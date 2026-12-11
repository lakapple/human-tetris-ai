import { normalizeModelLabel } from "../poses.ts";
import type { InferenceBackend, Keypoint, PosePrediction } from "../types.ts";
import { getPoseNet, getTf, initInferenceBackend } from "./backend.ts";

interface ModelMetadata {
  modelName?: string;
  labels: string[];
  modelSettings?: {
    posenet?: {
      architecture: "MobileNetV1" | "ResNet50";
      outputStride: 8 | 16 | 32;
      inputResolution: number | { width: number; height: number };
      multiplier?: 0.5 | 0.75 | 1.0;
      quantBytes?: 1 | 2 | 4;
    };
  };
}

const BODY_KEYPOINTS = new Set([
  "leftShoulder",
  "rightShoulder",
  "leftElbow",
  "rightElbow",
  "leftWrist",
  "rightWrist",
  "leftHip",
  "rightHip",
  "leftKnee",
  "rightKnee",
  "leftAnkle",
  "rightAnkle",
]);

const MIN_VISIBLE_BODY_KEYPOINTS = 6;

interface PadBox {
  padT: number;
  padB: number;
  padL: number;
  padR: number;
  paddedW: number;
  paddedH: number;
}

interface FocusBox {
  cx: number;
  cy: number;
  side: number;
}

function computePadBox(
  imgH: number,
  imgW: number,
  targetH: number,
  targetW: number,
): PadBox {
  const targetAspect = targetW / targetH;
  const aspect = imgW / imgH;

  let padT = 0;
  let padB = 0;
  let padL = 0;
  let padR = 0;

  if (aspect < targetAspect) {
    const padTotal = targetAspect * imgH - imgW;
    padL = Math.round(padTotal / 2);
    padR = Math.round(padTotal - padL);
  } else if (aspect > targetAspect) {
    const padTotal = imgW / targetAspect - imgH;
    padT = Math.round(padTotal / 2);
    padB = Math.round(padTotal - padT);
  }

  return {
    padT,
    padB,
    padL,
    padR,
    paddedW: imgW + padL + padR,
    paddedH: imgH + padT + padB,
  };
}

// deno-lint-ignore no-explicit-any
function padAndResizeTo(tf: any, imageTensor: any, targetH: number, targetW: number): any {
  const [height, width] = imageTensor.shape;
  const { padT, padB, padL, padR } = computePadBox(height, width, targetH, targetW);

  const padded = (padT || padB || padL || padR)
    ? tf.pad3d(imageTensor, [[padT, padB], [padL, padR], [0, 0]])
    : imageTensor;

  return tf.image.resizeBilinear(padded.toFloat(), [targetH, targetW]);
}

interface RawPose {
  score: number;
  keypoints: Array<{
    part: string;
    score: number;
    position: { x: number; y: number };
  }>;
}

function selectPrimaryPose(poses: RawPose[], targetW: number, targetH: number): RawPose | null {
  if (!poses || poses.length === 0) return null;
  if (poses.length === 1) return poses[0];

  const cx = targetW * 0.5;
  const cy = targetH * 0.5;
  const maxDist = Math.hypot(cx, cy);

  let bestPose = poses[0];
  let bestRank = -1;

  for (const pose of poses) {
    let sumX = 0;
    let sumY = 0;
    let validCount = 0;

    for (const kp of pose.keypoints) {
      if (kp.score >= 0.5) {
        sumX += kp.position.x;
        sumY += kp.position.y;
        validCount++;
      }
    }

    if (validCount === 0) continue;
    const meanX = sumX / validCount;
    const meanY = sumY / validCount;
    const distNorm = Math.hypot(meanX - cx, meanY - cy) / maxDist;
    // Prefer the highest-confidence person closest to the center of the 1:1 player box
    const centerBias = 1.0 - 0.45 * distNorm;
    const rank = pose.score * centerBias;

    if (rank > bestRank) {
      bestRank = rank;
      bestPose = pose;
    }
  }

  return bestPose;
}

function normalizePoseKeypoints(
  pose: RawPose | null,
  targetW: number,
  targetH: number,
  srcW: number,
  srcH: number,
): Keypoint[] {
  if (!pose) return [];
  const pad = computePadBox(srcH, srcW, targetH, targetW);
  return pose.keypoints.map((kp) => {
    const paddedX = (kp.position.x / targetW) * pad.paddedW;
    const paddedY = (kp.position.y / targetH) * pad.paddedH;
    return {
      part: kp.part,
      score: Math.max(0, Math.min(1, kp.score)),
      position: {
        x: Math.max(0, Math.min(1, (paddedX - pad.padL) / srcW)),
        y: Math.max(0, Math.min(1, (paddedY - pad.padT) / srcH)),
      },
    };
  });
}

/**
 * Wraps one PoseNet + Teachable Machine classifier pair.
 * Single mode creates 1 instance; Duo mode creates 2 independent instances
 * (left camera half and right camera half).
 */
export class PoseClassifierInstance {
  public readonly name: string;
  public labels: string[] = [];
  public activeBackend: InferenceBackend = "cpu";
  private inputRes = { width: 257, height: 257 };
  private outputStride = 16;
  // deno-lint-ignore no-explicit-any
  private classifier: any = null;
  // deno-lint-ignore no-explicit-any
  private posenetModel: any = null;
  private disposed = false;
  private smoothedKeypoints: Keypoint[] = [];
  private focusBox: FocusBox | null = null;
  private missedFocusFrames = 0;

  constructor(name: string) {
    this.name = name;
  }

  public async load(
    modelBaseUrl = "/model",
    preferredBackend?: InferenceBackend,
  ): Promise<InferenceBackend> {
    const tf = getTf();
    const posenet = getPoseNet();

    const order: InferenceBackend[] = preferredBackend
      ? [preferredBackend, "webgl", "cpu"]
      : ["webgpu", "webgl", "cpu"];
    this.activeBackend = await initInferenceBackend(order);

    const metaRes = await fetch(`${modelBaseUrl}/metadata.json`);
    if (!metaRes.ok) {
      throw new Error(`Không tải được metadata.json (${metaRes.status})`);
    }
    const metadata: ModelMetadata = await metaRes.json();
    this.labels = metadata.labels;

    const pnCfg = metadata.modelSettings?.posenet ?? {
      architecture: "MobileNetV1" as const,
      outputStride: 16 as const,
      inputResolution: 257,
      multiplier: 0.75 as const,
    };

    this.outputStride = pnCfg.outputStride ?? 16;
    this.inputRes = typeof pnCfg.inputResolution === "number"
      ? { width: pnCfg.inputResolution, height: pnCfg.inputResolution }
      : pnCfg.inputResolution;

    const loadModels = async () => {
      const [classifier, net] = await Promise.all([
        tf.loadLayersModel(`${modelBaseUrl}/model.json`),
        posenet.load({
          architecture: pnCfg.architecture,
          outputStride: this.outputStride,
          inputResolution: this.inputRes,
          multiplier: pnCfg.multiplier ?? 0.75,
          ...(pnCfg.quantBytes ? { quantBytes: pnCfg.quantBytes } : {}),
        }),
      ]);
      this.classifier = classifier;
      this.posenetModel = net;
      await this.warmup();
    };

    try {
      await loadModels();
    } catch (err) {
      if (this.activeBackend === "webgpu") {
        console.warn(
          `[${this.name}] WebGPU inference warmup failed, falling back to WebGL:`,
          err,
        );
        this.dispose();
        this.disposed = false;
        this.activeBackend = await initInferenceBackend(["webgl", "cpu"]);
        await loadModels();
      } else {
        throw err;
      }
    }

    return this.activeBackend;
  }

  private async warmup(): Promise<void> {
    const tf = getTf();
    const logits = tf.tidy(() => {
      const dummy = tf.zeros([this.inputRes.height, this.inputRes.width, 3], "int32");
      const resized = padAndResizeTo(tf, dummy, this.inputRes.height, this.inputRes.width);
      const { heatmapScores, offsets } = this.posenetModel.baseModel.predict(resized);
      const concat = tf.concat([heatmapScores, offsets], 2).reshape([1, -1]);
      return this.classifier.predict(concat);
    });
    try {
      await logits.data();
    } finally {
      logits.dispose();
    }
  }

  public async predict(inputCanvas: HTMLCanvasElement): Promise<PosePrediction> {
    if (this.disposed || !this.classifier || !this.posenetModel) {
      return {
        topLabel: "unknown",
        topConfidence: 0,
        probabilities: {},
      };
    }

    const tf = getTf();
    const posenet = getPoseNet();
    const srcW = inputCanvas.width || this.inputRes.width;
    const srcH = inputCanvas.height || this.inputRes.height;
    const cropRect = this.getCropRect(srcW, srcH);

    const outTensors = tf.tidy(() => {
      const img = tf.browser.fromPixels(inputCanvas);
      const cropped = (cropRect.side < srcW || cropRect.side < srcH)
        ? tf.slice(img, [cropRect.y0, cropRect.x0, 0], [cropRect.side, cropRect.side, 3])
        : img;
      const resized = padAndResizeTo(tf, cropped, this.inputRes.height, this.inputRes.width);
      const { heatmapScores, offsets, displacementFwd, displacementBwd } =
        this.posenetModel.baseModel.predict(resized);
      const concat = tf.concat([heatmapScores, offsets], 2).reshape([1, -1]);
      const probsTensor = this.classifier.predict(concat);
      return { probsTensor, heatmapScores, offsets, displacementFwd, displacementBwd };
    });

    let probsData: Float32Array | Int32Array | Uint8Array;
    // deno-lint-ignore no-explicit-any
    let scoresBuf: any;
    // deno-lint-ignore no-explicit-any
    let offsetsBuf: any;
    // deno-lint-ignore no-explicit-any
    let fwdBuf: any;
    // deno-lint-ignore no-explicit-any
    let bwdBuf: any;

    try {
      // Async .data() / .buffer() is mandatory on TF.js WebGPU backend (never call .dataSync()).
      [probsData, scoresBuf, offsetsBuf, fwdBuf, bwdBuf] = await Promise.all([
        outTensors.probsTensor.data(),
        outTensors.heatmapScores.buffer(),
        outTensors.offsets.buffer(),
        outTensors.displacementFwd.buffer(),
        outTensors.displacementBwd.buffer(),
      ]);
    } finally {
      outTensors.probsTensor.dispose();
      outTensors.heatmapScores.dispose();
      outTensors.offsets.dispose();
      outTensors.displacementFwd.dispose();
      outTensors.displacementBwd.dispose();
    }

    const probabilities: Record<string, number> = {};
    let bestIdx = 0;
    let bestProb = -1;

    for (let i = 0; i < this.labels.length; i++) {
      const label = this.labels[i];
      const p = probsData[i] ?? 0;
      probabilities[label] = p;
      if (p > bestProb) {
        bestProb = p;
        bestIdx = i;
      }
    }

    // Group keypoints per distinct person using PoseNet displacement vectors,
    // then select only the primary foreground person so background people never stitch in.
    const rawPoses: RawPose[] = posenet.decodeMultiplePoses(
      scoresBuf,
      offsetsBuf,
      fwdBuf,
      bwdBuf,
      this.outputStride,
      3,
      0.5,
      20,
    );
    const primaryPose = selectPrimaryPose(
      rawPoses,
      this.inputRes.width,
      this.inputRes.height,
    );
    const cropKeypoints = normalizePoseKeypoints(
      primaryPose,
      this.inputRes.width,
      this.inputRes.height,
      cropRect.side,
      cropRect.side,
    );
    const rawKeypoints = cropKeypoints.map((kp) => ({
      part: kp.part,
      score: kp.score,
      position: {
        x: Math.max(0, Math.min(1, (cropRect.x0 + kp.position.x * cropRect.side) / srcW)),
        y: Math.max(0, Math.min(1, (cropRect.y0 + kp.position.y * cropRect.side) / srcH)),
      },
    }));
    this.updateFocusBox(rawKeypoints);
    const keypoints = this.smoothKeypoints(rawKeypoints);

    const visibleBodyCount = rawKeypoints.filter(
      (kp) => BODY_KEYPOINTS.has(kp.part) && kp.score >= 0.35,
    ).length;

    const rawLabel = visibleBodyCount >= MIN_VISIBLE_BODY_KEYPOINTS
      ? (this.labels[bestIdx] ?? "unknown")
      : "unknown";
    const topLabel = normalizeModelLabel(rawLabel);
    return {
      topLabel,
      topConfidence: topLabel === "unknown" && visibleBodyCount < MIN_VISIBLE_BODY_KEYPOINTS
        ? 1.0
        : Math.max(0, bestProb),
      probabilities,
      keypoints,
    };
  }

  public dispose(): void {
    this.disposed = true;
    try {
      if (this.classifier && typeof this.classifier.dispose === "function") {
        this.classifier.dispose();
      }
    } catch {
      // ignore
    }
    try {
      if (this.posenetModel && typeof this.posenetModel.dispose === "function") {
        this.posenetModel.dispose();
      }
    } catch {
      // ignore
    }
    this.classifier = null;
    this.posenetModel = null;
    this.smoothedKeypoints = [];
    this.focusBox = null;
    this.missedFocusFrames = 0;
  }

  private getCropRect(srcW: number, srcH: number): { x0: number; y0: number; side: number } {
    const fullSide = Math.min(srcW, srcH);
    if (!this.focusBox) {
      return { x0: 0, y0: 0, side: fullSide };
    }
    const side = Math.max(32, Math.min(fullSide, Math.round(this.focusBox.side * fullSide)));
    const x0 = Math.max(0, Math.min(srcW - side, Math.round(this.focusBox.cx * srcW - side / 2)));
    const y0 = Math.max(0, Math.min(srcH - side, Math.round(this.focusBox.cy * srcH - side / 2)));
    return { x0, y0, side };
  }

  public captureFocusedPng(inputCanvas: HTMLCanvasElement): string | null {
    try {
      const srcW = inputCanvas.width || this.inputRes.width;
      const srcH = inputCanvas.height || this.inputRes.height;
      const { x0, y0, side } = this.getCropRect(srcW, srcH);
      const canvas = document.createElement("canvas");
      canvas.width = side;
      canvas.height = side;
      const ctx = canvas.getContext("2d");
      if (!ctx) return null;
      ctx.drawImage(inputCanvas, x0, y0, side, side, 0, 0, side, side);
      return canvas.toDataURL("image/png");
    } catch {
      return null;
    }
  }

  private updateFocusBox(keypoints: Keypoint[]): void {
    const valid = keypoints.filter((kp) => kp.score >= 0.35);
    const hasAnkle = valid.some(
      (kp) => kp.part === "leftAnkle" || kp.part === "rightAnkle",
    );

    // Never zoom in if ankles aren't visible — otherwise the crop can lock onto
    // the upper body in a feedback loop and permanently cut off the legs.
    if (valid.length < 7 || !hasAnkle) {
      this.missedFocusFrames++;
      if (this.missedFocusFrames >= 3) {
        this.focusBox = null;
      } else if (this.focusBox) {
        this.focusBox = {
          cx: this.focusBox.cx + (0.5 - this.focusBox.cx) * 0.35,
          cy: this.focusBox.cy + (0.5 - this.focusBox.cy) * 0.35,
          side: this.focusBox.side + (1.0 - this.focusBox.side) * 0.35,
        };
      }
      return;
    }

    this.missedFocusFrames = 0;
    let minX = 1;
    let maxX = 0;
    let minY = 1;
    let maxY = 0;
    for (const kp of valid) {
      minX = Math.min(minX, kp.position.x);
      maxX = Math.max(maxX, kp.position.x);
      minY = Math.min(minY, kp.position.y);
      maxY = Math.max(maxY, kp.position.y);
    }

    const bw = maxX - minX;
    const bh = maxY - minY;
    const targetCx = (minX + maxX) / 2;
    const targetCy = (minY + maxY) / 2 - bh * 0.03;
    const targetSide = Math.max(0.72, Math.min(1.0, Math.max(bw * 1.55, bh * 1.38)));

    if (!this.focusBox) {
      this.focusBox = { cx: targetCx, cy: targetCy, side: targetSide };
      return;
    }

    const alpha = 0.25;
    this.focusBox = {
      cx: this.focusBox.cx + (targetCx - this.focusBox.cx) * alpha,
      cy: this.focusBox.cy + (targetCy - this.focusBox.cy) * alpha,
      side: this.focusBox.side + (targetSide - this.focusBox.side) * alpha,
    };
  }

  private smoothKeypoints(next: Keypoint[]): Keypoint[] {
    if (next.length === 0) {
      this.smoothedKeypoints = [];
      return [];
    }
    if (this.smoothedKeypoints.length !== next.length) {
      this.smoothedKeypoints = next.map((kp) => ({
        part: kp.part,
        score: kp.score,
        position: { x: kp.position.x, y: kp.position.y },
      }));
      return this.smoothedKeypoints;
    }

    const alpha = 0.6;
    const out: Keypoint[] = new Array(next.length);
    for (let i = 0; i < next.length; i++) {
      const prev = this.smoothedKeypoints[i];
      const cur = next[i];
      const jump = Math.hypot(
        cur.position.x - prev.position.x,
        cur.position.y - prev.position.y,
      );
      // If a joint reappears after being low-confidence or makes a legitimate fast move, snap cleanly
      if (prev.score < 0.5 || cur.score < 0.5 || jump > 0.22) {
        out[i] = {
          part: cur.part,
          score: cur.score,
          position: { x: cur.position.x, y: cur.position.y },
        };
      } else {
        out[i] = {
          part: cur.part,
          score: cur.score,
          position: {
            x: prev.position.x + (cur.position.x - prev.position.x) * alpha,
            y: prev.position.y + (cur.position.y - prev.position.y) * alpha,
          },
        };
      }
    }
    this.smoothedKeypoints = out;
    return out;
  }
}
