/**
 * Generates augmented training data (e.g. `iteration_3/train_data`) from
 * `iteration_1/train_data`.
 *
 * Specifically targets Teachable Machine Pose's spatial grid sensitivity
 * (17x17 PoseNet heatmap) via:
 * - Zoom-out hallway/duo simulation (scale 0.72–0.85)
 * - Wider horizontal/vertical shifts (dx ±44px, dy ±16px)
 * - Stronger `unknown` coverage (3x total with zoom-out & shift)
 * - Built-in PoseNet validation (12/12 body keypoints > 0.5) on every augmented
 *   pose image, retrying with gentler transforms or skipping if any arm/leg
 *   keypoint drops below 0.5.
 *
 * Usage:
 *   deno run --allow-read --allow-write --allow-net --allow-env scripts/augment-data.ts [inputDir] [outputDir]
 */

import * as tf from "npm:@tensorflow/tfjs@3.21.0";
import * as posenet from "npm:@tensorflow-models/posenet@2.2.2";
import "npm:@tensorflow/tfjs-backend-wasm@3.21.0";
import jpeg from "npm:jpeg-js@0.4.4";
import { extname, fromFileUrl, join } from "jsr:@std/path@1";
import { emptyDir, ensureDir } from "jsr:@std/fs@1";

const DEFAULT_INPUT_DIR = fromFileUrl(
  new URL("../iteration_1/train_data", import.meta.url),
);
const DEFAULT_OUTPUT_DIR = fromFileUrl(
  new URL("../iteration_2/train_data", import.meta.url),
);

const IMAGE_EXTENSIONS = new Set([".jpg", ".jpeg"]);

// Classes where horizontal flip preserves the label.
// Asymmetric classes (balance_left/right, robot_left/right) are NEVER flipped.
const SYMMETRIC_CLASSES = new Set(["absolute_cinema", "x_shaped", "unknown"]);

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

const MIN_BODY_CONFIDENCE = 0.5;
const FALLBACK_SCALES = [0.84, 0.90, 0.96, 1.04, 1.08];
const JPEG_QUALITY = 90;
const SEED = 20261209;

interface AugParams {
  dx: number; // horizontal shift in pixels (+ = right, - = left)
  dy: number; // vertical shift in pixels (+ = down, - = up)
  scale: number; // >1 zooms in, <1 zooms out
  angleDeg: number; // rotation in degrees
  flipH: boolean;
  brightness: number; // additive [-24, +24]
  contrast: number; // multiplicative [0.85, 1.15]
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randRange(rng: () => number, min: number, max: number): number {
  return min + rng() * (max - min);
}

function clampByte(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : v | 0;
}

function softenParams(p: AugParams): AugParams {
  return {
    dx: p.dx * 0.6,
    dy: p.dy * 0.6,
    scale: 1 + (p.scale - 1) * 0.6,
    angleDeg: p.angleDeg * 0.6,
    flipH: p.flipH,
    brightness: p.brightness * 0.7,
    contrast: 1 + (p.contrast - 1) * 0.7,
  };
}

/**
 * Applies horizontal flip, rotation, scale, translation (with border pixel
 * replication to avoid harsh black bars), and brightness/contrast jitter.
 */
function transformRGBA(
  src: Uint8Array,
  width: number,
  height: number,
  p: AugParams,
): Uint8Array {
  const dst = new Uint8Array(width * height * 4);
  const cx = (width - 1) / 2;
  const cy = (height - 1) / 2;
  const rad = (-p.angleDeg * Math.PI) / 180;
  const cosA = Math.cos(rad) / p.scale;
  const sinA = Math.sin(rad) / p.scale;
  const maxX = width - 1;
  const maxY = height - 1;

  for (let y = 0; y < height; y++) {
    const ty = y - cy - p.dy;
    for (let x = 0; x < width; x++) {
      const tx = x - cx - p.dx;

      // Inverse mapping into source coordinates
      let sx = tx * cosA - ty * sinA + cx;
      let sy = tx * sinA + ty * cosA + cy;

      if (p.flipH) {
        sx = maxX - sx;
      }

      // Clamp to border (replicate edge pixels)
      if (sx < 0) sx = 0;
      else if (sx > maxX) sx = maxX;
      if (sy < 0) sy = 0;
      else if (sy > maxY) sy = maxY;

      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const x1 = x0 < maxX ? x0 + 1 : maxX;
      const y1 = y0 < maxY ? y0 + 1 : maxY;
      const fx = sx - x0;
      const fy = sy - y0;

      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;

      const i00 = (y0 * width + x0) * 4;
      const i10 = (y0 * width + x1) * 4;
      const i01 = (y1 * width + x0) * 4;
      const i11 = (y1 * width + x1) * 4;

      const outIdx = (y * width + x) * 4;
      for (let c = 0; c < 3; c++) {
        const val =
          src[i00 + c] * w00 +
          src[i10 + c] * w10 +
          src[i01 + c] * w01 +
          src[i11 + c] * w11;
        const adj = (val - 128) * p.contrast + 128 + p.brightness;
        dst[outIdx + c] = clampByte(Math.round(adj));
      }
      dst[outIdx + 3] = 255;
    }
  }

  return dst;
}

function rgbaToRgb(rgba: Uint8Array): Uint8Array {
  const pixels = rgba.length / 4;
  const rgb = new Uint8Array(pixels * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgb[j] = rgba[i];
    rgb[j + 1] = rgba[i + 1];
    rgb[j + 2] = rgba[i + 2];
  }
  return rgb;
}

async function loadPoseNet(): Promise<posenet.PoseNet> {
  await tf.setBackend("wasm");
  await tf.ready();
  console.log(`TensorFlow.js backend: ${tf.getBackend()}`);

  return await posenet.load({
    architecture: "MobileNetV1",
    outputStride: 16,
    inputResolution: { width: 257, height: 257 },
    multiplier: 0.75,
  });
}

async function hasAllBodyKeypoints(
  net: posenet.PoseNet,
  rgba: Uint8Array,
  width: number,
  height: number,
): Promise<boolean> {
  const rgb = rgbaToRgb(rgba);
  const tensor = tf.tensor3d(rgb, [height, width, 3], "int32");
  try {
    const pose = await net.estimateSinglePose(tensor, { flipHorizontal: false });
    let valid = 0;
    for (const kp of pose.keypoints) {
      if (BODY_KEYPOINTS.has(kp.part) && kp.score > MIN_BODY_CONFIDENCE) {
        valid++;
      }
    }
    return valid === BODY_KEYPOINTS.size;
  } finally {
    tensor.dispose();
  }
}

function buildAugPlans(className: string, rng: () => number): AugParams[] {
  const canFlip = SYMMETRIC_CLASSES.has(className);

  if (className === "unknown") {
    // 2 augmented copies per unknown image (original + 2 = 3x total)
    return [
      {
        dx: randRange(rng, -42, 42),
        dy: randRange(rng, -18, 18),
        scale: randRange(rng, 0.70, 0.92),
        angleDeg: randRange(rng, -8, 8),
        flipH: canFlip && rng() < 0.5,
        brightness: randRange(rng, -24, 24),
        contrast: randRange(rng, 0.85, 1.15),
      },
      {
        dx: randRange(rng, -42, 42),
        dy: randRange(rng, -18, 18),
        scale: randRange(rng, 0.86, 1.08),
        angleDeg: randRange(rng, -8, 8),
        flipH: canFlip && rng() < 0.5,
        brightness: randRange(rng, -24, 24),
        contrast: randRange(rng, 0.85, 1.15),
      },
    ];
  }

  // Stratified 3 augmented copies per pose image (original + 3 = 4x total):
  // 1) Zoom-out hallway/duo simulation (0.72–0.85) + moderate shift
  // 2) Shifted LEFT (covers off-center left positions in P1/P2 boxes)
  // 3) Shifted RIGHT (covers off-center right positions in P1/P2 boxes)
  return [
    {
      dx: randRange(rng, -28, 28),
      dy: randRange(rng, -16, 16),
      scale: randRange(rng, 0.72, 0.85),
      angleDeg: randRange(rng, -6, 6),
      flipH: canFlip && rng() < 0.5,
      brightness: randRange(rng, -22, 22),
      contrast: randRange(rng, 0.86, 1.14),
    },
    {
      dx: randRange(rng, -44, -14),
      dy: randRange(rng, -16, 16),
      scale: randRange(rng, 0.80, 1.04),
      angleDeg: randRange(rng, -5, 5),
      flipH: false,
      brightness: randRange(rng, -20, 20),
      contrast: randRange(rng, 0.88, 1.12),
    },
    {
      dx: randRange(rng, 14, 44),
      dy: randRange(rng, -16, 16),
      scale: randRange(rng, 0.80, 1.04),
      angleDeg: randRange(rng, -5, 5),
      flipH: false,
      brightness: randRange(rng, -20, 20),
      contrast: randRange(rng, 0.88, 1.12),
    },
  ];
}

async function main() {
  const inputDir = Deno.args[0] ?? DEFAULT_INPUT_DIR;
  const outputDir = Deno.args[1] ?? DEFAULT_OUTPUT_DIR;
  const rng = mulberry32(SEED);

  console.log(`Input directory : ${inputDir}`);
  console.log(`Output directory: ${outputDir}`);

  const net = await loadPoseNet();
  console.log("PoseNet loaded for 12/12 body keypoint validation.\n");

  await ensureDir(outputDir);

  const classDirs: string[] = [];
  for await (const entry of Deno.readDir(inputDir)) {
    if (entry.isDirectory) {
      classDirs.push(entry.name);
    }
  }
  classDirs.sort();

  const startTime = performance.now();
  let grandOrig = 0;
  let grandTotal = 0;
  let grandRetried = 0;
  let grandSkipped = 0;

  for (const className of classDirs) {
    const srcClassDir = join(inputDir, className);
    const dstClassDir = join(outputDir, className);
    await emptyDir(dstClassDir);

    const files: string[] = [];
    for await (const entry of Deno.readDir(srcClassDir)) {
      if (entry.isFile && IMAGE_EXTENSIONS.has(extname(entry.name).toLowerCase())) {
        files.push(entry.name);
      }
    }
    files.sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));

    const validatePose = className !== "unknown";
    let outCount = 0;
    let retried = 0;
    let skipped = 0;

    for (const fname of files) {
      const srcPath = join(srcClassDir, fname);
      const rawBytes = await Deno.readFile(srcPath);

      // 1. Copy original image
      outCount++;
      await Deno.writeFile(join(dstClassDir, `image${outCount}.jpg`), rawBytes);

      // 2. Generate augmented variants
      const decoded = jpeg.decode(rawBytes, { useTArray: true, formatAsRGBA: true });
      const plans = buildAugPlans(className, rng);

      for (const initialParams of plans) {
        const candidates: AugParams[] = [
          initialParams,
          softenParams(initialParams),
          ...FALLBACK_SCALES.map((fallbackScale) => ({
            dx: initialParams.dx * 0.45,
            dy: initialParams.dy * 0.45,
            scale: fallbackScale,
            angleDeg: initialParams.angleDeg * 0.5,
            flipH: initialParams.flipH,
            brightness: initialParams.brightness,
            contrast: initialParams.contrast,
          })),
        ];

        let acceptedRGBA: Uint8Array | null = null;
        for (let attempt = 0; attempt < candidates.length; attempt++) {
          const candidate = transformRGBA(
            decoded.data,
            decoded.width,
            decoded.height,
            candidates[attempt],
          );
          if (!validatePose || await hasAllBodyKeypoints(net, candidate, decoded.width, decoded.height)) {
            acceptedRGBA = candidate;
            if (attempt > 0) retried++;
            break;
          }
        }

        if (acceptedRGBA) {
          const encoded = jpeg.encode(
            { data: acceptedRGBA, width: decoded.width, height: decoded.height },
            JPEG_QUALITY,
          );
          outCount++;
          await Deno.writeFile(join(dstClassDir, `image${outCount}.jpg`), encoded.data);
        } else {
          skipped++;
        }
      }
    }

    grandOrig += files.length;
    grandTotal += outCount;
    grandRetried += retried;
    grandSkipped += skipped;
    console.log(
      `${className.padEnd(18)} | orig: ${String(files.length).padStart(4)} -> total: ${String(outCount).padStart(4)} (${(outCount / files.length).toFixed(1)}x) | retried: ${retried}, skipped: ${skipped}`,
    );
  }

  const elapsedSec = ((performance.now() - startTime) / 1000).toFixed(1);
  console.log("-----------------------------------------------------------------------------");
  console.log(
    `${"TOTAL".padEnd(18)} | orig: ${String(grandOrig).padStart(4)} -> total: ${String(grandTotal).padStart(4)} (${(grandTotal / grandOrig).toFixed(2)}x) | retried: ${grandRetried}, skipped: ${grandSkipped} in ${elapsedSec}s`,
  );
}

if (import.meta.main) {
  await main();
}
