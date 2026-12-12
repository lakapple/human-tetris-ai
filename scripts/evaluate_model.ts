/**
 * Evaluates an exported Teachable Machine Pose model (`model.json`,
 * `weights.bin`, `metadata.json`) against a `test_data/[classname]/*.jpg`
 * directory and prints classification metrics + confusion matrix to the CLI.
 *
 * Referenced from `tfjs_snippet.txt` (`@teachablemachine/pose@0.8` uses
 * PoseNet's `heatmapScores` + `offsets` concatenated along axis 2 as the
 * classifier input).
 *
 * Usage:
 *   deno run --allow-read --allow-net --allow-env scripts/evaluate_model.ts <modelDir> <testDataDir>
 */

import * as tf from "npm:@tensorflow/tfjs@3.21.0";
import * as posenet from "npm:@tensorflow-models/posenet@2.2.2";
import "npm:@tensorflow/tfjs-backend-wasm@3.21.0";
import jpeg from "npm:jpeg-js@0.4.4";
import UPNG from "npm:upng-js@2.1.0";
import { extname, join, resolve } from "jsr:@std/path@1";
import { walk } from "jsr:@std/fs@1";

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

interface WeightsManifestEntry {
  paths: string[];
  weights: tf.io.WeightsManifestEntry[];
}

interface ModelJson {
  modelTopology: Record<string, unknown>;
  weightsManifest: WeightsManifestEntry[];
}

const IMAGE_EXTENSIONS = new Set([".jpg", ".jpeg", ".png"]);

function decodeImageRGB(
  bytes: Uint8Array,
  ext: string,
): { data: Uint8Array; width: number; height: number } {
  if (ext === ".png") {
    const png = UPNG.decode(bytes);
    const rgba = new Uint8Array(UPNG.toRGBA8(png)[0]);
    const rgb = new Uint8Array(png.width * png.height * 3);
    for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
      rgb[j] = rgba[i];
      rgb[j + 1] = rgba[i + 1];
      rgb[j + 2] = rgba[i + 2];
    }
    return { data: rgb, width: png.width, height: png.height };
  }
  const decoded = jpeg.decode(bytes, { useTArray: true, formatAsRGBA: false });
  return { data: decoded.data, width: decoded.width, height: decoded.height };
}

function padAndResizeTo(
  imageTensor: tf.Tensor3D,
  targetH: number,
  targetW: number,
): tf.Tensor3D {
  const [height, width] = imageTensor.shape;
  const targetAspect = targetW / targetH;
  const aspect = width / height;

  let padT = 0;
  let padB = 0;
  let padL = 0;
  let padR = 0;

  if (aspect < targetAspect) {
    const padTotal = targetAspect * height - width;
    padL = Math.round(padTotal / 2);
    padR = Math.round(padTotal - padL);
  } else if (aspect > targetAspect) {
    const padTotal = width / targetAspect - height;
    padT = Math.round(padTotal / 2);
    padB = Math.round(padTotal - padT);
  }

  const padded = (padT || padB || padL || padR)
    ? tf.pad3d(imageTensor, [[padT, padB], [padL, padR], [0, 0]])
    : imageTensor;

  return tf.image.resizeBilinear(padded.toFloat(), [targetH, targetW]);
}

async function loadLocalClassifier(modelDir: string): Promise<tf.LayersModel> {
  const modelJsonPath = join(modelDir, "model.json");
  const modelJson: ModelJson = JSON.parse(await Deno.readTextFile(modelJsonPath));

  const weightSpecs: tf.io.WeightsManifestEntry[] = [];
  const buffers: Uint8Array[] = [];
  let totalBytes = 0;

  for (const group of modelJson.weightsManifest) {
    weightSpecs.push(...group.weights);
    for (const relPath of group.paths) {
      const data = await Deno.readFile(join(modelDir, relPath));
      buffers.push(data);
      totalBytes += data.byteLength;
    }
  }

  const merged = new Uint8Array(totalBytes);
  let offset = 0;
  for (const buf of buffers) {
    merged.set(buf, offset);
    offset += buf.byteLength;
  }

  const ioHandler: tf.io.IOHandler = {
    load: async () => ({
      modelTopology: modelJson.modelTopology,
      weightSpecs,
      weightData: merged.buffer,
    }),
  };

  return await tf.loadLayersModel(ioHandler);
}

async function collectImages(dir: string): Promise<string[]> {
  const files: string[] = [];
  for await (const entry of walk(dir, { includeDirs: false, followSymlinks: false })) {
    if (IMAGE_EXTENSIONS.has(extname(entry.path).toLowerCase())) {
      files.push(entry.path);
    }
  }
  files.sort();
  return files;
}

function fmtPct(v: number): string {
  return `${(v * 100).toFixed(2)}%`;
}

async function main() {
  if (Deno.args.length < 2) {
    console.error(
      "Usage: deno run --allow-read --allow-net --allow-env scripts/evaluate_model.ts <modelDir> <testDataDir>",
    );
    Deno.exit(1);
  }

  const modelDir = resolve(Deno.args[0]);
  const testDataDir = resolve(Deno.args[1]);

  await tf.setBackend("wasm");
  await tf.ready();

  const metadata: ModelMetadata = JSON.parse(
    await Deno.readTextFile(join(modelDir, "metadata.json")),
  );
  const labels = metadata.labels;
  const labelToIdx = new Map(labels.map((l, i) => [l, i]));

  const pnCfg = metadata.modelSettings?.posenet ?? {
    architecture: "MobileNetV1" as const,
    outputStride: 16 as const,
    inputResolution: 257,
    multiplier: 0.75 as const,
  };
  const res = typeof pnCfg.inputResolution === "number"
    ? { width: pnCfg.inputResolution, height: pnCfg.inputResolution }
    : pnCfg.inputResolution;

  console.log(`Model directory : ${modelDir}`);
  console.log(`Test data dir   : ${testDataDir}`);
  console.log(`TFJS backend    : ${tf.getBackend()}`);
  console.log(`Model labels (${labels.length}): ${labels.join(", ")}`);
  console.log(
    `PoseNet config  : ${pnCfg.architecture}, stride=${pnCfg.outputStride}, res=${res.width}x${res.height}, mult=${pnCfg.multiplier ?? 0.75}`,
  );

  const [classifier, net] = await Promise.all([
    loadLocalClassifier(modelDir),
    posenet.load({
      architecture: pnCfg.architecture,
      outputStride: pnCfg.outputStride,
      inputResolution: res,
      multiplier: pnCfg.multiplier ?? 0.75,
      ...(pnCfg.quantBytes ? { quantBytes: pnCfg.quantBytes } : {}),
    }),
  ]);
  console.log("Models loaded.\n");

  // Discover class subdirectories in testDataDir
  const testClassDirs: string[] = [];
  for await (const entry of Deno.readDir(testDataDir)) {
    if (entry.isDirectory) {
      testClassDirs.push(entry.name);
    }
  }
  testClassDirs.sort();

  const skippedClasses = testClassDirs.filter((c) => !labelToIdx.has(c));
  const evalClasses = testClassDirs.filter((c) => labelToIdx.has(c));

  if (skippedClasses.length > 0) {
    console.log(
      `Note: Skipping test folders not in model labels: ${skippedClasses.join(", ")}\n`,
    );
  }

  const n = labels.length;
  const confusion: number[][] = Array.from({ length: n }, () => Array(n).fill(0));
  const confSum = new Float64Array(n);
  const classCounts = new Int32Array(n);

  let totalImages = 0;
  let totalCorrect = 0;
  let totalErrors = 0;
  const tStart = performance.now();

  for (const className of evalClasses) {
    const trueIdx = labelToIdx.get(className)!;
    const images = await collectImages(join(testDataDir, className));
    let classCorrect = 0;

    for (const imgPath of images) {
      try {
        const bytes = await Deno.readFile(imgPath);
        const decoded = decodeImageRGB(bytes, extname(imgPath).toLowerCase());

        const probs = tf.tidy(() => {
          const img = tf.tensor3d(decoded.data, [decoded.height, decoded.width, 3], "int32");
          const resized = padAndResizeTo(img, res.height, res.width);
          // deno-lint-ignore no-explicit-any
          const { heatmapScores, offsets } = (net as any).baseModel.predict(resized);
          const concat = tf.concat([heatmapScores, offsets], 2).reshape([1, -1]);
          const logits = classifier.predict(concat) as tf.Tensor;
          return Array.from(logits.dataSync());
        });

        let predIdx = 0;
        let maxProb = probs[0];
        for (let j = 1; j < probs.length; j++) {
          if (probs[j] > maxProb) {
            maxProb = probs[j];
            predIdx = j;
          }
        }

        confusion[trueIdx][predIdx]++;
        classCounts[trueIdx]++;
        confSum[trueIdx] += maxProb;
        totalImages++;

        if (predIdx === trueIdx) {
          classCorrect++;
          totalCorrect++;
        }
      } catch (err) {
        totalErrors++;
        console.error(
          `  Error evaluating ${imgPath}:`,
          err instanceof Error ? err.message : err,
        );
      }
    }

    const acc = images.length > 0 ? classCorrect / images.length : 0;
    console.log(
      `Evaluated ${className.padEnd(18)}: ${classCorrect}/${images.length} (${fmtPct(acc)})`,
    );
  }

  const elapsedSec = (performance.now() - tStart) / 1000;

  // Per-class metrics
  console.log("\n=== Per-Class Metrics ===");
  const header =
    `${"Class".padEnd(18)} | ${"Support".padStart(7)} | ${"Correct".padStart(7)} | ${"Precision".padStart(9)} | ${"Recall".padStart(8)} | ${"F1-Score".padStart(8)} | ${"Avg Conf".padStart(8)}`;
  console.log(header);
  console.log("-".repeat(header.length));

  let macroP = 0;
  let macroR = 0;
  let macroF1 = 0;
  let weightedF1 = 0;
  let activeClasses = 0;

  for (let i = 0; i < n; i++) {
    const tp = confusion[i][i];
    const support = classCounts[i];
    let predTotal = 0;
    for (let r = 0; r < n; r++) predTotal += confusion[r][i];

    const precision = predTotal > 0 ? tp / predTotal : 0;
    const recall = support > 0 ? tp / support : 0;
    const f1 = (precision + recall) > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    const avgConf = support > 0 ? confSum[i] / support : 0;

    if (support > 0) {
      macroP += precision;
      macroR += recall;
      macroF1 += f1;
      weightedF1 += f1 * support;
      activeClasses++;
    }

    console.log(
      `${labels[i].padEnd(18)} | ${String(support).padStart(7)} | ${String(tp).padStart(7)} | ${fmtPct(precision).padStart(9)} | ${fmtPct(recall).padStart(8)} | ${fmtPct(f1).padStart(8)} | ${fmtPct(avgConf).padStart(8)}`,
    );
  }

  const overallAcc = totalImages > 0 ? totalCorrect / totalImages : 0;
  macroP = activeClasses > 0 ? macroP / activeClasses : 0;
  macroR = activeClasses > 0 ? macroR / activeClasses : 0;
  macroF1 = activeClasses > 0 ? macroF1 / activeClasses : 0;
  weightedF1 = totalImages > 0 ? weightedF1 / totalImages : 0;

  console.log("\n=== Overall Summary ===");
  console.log(`Total evaluated  : ${totalImages} images (errors: ${totalErrors})`);
  console.log(`Overall Accuracy : ${fmtPct(overallAcc)} (${totalCorrect}/${totalImages})`);
  console.log(`Macro Precision  : ${fmtPct(macroP)}`);
  console.log(`Macro Recall     : ${fmtPct(macroR)}`);
  console.log(`Macro F1-Score   : ${fmtPct(macroF1)}`);
  console.log(`Weighted F1-Score: ${fmtPct(weightedF1)}`);
  console.log(
    `Elapsed time     : ${elapsedSec.toFixed(1)}s (${totalImages > 0 ? ((elapsedSec * 1000) / totalImages).toFixed(1) : "0"} ms/image)`,
  );

  // Confusion Matrix
  console.log("\n=== Confusion Matrix (rows = true, cols = predicted) ===");
  const shortLabels = labels.map((l) => (l.length > 10 ? l.slice(0, 10) : l));
  const colW = 11;
  console.log(`${"True \\ Pred".padEnd(18)} | ${shortLabels.map((s) => s.padStart(colW)).join(" ")}`);
  console.log("-".repeat(21 + shortLabels.length * (colW + 1)));
  for (let r = 0; r < n; r++) {
    const rowStr = confusion[r].map((v) => String(v).padStart(colW)).join(" ");
    console.log(`${labels[r].padEnd(18)} | ${rowStr}`);
  }
}

if (import.meta.main) {
  await main();
}
