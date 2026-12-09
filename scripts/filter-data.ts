/**
 * Standalone PoseNet data filter for Human Tetris AI.
 *
 * Referenced from `tfjs_snippet.txt` (Teachable Machine Pose uses PoseNet
 * MobileNetV1 with outputStride 16, inputResolution 257x257, multiplier 0.75,
 * and minPartConfidence 0.5).
 *
 * Filters images from `/home/lakapple/Downloads/raw_data/[classname]/...` and
 * copies only images where all 12 body keypoints (excluding the 5 face
 * keypoints: nose, leftEye, rightEye, leftEar, rightEar) have confidence > 0.5
 * into `human-tetris-ai/raw_data/[classname]/image1.jpg, image2.jpg, ...`.
 *
 * Usage:
 *   deno run --allow-read --allow-write --allow-net --allow-env scripts/filter-data.ts [inputDir] [outputDir]
 */

import * as tf from "npm:@tensorflow/tfjs@3.21.0";
import * as posenet from "npm:@tensorflow-models/posenet@2.2.2";
import "npm:@tensorflow/tfjs-backend-wasm@3.21.0";
import jpeg from "npm:jpeg-js@0.4.4";
import { extname, fromFileUrl, join } from "jsr:@std/path@1";
import { emptyDir, ensureDir, walk } from "jsr:@std/fs@1";

const DEFAULT_INPUT_DIR = "/home/lakapple/Downloads/raw_data";
const DEFAULT_OUTPUT_DIR = fromFileUrl(new URL("../raw_data", import.meta.url));

const MIN_CONFIDENCE = 0.5;
const SKIP_FILTER_CLASSES = new Set(["unknown"]);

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

const IMAGE_EXTENSIONS = new Set([".jpg", ".jpeg"]);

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

function hasAllBodyKeypoints(pose: posenet.Pose, minConfidence: number): boolean {
  let validCount = 0;
  for (const kp of pose.keypoints) {
    if (BODY_KEYPOINTS.has(kp.part) && kp.score > minConfidence) {
      validCount++;
    }
  }
  return validCount === BODY_KEYPOINTS.size;
}

async function decodeImageToTensor(filePath: string): Promise<tf.Tensor3D> {
  const bytes = await Deno.readFile(filePath);
  const decoded = jpeg.decode(bytes, { useTArray: true, formatAsRGBA: false });
  return tf.tensor3d(decoded.data, [decoded.height, decoded.width, 3], "int32");
}

async function collectImages(dir: string): Promise<string[]> {
  const files: string[] = [];
  for await (const entry of walk(dir, { includeDirs: false, followSymlinks: false })) {
    const ext = extname(entry.path).toLowerCase();
    if (IMAGE_EXTENSIONS.has(ext)) {
      files.push(entry.path);
    }
  }
  files.sort();
  return files;
}

async function main() {
  const inputDir = Deno.args[0] ?? DEFAULT_INPUT_DIR;
  const outputDir = Deno.args[1] ?? DEFAULT_OUTPUT_DIR;

  console.log(`Input directory : ${inputDir}`);
  console.log(`Output directory: ${outputDir}`);
  console.log(`Filter criteria : all ${BODY_KEYPOINTS.size} body keypoints with confidence > ${MIN_CONFIDENCE}`);

  const net = await loadPoseNet();
  console.log("PoseNet loaded successfully.\n");

  await ensureDir(outputDir);

  const classDirs: string[] = [];
  for await (const entry of Deno.readDir(inputDir)) {
    if (entry.isDirectory) {
      classDirs.push(entry.name);
    }
  }
  classDirs.sort();

  let grandTotal = 0;
  let grandKept = 0;
  let grandErrors = 0;
  const startTime = performance.now();

  const summary: Array<{ className: string; total: number; kept: number; dropped: number; errors: number }> = [];

  for (const className of classDirs) {
    const classInputDir = join(inputDir, className);
    const classOutputDir = join(outputDir, className);
    await emptyDir(classOutputDir);

    const images = await collectImages(classInputDir);
    let kept = 0;
    let errors = 0;

    const skipFilter = SKIP_FILTER_CLASSES.has(className);
    console.log(
      `[${className}] Processing ${images.length} images${skipFilter ? " (skipping PoseNet filter)" : ""}...`,
    );

    for (let i = 0; i < images.length; i++) {
      const imgPath = images[i];
      let tensor: tf.Tensor3D | undefined;
      try {
        let shouldKeep = skipFilter;
        if (!skipFilter) {
          tensor = await decodeImageToTensor(imgPath);
          const pose = await net.estimateSinglePose(tensor, {
            flipHorizontal: false,
          });
          shouldKeep = hasAllBodyKeypoints(pose, MIN_CONFIDENCE);
        }

        if (shouldKeep) {
          kept++;
          const ext = extname(imgPath).toLowerCase() || ".jpg";
          const destPath = join(classOutputDir, `image${kept}${ext}`);
          await Deno.copyFile(imgPath, destPath);
        }
      } catch (err) {
        errors++;
        console.error(`  Error processing ${imgPath}:`, err instanceof Error ? err.message : err);
      } finally {
        tensor?.dispose();
      }

      if ((i + 1) % 100 === 0 || i + 1 === images.length) {
        console.log(`  [${className}] ${i + 1}/${images.length} processed (kept: ${kept}, dropped: ${i + 1 - kept - errors})`);
      }
    }

    const dropped = images.length - kept - errors;
    summary.push({ className, total: images.length, kept, dropped, errors });
    grandTotal += images.length;
    grandKept += kept;
    grandErrors += errors;
  }

  const elapsedSec = ((performance.now() - startTime) / 1000).toFixed(1);
  console.log("\n=== Summary ===");
  for (const row of summary) {
    const pct = row.total > 0 ? ((row.kept / row.total) * 100).toFixed(1) : "0.0";
    console.log(
      `${row.className.padEnd(18)} | total: ${String(row.total).padStart(4)} | kept: ${String(row.kept).padStart(4)} (${pct.padStart(5)}%) | dropped: ${String(row.dropped).padStart(4)} | errors: ${row.errors}`,
    );
  }
  const grandPct = grandTotal > 0 ? ((grandKept / grandTotal) * 100).toFixed(1) : "0.0";
  console.log("-----------------------------------------------------------------------");
  console.log(
    `${"TOTAL".padEnd(18)} | total: ${String(grandTotal).padStart(4)} | kept: ${String(grandKept).padStart(4)} (${grandPct.padStart(5)}%) | dropped: ${String(grandTotal - grandKept - grandErrors).padStart(4)} | errors: ${grandErrors}`,
  );
  console.log(`Done in ${elapsedSec}s. Active tensors: ${tf.memory().numTensors}`);
}

if (import.meta.main) {
  await main();
}
