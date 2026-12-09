/**
 * Deduplicates images inside each class directory using:
 *   1. Exact SHA-256 content hash
 *   2. PoseNet `heatmapScores` (17x17x17) RMSE <= threshold
 *
 * Matches Teachable Machine Pose's PoseNet config (MobileNetV1, stride 16,
 * inputResolution 257x257, multiplier 0.75).
 *
 * Usage:
 *   deno run --allow-read --allow-write --allow-net --allow-env scripts/dedup-data.ts [targetDir] [--threshold=0.03] [--dry-run] [--sweep]
 */

import * as tf from "@tensorflow/tfjs";
import * as posenet from "@tensorflow-models/posenet";
import "@tensorflow/tfjs-backend-wasm";
import jpeg from "jpeg-js";
import { extname, fromFileUrl, join } from "@std/path";

const DEFAULT_TARGET_DIR = fromFileUrl(new URL("../raw_data", import.meta.url));
const DEFAULT_THRESHOLD = 0.01;
const DEFAULT_MAX_DIFF = 0.2;
const INPUT_RES = 257;
const IMAGE_EXTENSIONS = new Set([".jpg", ".jpeg"]);

async function sha256Hex(bytes: Uint8Array<ArrayBuffer>): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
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

function heatmapRmseWithin(
  a: Float32Array,
  b: Float32Array,
  threshold: number,
  maxCellDiff: number,
): boolean {
  const maxSqSum = threshold * threshold * a.length;
  let sqSum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    if (d > maxCellDiff || d < -maxCellDiff) return false;
    sqSum += d * d;
    if (sqSum > maxSqSum) return false;
  }
  return true;
}

function parseNumericArg(args: string[], prefix: string, fallback: number): number {
  const flag = args.find((a) => a.startsWith(prefix));
  if (!flag) return fallback;
  const val = Number(flag.slice(prefix.length));
  return Number.isFinite(val) && val >= 0 ? val : fallback;
}

async function main() {
  const positional = Deno.args.filter((a) => !a.startsWith("--"));
  const dryRun = Deno.args.includes("--dry-run");
  const sweep = Deno.args.includes("--sweep");
  const threshold = parseNumericArg(Deno.args, "--threshold=", DEFAULT_THRESHOLD);
  const maxDiff = parseNumericArg(Deno.args, "--max-diff=", DEFAULT_MAX_DIFF);
  const targetDir = positional[0] ?? DEFAULT_TARGET_DIR;

  await tf.setBackend("wasm");
  await tf.ready();

  console.log(`Target directory : ${targetDir}`);
  console.log(`TFJS backend     : ${tf.getBackend()}`);
  console.log(
    `Mode             : PoseNet heatmapScores RMSE <= ${threshold} & maxCellDiff <= ${maxDiff}${dryRun ? " (dry-run)" : ""}${sweep ? " (sweep)" : ""}`,
  );

  const net = await posenet.load({
    architecture: "MobileNetV1",
    outputStride: 16,
    inputResolution: { width: INPUT_RES, height: INPUT_RES },
    multiplier: 0.75,
  });
  console.log("PoseNet loaded.\n");

  const classDirs: string[] = [];
  for await (const entry of Deno.readDir(targetDir)) {
    if (entry.isDirectory) classDirs.push(entry.name);
  }
  classDirs.sort();

  const sweepPairs: Array<[number, number]> = [
    [0.006, 0.12],
    [0.008, 0.15],
    [0.01, 0.2],
    [0.012, 0.25],
  ];
  let grandTotal = 0;
  let grandExact = 0;
  let grandNear = 0;
  let grandKept = 0;

  for (const cls of classDirs) {
    const dir = join(targetDir, cls);
    const files: string[] = [];
    for await (const entry of Deno.readDir(dir)) {
      if (entry.isFile && IMAGE_EXTENSIONS.has(extname(entry.name).toLowerCase())) {
        files.push(entry.name);
      }
    }
    files.sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));

    const seenExact = new Set<string>();
    const uniqueHeatmaps: Float32Array[] = [];
    const keptHeatmaps: Float32Array[] = [];
    let exactRemoved = 0;
    let nearRemoved = 0;

    for (const file of files) {
      const fullPath = join(dir, file);
      const bytes = await Deno.readFile(fullPath);
      const hash = await sha256Hex(bytes);

      if (seenExact.has(hash)) {
        exactRemoved++;
        if (!dryRun && !sweep) await Deno.remove(fullPath);
        continue;
      }
      seenExact.add(hash);

      const decoded = jpeg.decode(bytes, { useTArray: true, formatAsRGBA: false });
      const heatmap = tf.tidy(() => {
        const img = tf.tensor3d(
          decoded.data,
          [decoded.height, decoded.width, 3],
          "int32",
        );
        const resized = padAndResizeTo(img, INPUT_RES, INPUT_RES);
        // deno-lint-ignore no-explicit-any
        const { heatmapScores } = (net as any).baseModel.predict(resized);
        return new Float32Array(heatmapScores.dataSync());
      });

      if (sweep) {
        uniqueHeatmaps.push(heatmap);
      } else if (
        threshold > 0 &&
        keptHeatmaps.some((k) => heatmapRmseWithin(k, heatmap, threshold, maxDiff))
      ) {
        nearRemoved++;
        if (!dryRun) await Deno.remove(fullPath);
      } else {
        keptHeatmaps.push(heatmap);
      }
    }

    if (sweep) {
      const cols = sweepPairs.map(([t, md]) => {
        const kept: Float32Array[] = [];
        for (const h of uniqueHeatmaps) {
          if (!kept.some((k) => heatmapRmseWithin(k, h, t, md))) kept.push(h);
        }
        return `(${t}/${md}): ${String(kept.length).padStart(3)}`;
      });
      console.log(
        `${cls.padEnd(16)} (uniq ${String(uniqueHeatmaps.length).padStart(3)} / ${String(files.length).padStart(3)}) | ${cols.join(" | ")}`,
      );
    } else {
      const kept = files.length - exactRemoved - nearRemoved;
      grandTotal += files.length;
      grandExact += exactRemoved;
      grandNear += nearRemoved;
      grandKept += kept;
      console.log(
        `${cls.padEnd(18)} | before: ${String(files.length).padStart(4)} | exact: ${String(exactRemoved).padStart(3)} | near: ${String(nearRemoved).padStart(3)} | after: ${String(kept).padStart(4)}`,
      );
    }
  }

  if (!sweep) {
    console.log("------------------------------------------------------------------------");
    console.log(
      `${"TOTAL".padEnd(18)} | before: ${String(grandTotal).padStart(4)} | exact: ${String(grandExact).padStart(3)} | near: ${String(grandNear).padStart(3)} | after: ${String(grandKept).padStart(4)}`,
    );
  }
}

if (import.meta.main) {
  await main();
}
