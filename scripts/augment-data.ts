/**
 * Generates augmented training data for `iteration_2/train_data` from
 * `iteration_1/train_data`.
 *
 * Specifically targets Teachable Machine Pose's spatial grid sensitivity
 * (17x17 PoseNet heatmap) via stratified horizontal/vertical shifts, scale
 * jitter, slight rotation, and brightness/contrast variation, while strictly
 * preserving left/right semantics for asymmetric pose classes.
 *
 * Usage:
 *   deno run --allow-read --allow-write scripts/augment-data.ts [inputDir] [outputDir]
 */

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

const JPEG_QUALITY = 90;
const SEED = 20261209;

interface AugParams {
  dx: number; // horizontal shift in pixels (+ = right, - = left)
  dy: number; // vertical shift in pixels (+ = down, - = up)
  scale: number; // >1 zooms in, <1 zooms out
  angleDeg: number; // rotation in degrees
  flipH: boolean;
  brightness: number; // additive [-25, +25]
  contrast: number; // multiplicative [0.88, 1.12]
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

function buildAugPlans(className: string, rng: () => number): AugParams[] {
  const canFlip = SYMMETRIC_CLASSES.has(className);

  if (className === "unknown") {
    // 1 augmented copy per unknown image (250 -> 500 total)
    return [
      {
        dx: randRange(rng, -34, 34),
        dy: randRange(rng, -16, 16),
        scale: randRange(rng, 0.85, 1.12),
        angleDeg: randRange(rng, -8, 8),
        flipH: canFlip && rng() < 0.5,
        brightness: randRange(rng, -20, 20),
        contrast: randRange(rng, 0.88, 1.12),
      },
    ];
  }

  // Stratified 3 augmented copies per pose image (original + 3 = 4x total):
  // 1) Shifted LEFT (covers off-center left positions like x ≈ 80px)
  // 2) Shifted RIGHT (covers off-center right positions)
  // 3) Zoom + rotation + moderate shift (+ optional flip for symmetric poses)
  return [
    {
      dx: randRange(rng, -38, -14),
      dy: randRange(rng, -14, 14),
      scale: randRange(rng, 0.88, 1.08),
      angleDeg: randRange(rng, -5, 5),
      flipH: false,
      brightness: randRange(rng, -18, 18),
      contrast: randRange(rng, 0.9, 1.1),
    },
    {
      dx: randRange(rng, 14, 38),
      dy: randRange(rng, -14, 14),
      scale: randRange(rng, 0.88, 1.08),
      angleDeg: randRange(rng, -5, 5),
      flipH: false,
      brightness: randRange(rng, -18, 18),
      contrast: randRange(rng, 0.9, 1.1),
    },
    {
      dx: randRange(rng, -24, 24),
      dy: randRange(rng, -14, 14),
      scale: randRange(rng, 0.82, 1.14),
      angleDeg: randRange(rng, -8, 8),
      flipH: canFlip && rng() < 0.5,
      brightness: randRange(rng, -22, 22),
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

    let outCount = 0;
    for (const fname of files) {
      const srcPath = join(srcClassDir, fname);
      const rawBytes = await Deno.readFile(srcPath);

      // 1. Copy original image
      outCount++;
      await Deno.writeFile(join(dstClassDir, `image${outCount}.jpg`), rawBytes);

      // 2. Generate augmented variants
      const decoded = jpeg.decode(rawBytes, { useTArray: true, formatAsRGBA: true });
      const plans = buildAugPlans(className, rng);

      for (const params of plans) {
        const augRGBA = transformRGBA(decoded.data, decoded.width, decoded.height, params);
        const encoded = jpeg.encode(
          { data: augRGBA, width: decoded.width, height: decoded.height },
          JPEG_QUALITY,
        );
        outCount++;
        await Deno.writeFile(join(dstClassDir, `image${outCount}.jpg`), encoded.data);
      }
    }

    grandOrig += files.length;
    grandTotal += outCount;
    console.log(
      `${className.padEnd(18)} | orig: ${String(files.length).padStart(4)} -> total: ${String(outCount).padStart(4)} (${(outCount / files.length).toFixed(1)}x)`,
    );
  }

  const elapsedSec = ((performance.now() - startTime) / 1000).toFixed(1);
  console.log("---------------------------------------------------------");
  console.log(
    `${"TOTAL".padEnd(18)} | orig: ${String(grandOrig).padStart(4)} -> total: ${String(grandTotal).padStart(4)} (${(grandTotal / grandOrig).toFixed(2)}x) in ${elapsedSec}s`,
  );
}

if (import.meta.main) {
  await main();
}
