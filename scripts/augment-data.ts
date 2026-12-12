/**
 * Generates augmented datasets using:
 *   - x/y shift (stratified left, right, vertical/mixed)
 *   - crop / zoom (scale jitter: zoom-out & moderate zoom-in)
 *   - brightness & contrast jitter
 *
 * Strictly NO rotation and NO horizontal flip, so poses like `x_shaped` and
 * `balance_left/right` never get tilted or mirrored into each other.
 *
 * Usage:
 *   deno run --allow-read --allow-write scripts/augment-data.ts [inputDir] [outputDir] [--uniform]
 *
 * Defaults:
 *   inputDir  = iteration_1/train_data
 *   outputDir = iteration_3/train_data
 *   --uniform : apply the same 3 augmented copies to all classes (including `unknown`),
 *               useful for creating balanced augmented test sets.
 */

import jpeg from "npm:jpeg-js@0.4.4";
import { extname, fromFileUrl, join } from "jsr:@std/path@1";
import { emptyDir, ensureDir } from "jsr:@std/fs@1";

const DEFAULT_INPUT_DIR = fromFileUrl(
  new URL("../iteration_1/train_data", import.meta.url),
);
const DEFAULT_OUTPUT_DIR = fromFileUrl(
  new URL("../iteration_3/train_data", import.meta.url),
);

const IMAGE_EXTENSIONS = new Set([".jpg", ".jpeg"]);
const JPEG_QUALITY = 92;
const SEED = 20261212;

interface AugParams {
  dx: number; // horizontal shift in pixels (+ = right, - = left)
  dy: number; // vertical shift in pixels (+ = down, - = up)
  scale: number; // >1 = crop/zoom in, <1 = zoom out (border replicated)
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

/**
 * Applies scale (crop/zoom), x/y translation with border pixel replication
 * (no black bars), and brightness/contrast jitter — with NO rotation.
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
  const invScale = 1 / p.scale;
  const maxX = width - 1;
  const maxY = height - 1;

  for (let y = 0; y < height; y++) {
    let sy = (y - cy - p.dy) * invScale + cy;
    if (sy < 0) sy = 0;
    else if (sy > maxY) sy = maxY;

    const y0 = Math.floor(sy);
    const y1 = y0 < maxY ? y0 + 1 : maxY;
    const fy = sy - y0;
    const row0 = y0 * width;
    const row1 = y1 * width;
    const dstRow = y * width;

    for (let x = 0; x < width; x++) {
      let sx = (x - cx - p.dx) * invScale + cx;
      if (sx < 0) sx = 0;
      else if (sx > maxX) sx = maxX;

      const x0 = Math.floor(sx);
      const x1 = x0 < maxX ? x0 + 1 : maxX;
      const fx = sx - x0;

      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;

      const i00 = (row0 + x0) * 4;
      const i10 = (row0 + x1) * 4;
      const i01 = (row1 + x0) * 4;
      const i11 = (row1 + x1) * 4;

      const outIdx = (dstRow + x) * 4;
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

function buildAugPlans(
  className: string,
  rng: () => number,
  uniform: boolean,
): AugParams[] {
  if (!uniform && className === "unknown") {
    // 2 augmented copies per unknown image in train_data (3x total):
    // 1) pure 1.0x shift + lighting, 2) zoom + shift + lighting
    return [
      {
        dx: randRange(rng, -34, 34),
        dy: randRange(rng, -16, 16),
        scale: 1.0,
        brightness: randRange(rng, -22, 22),
        contrast: randRange(rng, 0.85, 1.15),
      },
      {
        dx: randRange(rng, -24, 24),
        dy: randRange(rng, -16, 16),
        scale: randRange(rng, 0.84, 1.14),
        brightness: randRange(rng, -22, 22),
        contrast: randRange(rng, 0.85, 1.15),
      },
    ];
  }

  // Stratified 4 augmented copies per pose image (original + 4 = 5x total):
  // 1) Shift LEFT at exact 1.0x scale + lighting (decoupled from zoom)
  // 2) Shift RIGHT at exact 1.0x scale + lighting (decoupled from zoom)
  // 3) Zoom-out (0.84-0.94x) + vertical/mixed shift + lighting
  // 4) Moderate crop/zoom-in (1.05-1.14x) + mild shift + lighting
  const dySign = rng() < 0.5 ? -1 : 1;
  return [
    {
      dx: randRange(rng, -36, -14),
      dy: randRange(rng, -14, 14),
      scale: 1.0,
      brightness: randRange(rng, -20, 20),
      contrast: randRange(rng, 0.88, 1.12),
    },
    {
      dx: randRange(rng, 14, 36),
      dy: randRange(rng, -14, 14),
      scale: 1.0,
      brightness: randRange(rng, -20, 20),
      contrast: randRange(rng, 0.88, 1.12),
    },
    {
      dx: randRange(rng, -22, 22),
      dy: dySign * randRange(rng, 8, 18),
      scale: randRange(rng, 0.84, 0.94),
      brightness: randRange(rng, -22, 22),
      contrast: randRange(rng, 0.86, 1.14),
    },
    {
      dx: randRange(rng, -16, 16),
      dy: -dySign * randRange(rng, 6, 14),
      scale: randRange(rng, 1.05, 1.14),
      brightness: randRange(rng, -22, 22),
      contrast: randRange(rng, 0.86, 1.14),
    },
  ];
}

async function main() {
  const positional: string[] = [];
  let uniform = false;

  for (const arg of Deno.args) {
    if (arg === "--uniform") {
      uniform = true;
    } else {
      positional.push(arg);
    }
  }

  const inputDir = positional[0] ?? DEFAULT_INPUT_DIR;
  const outputDir = positional[1] ?? DEFAULT_OUTPUT_DIR;
  const rng = mulberry32(SEED);

  console.log(`Input directory : ${inputDir}`);
  console.log(`Output directory: ${outputDir}`);
  console.log(
    `Mode            : shift(x/y) + crop/zoom + brightness/contrast (NO rotation)${uniform ? " [uniform]" : ""}`,
  );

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
      const plans = buildAugPlans(className, rng, uniform);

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
