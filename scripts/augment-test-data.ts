/**
 * Generates a balanced, neutral, realistic webcam stress-test dataset
 * (`100` images per class by default) from a diverse raw `test_data` folder.
 *
 * Designed to evaluate iterations FAIRLY without mirroring `augment-data.ts`'s
 * training distribution:
 *   - Supports JPEG and PNG of any resolution (center-cropped to 224x224).
 *   - Keeps all original images first, then expands round-robin to targetCount.
 *   - Uses realistic webcam perturbations unseen in training:
 *       * Real high-res multi-crop when source > 224px (no artificial border streaks)
 *       * Mild framing/scale jitter with soft darkened background on zoom-out
 *       * Color temperature (warm/cool white balance) shift
 *       * Nonlinear gamma/exposure curve
 *       * Mild Gaussian sensor noise + varying JPEG quality (65-92)
 *       * Optional gentle 3x3 defocus soften (~30% of augmented samples)
 *   - Strictly NO rotation and NO horizontal flip (preserves pose labels).
 *
 * Usage:
 *   deno run --allow-read --allow-write scripts/augment-test-data.ts [inputDir] [outputDir] [targetPerClass]
 */

import jpeg from "npm:jpeg-js@0.4.4";
import UPNG from "npm:upng-js@2.1.0";
import { extname, fromFileUrl, join } from "jsr:@std/path@1";
import { emptyDir, ensureDir } from "jsr:@std/fs@1";

const DEFAULT_INPUT_DIR = fromFileUrl(new URL("../test_data", import.meta.url));
const DEFAULT_OUTPUT_DIR = fromFileUrl(
  new URL("../test_data_100", import.meta.url),
);
const DEFAULT_TARGET_PER_CLASS = 100;
const OUT_SIZE = 224;
const SEED = 20261299;

const IMAGE_EXTENSIONS = new Set([".jpg", ".jpeg", ".png"]);

interface DecodedImage {
  data: Uint8Array; // RGBA
  width: number;
  height: number;
}

interface TestPerturbParams {
  dxFrac: number; // fraction of crop side (-0.12..+0.12)
  dyFrac: number; // fraction of crop side (-0.08..+0.08)
  scale: number; // 0.88..1.14
  gamma: number; // 0.80..1.25
  tempShift: number; // -18..+18 (+ = warmer/yellow, - = cooler/blue)
  noiseSigma: number; // 0..8
  soften: boolean;
  jpegQuality: number; // 65..92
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

function randGaussian(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function clampByte(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : v | 0;
}

function decodeRGBA(bytes: Uint8Array, ext: string): DecodedImage {
  if (ext === ".png") {
    const png = UPNG.decode(bytes);
    const rgba = new Uint8Array(UPNG.toRGBA8(png)[0]);
    return { data: rgba, width: png.width, height: png.height };
  }
  const decoded = jpeg.decode(bytes, { useTArray: true, formatAsRGBA: true });
  return { data: decoded.data, width: decoded.width, height: decoded.height };
}

/**
 * Center-crops (cover) to 224x224 with optional neutral framing jitter,
 * nonlinear gamma, color-temperature white balance shift, sensor noise,
 * and gentle 3x3 defocus soften.
 */
function renderPerturbed(
  img: DecodedImage,
  p: TestPerturbParams,
  rng: () => number,
): Uint8Array {
  const { data: src, width: sw, height: sh } = img;
  const baseSide = Math.min(sw, sh);
  const cropSide = baseSide / p.scale;
  const cx = sw / 2 + p.dxFrac * baseSide;
  const cy = sh / 2 + p.dyFrac * baseSide;
  const xStart = cx - cropSide / 2;
  const yStart = cy - cropSide / 2;

  // Precompute gamma LUT
  const gammaLut = new Uint8Array(256);
  for (let i = 0; i < 256; i++) {
    gammaLut[i] = clampByte(Math.round(Math.pow(i / 255, p.gamma) * 255));
  }

  // Average edge color for neutral darkened out-of-bounds fill (not 1px streaks)
  const bgR = 28;
  const bgG = 32;
  const bgB = 38;

  const buf = new Uint8Array(OUT_SIZE * OUT_SIZE * 4);
  const step = cropSide / OUT_SIZE;

  for (let y = 0; y < OUT_SIZE; y++) {
    const sy = yStart + (y + 0.5) * step - 0.5;
    const outRow = y * OUT_SIZE;

    for (let x = 0; x < OUT_SIZE; x++) {
      const sx = xStart + (x + 0.5) * step - 0.5;
      const outIdx = (outRow + x) * 4;

      let r: number;
      let g: number;
      let b: number;

      if (sx < 0 || sx > sw - 1 || sy < 0 || sy > sh - 1) {
        r = bgR;
        g = bgG;
        b = bgB;
      } else {
        const x0 = Math.floor(sx);
        const y0 = Math.floor(sy);
        const x1 = x0 + 1 < sw ? x0 + 1 : sw - 1;
        const y1 = y0 + 1 < sh ? y0 + 1 : sh - 1;
        const fx = sx - x0;
        const fy = sy - y0;

        const w00 = (1 - fx) * (1 - fy);
        const w10 = fx * (1 - fy);
        const w01 = (1 - fx) * fy;
        const w11 = fx * fy;

        const i00 = (y0 * sw + x0) * 4;
        const i10 = (y0 * sw + x1) * 4;
        const i01 = (y1 * sw + x0) * 4;
        const i11 = (y1 * sw + x1) * 4;

        r = src[i00] * w00 + src[i10] * w10 + src[i01] * w01 + src[i11] * w11;
        g = src[i00 + 1] * w00 + src[i10 + 1] * w10 + src[i01 + 1] * w01 + src[i11 + 1] * w11;
        b = src[i00 + 2] * w00 + src[i10 + 2] * w10 + src[i01 + 2] * w01 + src[i11 + 2] * w11;
      }

      // Nonlinear gamma + white-balance color temperature + sensor noise
      r = gammaLut[clampByte(Math.round(r))] + p.tempShift;
      g = gammaLut[clampByte(Math.round(g))] + p.tempShift * 0.15;
      b = gammaLut[clampByte(Math.round(b))] - p.tempShift;

      if (p.noiseSigma > 0) {
        r += randGaussian(rng) * p.noiseSigma;
        g += randGaussian(rng) * p.noiseSigma;
        b += randGaussian(rng) * p.noiseSigma;
      }

      buf[outIdx] = clampByte(Math.round(r));
      buf[outIdx + 1] = clampByte(Math.round(g));
      buf[outIdx + 2] = clampByte(Math.round(b));
      buf[outIdx + 3] = 255;
    }
  }

  if (!p.soften) return buf;

  // Gentle 3x3 Gaussian-like soften (center=4, edges=2, corners=1, sum=16)
  const out = new Uint8Array(buf.length);
  for (let y = 0; y < OUT_SIZE; y++) {
    const ym = y > 0 ? y - 1 : 0;
    const yp = y + 1 < OUT_SIZE ? y + 1 : OUT_SIZE - 1;
    for (let x = 0; x < OUT_SIZE; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x + 1 < OUT_SIZE ? x + 1 : OUT_SIZE - 1;
      const idx = (y * OUT_SIZE + x) * 4;
      for (let c = 0; c < 3; c++) {
        const sum =
          buf[(ym * OUT_SIZE + xm) * 4 + c] +
          buf[(ym * OUT_SIZE + x) * 4 + c] * 2 +
          buf[(ym * OUT_SIZE + xp) * 4 + c] +
          buf[(y * OUT_SIZE + xm) * 4 + c] * 2 +
          buf[idx + c] * 4 +
          buf[(y * OUT_SIZE + xp) * 4 + c] * 2 +
          buf[(yp * OUT_SIZE + xm) * 4 + c] +
          buf[(yp * OUT_SIZE + x) * 4 + c] * 2 +
          buf[(yp * OUT_SIZE + xp) * 4 + c];
        out[idx + c] = (sum + 8) >> 4;
      }
      out[idx + 3] = 255;
    }
  }
  return out;
}

function sampleNeutralParams(rng: () => number): TestPerturbParams {
  return {
    dxFrac: randRange(rng, -0.11, 0.11),
    dyFrac: randRange(rng, -0.07, 0.07),
    scale: randRange(rng, 0.90, 1.13),
    gamma: randRange(rng, 0.80, 1.25),
    tempShift: randRange(rng, -18, 18),
    noiseSigma: rng() < 0.7 ? randRange(rng, 2.5, 8.0) : 0,
    soften: rng() < 0.3,
    jpegQuality: Math.round(randRange(rng, 65, 92)),
  };
}

const IDENTITY_PARAMS: TestPerturbParams = {
  dxFrac: 0,
  dyFrac: 0,
  scale: 1.0,
  gamma: 1.0,
  tempShift: 0,
  noiseSigma: 0,
  soften: false,
  jpegQuality: 92,
};

async function main() {
  const inputDir = Deno.args[0] ?? DEFAULT_INPUT_DIR;
  const outputDir = Deno.args[1] ?? DEFAULT_OUTPUT_DIR;
  const targetPerClass = Number(Deno.args[2] ?? DEFAULT_TARGET_PER_CLASS);
  const rng = mulberry32(SEED);

  console.log(`Input directory : ${inputDir}`);
  console.log(`Output directory: ${outputDir}`);
  console.log(`Target per class: ${targetPerClass} (neutral webcam stress-test, NO rotation)`);

  await ensureDir(outputDir);

  const classDirs: string[] = [];
  for await (const entry of Deno.readDir(inputDir)) {
    if (entry.isDirectory) {
      classDirs.push(entry.name);
    }
  }
  classDirs.sort();

  const t0 = performance.now();
  let grandOrig = 0;
  let grandOut = 0;

  for (const className of classDirs) {
    const srcDir = join(inputDir, className);
    const dstDir = join(outputDir, className);
    await emptyDir(dstDir);

    const files: string[] = [];
    for await (const entry of Deno.readDir(srcDir)) {
      if (entry.isFile && IMAGE_EXTENSIONS.has(extname(entry.name).toLowerCase())) {
        files.push(entry.name);
      }
    }
    files.sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));

    // Decode all originals once
    const decodedList: DecodedImage[] = [];
    for (const f of files) {
      const bytes = await Deno.readFile(join(srcDir, f));
      decodedList.push(decodeRGBA(bytes, extname(f).toLowerCase()));
    }

    let outCount = 0;

    // 1. Write all normalized original images (224x224 center-cropped, clean)
    const origToKeep = Math.min(decodedList.length, targetPerClass);
    for (let i = 0; i < origToKeep; i++) {
      const cleanRGBA = renderPerturbed(decodedList[i], IDENTITY_PARAMS, rng);
      const encoded = jpeg.encode(
        { data: cleanRGBA, width: OUT_SIZE, height: OUT_SIZE },
        IDENTITY_PARAMS.jpegQuality,
      );
      outCount++;
      await Deno.writeFile(join(dstDir, `image${outCount}.jpg`), encoded.data);
    }

    // 2. Round-robin neutral webcam perturbations up to targetPerClass
    let rr = 0;
    while (outCount < targetPerClass && decodedList.length > 0) {
      const srcImg = decodedList[rr % decodedList.length];
      rr++;
      const params = sampleNeutralParams(rng);
      const augRGBA = renderPerturbed(srcImg, params, rng);
      const encoded = jpeg.encode(
        { data: augRGBA, width: OUT_SIZE, height: OUT_SIZE },
        params.jpegQuality,
      );
      outCount++;
      await Deno.writeFile(join(dstDir, `image${outCount}.jpg`), encoded.data);
    }

    grandOrig += decodedList.length;
    grandOut += outCount;
    console.log(
      `${className.padEnd(18)} | orig: ${String(decodedList.length).padStart(3)} -> total: ${String(outCount).padStart(3)}`,
    );
  }

  const elapsed = ((performance.now() - t0) / 1000).toFixed(1);
  console.log("------------------------------------------");
  console.log(
    `${"TOTAL".padEnd(18)} | orig: ${String(grandOrig).padStart(3)} -> total: ${String(grandOut).padStart(3)} in ${elapsed}s`,
  );
}

if (import.meta.main) {
  await main();
}
