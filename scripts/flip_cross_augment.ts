/**
 * Randomly samples images from symmetric left/right pose pairs in a train_data
 * directory, flips them horizontally, and writes them into the opposite class.
 *
 * Usage:
 *   deno run --allow-read --allow-write scripts/flip_cross_augment.ts [trainDataDir] [countPerSide]
 */

import jpeg from "npm:jpeg-js@0.4.4";
import { extname, join, resolve } from "jsr:@std/path@1";

const DEFAULT_DIR = "iterations/iteration_3/train_data";
const DEFAULT_COUNT = 200;
const JPEG_QUALITY = 92;
const SEED = 20261213;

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

function shuffle<T>(arr: T[], rng: () => number): T[] {
  const copy = [...arr];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

function flipRgbaHorizontal(
  src: Uint8Array,
  width: number,
  height: number,
): Uint8Array {
  const dst = new Uint8Array(src.length);
  const rowBytes = width * 4;
  for (let y = 0; y < height; y++) {
    const rowStart = y * rowBytes;
    for (let x = 0; x < width; x++) {
      const s = rowStart + x * 4;
      const d = rowStart + (width - 1 - x) * 4;
      dst[d] = src[s];
      dst[d + 1] = src[s + 1];
      dst[d + 2] = src[s + 2];
      dst[d + 3] = src[s + 3];
    }
  }
  return dst;
}

async function listOriginalJpegs(dir: string): Promise<string[]> {
  const files: string[] = [];
  for await (const entry of Deno.readDir(dir)) {
    if (!entry.isFile) continue;
    const ext = extname(entry.name).toLowerCase();
    if ((ext === ".jpg" || ext === ".jpeg") && !entry.name.startsWith("flip_from_")) {
      files.push(entry.name);
    }
  }
  files.sort();
  return files;
}

async function countAllFiles(dir: string): Promise<number> {
  let count = 0;
  for await (const entry of Deno.readDir(dir)) {
    if (entry.isFile) count++;
  }
  return count;
}

async function flipAndCopy(
  baseDir: string,
  srcClass: string,
  dstClass: string,
  sampleCount: number,
  rng: () => number,
): Promise<number> {
  const srcDir = join(baseDir, srcClass);
  const dstDir = join(baseDir, dstClass);
  const candidates = await listOriginalJpegs(srcDir);
  const picked = shuffle(candidates, rng).slice(0, Math.min(sampleCount, candidates.length));

  for (const filename of picked) {
    const raw = await Deno.readFile(join(srcDir, filename));
    const decoded = jpeg.decode(raw, { useTArray: true });
    const flipped = flipRgbaHorizontal(decoded.data, decoded.width, decoded.height);
    const encoded = jpeg.encode(
      { data: flipped, width: decoded.width, height: decoded.height },
      JPEG_QUALITY,
    );
    const outName = `flip_from_${srcClass}_${filename}`;
    await Deno.writeFile(join(dstDir, outName), encoded.data);
  }
  return picked.length;
}

async function main() {
  const baseDir = resolve(Deno.args[0] ?? DEFAULT_DIR);
  const countPerSide = Number(Deno.args[1] ?? DEFAULT_COUNT);
  const rng = mulberry32(SEED);

  const pairs: Array<[string, string]> = [
    ["balance_left", "balance_right"],
    ["robot_left", "robot_right"],
  ];

  console.log(`Target directory: ${baseDir}`);
  console.log(`Sampling ${countPerSide} random images per side...\n`);

  for (const [leftCls, rightCls] of pairs) {
    const beforeL = await countAllFiles(join(baseDir, leftCls));
    const beforeR = await countAllFiles(join(baseDir, rightCls));

    const addedToR = await flipAndCopy(baseDir, leftCls, rightCls, countPerSide, rng);
    const addedToL = await flipAndCopy(baseDir, rightCls, leftCls, countPerSide, rng);

    const afterL = await countAllFiles(join(baseDir, leftCls));
    const afterR = await countAllFiles(join(baseDir, rightCls));

    console.log(`${leftCls}: ${beforeL} -> ${afterL} (+${addedToL} flipped from ${rightCls})`);
    console.log(`${rightCls}: ${beforeR} -> ${afterR} (+${addedToR} flipped from ${leftCls})`);
  }
}

main();
