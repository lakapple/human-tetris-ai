/**
 * Balances all classes in a train_data directory to the same count (max class count)
 * by horizontally flipping unused original images:
 *   - Cross-flip for asymmetric pairs: balance_left <-> balance_right, robot_left <-> robot_right
 *   - Self-flip for symmetric classes: absolute_cinema, x_shaped, unknown
 *
 * Usage:
 *   deno run --allow-read --allow-write scripts/balance_train_data.ts [trainDataDir]
 */

import jpeg from "npm:jpeg-js@0.4.4";
import { extname, join, resolve } from "jsr:@std/path@1";

const DEFAULT_DIR = "iterations/iteration_3/train_data";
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

async function listAllFiles(dir: string): Promise<Set<string>> {
  const set = new Set<string>();
  for await (const entry of Deno.readDir(dir)) {
    if (entry.isFile) set.add(entry.name);
  }
  return set;
}

async function listOriginalJpegs(dir: string): Promise<string[]> {
  const files: string[] = [];
  for await (const entry of Deno.readDir(dir)) {
    if (!entry.isFile) continue;
    const ext = extname(entry.name).toLowerCase();
    if (
      (ext === ".jpg" || ext === ".jpeg") &&
      !entry.name.startsWith("flip_from_") &&
      !entry.name.startsWith("flip_self_")
    ) {
      files.push(entry.name);
    }
  }
  files.sort();
  return files;
}

async function main() {
  const baseDir = resolve(Deno.args[0] ?? DEFAULT_DIR);
  const rng = mulberry32(SEED);

  const sourceMap: Record<string, { srcClass: string; prefix: string }> = {
    balance_left: { srcClass: "balance_right", prefix: "flip_from_balance_right_" },
    balance_right: { srcClass: "balance_left", prefix: "flip_from_balance_left_" },
    robot_left: { srcClass: "robot_right", prefix: "flip_from_robot_right_" },
    robot_right: { srcClass: "robot_left", prefix: "flip_from_robot_left_" },
    absolute_cinema: { srcClass: "absolute_cinema", prefix: "flip_self_" },
    x_shaped: { srcClass: "x_shaped", prefix: "flip_self_" },
    unknown: { srcClass: "unknown", prefix: "flip_self_" },
  };

  const classes = Object.keys(sourceMap);
  const counts: Record<string, number> = {};
  let targetCount = 0;

  for (const cls of classes) {
    const files = await listAllFiles(join(baseDir, cls));
    counts[cls] = files.size;
    if (files.size > targetCount) targetCount = files.size;
  }

  console.log(`Target directory: ${baseDir}`);
  console.log(`Balancing all classes to ${targetCount} images...\n`);

  for (const dstClass of classes) {
    const before = counts[dstClass];
    const needed = targetCount - before;
    if (needed <= 0) {
      console.log(`${dstClass.padEnd(16)}: ${before} -> ${before} (+0)`);
      continue;
    }

    const { srcClass, prefix } = sourceMap[dstClass];
    const srcDir = join(baseDir, srcClass);
    const dstDir = join(baseDir, dstClass);
    const existingDst = await listAllFiles(dstDir);
    const originals = await listOriginalJpegs(srcDir);

    const unused = originals.filter((name) => !existingDst.has(`${prefix}${name}`));
    const picked = shuffle(unused, rng).slice(0, needed);

    for (const filename of picked) {
      const raw = await Deno.readFile(join(srcDir, filename));
      const decoded = jpeg.decode(raw, { useTArray: true });
      const flipped = flipRgbaHorizontal(decoded.data, decoded.width, decoded.height);
      const encoded = jpeg.encode(
        { data: flipped, width: decoded.width, height: decoded.height },
        JPEG_QUALITY,
      );
      await Deno.writeFile(join(dstDir, `${prefix}${filename}`), encoded.data);
    }

    const after = before + picked.length;
    console.log(
      `${dstClass.padEnd(16)}: ${before} -> ${after} (+${picked.length} flipped from ${srcClass})`,
    );
  }
}

main();
