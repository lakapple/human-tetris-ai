/**
 * Splits `raw_data/[classname]` into disjoint `train_data` and `test_data`
 * folders inside `iteration_1/`.
 *
 * Guarantees both zero filename overlap and zero byte-identical (SHA-256)
 * content leakage between `train_data` and `test_data`.
 *
 * Default counts:
 * - Standard classes: 150 train, 50 test
 * - `unknown` class : 250 train, 50 test
 *
 * Usage:
 *   deno run --allow-read --allow-write scripts/split-data.ts [rawDataDir] [outDir]
 */

import { basename, extname, fromFileUrl, join } from "jsr:@std/path@1";
import { emptyDir, ensureDir } from "jsr:@std/fs@1";

const DEFAULT_RAW_DIR = fromFileUrl(new URL("../raw_data", import.meta.url));
const DEFAULT_OUT_DIR = fromFileUrl(new URL("../iteration_1", import.meta.url));

const DEFAULT_TRAIN_COUNT = 150;
const CLASS_TRAIN_OVERRIDES: Record<string, number> = {
  unknown: 250,
};
const TEST_COUNT = 50;

const IMAGE_EXTENSIONS = new Set([".jpg", ".jpeg", ".png", ".webp"]);

function shuffle<T>(arr: T[]): T[] {
  const copy = [...arr];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

async function sha256Hex(filePath: string): Promise<string> {
  const bytes = await Deno.readFile(filePath);
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

async function main() {
  const rawDir = Deno.args[0] ?? DEFAULT_RAW_DIR;
  const outDir = Deno.args[1] ?? DEFAULT_OUT_DIR;
  const trainRoot = join(outDir, "train_data");
  const testRoot = join(outDir, "test_data");

  await ensureDir(trainRoot);
  await ensureDir(testRoot);

  const classDirs: string[] = [];
  for await (const entry of Deno.readDir(rawDir)) {
    if (entry.isDirectory) {
      classDirs.push(entry.name);
    }
  }
  classDirs.sort();

  let totalTrain = 0;
  let totalTest = 0;

  for (const className of classDirs) {
    const srcDir = join(rawDir, className);
    const images: string[] = [];

    for await (const entry of Deno.readDir(srcDir)) {
      if (entry.isFile && IMAGE_EXTENSIONS.has(extname(entry.name).toLowerCase())) {
        images.push(join(srcDir, entry.name));
      }
    }
    images.sort();

    const trainCount = CLASS_TRAIN_OVERRIDES[className] ?? DEFAULT_TRAIN_COUNT;
    const needed = trainCount + TEST_COUNT;
    if (images.length < needed) {
      throw new Error(
        `Class "${className}" only has ${images.length} images, need at least ${needed} (${trainCount} train + ${TEST_COUNT} test).`,
      );
    }

    // Group files by SHA-256 hash so identical images never leak across train/test.
    const byHash = new Map<string, string[]>();
    for (const imgPath of images) {
      const hash = await sha256Hex(imgPath);
      const group = byHash.get(hash) ?? [];
      group.push(imgPath);
      byHash.set(hash, group);
    }

    const groups = shuffle(Array.from(byHash.values()));

    // Prefer unique images (1 file per hash) for test_data first.
    const testImages: string[] = [];
    const remainingGroups: string[][] = [];
    for (const group of groups) {
      if (testImages.length < TEST_COUNT && group.length === 1) {
        testImages.push(group[0]);
      } else {
        remainingGroups.push(group);
      }
    }
    // If not enough single-occurrence hashes, take 1 file from multi-occurrence groups
    // and discard the rest of that group so it cannot appear in train_data.
    while (testImages.length < TEST_COUNT && remainingGroups.length > 0) {
      const group = remainingGroups.pop()!;
      testImages.push(group[0]);
    }

    // Build train pool from remaining hashes: take 1 per hash first, then duplicates only if needed.
    const trainPrimary: string[] = [];
    const trainExtras: string[] = [];
    for (const group of remainingGroups) {
      const shuffledGroup = shuffle(group);
      trainPrimary.push(shuffledGroup[0]);
      for (let i = 1; i < shuffledGroup.length; i++) {
        trainExtras.push(shuffledGroup[i]);
      }
    }

    const trainPool = [...shuffle(trainPrimary), ...shuffle(trainExtras)];
    if (testImages.length < TEST_COUNT || trainPool.length < trainCount) {
      throw new Error(
        `Class "${className}" cannot be split without content overlap (unique hashes: ${byHash.size}).`,
      );
    }
    const trainImages = trainPool.slice(0, trainCount);

    const trainClassDir = join(trainRoot, className);
    const testClassDir = join(testRoot, className);
    await emptyDir(trainClassDir);
    await emptyDir(testClassDir);

    for (const src of trainImages) {
      await Deno.copyFile(src, join(trainClassDir, basename(src)));
    }
    for (const src of testImages) {
      await Deno.copyFile(src, join(testClassDir, basename(src)));
    }

    totalTrain += trainImages.length;
    totalTest += testImages.length;
    console.log(
      `${className.padEnd(18)} | available: ${String(images.length).padStart(4)} (unique: ${String(byHash.size).padStart(4)}) | train: ${String(trainImages.length).padStart(3)} | test: ${String(testImages.length).padStart(2)}`,
    );
  }

  console.log("-----------------------------------------------------------------------");
  console.log(
    `${"TOTAL".padEnd(18)} | train: ${totalTrain} | test: ${totalTest}`,
  );
}

if (import.meta.main) {
  await main();
}
