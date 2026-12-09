/**
 * Generates a Teachable Machine Pose project file (`training.tm`) from a
 * `train_data/[classname]/*.jpg` folder.
 *
 * A `.tm` file is a standard ZIP archive containing:
 *   - `manifest.json`
 *   - `<classname>-!-0.jpg`, `<classname>-!-1.jpg`, ...
 *
 * Usage:
 *   deno run --allow-read --allow-write scripts/generate-tm.ts <trainDataDir> [outputPath]
 *
 * If [outputPath] is omitted, defaults to `<parent-of-trainDataDir>/training.tm`
 * (e.g. `iteration_2/train_data` -> `iteration_2/training.tm`).
 */

import { zipSync, type Zippable } from "npm:fflate@0.8.2";
import { dirname, extname, join, resolve } from "jsr:@std/path@1";
import { ensureDir } from "jsr:@std/fs@1";

const IMAGE_EXTENSIONS = new Set([".jpg", ".jpeg", ".png", ".webp"]);

const MANIFEST = {
  type: "pose",
  version: "2.4.19",
  appdata: {
    publishResults: {},
    trainEpochs: 50,
    trainBatchSize: 16,
    trainLearningRate: 0.0001,
  },
};

async function main() {
  if (Deno.args.length < 1) {
    console.error(
      "Usage: deno run --allow-read --allow-write scripts/generate-tm.ts <trainDataDir> [outputPath]",
    );
    Deno.exit(1);
  }

  const trainDataDir = resolve(Deno.args[0]);
  const outputPath = Deno.args[1]
    ? resolve(Deno.args[1])
    : join(dirname(trainDataDir), "training.tm");

  console.log(`Train data dir: ${trainDataDir}`);
  console.log(`Output file   : ${outputPath}`);

  const classDirs: string[] = [];
  for await (const entry of Deno.readDir(trainDataDir)) {
    if (entry.isDirectory) {
      classDirs.push(entry.name);
    }
  }
  classDirs.sort();

  if (classDirs.length === 0) {
    throw new Error(`No class subdirectories found in ${trainDataDir}`);
  }

  const t0 = performance.now();
  const encoder = new TextEncoder();
  const entries: Zippable = {
    "manifest.json": [encoder.encode(JSON.stringify(MANIFEST)), { level: 6 }],
  };

  let totalImages = 0;

  for (const className of classDirs) {
    const classDir = join(trainDataDir, className);
    const files: string[] = [];

    for await (const entry of Deno.readDir(classDir)) {
      if (entry.isFile && IMAGE_EXTENSIONS.has(extname(entry.name).toLowerCase())) {
        files.push(entry.name);
      }
    }
    files.sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));

    for (let i = 0; i < files.length; i++) {
      const ext = extname(files[i]).toLowerCase() || ".jpg";
      const bytes = await Deno.readFile(join(classDir, files[i]));
      // Store JPEGs uncompressed (level 0) since they are already compressed
      entries[`${className}-!-${i}${ext}`] = [bytes, { level: 0 }];
    }

    totalImages += files.length;
    console.log(`  ${className.padEnd(18)}: ${String(files.length).padStart(4)} images`);
  }

  const zipped = zipSync(entries);
  await ensureDir(dirname(outputPath));
  await Deno.writeFile(outputPath, zipped);

  const sizeMB = (zipped.byteLength / (1024 * 1024)).toFixed(2);
  const elapsed = ((performance.now() - t0) / 1000).toFixed(2);
  console.log("------------------------------------------");
  console.log(
    `Generated ${outputPath} (${totalImages} images, ${classDirs.length} classes, ${sizeMB} MB) in ${elapsed}s`,
  );
}

if (import.meta.main) {
  await main();
}
