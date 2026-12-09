import {
  ACTIVE_POSES,
  ALL_MODEL_LABELS,
  getCharacterSpriteUrl,
  POSE_META,
} from "../poses.ts";
import type { ActivePoseId, ModelLabel } from "../types.ts";

export interface LoadedSpriteSet {
  wallCanvases: Record<ActivePoseId, HTMLCanvasElement>;
  characterCanvases: Record<ModelLabel, HTMLCanvasElement>;
}

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Không tải được sprite: ${url}`));
    img.src = url;
  });
}

function rasterizeToCanvas(
  img: HTMLImageElement,
  width: number,
  height: number,
): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (ctx) {
    ctx.clearRect(0, 0, width, height);
    ctx.drawImage(img, 0, 0, width, height);
  }
  return canvas;
}

let cachedSpritesPromise: Promise<LoadedSpriteSet> | null = null;

export function loadAllSprites(): Promise<LoadedSpriteSet> {
  if (cachedSpritesPromise) return cachedSpritesPromise;

  cachedSpritesPromise = (async () => {
    const [wallEntries, charEntries] = await Promise.all([
      Promise.all(
        ACTIVE_POSES.map(async (id) => {
          const img = await loadImage(POSE_META[id].wallSpriteUrl);
          return [id, rasterizeToCanvas(img, 640, 480)] as const;
        }),
      ),
      Promise.all(
        ALL_MODEL_LABELS.map(async (label) => {
          const img = await loadImage(getCharacterSpriteUrl(label));
          return [label, rasterizeToCanvas(img, 400, 400)] as const;
        }),
      ),
    ]);

    const wallCanvases = Object.fromEntries(wallEntries) as Record<
      ActivePoseId,
      HTMLCanvasElement
    >;
    const characterCanvases = Object.fromEntries(charEntries) as Record<
      ModelLabel,
      HTMLCanvasElement
    >;

    return { wallCanvases, characterCanvases };
  })();

  return cachedSpritesPromise;
}
