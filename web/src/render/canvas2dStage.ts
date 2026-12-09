import { POSE_META } from "../poses.ts";
import type { LaneState, StageRenderer } from "../types.ts";
import type { LoadedSpriteSet } from "./spriteLoader.ts";
import { computeStageLayout, type StageRectNdc } from "./stageGeometry.ts";

function drawNdcCanvas(
  ctx: CanvasRenderingContext2D,
  src: HTMLCanvasElement,
  rect: StageRectNdc,
  stageW: number,
  stageH: number,
  alpha = 1,
): void {
  const drawW = rect.halfW * stageW;
  const drawH = rect.halfH * stageH;
  const cx = (rect.centerX * 0.5 + 0.5) * stageW;
  const cy = (0.5 - rect.centerY * 0.5) * stageH;

  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.drawImage(src, cx - drawW / 2, cy - drawH / 2, drawW, drawH);
  ctx.restore();
}

export class Canvas2DStageRenderer implements StageRenderer {
  public readonly backend = "canvas2d" as const;
  private sprites: LoadedSpriteSet;
  private ctx: CanvasRenderingContext2D | null = null;
  private canvas: HTMLCanvasElement | null = null;

  constructor(sprites: LoadedSpriteSet) {
    this.sprites = sprites;
  }

  public async init(canvas: HTMLCanvasElement): Promise<boolean> {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    return await Promise.resolve(this.ctx !== null);
  }

  public render(lane: LaneState, timeSec: number): void {
    const ctx = this.ctx;
    const canvas = this.canvas;
    if (!ctx || !canvas) return;

    const w = canvas.width;
    const h = canvas.height;
    const wall = lane.wall;
    const meta = POSE_META[wall.targetPose];

    // 1. Light retro Tetris studio background with horizon at y = 0.24H
    ctx.fillStyle = "#f5f7fb";
    ctx.fillRect(0, 0, w, h);

    const vanishX = w * 0.5;
    const vanishY = h * 0.24;

    ctx.save();
    for (let i = 0; i < 6; i++) {
      const phase = (i / 6 + timeSec * (0.28 + lane.speedMultiplier * 0.14)) % 1;
      const s = 0.12 + phase * 0.88;
      ctx.strokeStyle = i % 2 === 0 ? meta.accent : "#cbd5e1";
      ctx.globalAlpha = 0.18 + phase * 0.35;
      ctx.lineWidth = 2.5;
      const rw = w * s;
      const rh = h * s;
      const cx = vanishX + (w * 0.5 - vanishX) * s;
      const cy = vanishY + (h * 0.5 - vanishY) * s;
      ctx.strokeRect(cx - rw / 2, cy - rh / 2, rw, rh);
    }
    ctx.restore();

    // 2. Compute unified layout for 1/2-height character sprite and descending wall
    const layout = computeStageLayout(lane, w, h, timeSec);
    const wallCanvas = this.sprites.wallCanvases[wall.targetPose];
    const charCanvas = this.sprites.characterCanvases[layout.charLabel];

    if (layout.drawWallInFront) {
      if (charCanvas) drawNdcCanvas(ctx, charCanvas, layout.charRect, w, h, 1);
      if (wallCanvas) drawNdcCanvas(ctx, wallCanvas, layout.wallRect, w, h, layout.wallAlpha);
    } else {
      if (wallCanvas) drawNdcCanvas(ctx, wallCanvas, layout.wallRect, w, h, layout.wallAlpha);
      if (charCanvas) drawNdcCanvas(ctx, charCanvas, layout.charRect, w, h, 1);
    }

    // 3. Pass / Hit overlay flash
    if (wall.status === "passing") {
      const a = Math.max(0, 1 - wall.effectTimer / 0.4) * 0.35;
      ctx.fillStyle = `rgba(100, 179, 74, ${a})`;
      ctx.fillRect(0, 0, w, h);
    } else if (wall.status === "impact") {
      const a = Math.max(0, 1 - wall.effectTimer / 0.75) * 0.42;
      ctx.fillStyle = `rgba(228, 61, 48, ${a})`;
      ctx.fillRect(0, 0, w, h);
    }
  }

  public dispose(): void {
    this.ctx = null;
    this.canvas = null;
  }
}
