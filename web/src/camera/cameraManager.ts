import type { DuoController } from "../game/duoController.ts";
import { POSE_META } from "../poses.ts";
import { drawSkeletonInRect } from "../render/skeletonDraw.ts";

export const SINGLE_CAM_SIZE = 480; // Exact 1:1 square matching Teachable Machine
export const DUO_CAM_W = 640;
export const DUO_CAM_H = 320; // Exact 2:1 aspect ratio
const DUO_BOX_SIZE = DUO_CAM_H; // Full-height 1:1 square (320x320) per player
const DUO_BOX_Y = 0;
const DUO_LEFT_X = 0;
const DUO_RIGHT_X = DUO_CAM_W - DUO_BOX_SIZE; // 320px

/**
 * Manages webcam stream lifecycle, 1:1 Single square center-cropping,
 * 2:1 full-height Duo framing + dual 1:1 crops, Duo dock rendering,
 * and raw PNG snapshot capture for dev debugging.
 */
export class CameraManager {
  public mirror = true;
  public readonly singleSquareCanvas: HTMLCanvasElement;
  public readonly duoFullCanvas: HTMLCanvasElement;
  public readonly leftCropCanvas: HTMLCanvasElement;
  public readonly rightCropCanvas: HTMLCanvasElement;

  private stream: MediaStream | null = null;
  private videoEl: HTMLVideoElement;
  private duoDockCanvas: HTMLCanvasElement;
  private duoDockCtx: CanvasRenderingContext2D | null;

  constructor(duoDockCanvas: HTMLCanvasElement) {
    this.duoDockCanvas = duoDockCanvas;
    this.duoDockCtx = duoDockCanvas.getContext("2d");

    this.videoEl = document.createElement("video");
    this.videoEl.playsInline = true;
    this.videoEl.muted = true;

    this.singleSquareCanvas = this.createCanvas(SINGLE_CAM_SIZE, SINGLE_CAM_SIZE);
    this.duoFullCanvas = this.createCanvas(DUO_CAM_W, DUO_CAM_H);
    this.leftCropCanvas = this.createCanvas(DUO_BOX_SIZE, DUO_BOX_SIZE);
    this.rightCropCanvas = this.createCanvas(DUO_BOX_SIZE, DUO_BOX_SIZE);
  }

  private createCanvas(width: number, height: number): HTMLCanvasElement {
    const c = document.createElement("canvas");
    c.width = width;
    c.height = height;
    return c;
  }

  public async start(): Promise<{ ok: true } | { ok: false; message: string }> {
    if (!navigator.mediaDevices?.getUserMedia) {
      return {
        ok: false,
        message:
          "Trình duyệt không hỗ trợ Webcam API. Vui lòng mở trên trình duyệt hỗ trợ camera.",
      };
    }

    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 1280 },
          height: { ideal: 720 },
          facingMode: "user",
        },
        audio: false,
      });
      this.videoEl.srcObject = this.stream;
      await this.videoEl.play();
      return { ok: true };
    } catch (err) {
      console.warn("Webcam access unavailable:", err);
      return {
        ok: false,
        message:
          "Không mở được camera. Vui lòng cấp quyền Camera cho trình duyệt rồi thử lại.",
      };
    }
  }

  public stop(): void {
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        track.stop();
      }
      this.stream = null;
    }
    this.videoEl.srcObject = null;
  }

  /** Center-crops the raw webcam video to an exact 1:1 square (matching Teachable Machine). */
  public updateSingleSquare(): boolean {
    if (this.videoEl.readyState < 2 || this.videoEl.videoWidth === 0) {
      return false;
    }

    const vw = this.videoEl.videoWidth;
    const vh = this.videoEl.videoHeight;
    const side = Math.min(vw, vh);
    const sx = (vw - side) / 2;
    const sy = (vh - side) / 2;

    const size = this.singleSquareCanvas.width;
    const ctx = this.singleSquareCanvas.getContext("2d");
    if (!ctx) return false;

    ctx.save();
    if (this.mirror) {
      ctx.translate(size, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(this.videoEl, sx, sy, side, side, 0, 0, size, size);
    ctx.restore();
    return true;
  }

  /**
   * Draws the raw webcam video at full vertical height (zero top/bottom crop)
   * into the 2:1 Duo frame, then extracts two 1:1 square crops (left = P1, right = P2).
   */
  public updateDuoFrames(): boolean {
    if (this.videoEl.readyState < 2 || this.videoEl.videoWidth === 0) {
      return false;
    }

    const vw = this.videoEl.videoWidth;
    const vh = this.videoEl.videoHeight;
    const drawH = DUO_CAM_H;
    const drawW = Math.round(drawH * (vw / vh));
    const offX = Math.round((DUO_CAM_W - drawW) / 2);

    const fullCtx = this.duoFullCanvas.getContext("2d");
    if (!fullCtx) return false;

    fullCtx.fillStyle = "#0f172a";
    fullCtx.fillRect(0, 0, DUO_CAM_W, DUO_CAM_H);

    fullCtx.save();
    if (this.mirror) {
      fullCtx.translate(DUO_CAM_W, 0);
      fullCtx.scale(-1, 1);
    }
    fullCtx.drawImage(this.videoEl, 0, 0, vw, vh, offX, 0, drawW, drawH);
    fullCtx.restore();

    // Replicate outermost pixel columns to fill any horizontal pillarbox
    // (preserving 100% vertical height while matching augment-data.ts border replication).
    if (offX > 0) {
      fullCtx.drawImage(this.duoFullCanvas, offX, 0, 1, DUO_CAM_H, 0, 0, offX, DUO_CAM_H);
    }
    const rightEdgeX = offX + drawW;
    const rightPadW = DUO_CAM_W - rightEdgeX;
    if (rightPadW > 0) {
      fullCtx.drawImage(
        this.duoFullCanvas,
        rightEdgeX - 1,
        0,
        1,
        DUO_CAM_H,
        rightEdgeX,
        0,
        rightPadW,
        DUO_CAM_H,
      );
    }

    this.leftCropCanvas.getContext("2d")?.drawImage(
      this.duoFullCanvas,
      DUO_LEFT_X,
      DUO_BOX_Y,
      DUO_BOX_SIZE,
      DUO_BOX_SIZE,
      0,
      0,
      DUO_BOX_SIZE,
      DUO_BOX_SIZE,
    );
    this.rightCropCanvas.getContext("2d")?.drawImage(
      this.duoFullCanvas,
      DUO_RIGHT_X,
      DUO_BOX_Y,
      DUO_BOX_SIZE,
      DUO_BOX_SIZE,
      0,
      0,
      DUO_BOX_SIZE,
      DUO_BOX_SIZE,
    );
    return true;
  }

  public renderDuoDock(duo: DuoController, hasFrame: boolean): void {
    const ctx = this.duoDockCtx;
    if (!ctx) return;

    const w = this.duoDockCanvas.width;
    const h = this.duoDockCanvas.height;

    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, w, h);

    if (hasFrame) {
      ctx.drawImage(this.duoFullCanvas, 0, 0, w, h);
    }

    const scaleX = w / DUO_CAM_W;
    const scaleY = h / DUO_CAM_H;
    const lx = DUO_LEFT_X * scaleX;
    const rx = DUO_RIGHT_X * scaleX;
    const by = DUO_BOX_Y * scaleY;
    const bw = DUO_BOX_SIZE * scaleX;
    const bh = DUO_BOX_SIZE * scaleY;

    const leftAccent = POSE_META[duo.left.state.wall.targetPose].accent;
    const rightAccent = POSE_META[duo.right.state.wall.targetPose].accent;

    if (hasFrame) {
      drawSkeletonInRect(
        ctx,
        duo.left.state.lastPrediction.keypoints,
        lx,
        by,
        bw,
        bh,
        leftAccent,
      );
      drawSkeletonInRect(
        ctx,
        duo.right.state.lastPrediction.keypoints,
        rx,
        by,
        bw,
        bh,
        rightAccent,
      );
    }

    ctx.lineWidth = 3;
    ctx.strokeStyle = leftAccent;
    ctx.strokeRect(lx, by, bw, bh);

    ctx.strokeStyle = rightAccent;
    ctx.strokeRect(rx, by, bw, bh);

    ctx.font = "bold 13px monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillStyle = "rgba(255,255,255,0.92)";
    ctx.fillRect(lx + 6, by + 6, 62, 18);
    ctx.fillRect(rx + 6, by + 6, 62, 18);
    ctx.fillStyle = "#262830";
    ctx.fillText("P1 1:1", lx + 12, by + 9);
    ctx.fillText("P2 1:1", rx + 12, by + 9);
  }

  public captureSingleRawPng(): string | null {
    try {
      return this.singleSquareCanvas.toDataURL("image/png");
    } catch {
      return null;
    }
  }

  public captureDuoRawPng(): string | null {
    try {
      return this.duoFullCanvas.toDataURL("image/png");
    } catch {
      return null;
    }
  }
}
