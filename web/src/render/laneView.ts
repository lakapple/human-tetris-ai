import { HOLD_REQUIRED_SEC } from "../game/laneEngine.ts";
import { POSE_META } from "../poses.ts";
import type {
  Keypoint,
  LaneState,
  StageRenderBackend,
  StageRenderer,
} from "../types.ts";
import { Canvas2DStageRenderer } from "./canvas2dStage.ts";
import { drawSkeletonInRect } from "./skeletonDraw.ts";
import type { LoadedSpriteSet } from "./spriteLoader.ts";
import { WebGPUStageRenderer } from "./webgpuStage.ts";

/**
 * Reusable player lane UI + stage renderer component.
 * Instantiated once in Single mode (with 1:1 bottom-right PiP) and
 * twice side-by-side in Duo mode (using the shared 2:1 bottom camera dock).
 */
export class LaneView {
  public readonly root: HTMLElement;
  public readonly canvas: HTMLCanvasElement;
  public renderBackend: StageRenderBackend = "canvas2d";
  private renderer: StageRenderer | null = null;
  private showPip: boolean;

  private stageWrapEl: HTMLElement;
  private pipWrapEl: HTMLElement;
  private pipCanvas: HTMLCanvasElement;
  private pipCtx: CanvasRenderingContext2D | null;
  private heartsEl: HTMLElement;
  private streakEl: HTMLElement;
  private speedEl: HTMLElement;
  private scoreEl: HTMLElement;
  private targetImgEl: HTMLImageElement;
  private targetNameEl: HTMLElement;
  private targetHintEl: HTMLElement;
  private holdFillEl: HTMLElement;
  private holdTextEl: HTMLElement;
  private statusBannerEl: HTMLElement;

  constructor(playerName: string, sideLabel: string, showPip = true) {
    this.showPip = showPip;
    this.root = document.createElement("section");
    this.root.className = `lane-card ${showPip ? "" : "no-pip"}`;

    this.root.innerHTML = `
      <div class="lane-hud">
        <div class="lane-player">
          <span class="lane-tag">${sideLabel}</span>
          <strong>${playerName}</strong>
        </div>
        <div class="lane-hearts" aria-label="Hearts"></div>
        <div class="lane-metrics">
          <span class="metric-pill streak-pill">Chuỗi: <strong data-role="streak">0</strong></span>
          <span class="metric-pill speed-pill">Tốc độ: <strong data-role="speed">1.00x</strong></span>
          <span class="metric-pill score-pill">Điểm: <strong data-role="score">0</strong></span>
        </div>
      </div>

      <div class="stage-wrap">
        <canvas class="stage-canvas" width="640" height="480"></canvas>
        <div class="target-overlay">
          <img class="target-sprite" alt="Target Pose" />
          <div class="target-info">
            <div class="target-label">TƯ THẾ TƯỜNG</div>
            <div class="target-name" data-role="target-name">-</div>
            <div class="target-hint" data-role="target-hint"></div>
          </div>
        </div>
        <div class="hold-overlay">
          <div class="hold-label">
            <span>SKIP SỚM (${HOLD_REQUIRED_SEC.toFixed(1)}s)</span>
            <strong data-role="hold-text">0.00s / ${HOLD_REQUIRED_SEC.toFixed(2)}s</strong>
          </div>
          <div class="hold-track">
            <div class="hold-fill" data-role="hold-fill"></div>
          </div>
        </div>
        <div class="camera-pip ${showPip ? "" : "hidden"}">
          <canvas class="pip-canvas" width="256" height="256"></canvas>
        </div>
        <div class="status-banner hidden" data-role="status-banner"></div>
      </div>
    `;

    this.stageWrapEl = this.root.querySelector(".stage-wrap") as HTMLElement;
    this.pipWrapEl = this.root.querySelector(".camera-pip") as HTMLElement;
    this.canvas = this.root.querySelector(".stage-canvas") as HTMLCanvasElement;
    this.pipCanvas = this.root.querySelector(".pip-canvas") as HTMLCanvasElement;
    this.pipCtx = this.pipCanvas.getContext("2d");
    this.heartsEl = this.root.querySelector(".lane-hearts") as HTMLElement;
    this.streakEl = this.root.querySelector('[data-role="streak"]') as HTMLElement;
    this.speedEl = this.root.querySelector('[data-role="speed"]') as HTMLElement;
    this.scoreEl = this.root.querySelector('[data-role="score"]') as HTMLElement;
    this.targetImgEl = this.root.querySelector(".target-sprite") as HTMLImageElement;
    this.targetNameEl = this.root.querySelector('[data-role="target-name"]') as HTMLElement;
    this.targetHintEl = this.root.querySelector('[data-role="target-hint"]') as HTMLElement;
    this.holdFillEl = this.root.querySelector('[data-role="hold-fill"]') as HTMLElement;
    this.holdTextEl = this.root.querySelector('[data-role="hold-text"]') as HTMLElement;
    this.statusBannerEl = this.root.querySelector('[data-role="status-banner"]') as HTMLElement;
  }

  public async initRenderer(
    sprites: LoadedSpriteSet,
    preferWebGPU = true,
  ): Promise<StageRenderBackend> {
    this.renderer?.dispose();

    if (preferWebGPU) {
      const gpuRenderer = new WebGPUStageRenderer(sprites);
      const ok = await gpuRenderer.init(this.canvas);
      if (ok) {
        this.renderer = gpuRenderer;
        this.renderBackend = "webgpu";
        return "webgpu";
      }
    }

    const c2dRenderer = new Canvas2DStageRenderer(sprites);
    await c2dRenderer.init(this.canvas);
    this.renderer = c2dRenderer;
    this.renderBackend = "canvas2d";
    return "canvas2d";
  }

  private renderCameraPip(
    videoSource: HTMLCanvasElement | null,
    keypoints: Keypoint[] | undefined,
    accentColor: string,
  ): void {
    if (!this.showPip || this.pipWrapEl.classList.contains("hidden")) return;
    const ctx = this.pipCtx;
    if (!ctx) return;

    const pw = this.pipCanvas.width;
    const ph = this.pipCanvas.height;

    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, pw, ph);

    if (!videoSource || videoSource.width === 0 || videoSource.height === 0) {
      return;
    }

    // Single camera source is already 1:1 square matching Teachable Machine
    ctx.drawImage(videoSource, 0, 0, pw, ph);
    drawSkeletonInRect(ctx, keypoints, 0, 0, pw, ph, accentColor);
  }

  private syncCanvasSize(): void {
    const cw = this.stageWrapEl.clientWidth;
    const ch = this.stageWrapEl.clientHeight;
    if (cw <= 0 || ch <= 0) return;
    const dpr = Math.min(globalThis.devicePixelRatio || 1, 1.5);
    const targetW = Math.round(cw * dpr);
    const targetH = Math.round(ch * dpr);
    if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
      this.canvas.width = targetW;
      this.canvas.height = targetH;
    }
  }

  public updateView(
    videoSource: HTMLCanvasElement | null,
    lane: LaneState,
    timeSec: number,
  ): void {
    this.syncCanvasSize();
    this.renderer?.render(lane, timeSec);

    const meta = POSE_META[lane.wall.targetPose];
    this.renderCameraPip(videoSource, lane.lastPrediction.keypoints, meta.accent);

    // Hearts
    let heartsHtml = "";
    for (let i = 0; i < lane.maxLives; i++) {
      const alive = i < lane.lives;
      heartsHtml += `<span class="heart ${alive ? "alive" : "lost"}">${alive ? "♥" : "♡"}</span>`;
    }
    this.heartsEl.innerHTML = heartsHtml;

    this.streakEl.textContent = String(lane.streak);
    this.speedEl.textContent = `${lane.speedMultiplier.toFixed(2)}x`;
    this.scoreEl.textContent = String(lane.score);

    // Target pose sprite card
    if (this.targetImgEl.getAttribute("src") !== meta.poseSpriteUrl) {
      this.targetImgEl.src = meta.poseSpriteUrl;
    }
    this.targetNameEl.textContent = meta.displayName;
    this.targetNameEl.style.color = meta.accent;
    this.targetHintEl.textContent = meta.viHint;

    // Hold progress
    const holdRatio = Math.min(1, lane.wall.holdElapsed / HOLD_REQUIRED_SEC);
    this.holdFillEl.style.width = `${(holdRatio * 100).toFixed(1)}%`;
    this.holdFillEl.style.background = meta.accent;
    this.holdTextEl.textContent = `${lane.wall.holdElapsed.toFixed(2)}s / ${HOLD_REQUIRED_SEC.toFixed(2)}s`;

    // Pass / Hit / Game Over status banner
    if (lane.gameOver) {
      this.statusBannerEl.className = "status-banner eliminated";
      this.statusBannerEl.textContent = "HẾT TIM!";
    } else if (lane.wall.status === "passing") {
      this.statusBannerEl.className = "status-banner pass";
      this.statusBannerEl.textContent = `QUA TƯỜNG! +${100 + lane.streak * 25}`;
    } else if (lane.wall.status === "impact") {
      this.statusBannerEl.className = "status-banner hit";
      this.statusBannerEl.textContent = "VA TƯỜNG! -1 ♥";
    } else {
      this.statusBannerEl.className = "status-banner hidden";
      this.statusBannerEl.textContent = "";
    }
  }

  public dispose(): void {
    this.renderer?.dispose();
    this.renderer = null;
  }
}
