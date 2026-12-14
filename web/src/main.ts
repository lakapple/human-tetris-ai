import { PoseClassifierInstance } from "./ai/poseClassifier.ts";
import { CameraManager } from "./camera/cameraManager.ts";
import { SoundFX } from "./game/audio.ts";
import { DuoController } from "./game/duoController.ts";
import {
  DEFAULT_PLAYER_NAME,
  type LeaderboardEntry,
  type LeaderboardResponse,
  type LeaderboardSubmission,
  recordLeaderboardEntry,
  sanitizePlayerName,
  sortLeaderboard,
} from "./game/leaderboard.ts";
import {
  createNeutralPrediction,
  DEFAULT_CONFIDENCE_THRESHOLD,
  GameLane,
} from "./game/laneEngine.ts";
import { ACTIVE_POSES, POSE_META } from "./poses.ts";
import { LaneView } from "./render/laneView.ts";
import { type LoadedSpriteSet, loadAllSprites } from "./render/spriteLoader.ts";
import type { GameMode, LaneEvent, LaneState, PosePrediction } from "./types.ts";
import { ResultModal } from "./ui/resultModal.ts";

class HumanTetrisApp {
  private sprites: LoadedSpriteSet | null = null;
  private sound = new SoundFX();
  private camera: CameraManager;
  private resultModal: ResultModal;

  private mode: GameMode = "single";
  private singlePlayerName = DEFAULT_PLAYER_NAME;
  private debugMode = false;
  private confidenceThreshold = DEFAULT_CONFIDENCE_THRESHOLD;

  private classifiers: PoseClassifierInstance[] = [];
  private laneViews: LaneView[] = [];
  private singleLane: GameLane | null = null;
  private duoController: DuoController | null = null;

  private latestPreds: [PosePrediction, PosePrediction] = [
    createNeutralPrediction(),
    createNeutralPrediction(),
  ];

  private running = false;
  private rafId = 0;
  private lastFrameMs = 0;
  private aiLoopToken = 0;

  // DOM refs
  private lobbyEl = document.getElementById("lobby-screen") as HTMLElement;
  private gameEl = document.getElementById("game-screen") as HTMLElement;
  private arenaEl = document.getElementById("arena-grid") as HTMLElement;
  private duoCamDockEl = document.getElementById("duo-camera-dock") as HTMLElement;
  private galleryEl = document.getElementById("sprite-gallery") as HTMLElement;
  private loadingOverlayEl = document.getElementById("loading-overlay") as HTMLElement;
  private loadingTextEl = document.getElementById("loading-text") as HTMLElement;
  private cameraNoticeEl = document.getElementById("camera-notice") as HTMLElement;
  private nameModalEl = document.getElementById("name-modal") as HTMLElement;
  private nameFormEl = document.getElementById("name-form") as HTMLFormElement;
  private nameInputEl = document.getElementById("single-player-name") as HTMLInputElement;
  private leaderboardModalEl = document.getElementById("leaderboard-modal") as HTMLElement;
  private leaderboardBodyEl = document.getElementById("leaderboard-body") as HTMLElement;

  private mirrorToggleEl = document.getElementById("opt-mirror") as HTMLInputElement;
  private muteToggleEl = document.getElementById("opt-mute") as HTMLInputElement;
  private thresholdSliderEl = document.getElementById("opt-threshold") as HTMLInputElement;
  private thresholdValEl = document.getElementById("opt-threshold-val") as HTMLElement;

  constructor() {
    const duoCanvas = document.getElementById("duo-camera-canvas") as HTMLCanvasElement;
    this.camera = new CameraManager(duoCanvas);
    this.resultModal = new ResultModal({
      onReplay: () => this.startMode(this.mode),
      onLobby: () => {
        this.stopMatch();
        this.showLobby();
      },
    });

    this.loadSavedPlayerName();
    this.renderSpriteGallery();
    this.bindEvents();
    this.loadRuntimeConfig();
  }

  private loadSavedPlayerName(): void {
    try {
      const saved = localStorage.getItem("human_tetris_player_name");
      if (saved) {
        this.singlePlayerName = sanitizePlayerName(saved);
      }
    } catch {
      // Ignore storage errors
    }
  }

  private openNameModal(): void {
    this.nameInputEl.value =
      this.singlePlayerName === DEFAULT_PLAYER_NAME ? "" : this.singlePlayerName;
    this.nameModalEl.classList.remove("hidden");
    requestAnimationFrame(() => {
      this.nameInputEl.focus();
      this.nameInputEl.select();
    });
  }

  private closeNameModal(): void {
    this.nameModalEl.classList.add("hidden");
  }

  private escapeHtml(text: string): string {
    return text
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  private readLocalLeaderboardEntries(): LeaderboardEntry[] {
    const STORAGE_KEY = "human-tetris-leaderboard-v1";
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) {
          return sortLeaderboard(parsed as LeaderboardEntry[]);
        }
      }
    } catch {
      // Ignore storage errors
    }
    return [];
  }

  private async openLeaderboardModal(): Promise<void> {
    this.leaderboardBodyEl.innerHTML = `<p class="name-modal-desc">Đang tải bảng xếp hạng...</p>`;
    this.leaderboardModalEl.classList.remove("hidden");

    let entries: LeaderboardEntry[] = [];
    let totalPlayers = 0;
    let loadedFromServer = false;

    try {
      const res = await fetch("./api/leaderboard", { cache: "no-store" });
      const contentType = res.headers.get("content-type") ?? "";
      if (res.ok && contentType.includes("application/json")) {
        const data = (await res.json()) as {
          entries?: LeaderboardEntry[];
          totalPlayers?: number;
        };
        entries = Array.isArray(data.entries) ? data.entries : [];
        totalPlayers = typeof data.totalPlayers === "number" ? data.totalPlayers : entries.length;
        loadedFromServer = true;
      }
    } catch {
      loadedFromServer = false;
    }

    if (!loadedFromServer) {
      const localEntries = this.readLocalLeaderboardEntries();
      entries = localEntries.slice(0, 10);
      totalPlayers = localEntries.length;
    }

    if (entries.length === 0) {
      this.leaderboardBodyEl.innerHTML = `
        <p class="name-modal-desc">Chưa có lượt chơi nào. Hãy chơi Single Mode để ghi tên lên bảng xếp hạng!</p>
      `;
      return;
    }

    const rows = entries
      .map((item, idx) => {
        const rank = idx + 1;
        const rankLabel =
          rank === 1 ? "🥇 1" : rank === 2 ? "🥈 2" : rank === 3 ? "🥉 3" : `#${rank}`;
        return `
          <tr>
            <td class="col-rank">${rankLabel}</td>
            <td>${this.escapeHtml(item.playerName)}</td>
            <td class="col-num">${item.wallsCleared}</td>
            <td class="col-num">${item.bestStreak}</td>
            <td class="col-num">${item.score}</td>
          </tr>
        `;
      })
      .join("");

    this.leaderboardBodyEl.innerHTML = `
      <div class="leaderboard-box">
        <div class="leaderboard-head">
          <span>TOP ${entries.length} NGƯỜI CHƠI</span>
          <span>Tổng: ${totalPlayers}</span>
        </div>
        <table class="leaderboard-table">
          <thead>
            <tr>
              <th class="col-rank">Hạng</th>
              <th>Tên</th>
              <th class="col-num">Tường</th>
              <th class="col-num">Streak</th>
              <th class="col-num">Điểm</th>
            </tr>
          </thead>
          <tbody>
            ${rows}
          </tbody>
        </table>
      </div>
    `;
  }

  private closeLeaderboardModal(): void {
    this.leaderboardModalEl.classList.add("hidden");
  }

  private async loadRuntimeConfig(): Promise<void> {
    try {
      const res = await fetch("./api/config", { cache: "no-store" });
      const contentType = res.headers.get("content-type") ?? "";
      if (res.ok && contentType.includes("application/json")) {
        const cfg = (await res.json()) as { debug?: boolean };
        this.debugMode = Boolean(cfg.debug);
      }
    } catch {
      this.debugMode = false;
    }
  }

  private renderSpriteGallery(): void {
    this.galleryEl.innerHTML = ACTIVE_POSES.map((id) => {
      const m = POSE_META[id];
      return `
        <div class="gallery-card" style="--accent: ${m.accent}">
          <div class="gallery-sprites">
            <img src="${m.poseSpriteUrl}" alt="${m.displayName} sprite" loading="lazy" />
            <img src="${m.wallSpriteUrl}" alt="${m.displayName} wall" loading="lazy" />
          </div>
          <div class="gallery-meta">
            <strong style="color: ${m.accent}">${m.displayName}</strong>
            <span>${m.viHint}</span>
          </div>
        </div>
      `;
    }).join("");
  }

  private bindEvents(): void {
    document.getElementById("btn-start-single")?.addEventListener("click", () => {
      this.openNameModal();
    });
    this.nameFormEl.addEventListener("submit", (e) => {
      e.preventDefault();
      this.singlePlayerName = sanitizePlayerName(this.nameInputEl.value);
      try {
        localStorage.setItem("human_tetris_player_name", this.singlePlayerName);
      } catch {
        // Ignore storage errors
      }
      this.closeNameModal();
      this.startMode("single");
    });
    document.getElementById("btn-name-cancel")?.addEventListener("click", () => {
      this.closeNameModal();
    });
    this.nameModalEl.addEventListener("click", (e) => {
      if (e.target === this.nameModalEl) {
        this.closeNameModal();
      }
    });
    document.getElementById("btn-start-duo")?.addEventListener("click", () => {
      this.startMode("duo");
    });
    document.getElementById("btn-open-leaderboard")?.addEventListener("click", () => {
      void this.openLeaderboardModal();
    });
    document.getElementById("btn-leaderboard-refresh")?.addEventListener("click", () => {
      void this.openLeaderboardModal();
    });
    document.getElementById("btn-leaderboard-close")?.addEventListener("click", () => {
      this.closeLeaderboardModal();
    });
    this.leaderboardModalEl.addEventListener("click", (e) => {
      if (e.target === this.leaderboardModalEl) {
        this.closeLeaderboardModal();
      }
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !this.leaderboardModalEl.classList.contains("hidden")) {
        this.closeLeaderboardModal();
      }
    });
    document.getElementById("btn-back-lobby")?.addEventListener("click", () => {
      this.stopMatch();
      this.showLobby();
    });
    document.getElementById("btn-restart-match")?.addEventListener("click", () => {
      this.startMode(this.mode);
    });

    const fsBtn = document.getElementById("btn-fullscreen");
    fsBtn?.addEventListener("click", async () => {
      try {
        if (!document.fullscreenElement) {
          await document.documentElement.requestFullscreen();
        } else {
          await document.exitFullscreen();
        }
      } catch {
        // Ignore if browser blocks fullscreen
      }
    });
    document.addEventListener("fullscreenchange", () => {
      if (fsBtn) {
        fsBtn.textContent = document.fullscreenElement
          ? "⛌ Thoát toàn màn hình"
          : "⛶ Toàn màn hình";
      }
    });

    this.mirrorToggleEl.addEventListener("change", () => {
      this.camera.mirror = this.mirrorToggleEl.checked;
    });
    this.muteToggleEl.addEventListener("change", () => {
      this.sound.muted = this.muteToggleEl.checked;
    });
    this.thresholdSliderEl.addEventListener("input", () => {
      this.confidenceThreshold = Number(this.thresholdSliderEl.value);
      this.thresholdValEl.textContent = `${Math.round(this.confidenceThreshold * 100)}%`;
      if (this.singleLane) {
        this.singleLane.confidenceThreshold = this.confidenceThreshold;
      }
      this.duoController?.setConfidenceThreshold(this.confidenceThreshold);
    });
  }

  private showLobby(): void {
    document.body.classList.remove("in-game");
    this.gameEl.classList.add("hidden");
    this.lobbyEl.classList.remove("hidden");
  }

  private showGame(): void {
    document.body.classList.add("in-game");
    this.lobbyEl.classList.add("hidden");
    this.gameEl.classList.remove("hidden");
  }

  private setLoading(visible: boolean, text = ""): void {
    this.loadingTextEl.textContent = text;
    this.loadingOverlayEl.classList.toggle("hidden", !visible);
  }

  private stopMatch(): void {
    this.running = false;
    this.aiLoopToken++;
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }

    for (const c of this.classifiers) c.dispose();
    this.classifiers = [];

    for (const lv of this.laneViews) lv.dispose();
    this.laneViews = [];

    this.arenaEl.innerHTML = "";
    this.duoCamDockEl.classList.add("hidden");
    this.singleLane = null;
    this.duoController = null;
    this.camera.stop();
  }

  private async startMode(mode: GameMode): Promise<void> {
    this.stopMatch();
    this.mode = mode;
    this.resultModal.hide();
    this.showGame();

    this.arenaEl.className = `arena-grid ${mode === "duo" ? "is-duo" : "is-single"}`;
    this.setLoading(true, "Đang tải sprite tường & nhân vật...");

    try {
      if (!this.sprites) {
        this.sprites = await loadAllSprites();
      }

      this.setLoading(true, "Đang khởi tạo camera...");
      const camRes = await this.camera.start();
      if (!camRes.ok) {
        this.cameraNoticeEl.textContent = camRes.message;
        this.cameraNoticeEl.classList.remove("hidden");
        this.setLoading(false);
        return;
      }
      this.cameraNoticeEl.classList.add("hidden");

      if (mode === "single") {
        this.setLoading(true, "Đang tải AI PoseNet + Classifier (WebGPU)...");
        const c = new PoseClassifierInstance("single");
        await c.load("./model", "webgpu");
        this.classifiers = [c];

        this.duoCamDockEl.classList.add("hidden");
        this.singleLane = new GameLane({
          playerId: "single",
          playerName: this.singlePlayerName,
          confidenceThreshold: this.confidenceThreshold,
        });
        const view = new LaneView(this.singlePlayerName, "SINGLE", true);
        this.arenaEl.appendChild(view.root);
        await view.initRenderer(this.sprites, true);
        this.laneViews = [view];
      } else {
        this.setLoading(true, "Đang tải 2 AI Models song song cho Duo Mode (WebGPU)...");
        const leftModel = new PoseClassifierInstance("duo-left");
        const rightModel = new PoseClassifierInstance("duo-right");
        const b1 = await leftModel.load("./model", "webgpu");
        await rightModel.load("./model", b1);
        this.classifiers = [leftModel, rightModel];

        this.duoCamDockEl.classList.remove("hidden");
        this.duoController = new DuoController({
          confidenceThreshold: this.confidenceThreshold,
        });
        const leftView = new LaneView("Player 1 (Trái)", "P1", false);
        const rightView = new LaneView("Player 2 (Phải)", "P2", false);
        this.arenaEl.appendChild(leftView.root);
        this.arenaEl.appendChild(rightView.root);

        await leftView.initRenderer(this.sprites, true);
        await rightView.initRenderer(this.sprites, true);
        this.laneViews = [leftView, rightView];
      }

      this.latestPreds = [createNeutralPrediction(), createNeutralPrediction()];
      this.running = true;
      this.lastFrameMs = performance.now();
      this.setLoading(false);

      const token = ++this.aiLoopToken;
      this.runAiLoop(token);
      this.rafId = requestAnimationFrame((now) => this.renderLoop(now));
    } catch (err) {
      console.error(err);
      this.setLoading(false);
      this.cameraNoticeEl.textContent = `Lỗi khởi tạo: ${
        err instanceof Error ? err.message : String(err)
      }`;
      this.cameraNoticeEl.classList.remove("hidden");
    }
  }

  private async runAiLoop(token: number): Promise<void> {
    while (this.running && token === this.aiLoopToken) {
      if (this.mode === "single" && this.classifiers[0]) {
        if (this.camera.updateSingleSquare()) {
          this.latestPreds[0] = await this.classifiers[0].predict(
            this.camera.singleSquareCanvas,
          );
        }
      } else if (this.mode === "duo" && this.classifiers[0] && this.classifiers[1]) {
        if (this.camera.updateDuoFrames()) {
          const [pLeft, pRight] = await Promise.all([
            this.classifiers[0].predict(this.camera.leftCropCanvas),
            this.classifiers[1].predict(this.camera.rightCropCanvas),
          ]);
          this.latestPreds[0] = pLeft;
          this.latestPreds[1] = pRight;
        }
      }
      await new Promise((r) => setTimeout(r, 8));
    }
  }

  private recordLocalLeaderboard(submission: LeaderboardSubmission): LeaderboardResponse {
    const STORAGE_KEY = "human-tetris-leaderboard-v1";
    let existing: LeaderboardEntry[] = [];
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) {
          existing = sortLeaderboard(parsed as LeaderboardEntry[]);
        }
      }
    } catch {
      existing = [];
    }

    const { entries, response } = recordLeaderboardEntry(existing, submission);
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(entries));
    } catch {
      // Ignore storage quota / private mode errors
    }
    return response;
  }

  private async finishSingleMatch(
    state: LaneState,
    debugPngUrl: string | null,
  ): Promise<void> {
    const submission: LeaderboardSubmission = {
      playerName: state.playerName,
      score: state.score,
      wallsCleared: state.wallsCleared,
      bestStreak: state.bestStreak,
    };

    let leaderboard: LeaderboardResponse | null = null;
    try {
      const res = await fetch("./api/leaderboard", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(submission),
      });
      const contentType = res.headers.get("content-type") ?? "";
      if (res.ok && contentType.includes("application/json")) {
        leaderboard = (await res.json()) as LeaderboardResponse;
      }
    } catch {
      leaderboard = null;
    }

    if (!leaderboard) {
      leaderboard = this.recordLocalLeaderboard(submission);
    }

    this.resultModal.showSingle(state, debugPngUrl, this.debugMode, leaderboard);
  }

  private handleLaneAudio(ev: LaneEvent | null): void {
    if (!ev) return;
    if (ev.type === "pass") this.sound.playPass(ev.streak);
    else if (ev.type === "hit") this.sound.playHit();
    else if (ev.type === "eliminated") this.sound.playGameOver();
  }

  private renderLoop(nowMs: number): void {
    if (!this.running) return;

    const dt = Math.min(0.1, Math.max(0.001, (nowMs - this.lastFrameMs) / 1000));
    this.lastFrameMs = nowMs;
    const timeSec = nowMs / 1000;

    if (this.mode === "single" && this.singleLane && this.laneViews[0]) {
      const ev = this.singleLane.update(dt, this.latestPreds[0]);
      this.handleLaneAudio(ev);

      const vid = this.camera.updateSingleSquare()
        ? this.camera.singleSquareCanvas
        : null;
      this.laneViews[0].updateView(vid, this.singleLane.state, timeSec);

      if (this.singleLane.state.gameOver) {
        this.running = false;
        const debugPngUrl = this.debugMode ? this.camera.captureSingleRawPng() : null;
        void this.finishSingleMatch(this.singleLane.state, debugPngUrl);
        return;
      }
    } else if (
      this.mode === "duo" &&
      this.duoController &&
      this.laneViews[0] &&
      this.laneViews[1]
    ) {
      const { leftEvent, rightEvent, justFinished } = this.duoController.update(
        dt,
        this.latestPreds[0],
        this.latestPreds[1],
      );
      this.handleLaneAudio(leftEvent);
      this.handleLaneAudio(rightEvent);

      const hasDuoFrame = this.camera.updateDuoFrames();
      this.laneViews[0].updateView(null, this.duoController.left.state, timeSec);
      this.laneViews[1].updateView(null, this.duoController.right.state, timeSec);
      this.camera.renderDuoDock(this.duoController, hasDuoFrame);

      if (justFinished) {
        this.running = false;
        this.sound.playVictory();
        this.resultModal.showDuo(
          this.duoController.getMatchState(),
          this.debugMode ? this.camera.captureDuoRawPng() : null,
          this.debugMode,
        );
        return;
      }
    }

    this.rafId = requestAnimationFrame((t) => this.renderLoop(t));
  }
}

new HumanTetrisApp();
