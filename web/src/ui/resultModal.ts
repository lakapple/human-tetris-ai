import type { DuoMatchState, LaneState } from "../types.ts";

export interface ResultModalCallbacks {
  onReplay: () => void;
  onLobby: () => void;
}

/**
 * Renders end-of-match results for Single and Duo modes, including
 * the raw final-frame debug snapshot when running in `deno task dev`.
 */
export class ResultModal {
  private modalEl = document.getElementById("result-modal") as HTMLElement;
  private titleEl = document.getElementById("result-title") as HTMLElement;
  private bodyEl = document.getElementById("result-body") as HTMLElement;

  constructor(callbacks: ResultModalCallbacks) {
    document.getElementById("btn-modal-replay")?.addEventListener("click", () => {
      this.hide();
      callbacks.onReplay();
    });
    document.getElementById("btn-modal-lobby")?.addEventListener("click", () => {
      this.hide();
      callbacks.onLobby();
    });
  }

  public hide(): void {
    this.modalEl.classList.add("hidden");
  }

  private renderDebugHtml(
    title: string,
    dataUrl: string | null,
    metaLines: string[],
    filename: string,
  ): string {
    if (!dataUrl) return "";
    return `
      <div class="debug-snapshot-box">
        <div class="debug-snapshot-head">
          <span>${title}</span>
          <a class="btn-pixel btn-light debug-download-btn" href="${dataUrl}" download="${filename}">
            ⬇ Tải PNG
          </a>
        </div>
        <img class="debug-snapshot-img" src="${dataUrl}" alt="${title}" />
        ${metaLines.length > 0 ? `<div class="debug-meta">${metaLines.join("<br />")}</div>` : ""}
      </div>
    `;
  }

  public showSingle(
    state: LaneState,
    debugPngUrl: string | null,
    debugMode: boolean,
    focusedPngUrl: string | null = null,
  ): void {
    let debugHtml = "";

    if (debugMode) {
      const ts = new Date().toISOString().replace(/[:.]/g, "-");
      const pred = state.lastPrediction;
      const topProbs = Object.entries(pred.probabilities)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 3)
        .map(([k, v]) => `${k}: ${(v * 100).toFixed(1)}%`)
        .join(" | ");

      // deno-lint-ignore no-explicit-any
      (globalThis as any).__lastDebugSnapshot = {
        mode: "single",
        timestamp: ts,
        dataUrl: debugPngUrl,
        focusedDataUrl: focusedPngUrl,
        targetPose: state.wall.targetPose,
        prediction: pred,
      };

      debugHtml = [
        this.renderDebugHtml(
          "DEBUG • ẢNH GỐC CUỐI CÙNG",
          debugPngUrl,
          [
            `Tường cuối: <strong>${state.wall.targetPose}</strong> • AI: <strong>${pred.topLabel}</strong> (${(pred.topConfidence * 100).toFixed(1)}%)`,
            topProbs ? `Top 3: ${topProbs}` : "",
          ].filter(Boolean),
          `human-tetris-single-${ts}.png`,
        ),
        this.renderDebugHtml(
          "DEBUG • ẢNH SAU AUTO-FOCUS CROP",
          focusedPngUrl,
          [],
          `human-tetris-single-focus-${ts}.png`,
        ),
      ].join("");
    }

    this.titleEl.textContent = "KẾT THÚC LƯỢT CHƠI";
    this.bodyEl.innerHTML = `
      <div class="stat-grid">
        <div class="stat-box"><span>Điểm số</span><strong>${state.score}</strong></div>
        <div class="stat-box"><span>Tường đã qua</span><strong>${state.wallsCleared}</strong></div>
        <div class="stat-box"><span>Chuỗi thắng cao nhất</span><strong>${state.bestStreak}</strong></div>
      </div>
      ${debugHtml}
    `;
    this.modalEl.classList.remove("hidden");
  }

  public showDuo(
    match: DuoMatchState,
    debugPngUrl: string | null,
    debugMode: boolean,
    focusedPngUrls: [string | null, string | null] = [null, null],
  ): void {
    let debugHtml = "";

    if (debugMode) {
      const ts = new Date().toISOString().replace(/[:.]/g, "-");
      // deno-lint-ignore no-explicit-any
      (globalThis as any).__lastDebugSnapshot = {
        mode: "duo",
        timestamp: ts,
        dataUrl: debugPngUrl,
        focusedDataUrls: focusedPngUrls,
        left: {
          targetPose: match.left.wall.targetPose,
          prediction: match.left.lastPrediction,
        },
        right: {
          targetPose: match.right.wall.targetPose,
          prediction: match.right.lastPrediction,
        },
      };

      debugHtml = [
        this.renderDebugHtml(
          "DEBUG • ẢNH GỐC DUO CUỐI CÙNG",
          debugPngUrl,
          [
            `P1 tường: <strong>${match.left.wall.targetPose}</strong> • AI: <strong>${match.left.lastPrediction.topLabel}</strong> (${(match.left.lastPrediction.topConfidence * 100).toFixed(1)}%)`,
            `P2 tường: <strong>${match.right.wall.targetPose}</strong> • AI: <strong>${match.right.lastPrediction.topLabel}</strong> (${(match.right.lastPrediction.topConfidence * 100).toFixed(1)}%)`,
          ],
          `human-tetris-duo-${ts}.png`,
        ),
        this.renderDebugHtml(
          "DEBUG • P1 SAU AUTO-FOCUS CROP",
          focusedPngUrls[0],
          [],
          `human-tetris-duo-p1-focus-${ts}.png`,
        ),
        this.renderDebugHtml(
          "DEBUG • P2 SAU AUTO-FOCUS CROP",
          focusedPngUrls[1],
          [],
          `human-tetris-duo-p2-focus-${ts}.png`,
        ),
      ].join("");
    }

    if (match.winner === "left") {
      this.titleEl.textContent = "PLAYER 1 (TRÁI) CHIẾN THẮNG!";
    } else if (match.winner === "right") {
      this.titleEl.textContent = "PLAYER 2 (PHẢI) CHIẾN THẮNG!";
    } else {
      this.titleEl.textContent = "HÒA NHAU!";
    }

    this.bodyEl.innerHTML = `
      <div class="duo-summary">
        <div class="summary-col">
          <h4>Player 1 (Trái)</h4>
          <p>Tim còn lại: <strong>${match.left.lives}/${match.left.maxLives}</strong></p>
          <p>Tường đã qua: <strong>${match.left.wallsCleared}</strong></p>
          <p>Chuỗi cao nhất: <strong>${match.left.bestStreak}</strong></p>
          <p>Điểm: <strong>${match.left.score}</strong></p>
        </div>
        <div class="summary-col">
          <h4>Player 2 (Phải)</h4>
          <p>Tim còn lại: <strong>${match.right.lives}/${match.right.maxLives}</strong></p>
          <p>Tường đã qua: <strong>${match.right.wallsCleared}</strong></p>
          <p>Chuỗi cao nhất: <strong>${match.right.bestStreak}</strong></p>
          <p>Điểm: <strong>${match.right.score}</strong></p>
        </div>
      </div>
      ${debugHtml}
    `;
    this.modalEl.classList.remove("hidden");
  }
}
