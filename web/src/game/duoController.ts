import {
  DEFAULT_CONFIDENCE_THRESHOLD,
  GameLane,
  pickRandomActivePose,
} from "./laneEngine.ts";
import type {
  ActivePoseId,
  DuoMatchState,
  DuoWinner,
  LaneEvent,
  PosePrediction,
} from "../types.ts";

export interface DuoControllerOptions {
  confidenceThreshold?: number;
  rng?: () => number;
}

/**
 * Coordinates Duo mode by reusing two independent GameLane instances
 * drawing from a shared fair pose queue, ending the match as soon as
 * either player loses all 3 hearts.
 */
export class DuoController {
  public readonly left: GameLane;
  public readonly right: GameLane;
  public winner: DuoWinner = null;
  public finished = false;

  private rng: () => number;
  private sharedSequence: ActivePoseId[] = [];
  private leftIdx = 0;
  private rightIdx = 0;

  constructor(options: DuoControllerOptions = {}) {
    this.rng = options.rng ?? Math.random;
    const threshold =
      options.confidenceThreshold ?? DEFAULT_CONFIDENCE_THRESHOLD;

    this.left = new GameLane({
      playerId: "p1",
      playerName: "Player 1 (Trái)",
      confidenceThreshold: threshold,
      rng: this.rng,
      nextPoseProvider: () => this.drawPoseFor("left"),
    });

    this.right = new GameLane({
      playerId: "p2",
      playerName: "Player 2 (Phải)",
      confidenceThreshold: threshold,
      rng: this.rng,
      nextPoseProvider: () => this.drawPoseFor("right"),
    });

    // Reset so both lanes start on index 0 of the shared sequence cleanly
    this.reset();
  }

  private ensureSequenceIndex(idx: number): ActivePoseId {
    while (this.sharedSequence.length <= idx) {
      const prev =
        this.sharedSequence.length > 0
          ? this.sharedSequence[this.sharedSequence.length - 1]
          : null;
      this.sharedSequence.push(pickRandomActivePose(prev, this.rng));
    }
    return this.sharedSequence[idx];
  }

  private drawPoseFor(side: "left" | "right"): ActivePoseId {
    if (side === "left") {
      return this.ensureSequenceIndex(this.leftIdx++);
    }
    return this.ensureSequenceIndex(this.rightIdx++);
  }

  public setConfidenceThreshold(threshold: number): void {
    this.left.confidenceThreshold = threshold;
    this.right.confidenceThreshold = threshold;
  }

  public reset(): void {
    this.sharedSequence = [];
    this.leftIdx = 0;
    this.rightIdx = 0;
    this.winner = null;
    this.finished = false;
    this.left.reset(() => this.drawPoseFor("left"));
    this.right.reset(() => this.drawPoseFor("right"));
  }

  public update(
    dt: number,
    leftPrediction: PosePrediction,
    rightPrediction: PosePrediction,
  ): {
    leftEvent: LaneEvent | null;
    rightEvent: LaneEvent | null;
    justFinished: boolean;
  } {
    if (this.finished) {
      return { leftEvent: null, rightEvent: null, justFinished: false };
    }

    const leftEvent = this.left.update(dt, leftPrediction);
    const rightEvent = this.right.update(dt, rightPrediction);

    let justFinished = false;
    const leftDead = this.left.state.gameOver;
    const rightDead = this.right.state.gameOver;

    if (leftDead || rightDead) {
      this.finished = true;
      justFinished = true;
      if (leftDead && rightDead) {
        this.winner = "draw";
      } else if (leftDead) {
        this.winner = "right";
      } else {
        this.winner = "left";
      }
    }

    return { leftEvent, rightEvent, justFinished };
  }

  public getMatchState(): DuoMatchState {
    return {
      finished: this.finished,
      winner: this.winner,
      left: this.left.state,
      right: this.right.state,
    };
  }
}
