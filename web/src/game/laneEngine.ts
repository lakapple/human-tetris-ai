import { ACTIVE_POSES, UNKNOWN_LABEL } from "../poses.ts";
import type {
  ActivePoseId,
  LaneEvent,
  LaneState,
  PosePrediction,
  WallState,
} from "../types.ts";

export const MAX_LIVES = 3;
export const HOLD_REQUIRED_SEC = 1.5;
export const FLICKER_GRACE_SEC = 0.1;
export const DEFAULT_CONFIDENCE_THRESHOLD = 0.65;
export const BASE_WALL_DURATION_SEC = 6.0;
export const MIN_SPEED_MULTIPLIER = 1.0;
export const SPEED_STEP_PER_PASS = 0.14;
export const MISS_SPEED_PENALTY = 0.3;
export const PASSING_ANIM_DURATION_SEC = 0.4;
export const IMPACT_ANIM_DURATION_SEC = 0.75;

export interface GameLaneOptions {
  playerId: string;
  playerName: string;
  confidenceThreshold?: number;
  rng?: () => number;
  nextPoseProvider?: (previousPose: ActivePoseId | null) => ActivePoseId;
}

export function createNeutralPrediction(): PosePrediction {
  return {
    topLabel: UNKNOWN_LABEL,
    topConfidence: 0,
    probabilities: {},
  };
}

export function computeNextSpeedOnPass(currentMultiplier: number): number {
  return Number((Math.max(MIN_SPEED_MULTIPLIER, currentMultiplier) + SPEED_STEP_PER_PASS).toFixed(2));
}

export function computeSpeedOnMiss(currentMultiplier: number): number {
  const reduced = currentMultiplier * (1 - MISS_SPEED_PENALTY);
  return Math.max(MIN_SPEED_MULTIPLIER, Number(reduced.toFixed(2)));
}

export function computeWallDuration(speedMultiplier: number): number {
  const safeMult = Math.max(MIN_SPEED_MULTIPLIER, speedMultiplier);
  return BASE_WALL_DURATION_SEC / safeMult;
}

export function pickRandomActivePose(
  previousPose: ActivePoseId | null,
  rng: () => number = Math.random,
): ActivePoseId {
  const candidates = previousPose
    ? ACTIVE_POSES.filter((p) => p !== previousPose)
    : ACTIVE_POSES;
  const index = Math.min(
    candidates.length - 1,
    Math.max(0, Math.floor(rng() * candidates.length)),
  );
  return candidates[index];
}

export class GameLane {
  public state: LaneState;
  public confidenceThreshold: number;
  private rng: () => number;
  private nextPoseProvider: (previousPose: ActivePoseId | null) => ActivePoseId;
  private nextWallId = 1;

  constructor(options: GameLaneOptions) {
    this.confidenceThreshold =
      options.confidenceThreshold ?? DEFAULT_CONFIDENCE_THRESHOLD;
    this.rng = options.rng ?? Math.random;
    this.nextPoseProvider =
      options.nextPoseProvider ??
      ((prev) => pickRandomActivePose(prev, this.rng));

    this.state = {
      playerId: options.playerId,
      playerName: options.playerName,
      lives: MAX_LIVES,
      maxLives: MAX_LIVES,
      streak: 0,
      bestStreak: 0,
      score: 0,
      wallsCleared: 0,
      speedMultiplier: MIN_SPEED_MULTIPLIER,
      gameOver: false,
      wall: this.createWall(null, MIN_SPEED_MULTIPLIER),
      lastEvent: null,
      lastPrediction: createNeutralPrediction(),
    };
  }

  public reset(nextPoseProvider?: (prev: ActivePoseId | null) => ActivePoseId): void {
    if (nextPoseProvider) {
      this.nextPoseProvider = nextPoseProvider;
    }
    this.nextWallId = 1;
    this.state = {
      playerId: this.state.playerId,
      playerName: this.state.playerName,
      lives: MAX_LIVES,
      maxLives: MAX_LIVES,
      streak: 0,
      bestStreak: 0,
      score: 0,
      wallsCleared: 0,
      speedMultiplier: MIN_SPEED_MULTIPLIER,
      gameOver: false,
      wall: this.createWall(null, MIN_SPEED_MULTIPLIER),
      lastEvent: null,
      lastPrediction: createNeutralPrediction(),
    };
  }

  private createWall(previousPose: ActivePoseId | null, speedMultiplier: number): WallState {
    const targetPose = this.nextPoseProvider(previousPose);
    return {
      id: this.nextWallId++,
      targetPose,
      progress: 0,
      duration: computeWallDuration(speedMultiplier),
      status: "approaching",
      holdElapsed: 0,
      flickerTimer: 0,
      effectTimer: 0,
    };
  }

  /**
   * Advances the lane by `dt` seconds given the latest AI pose prediction.
   * Returns a LaneEvent when a wall is passed, hit, or eliminates the player.
   */
  public update(dt: number, prediction: PosePrediction): LaneEvent | null {
    const safeDt = Math.max(0, Math.min(dt, 0.2));
    this.state.lastPrediction = prediction;

    if (this.state.gameOver || safeDt === 0) {
      return null;
    }

    const wall = this.state.wall;

    if (wall.status === "approaching") {
      wall.progress += safeDt / wall.duration;

      const isMatchingPose =
        prediction.topLabel === wall.targetPose &&
        prediction.topConfidence >= this.confidenceThreshold;

      if (isMatchingPose) {
        wall.holdElapsed += safeDt;
        wall.flickerTimer = 0;
      } else {
        wall.flickerTimer += safeDt;
        if (wall.flickerTimer > FLICKER_GRACE_SEC) {
          wall.holdElapsed = 0;
        }
      }

      const passWall = (): LaneEvent => {
        wall.status = "passing";
        wall.effectTimer = 0;
        this.state.streak += 1;
        this.state.bestStreak = Math.max(this.state.bestStreak, this.state.streak);
        this.state.wallsCleared += 1;
        this.state.score += 100 + this.state.streak * 25;
        this.state.speedMultiplier = computeNextSpeedOnPass(this.state.speedMultiplier);

        const ev: LaneEvent = {
          type: "pass",
          pose: wall.targetPose,
          streak: this.state.streak,
          livesRemaining: this.state.lives,
        };
        this.state.lastEvent = ev;
        return ev;
      };

      // Early skip when held continuously for 1.5s before wall arrives
      if (wall.holdElapsed >= HOLD_REQUIRED_SEC && wall.progress < 1.0) {
        return passWall();
      }

      if (wall.progress >= 1.0) {
        wall.progress = 1.0;

        // Also pass if player is holding the correct pose at the exact moment of wall impact
        const holdingAtImpact =
          isMatchingPose ||
          (wall.holdElapsed > 0 && wall.flickerTimer <= FLICKER_GRACE_SEC);
        if (holdingAtImpact) {
          return passWall();
        }

        wall.status = "impact";
        wall.effectTimer = 0;
        wall.holdElapsed = 0;

        this.state.lives = Math.max(0, this.state.lives - 1);
        this.state.streak = 0;
        this.state.speedMultiplier = computeSpeedOnMiss(this.state.speedMultiplier);

        if (this.state.lives <= 0) {
          this.state.gameOver = true;
          const ev: LaneEvent = {
            type: "eliminated",
            pose: wall.targetPose,
            streak: 0,
            livesRemaining: 0,
          };
          this.state.lastEvent = ev;
          return ev;
        }

        const ev: LaneEvent = {
          type: "hit",
          pose: wall.targetPose,
          streak: 0,
          livesRemaining: this.state.lives,
        };
        this.state.lastEvent = ev;
        return ev;
      }

      return null;
    }

    if (wall.status === "passing") {
      wall.effectTimer += safeDt;
      wall.progress += (safeDt / PASSING_ANIM_DURATION_SEC) * 0.45;
      if (wall.effectTimer >= PASSING_ANIM_DURATION_SEC) {
        this.state.wall = this.createWall(wall.targetPose, this.state.speedMultiplier);
      }
      return null;
    }

    // wall.status === "impact"
    wall.effectTimer += safeDt;
    if (wall.effectTimer >= IMPACT_ANIM_DURATION_SEC) {
      this.state.wall = this.createWall(wall.targetPose, this.state.speedMultiplier);
    }
    return null;
  }
}
