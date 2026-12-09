export type ActivePoseId =
  | "absolute_cinema"
  | "balance_left"
  | "balance_right"
  | "robot_left"
  | "robot_right"
  | "x_shaped";

export type ModelLabel = ActivePoseId | "unknown";

export type GameMode = "single" | "duo";

export type InferenceBackend = "webgpu" | "webgl" | "cpu";

export type StageRenderBackend = "webgpu" | "canvas2d";

export interface Keypoint {
  part: string;
  position: { x: number; y: number };
  score: number;
}

export interface PosePrediction {
  topLabel: ModelLabel;
  topConfidence: number;
  probabilities: Record<string, number>;
  keypoints?: Keypoint[];
}

export type WallStatus = "approaching" | "passing" | "impact";

export interface WallState {
  id: number;
  targetPose: ActivePoseId;
  progress: number; // 0 = far, 1 = player plane, >1 = passing camera
  duration: number; // seconds to travel from 0 -> 1
  status: WallStatus;
  holdElapsed: number; // accumulated valid pose seconds (0 -> 0.5)
  flickerTimer: number; // grace timer for single-frame jitter
  effectTimer: number; // timer during passing or impact animation
}

export type LaneEventType = "pass" | "hit" | "eliminated";

export interface LaneEvent {
  type: LaneEventType;
  pose: ActivePoseId;
  streak: number;
  livesRemaining: number;
}

export interface LaneState {
  playerId: string;
  playerName: string;
  lives: number;
  maxLives: number;
  streak: number;
  bestStreak: number;
  score: number;
  wallsCleared: number;
  speedMultiplier: number;
  gameOver: boolean;
  wall: WallState;
  lastEvent: LaneEvent | null;
  lastPrediction: PosePrediction;
}

export type DuoWinner = "left" | "right" | "draw" | null;

export interface DuoMatchState {
  finished: boolean;
  winner: DuoWinner;
  left: LaneState;
  right: LaneState;
}

export interface StageRenderer {
  readonly backend: StageRenderBackend;
  init(canvas: HTMLCanvasElement): Promise<boolean>;
  render(lane: LaneState, timeSec: number): void;
  dispose(): void;
}
