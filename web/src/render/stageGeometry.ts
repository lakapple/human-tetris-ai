import { UNKNOWN_LABEL } from "../poses.ts";
import type { LaneState, ModelLabel } from "../types.ts";

export interface StageRectNdc {
  centerX: number;
  centerY: number;
  halfW: number;
  halfH: number;
}

export interface StageLayout {
  charLabel: ModelLabel;
  charRect: StageRectNdc;
  wallRect: StageRectNdc;
  wallAlpha: number;
  wallTint: [number, number, number];
  drawWallInFront: boolean;
}

const CHAR_MIN_CONFIDENCE = 0.45;
const CHAR_CENTER_Y_NORM = 0.62; // 0 = top, 1 = bottom
const CHAR_HEIGHT_FRAC = 0.65; // Matches enlarged wallScale=0.72 cutout (0.72 * 448/480 ≈ 0.67)

export function computeStageLayout(
  lane: LaneState,
  stageWidth: number,
  stageHeight: number,
  timeSec: number,
): StageLayout {
  const aspect = stageWidth > 0 && stageHeight > 0
    ? stageWidth / stageHeight
    : 4 / 3;

  const pred = lane.lastPrediction;
  const charLabel: ModelLabel =
    pred.topConfidence >= CHAR_MIN_CONFIDENCE ? pred.topLabel : UNKNOWN_LABEL;

  // Square 400x400 character sprite with height = 0.50 * stageHeight
  const charHalfH = CHAR_HEIGHT_FRAC; // in NDC height [-1..1] has span 2, so 0.50 * 2 / 2 = 0.50
  const charHalfW = charHalfH / aspect;
  const charNdcY = 1 - 2 * CHAR_CENTER_Y_NORM; // -0.24

  const charRect: StageRectNdc = {
    centerX: 0,
    centerY: charNdcY,
    halfW: charHalfW,
    halfH: charHalfH,
  };

  // Wall descends from upper horizon (y = 0.24H, scale = 0.28) down to y = 0.62H, scale = 0.72 at progress=1
  const wall = lane.wall;
  const clampedP = Math.max(0, Math.min(wall.progress, 1.45));
  let wallScale: number;
  let wallCenterYNorm: number;

  if (clampedP <= 1.0) {
    const eased = Math.pow(clampedP, 1.35);
    wallScale = 0.28 + 0.44 * eased; // 0.28 -> 0.72
    wallCenterYNorm = 0.24 + (CHAR_CENTER_Y_NORM - 0.24) * eased; // 0.24 -> 0.62
  } else {
    const over = clampedP - 1.0;
    wallScale = 0.72 + over * 0.85;
    wallCenterYNorm = CHAR_CENTER_Y_NORM + over * 0.08;
  }

  const shakeX =
    wall.status === "impact"
      ? Math.sin(timeSec * 55) * 0.03 * (1 - wall.effectTimer / 0.75)
      : 0;
  const shakeY =
    wall.status === "impact"
      ? Math.cos(timeSec * 48) * 0.02 * (1 - wall.effectTimer / 0.75)
      : 0;

  const wallRect: StageRectNdc = {
    centerX: shakeX,
    centerY: 1 - 2 * wallCenterYNorm + shakeY,
    halfW: (wallScale * (640 / 480)) / aspect,
    halfH: wallScale,
  };

  let wallAlpha = 0.96;
  let wallTint: [number, number, number] = [1, 1, 1];
  if (wall.status === "passing") {
    wallAlpha = Math.max(0, 1 - wall.effectTimer / 0.4);
    wallTint = [0.78, 1.12, 0.78];
  } else if (wall.status === "impact") {
    wallTint = [1.18, 0.65, 0.65];
  }

  return {
    charLabel,
    charRect,
    wallRect,
    wallAlpha,
    wallTint,
    drawWallInFront: wall.status === "passing" || wall.progress >= 1.0,
  };
}
