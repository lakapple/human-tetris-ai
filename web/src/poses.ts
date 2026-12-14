import type { ActivePoseId, ModelLabel } from "./types.ts";

export const UNKNOWN_LABEL = "unknown" as const;

export const ACTIVE_POSES: readonly ActivePoseId[] = [
  "absolute_cinema",
  "balance_left",
  "balance_right",
  "robot_left",
  "robot_right",
  "x_shaped",
] as const;

export const ALL_MODEL_LABELS: readonly ModelLabel[] = [
  ...ACTIVE_POSES,
  UNKNOWN_LABEL,
] as const;

export const UNKNOWN_CHARACTER_SPRITE_URL = "./sprites/characters/unknown.svg";

export interface PoseMeta {
  id: ActivePoseId;
  displayName: string;
  viHint: string;
  accent: string;
  accentRgb: [number, number, number];
  poseSpriteUrl: string;
  wallSpriteUrl: string;
  characterSpriteUrl: string;
}

export const POSE_META: Record<ActivePoseId, PoseMeta> = {
  absolute_cinema: {
    id: "absolute_cinema",
    displayName: "Absolute Cinema",
    viHint: "Giơ 2 tay vuông góc chữ U",
    accent: "#4d8ee0",
    accentRgb: [0.3, 0.56, 0.88],
    poseSpriteUrl: "./sprites/poses/absolute_cinema.svg",
    wallSpriteUrl: "./sprites/walls/absolute_cinema_wall.svg",
    characterSpriteUrl: "./sprites/characters/absolute_cinema.svg",
  },
  robot_left: {
    id: "robot_left",
    displayName: "Robot Left",
    viHint: "Tay trái gập xuống, tay phải gập lên",
    accent: "#f59223",
    accentRgb: [0.96, 0.57, 0.14],
    poseSpriteUrl: "./sprites/poses/robot_left.svg",
    wallSpriteUrl: "./sprites/walls/robot_left_wall.svg",
    characterSpriteUrl: "./sprites/characters/robot_left.svg",
  },
  robot_right: {
    id: "robot_right",
    displayName: "Robot Right",
    viHint: "Tay trái gập lên, tay phải gập xuống",
    accent: "#e43d30",
    accentRgb: [0.89, 0.24, 0.19],
    poseSpriteUrl: "./sprites/poses/robot_right.svg",
    wallSpriteUrl: "./sprites/walls/robot_right_wall.svg",
    characterSpriteUrl: "./sprites/characters/robot_right.svg",
  },
  balance_left: {
    id: "balance_left",
    displayName: "Balance Left",
    viHint: "Tay trái dang ngang, tay phải giơ thẳng, đá chân phải",
    accent: "#64b34a",
    accentRgb: [0.39, 0.7, 0.29],
    poseSpriteUrl: "./sprites/poses/balance_left.svg",
    wallSpriteUrl: "./sprites/walls/balance_left_wall.svg",
    characterSpriteUrl: "./sprites/characters/balance_left.svg",
  },
  balance_right: {
    id: "balance_right",
    displayName: "Balance Right",
    viHint: "Tay trái giơ thẳng, tay phải dang ngang, đá chân trái",
    accent: "#eab308",
    accentRgb: [0.92, 0.7, 0.03],
    poseSpriteUrl: "./sprites/poses/balance_right.svg",
    wallSpriteUrl: "./sprites/walls/balance_right_wall.svg",
    characterSpriteUrl: "./sprites/characters/balance_right.svg",
  },
  x_shaped: {
    id: "x_shaped",
    displayName: "X Shaped",
    viHint: "Dang 2 tay & 2 chân tạo hình chữ X",
    accent: "#29a8a8",
    accentRgb: [0.16, 0.66, 0.66],
    poseSpriteUrl: "./sprites/poses/x_shaped.svg",
    wallSpriteUrl: "./sprites/walls/x_shaped_wall.svg",
    characterSpriteUrl: "./sprites/characters/x_shaped.svg",
  },
};

export function isActivePose(label: string): label is ActivePoseId {
  return (ACTIVE_POSES as readonly string[]).includes(label);
}

export function normalizeModelLabel(label: string): ModelLabel {
  if (isActivePose(label)) return label;
  return UNKNOWN_LABEL;
}

export function getCharacterSpriteUrl(label: ModelLabel): string {
  if (isActivePose(label)) {
    return POSE_META[label].characterSpriteUrl;
  }
  return UNKNOWN_CHARACTER_SPRITE_URL;
}
