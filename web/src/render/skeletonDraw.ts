import type { Keypoint } from "../types.ts";

/**
 * Exact 12 body skeleton edges used by Teachable Machine / PoseNet
 * (`posenet.getAdjacentKeyPoints`). Face points are drawn as dots only.
 */
export const SKELETON_EDGES: readonly [string, string][] = [
  ["leftShoulder", "rightShoulder"],
  ["leftShoulder", "leftHip"],
  ["rightShoulder", "rightHip"],
  ["leftHip", "rightHip"],
  ["leftShoulder", "leftElbow"],
  ["leftElbow", "leftWrist"],
  ["rightShoulder", "rightElbow"],
  ["rightElbow", "rightWrist"],
  ["leftHip", "leftKnee"],
  ["leftKnee", "leftAnkle"],
  ["rightHip", "rightKnee"],
  ["rightKnee", "rightAnkle"],
];

export const KEYPOINT_MIN_SCORE = 0.5;
const LEG_MIN_SCORE = 0.6;

function dist(a: Keypoint, b: Keypoint): number {
  return Math.hypot(a.position.x - b.position.x, a.position.y - b.position.y);
}

/**
 * Filters out anatomically impossible / cross-person / tangled-leg keypoints
 * before drawing the skeleton.
 */
function buildValidatedKeypointMap(keypoints: Keypoint[]): Map<string, Keypoint> {
  const valid = new Map<string, Keypoint>();

  for (const kp of keypoints) {
    const isLeg =
      kp.part === "leftKnee" ||
      kp.part === "rightKnee" ||
      kp.part === "leftAnkle" ||
      kp.part === "rightAnkle";
    const minScore = isLeg ? LEG_MIN_SCORE : KEYPOINT_MIN_SCORE;
    if (kp.score >= minScore) {
      valid.set(kp.part, kp);
    }
  }

  // Estimate body reference scale from torso (shoulder width & torso height)
  const ls = valid.get("leftShoulder");
  const rs = valid.get("rightShoulder");
  const lh = valid.get("leftHip");
  const rh = valid.get("rightHip");

  // Reject impossible shoulder/hip spans (e.g. stitched to another person across the frame)
  if (ls && rs && dist(ls, rs) > 0.62) {
    if (ls.score < rs.score) valid.delete("leftShoulder");
    else valid.delete("rightShoulder");
  }
  if (lh && rh && dist(lh, rh) > 0.58) {
    if (lh.score < rh.score) valid.delete("leftHip");
    else valid.delete("rightHip");
  }

  const ls2 = valid.get("leftShoulder");
  const rs2 = valid.get("rightShoulder");
  const lh2 = valid.get("leftHip");
  const rh2 = valid.get("rightHip");

  let refScale = 0.22;
  const scales: number[] = [];
  if (ls2 && rs2) scales.push(dist(ls2, rs2));
  if (ls2 && lh2) scales.push(dist(ls2, lh2) * 0.72);
  if (rs2 && rh2) scales.push(dist(rs2, rh2) * 0.72);
  if (scales.length > 0) {
    refScale = Math.max(0.14, Math.min(0.42, Math.max(...scales)));
  }

  const maxTorsoLen = refScale * 2.1;
  const maxLimbSeg = refScale * 1.35;

  // Reject hips that jump to a second person far away from the shoulders
  if (ls2 && lh2 && (dist(ls2, lh2) > maxTorsoLen || lh2.position.y < ls2.position.y - 0.05)) {
    valid.delete("leftHip");
  }
  if (rs2 && rh2 && (dist(rs2, rh2) > maxTorsoLen || rh2.position.y < rs2.position.y - 0.05)) {
    valid.delete("rightHip");
  }

  // Validate arm chains (shoulder -> elbow -> wrist)
  const checkChain = (parentName: string, childName: string, maxLen: number) => {
    const parent = valid.get(parentName);
    const child = valid.get(childName);
    if (!child) return;
    if (!parent || dist(parent, child) > maxLen) {
      valid.delete(childName);
    }
  };

  checkChain("leftShoulder", "leftElbow", maxLimbSeg);
  checkChain("leftElbow", "leftWrist", maxLimbSeg);
  checkChain("rightShoulder", "rightElbow", maxLimbSeg);
  checkChain("rightElbow", "rightWrist", maxLimbSeg);

  // Validate leg chains (hip -> knee -> ankle) + prevent upward/tangled leg jumps
  const checkLeg = (
    hipName: string,
    kneeName: string,
    ankleName: string,
  ) => {
    const hip = valid.get(hipName);
    const knee = valid.get(kneeName);
    if (knee) {
      if (
        !hip ||
        dist(hip, knee) > maxLimbSeg ||
        knee.position.y < hip.position.y - 0.06
      ) {
        valid.delete(kneeName);
      }
    }
    const validKnee = valid.get(kneeName);
    const ankle = valid.get(ankleName);
    if (ankle) {
      if (
        !validKnee ||
        dist(validKnee, ankle) > maxLimbSeg ||
        ankle.position.y < validKnee.position.y - 0.06
      ) {
        valid.delete(ankleName);
      }
    }
  };

  checkLeg("leftHip", "leftKnee", "leftAnkle");
  checkLeg("rightHip", "rightKnee", "rightAnkle");

  // Untangle swapped left/right knees or ankles when hips have clear left/right separation
  const vLH = valid.get("leftHip");
  const vRH = valid.get("rightHip");
  if (vLH && vRH && Math.abs(vLH.position.x - vRH.position.x) > 0.04) {
    const hipSign = Math.sign(vLH.position.x - vRH.position.x);

    const vLK = valid.get("leftKnee");
    const vRK = valid.get("rightKnee");
    if (vLK && vRK) {
      const kneeSign = Math.sign(vLK.position.x - vRK.position.x);
      const kneesCollapsed = dist(vLK, vRK) < Math.max(0.045, refScale * 0.3);
      if (kneesCollapsed || (kneeSign !== 0 && kneeSign !== hipSign)) {
        // Knees collapsed onto same leg or crossed anomalously: keep the one closer to its hip
        const dL = dist(vLH, vLK);
        const dR = dist(vRH, vRK);
        if (dL > dR) {
          valid.delete("leftKnee");
          valid.delete("leftAnkle");
        } else {
          valid.delete("rightKnee");
          valid.delete("rightAnkle");
        }
      }
    }

    const vLA = valid.get("leftAnkle");
    const vRA = valid.get("rightAnkle");
    if (vLA && vRA) {
      const ankleSign = Math.sign(vLA.position.x - vRA.position.x);
      const anklesCollapsed = dist(vLA, vRA) < Math.max(0.055, refScale * 0.38);
      if (anklesCollapsed || (ankleSign !== 0 && ankleSign !== hipSign)) {
        // Both ankles snapped to the same standing foot or crossed: drop the farther/lower-score one
        const kL = valid.get("leftKnee");
        const kR = valid.get("rightKnee");
        const dL = kL ? dist(kL, vLA) : Infinity;
        const dR = kR ? dist(kR, vRA) : Infinity;
        if (dL > dR) valid.delete("leftAnkle");
        else valid.delete("rightAnkle");
      }
    }
  }

  return valid;
}

export function drawSkeletonInRect(
  ctx: CanvasRenderingContext2D,
  keypoints: Keypoint[] | undefined,
  rectX: number,
  rectY: number,
  rectW: number,
  rectH: number,
  accentColor: string,
): void {
  if (!keypoints || keypoints.length === 0) return;

  const byPart = buildValidatedKeypointMap(keypoints);

  ctx.save();
  ctx.lineCap = "round";

  for (const [aName, bName] of SKELETON_EDGES) {
    const a = byPart.get(aName);
    const b = byPart.get(bName);
    if (!a || !b) continue;

    const ax = rectX + a.position.x * rectW;
    const ay = rectY + a.position.y * rectH;
    const bx = rectX + b.position.x * rectW;
    const by = rectY + b.position.y * rectH;

    ctx.strokeStyle = "#262830";
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.stroke();

    ctx.strokeStyle = accentColor;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.stroke();
  }

  for (const kp of byPart.values()) {
    const kx = rectX + kp.position.x * rectW;
    const ky = rectY + kp.position.y * rectH;

    ctx.fillStyle = "#f6c927";
    ctx.strokeStyle = "#262830";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.arc(kx, ky, 3.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  ctx.restore();
}
