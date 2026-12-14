// web/src/poses.ts
var UNKNOWN_LABEL = "unknown";
var ACTIVE_POSES = [
  "absolute_cinema",
  "balance_left",
  "balance_right",
  "robot_left",
  "robot_right",
  "x_shaped"
];
var ALL_MODEL_LABELS = [
  ...ACTIVE_POSES,
  UNKNOWN_LABEL
];
var UNKNOWN_CHARACTER_SPRITE_URL = "./sprites/characters/unknown.svg";
var POSE_META = {
  absolute_cinema: {
    id: "absolute_cinema",
    displayName: "Absolute Cinema",
    viHint: "Gi\u01A1 2 tay vu\xF4ng g\xF3c ch\u1EEF U",
    accent: "#4d8ee0",
    accentRgb: [
      0.3,
      0.56,
      0.88
    ],
    poseSpriteUrl: "./sprites/poses/absolute_cinema.svg",
    wallSpriteUrl: "./sprites/walls/absolute_cinema_wall.svg",
    characterSpriteUrl: "./sprites/characters/absolute_cinema.svg"
  },
  robot_left: {
    id: "robot_left",
    displayName: "Robot Left",
    viHint: "Tay tr\xE1i g\u1EADp xu\u1ED1ng, tay ph\u1EA3i g\u1EADp l\xEAn",
    accent: "#f59223",
    accentRgb: [
      0.96,
      0.57,
      0.14
    ],
    poseSpriteUrl: "./sprites/poses/robot_left.svg",
    wallSpriteUrl: "./sprites/walls/robot_left_wall.svg",
    characterSpriteUrl: "./sprites/characters/robot_left.svg"
  },
  robot_right: {
    id: "robot_right",
    displayName: "Robot Right",
    viHint: "Tay tr\xE1i g\u1EADp l\xEAn, tay ph\u1EA3i g\u1EADp xu\u1ED1ng",
    accent: "#e43d30",
    accentRgb: [
      0.89,
      0.24,
      0.19
    ],
    poseSpriteUrl: "./sprites/poses/robot_right.svg",
    wallSpriteUrl: "./sprites/walls/robot_right_wall.svg",
    characterSpriteUrl: "./sprites/characters/robot_right.svg"
  },
  balance_left: {
    id: "balance_left",
    displayName: "Balance Left",
    viHint: "Tay tr\xE1i dang ngang, tay ph\u1EA3i gi\u01A1 th\u1EB3ng, \u0111\xE1 ch\xE2n ph\u1EA3i",
    accent: "#64b34a",
    accentRgb: [
      0.39,
      0.7,
      0.29
    ],
    poseSpriteUrl: "./sprites/poses/balance_left.svg",
    wallSpriteUrl: "./sprites/walls/balance_left_wall.svg",
    characterSpriteUrl: "./sprites/characters/balance_left.svg"
  },
  balance_right: {
    id: "balance_right",
    displayName: "Balance Right",
    viHint: "Tay tr\xE1i gi\u01A1 th\u1EB3ng, tay ph\u1EA3i dang ngang, \u0111\xE1 ch\xE2n tr\xE1i",
    accent: "#eab308",
    accentRgb: [
      0.92,
      0.7,
      0.03
    ],
    poseSpriteUrl: "./sprites/poses/balance_right.svg",
    wallSpriteUrl: "./sprites/walls/balance_right_wall.svg",
    characterSpriteUrl: "./sprites/characters/balance_right.svg"
  },
  x_shaped: {
    id: "x_shaped",
    displayName: "X Shaped",
    viHint: "Dang 2 tay & 2 ch\xE2n t\u1EA1o h\xECnh ch\u1EEF X",
    accent: "#29a8a8",
    accentRgb: [
      0.16,
      0.66,
      0.66
    ],
    poseSpriteUrl: "./sprites/poses/x_shaped.svg",
    wallSpriteUrl: "./sprites/walls/x_shaped_wall.svg",
    characterSpriteUrl: "./sprites/characters/x_shaped.svg"
  }
};
function isActivePose(label) {
  return ACTIVE_POSES.includes(label);
}
function normalizeModelLabel(label) {
  if (isActivePose(label)) return label;
  return UNKNOWN_LABEL;
}
function getCharacterSpriteUrl(label) {
  if (isActivePose(label)) {
    return POSE_META[label].characterSpriteUrl;
  }
  return UNKNOWN_CHARACTER_SPRITE_URL;
}

// web/src/ai/backend.ts
function getTf() {
  const tf = globalThis.tf;
  if (!tf) {
    throw new Error("TensorFlow.js ch\u01B0a \u0111\u01B0\u1EE3c t\u1EA3i tr\xEAn tr\xECnh duy\u1EC7t.");
  }
  return tf;
}
function getPoseNet() {
  const posenet = globalThis.posenet;
  if (!posenet) {
    throw new Error("PoseNet ch\u01B0a \u0111\u01B0\u1EE3c t\u1EA3i tr\xEAn tr\xECnh duy\u1EC7t.");
  }
  return posenet;
}
async function initInferenceBackend(preferredOrder = [
  "webgpu",
  "webgl",
  "cpu"
]) {
  const tf = getTf();
  for (const backend of preferredOrder) {
    if (backend === "webgpu") {
      const nav = navigator;
      if (!nav.gpu) continue;
      try {
        const adapter = await nav.gpu.requestAdapter();
        if (!adapter) continue;
      } catch {
        continue;
      }
    }
    try {
      const ok = await tf.setBackend(backend);
      if (ok) {
        await tf.ready();
        return tf.getBackend();
      }
    } catch {
    }
  }
  await tf.ready();
  return tf.getBackend() ?? "cpu";
}

// web/src/ai/poseClassifier.ts
var PROB_EMA_ALPHA = 0.6;
function computePadBox(imgH, imgW, targetH, targetW) {
  const targetAspect = targetW / targetH;
  const aspect = imgW / imgH;
  let padT = 0;
  let padB = 0;
  let padL = 0;
  let padR = 0;
  if (aspect < targetAspect) {
    const padTotal = targetAspect * imgH - imgW;
    padL = Math.round(padTotal / 2);
    padR = Math.round(padTotal - padL);
  } else if (aspect > targetAspect) {
    const padTotal = imgW / targetAspect - imgH;
    padT = Math.round(padTotal / 2);
    padB = Math.round(padTotal - padT);
  }
  return {
    padT,
    padB,
    padL,
    padR,
    paddedW: imgW + padL + padR,
    paddedH: imgH + padT + padB
  };
}
function padAndResizeTo(tf, imageTensor, targetH, targetW) {
  const [height, width] = imageTensor.shape;
  const { padT, padB, padL, padR } = computePadBox(height, width, targetH, targetW);
  const padded = padT || padB || padL || padR ? tf.pad3d(imageTensor, [
    [
      padT,
      padB
    ],
    [
      padL,
      padR
    ],
    [
      0,
      0
    ]
  ]) : imageTensor;
  return tf.image.resizeBilinear(padded.toFloat(), [
    targetH,
    targetW
  ]);
}
function selectPrimaryPose(poses, targetW, targetH) {
  if (!poses || poses.length === 0) return null;
  if (poses.length === 1) return poses[0];
  const cx = targetW * 0.5;
  const cy = targetH * 0.5;
  const maxDist = Math.hypot(cx, cy);
  let bestPose = poses[0];
  let bestRank = -1;
  for (const pose of poses) {
    let sumX = 0;
    let sumY = 0;
    let validCount = 0;
    for (const kp of pose.keypoints) {
      if (kp.score >= 0.5) {
        sumX += kp.position.x;
        sumY += kp.position.y;
        validCount++;
      }
    }
    if (validCount === 0) continue;
    const meanX = sumX / validCount;
    const meanY = sumY / validCount;
    const distNorm = Math.hypot(meanX - cx, meanY - cy) / maxDist;
    const centerBias = 1 - 0.45 * distNorm;
    const rank = pose.score * centerBias;
    if (rank > bestRank) {
      bestRank = rank;
      bestPose = pose;
    }
  }
  return bestPose;
}
function normalizePoseKeypoints(pose, targetW, targetH, srcW, srcH) {
  if (!pose) return [];
  const pad = computePadBox(srcH, srcW, targetH, targetW);
  return pose.keypoints.map((kp) => {
    const paddedX = kp.position.x / targetW * pad.paddedW;
    const paddedY = kp.position.y / targetH * pad.paddedH;
    return {
      part: kp.part,
      score: Math.max(0, Math.min(1, kp.score)),
      position: {
        x: Math.max(0, Math.min(1, (paddedX - pad.padL) / srcW)),
        y: Math.max(0, Math.min(1, (paddedY - pad.padT) / srcH))
      }
    };
  });
}
var PoseClassifierInstance = class {
  name;
  labels = [];
  activeBackend = "cpu";
  inputRes = {
    width: 257,
    height: 257
  };
  outputStride = 16;
  // deno-lint-ignore no-explicit-any
  classifier = null;
  // deno-lint-ignore no-explicit-any
  posenetModel = null;
  disposed = false;
  smoothedKeypoints = [];
  smoothedProbs = null;
  constructor(name) {
    this.name = name;
  }
  async load(modelBaseUrl = "./model", preferredBackend) {
    const tf = getTf();
    const posenet = getPoseNet();
    const order = preferredBackend ? [
      preferredBackend,
      "webgl",
      "cpu"
    ] : [
      "webgpu",
      "webgl",
      "cpu"
    ];
    this.activeBackend = await initInferenceBackend(order);
    const metaRes = await fetch(`${modelBaseUrl}/metadata.json`);
    if (!metaRes.ok) {
      throw new Error(`Kh\xF4ng t\u1EA3i \u0111\u01B0\u1EE3c metadata.json (${metaRes.status})`);
    }
    const metadata = await metaRes.json();
    this.labels = metadata.labels;
    const pnCfg = metadata.modelSettings?.posenet ?? {
      architecture: "MobileNetV1",
      outputStride: 16,
      inputResolution: 257,
      multiplier: 0.75
    };
    this.outputStride = pnCfg.outputStride ?? 16;
    this.inputRes = typeof pnCfg.inputResolution === "number" ? {
      width: pnCfg.inputResolution,
      height: pnCfg.inputResolution
    } : pnCfg.inputResolution;
    const loadModels = async () => {
      const [classifier, net] = await Promise.all([
        tf.loadLayersModel(`${modelBaseUrl}/model.json`),
        posenet.load({
          architecture: pnCfg.architecture,
          outputStride: this.outputStride,
          inputResolution: this.inputRes,
          multiplier: pnCfg.multiplier ?? 0.75,
          ...pnCfg.quantBytes ? {
            quantBytes: pnCfg.quantBytes
          } : {}
        })
      ]);
      this.classifier = classifier;
      this.posenetModel = net;
      await this.warmup();
    };
    try {
      await loadModels();
    } catch (err) {
      if (this.activeBackend === "webgpu") {
        console.warn(`[${this.name}] WebGPU inference warmup failed, falling back to WebGL:`, err);
        this.dispose();
        this.disposed = false;
        this.activeBackend = await initInferenceBackend([
          "webgl",
          "cpu"
        ]);
        await loadModels();
      } else {
        throw err;
      }
    }
    return this.activeBackend;
  }
  async warmup() {
    const tf = getTf();
    const logits = tf.tidy(() => {
      const dummy = tf.zeros([
        this.inputRes.height,
        this.inputRes.width,
        3
      ], "int32");
      const resized = padAndResizeTo(tf, dummy, this.inputRes.height, this.inputRes.width);
      const { heatmapScores, offsets } = this.posenetModel.baseModel.predict(resized);
      const concat = tf.concat([
        heatmapScores,
        offsets
      ], 2).reshape([
        1,
        -1
      ]);
      return this.classifier.predict(concat);
    });
    try {
      await logits.data();
    } finally {
      logits.dispose();
    }
  }
  async predict(inputCanvas) {
    if (this.disposed || !this.classifier || !this.posenetModel) {
      return {
        topLabel: "unknown",
        topConfidence: 0,
        probabilities: {}
      };
    }
    const tf = getTf();
    const posenet = getPoseNet();
    const srcW = inputCanvas.width || this.inputRes.width;
    const srcH = inputCanvas.height || this.inputRes.height;
    const outTensors = tf.tidy(() => {
      const img = tf.browser.fromPixels(inputCanvas);
      const resized = padAndResizeTo(tf, img, this.inputRes.height, this.inputRes.width);
      const { heatmapScores, offsets, displacementFwd, displacementBwd } = this.posenetModel.baseModel.predict(resized);
      const concat = tf.concat([
        heatmapScores,
        offsets
      ], 2).reshape([
        1,
        -1
      ]);
      const probsTensor = this.classifier.predict(concat);
      return {
        probsTensor,
        heatmapScores,
        offsets,
        displacementFwd,
        displacementBwd
      };
    });
    let probsData;
    let scoresBuf;
    let offsetsBuf;
    let fwdBuf;
    let bwdBuf;
    try {
      [probsData, scoresBuf, offsetsBuf, fwdBuf, bwdBuf] = await Promise.all([
        outTensors.probsTensor.data(),
        outTensors.heatmapScores.buffer(),
        outTensors.offsets.buffer(),
        outTensors.displacementFwd.buffer(),
        outTensors.displacementBwd.buffer()
      ]);
    } finally {
      outTensors.probsTensor.dispose();
      outTensors.heatmapScores.dispose();
      outTensors.offsets.dispose();
      outTensors.displacementFwd.dispose();
      outTensors.displacementBwd.dispose();
    }
    const rawProbabilities = {};
    for (let i = 0; i < this.labels.length; i++) {
      const label = this.labels[i];
      rawProbabilities[label] = probsData[i] ?? 0;
    }
    const probabilities = this.smoothProbabilities(rawProbabilities);
    let bestIdx = 0;
    let bestProb = -1;
    for (let i = 0; i < this.labels.length; i++) {
      const p = probabilities[this.labels[i]] ?? 0;
      if (p > bestProb) {
        bestProb = p;
        bestIdx = i;
      }
    }
    const rawPoses = posenet.decodeMultiplePoses(scoresBuf, offsetsBuf, fwdBuf, bwdBuf, this.outputStride, 3, 0.5, 20);
    const primaryPose = selectPrimaryPose(rawPoses, this.inputRes.width, this.inputRes.height);
    const rawKeypoints = normalizePoseKeypoints(primaryPose, this.inputRes.width, this.inputRes.height, srcW, srcH);
    const keypoints = this.smoothKeypoints(rawKeypoints);
    if (!primaryPose) {
      this.smoothedProbs = null;
      return {
        topLabel: "unknown",
        topConfidence: 1,
        probabilities,
        keypoints
      };
    }
    const rawLabel = this.labels[bestIdx] ?? "unknown";
    return {
      topLabel: normalizeModelLabel(rawLabel),
      topConfidence: Math.max(0, bestProb),
      probabilities,
      keypoints
    };
  }
  smoothProbabilities(raw) {
    if (!this.smoothedProbs) {
      this.smoothedProbs = {
        ...raw
      };
      return {
        ...this.smoothedProbs
      };
    }
    const next = {};
    for (const label of this.labels) {
      const prev = this.smoothedProbs[label] ?? 0;
      const cur = raw[label] ?? 0;
      next[label] = prev + (cur - prev) * PROB_EMA_ALPHA;
    }
    this.smoothedProbs = next;
    return {
      ...next
    };
  }
  dispose() {
    this.disposed = true;
    try {
      if (this.classifier && typeof this.classifier.dispose === "function") {
        this.classifier.dispose();
      }
    } catch {
    }
    try {
      if (this.posenetModel && typeof this.posenetModel.dispose === "function") {
        this.posenetModel.dispose();
      }
    } catch {
    }
    this.classifier = null;
    this.posenetModel = null;
    this.smoothedKeypoints = [];
    this.smoothedProbs = null;
  }
  smoothKeypoints(next) {
    if (next.length === 0) {
      this.smoothedKeypoints = [];
      return [];
    }
    if (this.smoothedKeypoints.length !== next.length) {
      this.smoothedKeypoints = next.map((kp) => ({
        part: kp.part,
        score: kp.score,
        position: {
          x: kp.position.x,
          y: kp.position.y
        }
      }));
      return this.smoothedKeypoints;
    }
    const alpha = 0.6;
    const out = new Array(next.length);
    for (let i = 0; i < next.length; i++) {
      const prev = this.smoothedKeypoints[i];
      const cur = next[i];
      const jump = Math.hypot(cur.position.x - prev.position.x, cur.position.y - prev.position.y);
      if (prev.score < 0.5 || cur.score < 0.5 || jump > 0.22) {
        out[i] = {
          part: cur.part,
          score: cur.score,
          position: {
            x: cur.position.x,
            y: cur.position.y
          }
        };
      } else {
        out[i] = {
          part: cur.part,
          score: cur.score,
          position: {
            x: prev.position.x + (cur.position.x - prev.position.x) * alpha,
            y: prev.position.y + (cur.position.y - prev.position.y) * alpha
          }
        };
      }
    }
    this.smoothedKeypoints = out;
    return out;
  }
};

// web/src/render/skeletonDraw.ts
var SKELETON_EDGES = [
  [
    "leftShoulder",
    "rightShoulder"
  ],
  [
    "leftShoulder",
    "leftHip"
  ],
  [
    "rightShoulder",
    "rightHip"
  ],
  [
    "leftHip",
    "rightHip"
  ],
  [
    "leftShoulder",
    "leftElbow"
  ],
  [
    "leftElbow",
    "leftWrist"
  ],
  [
    "rightShoulder",
    "rightElbow"
  ],
  [
    "rightElbow",
    "rightWrist"
  ],
  [
    "leftHip",
    "leftKnee"
  ],
  [
    "leftKnee",
    "leftAnkle"
  ],
  [
    "rightHip",
    "rightKnee"
  ],
  [
    "rightKnee",
    "rightAnkle"
  ]
];
var KEYPOINT_MIN_SCORE = 0.5;
var LEG_MIN_SCORE = 0.6;
function dist(a, b) {
  return Math.hypot(a.position.x - b.position.x, a.position.y - b.position.y);
}
function buildValidatedKeypointMap(keypoints) {
  const valid = /* @__PURE__ */ new Map();
  for (const kp of keypoints) {
    const isLeg = kp.part === "leftKnee" || kp.part === "rightKnee" || kp.part === "leftAnkle" || kp.part === "rightAnkle";
    const minScore = isLeg ? LEG_MIN_SCORE : KEYPOINT_MIN_SCORE;
    if (kp.score >= minScore) {
      valid.set(kp.part, kp);
    }
  }
  const ls = valid.get("leftShoulder");
  const rs = valid.get("rightShoulder");
  const lh = valid.get("leftHip");
  const rh = valid.get("rightHip");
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
  const scales = [];
  if (ls2 && rs2) scales.push(dist(ls2, rs2));
  if (ls2 && lh2) scales.push(dist(ls2, lh2) * 0.72);
  if (rs2 && rh2) scales.push(dist(rs2, rh2) * 0.72);
  if (scales.length > 0) {
    refScale = Math.max(0.14, Math.min(0.42, Math.max(...scales)));
  }
  const maxTorsoLen = refScale * 2.1;
  const maxLimbSeg = refScale * 1.35;
  if (ls2 && lh2 && (dist(ls2, lh2) > maxTorsoLen || lh2.position.y < ls2.position.y - 0.05)) {
    valid.delete("leftHip");
  }
  if (rs2 && rh2 && (dist(rs2, rh2) > maxTorsoLen || rh2.position.y < rs2.position.y - 0.05)) {
    valid.delete("rightHip");
  }
  const checkChain = (parentName, childName, maxLen) => {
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
  const checkLeg = (hipName, kneeName, ankleName) => {
    const hip = valid.get(hipName);
    const knee = valid.get(kneeName);
    if (knee) {
      if (!hip || dist(hip, knee) > maxLimbSeg || knee.position.y < hip.position.y - 0.06) {
        valid.delete(kneeName);
      }
    }
    const validKnee = valid.get(kneeName);
    const ankle = valid.get(ankleName);
    if (ankle) {
      if (!validKnee || dist(validKnee, ankle) > maxLimbSeg || ankle.position.y < validKnee.position.y - 0.06) {
        valid.delete(ankleName);
      }
    }
  };
  checkLeg("leftHip", "leftKnee", "leftAnkle");
  checkLeg("rightHip", "rightKnee", "rightAnkle");
  const vLH = valid.get("leftHip");
  const vRH = valid.get("rightHip");
  if (vLH && vRH && Math.abs(vLH.position.x - vRH.position.x) > 0.04) {
    const hipSign = Math.sign(vLH.position.x - vRH.position.x);
    const vLK = valid.get("leftKnee");
    const vRK = valid.get("rightKnee");
    if (vLK && vRK) {
      const kneeSign = Math.sign(vLK.position.x - vRK.position.x);
      const kneesCollapsed = dist(vLK, vRK) < Math.max(0.045, refScale * 0.3);
      if (kneesCollapsed || kneeSign !== 0 && kneeSign !== hipSign) {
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
      if (anklesCollapsed || ankleSign !== 0 && ankleSign !== hipSign) {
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
function drawSkeletonInRect(ctx, keypoints, rectX, rectY, rectW, rectH, accentColor) {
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

// web/src/camera/cameraManager.ts
var SINGLE_CAM_SIZE = 480;
var DUO_CAM_W = 640;
var DUO_CAM_H = 320;
var DUO_BOX_SIZE = DUO_CAM_H;
var DUO_BOX_Y = 0;
var DUO_LEFT_X = 0;
var DUO_RIGHT_X = DUO_CAM_W - DUO_BOX_SIZE;
var CameraManager = class {
  mirror = true;
  singleSquareCanvas;
  duoFullCanvas;
  leftCropCanvas;
  rightCropCanvas;
  stream = null;
  videoEl;
  duoDockCanvas;
  duoDockCtx;
  constructor(duoDockCanvas) {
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
  createCanvas(width, height) {
    const c = document.createElement("canvas");
    c.width = width;
    c.height = height;
    return c;
  }
  async start() {
    if (!navigator.mediaDevices?.getUserMedia) {
      return {
        ok: false,
        message: "Tr\xECnh duy\u1EC7t kh\xF4ng h\u1ED7 tr\u1EE3 Webcam API. Vui l\xF2ng m\u1EDF tr\xEAn tr\xECnh duy\u1EC7t h\u1ED7 tr\u1EE3 camera."
      };
    }
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: {
            ideal: 1280
          },
          height: {
            ideal: 720
          },
          facingMode: "user"
        },
        audio: false
      });
      this.videoEl.srcObject = this.stream;
      await this.videoEl.play();
      return {
        ok: true
      };
    } catch (err) {
      console.warn("Webcam access unavailable:", err);
      return {
        ok: false,
        message: "Kh\xF4ng m\u1EDF \u0111\u01B0\u1EE3c camera. Vui l\xF2ng c\u1EA5p quy\u1EC1n Camera cho tr\xECnh duy\u1EC7t r\u1ED3i th\u1EED l\u1EA1i."
      };
    }
  }
  stop() {
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        track.stop();
      }
      this.stream = null;
    }
    this.videoEl.srcObject = null;
  }
  /** Center-crops the raw webcam video to an exact 1:1 square (matching Teachable Machine). */
  updateSingleSquare() {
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
   * Center-crops (cover) the raw webcam video to an exact 2:1 Duo frame with
   * zero left/right padding, then extracts two full 1:1 square crops
   * (left = P1, right = P2).
   */
  updateDuoFrames() {
    if (this.videoEl.readyState < 2 || this.videoEl.videoWidth === 0) {
      return false;
    }
    const vw = this.videoEl.videoWidth;
    const vh = this.videoEl.videoHeight;
    const targetAspect = DUO_CAM_W / DUO_CAM_H;
    const videoAspect = vw / vh;
    let sx = 0;
    let sy = 0;
    let sw = vw;
    let sh = vh;
    if (videoAspect < targetAspect) {
      sh = vw / targetAspect;
      sy = (vh - sh) / 2;
    } else if (videoAspect > targetAspect) {
      sw = vh * targetAspect;
      sx = (vw - sw) / 2;
    }
    const fullCtx = this.duoFullCanvas.getContext("2d");
    if (!fullCtx) return false;
    fullCtx.save();
    if (this.mirror) {
      fullCtx.translate(DUO_CAM_W, 0);
      fullCtx.scale(-1, 1);
    }
    fullCtx.drawImage(this.videoEl, sx, sy, sw, sh, 0, 0, DUO_CAM_W, DUO_CAM_H);
    fullCtx.restore();
    this.leftCropCanvas.getContext("2d")?.drawImage(this.duoFullCanvas, DUO_LEFT_X, DUO_BOX_Y, DUO_BOX_SIZE, DUO_BOX_SIZE, 0, 0, DUO_BOX_SIZE, DUO_BOX_SIZE);
    this.rightCropCanvas.getContext("2d")?.drawImage(this.duoFullCanvas, DUO_RIGHT_X, DUO_BOX_Y, DUO_BOX_SIZE, DUO_BOX_SIZE, 0, 0, DUO_BOX_SIZE, DUO_BOX_SIZE);
    return true;
  }
  renderDuoDock(duo, hasFrame) {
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
      drawSkeletonInRect(ctx, duo.left.state.lastPrediction.keypoints, lx, by, bw, bh, leftAccent);
      drawSkeletonInRect(ctx, duo.right.state.lastPrediction.keypoints, rx, by, bw, bh, rightAccent);
    }
    ctx.lineWidth = 3;
    ctx.strokeStyle = leftAccent;
    ctx.strokeRect(lx, by, bw, bh);
    ctx.strokeStyle = rightAccent;
    ctx.strokeRect(rx, by, bw, bh);
    ctx.font = 'bold 14px "SVN-Determination Sans", monospace';
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillStyle = "rgba(255,255,255,0.92)";
    ctx.fillRect(lx + 6, by + 6, 62, 18);
    ctx.fillRect(rx + 6, by + 6, 62, 18);
    ctx.fillStyle = "#262830";
    ctx.fillText("P1 1:1", lx + 12, by + 9);
    ctx.fillText("P2 1:1", rx + 12, by + 9);
  }
  captureSingleRawPng() {
    try {
      return this.singleSquareCanvas.toDataURL("image/png");
    } catch {
      return null;
    }
  }
  captureDuoRawPng() {
    try {
      return this.duoFullCanvas.toDataURL("image/png");
    } catch {
      return null;
    }
  }
};

// web/src/game/audio.ts
var SoundFX = class {
  ctx = null;
  muted = false;
  ensureContext() {
    if (this.muted) return null;
    if (!this.ctx && typeof AudioContext !== "undefined") {
      this.ctx = new AudioContext();
    }
    if (this.ctx && this.ctx.state === "suspended") {
      this.ctx.resume().catch(() => {
      });
    }
    return this.ctx;
  }
  playTone(freq, endFreq, durationSec, type, gainPeak = 0.14) {
    const ctx = this.ensureContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, now);
    if (endFreq !== freq) {
      osc.frequency.exponentialRampToValueAtTime(Math.max(40, endFreq), now + durationSec);
    }
    gain.gain.setValueAtTime(1e-3, now);
    gain.gain.linearRampToValueAtTime(gainPeak, now + 0.015);
    gain.gain.exponentialRampToValueAtTime(1e-3, now + durationSec);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + durationSec + 0.02);
  }
  playPass(streak) {
    const base = 440 + Math.min(streak, 10) * 28;
    this.playTone(base, base * 1.5, 0.22, "triangle", 0.15);
  }
  playHit() {
    this.playTone(170, 58, 0.32, "sawtooth", 0.18);
  }
  playGameOver() {
    this.playTone(320, 110, 0.55, "sawtooth", 0.16);
  }
  playVictory() {
    const ctx = this.ensureContext();
    if (!ctx) return;
    const notes = [
      523.25,
      659.25,
      783.99,
      1046.5
    ];
    notes.forEach((n, idx) => {
      setTimeout(() => this.playTone(n, n, 0.18, "triangle", 0.13), idx * 95);
    });
  }
};

// web/src/game/laneEngine.ts
var MAX_LIVES = 3;
var HOLD_REQUIRED_SEC = 1.5;
var FLICKER_GRACE_SEC = 0.1;
var DEFAULT_CONFIDENCE_THRESHOLD = 0.65;
var BASE_WALL_DURATION_SEC = 6;
var MIN_SPEED_MULTIPLIER = 1;
var SPEED_STEP_PER_PASS = 0.14;
var MISS_SPEED_PENALTY = 0.3;
var PASSING_ANIM_DURATION_SEC = 0.4;
var IMPACT_ANIM_DURATION_SEC = 0.75;
function createNeutralPrediction() {
  return {
    topLabel: UNKNOWN_LABEL,
    topConfidence: 0,
    probabilities: {}
  };
}
function computeNextSpeedOnPass(currentMultiplier) {
  return Number((Math.max(MIN_SPEED_MULTIPLIER, currentMultiplier) + SPEED_STEP_PER_PASS).toFixed(2));
}
function computeSpeedOnMiss(currentMultiplier) {
  const reduced = currentMultiplier * (1 - MISS_SPEED_PENALTY);
  return Math.max(MIN_SPEED_MULTIPLIER, Number(reduced.toFixed(2)));
}
function computeWallDuration(speedMultiplier) {
  const safeMult = Math.max(MIN_SPEED_MULTIPLIER, speedMultiplier);
  return BASE_WALL_DURATION_SEC / safeMult;
}
function pickRandomActivePose(previousPose, rng = Math.random) {
  const candidates = previousPose ? ACTIVE_POSES.filter((p) => p !== previousPose) : ACTIVE_POSES;
  const index = Math.min(candidates.length - 1, Math.max(0, Math.floor(rng() * candidates.length)));
  return candidates[index];
}
var GameLane = class {
  state;
  confidenceThreshold;
  rng;
  nextPoseProvider;
  nextWallId = 1;
  constructor(options) {
    this.confidenceThreshold = options.confidenceThreshold ?? DEFAULT_CONFIDENCE_THRESHOLD;
    this.rng = options.rng ?? Math.random;
    this.nextPoseProvider = options.nextPoseProvider ?? ((prev) => pickRandomActivePose(prev, this.rng));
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
      lastPrediction: createNeutralPrediction()
    };
  }
  reset(nextPoseProvider) {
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
      lastPrediction: createNeutralPrediction()
    };
  }
  createWall(previousPose, speedMultiplier) {
    const targetPose = this.nextPoseProvider(previousPose);
    return {
      id: this.nextWallId++,
      targetPose,
      progress: 0,
      duration: computeWallDuration(speedMultiplier),
      status: "approaching",
      holdElapsed: 0,
      flickerTimer: 0,
      effectTimer: 0
    };
  }
  /**
   * Advances the lane by `dt` seconds given the latest AI pose prediction.
   * Returns a LaneEvent when a wall is passed, hit, or eliminates the player.
   */
  update(dt, prediction) {
    const safeDt = Math.max(0, Math.min(dt, 0.2));
    this.state.lastPrediction = prediction;
    if (this.state.gameOver || safeDt === 0) {
      return null;
    }
    const wall = this.state.wall;
    if (wall.status === "approaching") {
      wall.progress += safeDt / wall.duration;
      const isMatchingPose = prediction.topLabel === wall.targetPose && prediction.topConfidence >= this.confidenceThreshold;
      if (isMatchingPose) {
        wall.holdElapsed += safeDt;
        wall.flickerTimer = 0;
      } else {
        wall.flickerTimer += safeDt;
        if (wall.flickerTimer > FLICKER_GRACE_SEC) {
          wall.holdElapsed = 0;
        }
      }
      const passWall = () => {
        wall.status = "passing";
        wall.effectTimer = 0;
        this.state.streak += 1;
        this.state.bestStreak = Math.max(this.state.bestStreak, this.state.streak);
        this.state.wallsCleared += 1;
        this.state.score += 100 + this.state.streak * 25;
        this.state.speedMultiplier = computeNextSpeedOnPass(this.state.speedMultiplier);
        const ev = {
          type: "pass",
          pose: wall.targetPose,
          streak: this.state.streak,
          livesRemaining: this.state.lives
        };
        this.state.lastEvent = ev;
        return ev;
      };
      if (wall.holdElapsed >= HOLD_REQUIRED_SEC && wall.progress < 1) {
        return passWall();
      }
      if (wall.progress >= 1) {
        wall.progress = 1;
        const holdingAtImpact = isMatchingPose || wall.holdElapsed > 0 && wall.flickerTimer <= FLICKER_GRACE_SEC;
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
          const ev2 = {
            type: "eliminated",
            pose: wall.targetPose,
            streak: 0,
            livesRemaining: 0
          };
          this.state.lastEvent = ev2;
          return ev2;
        }
        const ev = {
          type: "hit",
          pose: wall.targetPose,
          streak: 0,
          livesRemaining: this.state.lives
        };
        this.state.lastEvent = ev;
        return ev;
      }
      return null;
    }
    if (wall.status === "passing") {
      wall.effectTimer += safeDt;
      wall.progress += safeDt / PASSING_ANIM_DURATION_SEC * 0.45;
      if (wall.effectTimer >= PASSING_ANIM_DURATION_SEC) {
        this.state.wall = this.createWall(wall.targetPose, this.state.speedMultiplier);
      }
      return null;
    }
    wall.effectTimer += safeDt;
    if (wall.effectTimer >= IMPACT_ANIM_DURATION_SEC) {
      this.state.wall = this.createWall(wall.targetPose, this.state.speedMultiplier);
    }
    return null;
  }
};

// web/src/game/duoController.ts
var DuoController = class {
  left;
  right;
  winner = null;
  finished = false;
  rng;
  sharedSequence = [];
  leftIdx = 0;
  rightIdx = 0;
  constructor(options = {}) {
    this.rng = options.rng ?? Math.random;
    const threshold = options.confidenceThreshold ?? DEFAULT_CONFIDENCE_THRESHOLD;
    this.left = new GameLane({
      playerId: "p1",
      playerName: "Player 1 (Tr\xE1i)",
      confidenceThreshold: threshold,
      rng: this.rng,
      nextPoseProvider: () => this.drawPoseFor("left")
    });
    this.right = new GameLane({
      playerId: "p2",
      playerName: "Player 2 (Ph\u1EA3i)",
      confidenceThreshold: threshold,
      rng: this.rng,
      nextPoseProvider: () => this.drawPoseFor("right")
    });
    this.reset();
  }
  ensureSequenceIndex(idx) {
    while (this.sharedSequence.length <= idx) {
      const prev = this.sharedSequence.length > 0 ? this.sharedSequence[this.sharedSequence.length - 1] : null;
      this.sharedSequence.push(pickRandomActivePose(prev, this.rng));
    }
    return this.sharedSequence[idx];
  }
  drawPoseFor(side) {
    if (side === "left") {
      return this.ensureSequenceIndex(this.leftIdx++);
    }
    return this.ensureSequenceIndex(this.rightIdx++);
  }
  setConfidenceThreshold(threshold) {
    this.left.confidenceThreshold = threshold;
    this.right.confidenceThreshold = threshold;
  }
  reset() {
    this.sharedSequence = [];
    this.leftIdx = 0;
    this.rightIdx = 0;
    this.winner = null;
    this.finished = false;
    this.left.reset(() => this.drawPoseFor("left"));
    this.right.reset(() => this.drawPoseFor("right"));
  }
  update(dt, leftPrediction, rightPrediction) {
    if (this.finished) {
      return {
        leftEvent: null,
        rightEvent: null,
        justFinished: false
      };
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
    return {
      leftEvent,
      rightEvent,
      justFinished
    };
  }
  getMatchState() {
    return {
      finished: this.finished,
      winner: this.winner,
      left: this.left.state,
      right: this.right.state
    };
  }
};

// web/src/game/leaderboard.ts
var DEFAULT_PLAYER_NAME = "Ng\u01B0\u1EDDi Ch\u01A1i";
var MAX_PLAYER_NAME_LENGTH = 24;
var DEFAULT_TOP_LIMIT = 10;
function sanitizePlayerName(raw) {
  if (typeof raw !== "string") return DEFAULT_PLAYER_NAME;
  const normalized = raw.replace(/\s+/g, " ").trim();
  if (!normalized) return DEFAULT_PLAYER_NAME;
  return normalized.slice(0, MAX_PLAYER_NAME_LENGTH);
}
function toNonNegativeInt(value) {
  const num = Number(value);
  if (!Number.isFinite(num) || num < 0) return 0;
  return Math.floor(num);
}
function compareLeaderboardEntries(a, b) {
  if (b.score !== a.score) return b.score - a.score;
  if (b.wallsCleared !== a.wallsCleared) return b.wallsCleared - a.wallsCleared;
  if (b.bestStreak !== a.bestStreak) return b.bestStreak - a.bestStreak;
  return a.createdAt.localeCompare(b.createdAt);
}
function sortLeaderboard(entries) {
  return [
    ...entries
  ].sort(compareLeaderboardEntries);
}
function recordLeaderboardEntry(existing, submission, options) {
  const entry = {
    id: options?.id ?? crypto.randomUUID(),
    playerName: sanitizePlayerName(submission.playerName),
    score: toNonNegativeInt(submission.score),
    wallsCleared: toNonNegativeInt(submission.wallsCleared),
    bestStreak: toNonNegativeInt(submission.bestStreak),
    createdAt: options?.createdAt ?? (/* @__PURE__ */ new Date()).toISOString()
  };
  const sorted = sortLeaderboard([
    ...existing,
    entry
  ]);
  const rank = sorted.findIndex((item) => item.id === entry.id) + 1;
  const topLimit = options?.topLimit ?? DEFAULT_TOP_LIMIT;
  return {
    entries: sorted,
    response: {
      entry,
      rank,
      totalPlayers: sorted.length,
      top: sorted.slice(0, topLimit)
    }
  };
}

// web/src/render/stageGeometry.ts
var CHAR_MIN_CONFIDENCE = 0.45;
var CHAR_CENTER_Y_NORM = 0.62;
var CHAR_HEIGHT_FRAC = 0.65;
function computeStageLayout(lane, stageWidth, stageHeight, timeSec) {
  const aspect = stageWidth > 0 && stageHeight > 0 ? stageWidth / stageHeight : 4 / 3;
  const pred = lane.lastPrediction;
  const charLabel = pred.topConfidence >= CHAR_MIN_CONFIDENCE ? pred.topLabel : UNKNOWN_LABEL;
  const charHalfH = CHAR_HEIGHT_FRAC;
  const charHalfW = charHalfH / aspect;
  const charNdcY = 1 - 2 * CHAR_CENTER_Y_NORM;
  const charRect = {
    centerX: 0,
    centerY: charNdcY,
    halfW: charHalfW,
    halfH: charHalfH
  };
  const wall = lane.wall;
  const clampedP = Math.max(0, Math.min(wall.progress, 1.45));
  let wallScale;
  let wallCenterYNorm;
  if (clampedP <= 1) {
    const eased = Math.pow(clampedP, 1.35);
    wallScale = 0.28 + 0.44 * eased;
    wallCenterYNorm = 0.24 + (CHAR_CENTER_Y_NORM - 0.24) * eased;
  } else {
    const over = clampedP - 1;
    wallScale = 0.72 + over * 0.85;
    wallCenterYNorm = CHAR_CENTER_Y_NORM + over * 0.08;
  }
  const shakeX = wall.status === "impact" ? Math.sin(timeSec * 55) * 0.03 * (1 - wall.effectTimer / 0.75) : 0;
  const shakeY = wall.status === "impact" ? Math.cos(timeSec * 48) * 0.02 * (1 - wall.effectTimer / 0.75) : 0;
  const wallRect = {
    centerX: shakeX,
    centerY: 1 - 2 * wallCenterYNorm + shakeY,
    halfW: wallScale * (640 / 480) / aspect,
    halfH: wallScale
  };
  let wallAlpha = 0.96;
  let wallTint = [
    1,
    1,
    1
  ];
  if (wall.status === "passing") {
    wallAlpha = Math.max(0, 1 - wall.effectTimer / 0.4);
    wallTint = [
      0.78,
      1.12,
      0.78
    ];
  } else if (wall.status === "impact") {
    wallTint = [
      1.18,
      0.65,
      0.65
    ];
  }
  return {
    charLabel,
    charRect,
    wallRect,
    wallAlpha,
    wallTint,
    drawWallInFront: wall.status === "passing" || wall.progress >= 1
  };
}

// web/src/render/canvas2dStage.ts
function drawNdcCanvas(ctx, src, rect, stageW, stageH, alpha = 1) {
  const drawW = rect.halfW * stageW;
  const drawH = rect.halfH * stageH;
  const cx = (rect.centerX * 0.5 + 0.5) * stageW;
  const cy = (0.5 - rect.centerY * 0.5) * stageH;
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.drawImage(src, cx - drawW / 2, cy - drawH / 2, drawW, drawH);
  ctx.restore();
}
var Canvas2DStageRenderer = class {
  backend = "canvas2d";
  sprites;
  ctx = null;
  canvas = null;
  constructor(sprites) {
    this.sprites = sprites;
  }
  async init(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    return await Promise.resolve(this.ctx !== null);
  }
  render(lane, timeSec) {
    const ctx = this.ctx;
    const canvas = this.canvas;
    if (!ctx || !canvas) return;
    const w = canvas.width;
    const h = canvas.height;
    const wall = lane.wall;
    const meta = POSE_META[wall.targetPose];
    ctx.fillStyle = "#f5f7fb";
    ctx.fillRect(0, 0, w, h);
    const vanishX = w * 0.5;
    const vanishY = h * 0.24;
    ctx.save();
    for (let i = 0; i < 6; i++) {
      const phase = (i / 6 + timeSec * (0.28 + lane.speedMultiplier * 0.14)) % 1;
      const s = 0.12 + phase * 0.88;
      ctx.strokeStyle = i % 2 === 0 ? meta.accent : "#cbd5e1";
      ctx.globalAlpha = 0.18 + phase * 0.35;
      ctx.lineWidth = 2.5;
      const rw = w * s;
      const rh = h * s;
      const cx = vanishX + (w * 0.5 - vanishX) * s;
      const cy = vanishY + (h * 0.5 - vanishY) * s;
      ctx.strokeRect(cx - rw / 2, cy - rh / 2, rw, rh);
    }
    ctx.restore();
    const layout = computeStageLayout(lane, w, h, timeSec);
    const wallCanvas = this.sprites.wallCanvases[wall.targetPose];
    const charCanvas = this.sprites.characterCanvases[layout.charLabel];
    if (layout.drawWallInFront) {
      if (charCanvas) drawNdcCanvas(ctx, charCanvas, layout.charRect, w, h, 1);
      if (wallCanvas) drawNdcCanvas(ctx, wallCanvas, layout.wallRect, w, h, layout.wallAlpha);
    } else {
      if (wallCanvas) drawNdcCanvas(ctx, wallCanvas, layout.wallRect, w, h, layout.wallAlpha);
      if (charCanvas) drawNdcCanvas(ctx, charCanvas, layout.charRect, w, h, 1);
    }
    if (wall.status === "passing") {
      const a = Math.max(0, 1 - wall.effectTimer / 0.4) * 0.35;
      ctx.fillStyle = `rgba(100, 179, 74, ${a})`;
      ctx.fillRect(0, 0, w, h);
    } else if (wall.status === "impact") {
      const a = Math.max(0, 1 - wall.effectTimer / 0.75) * 0.42;
      ctx.fillStyle = `rgba(228, 61, 48, ${a})`;
      ctx.fillRect(0, 0, w, h);
    }
  }
  dispose() {
    this.ctx = null;
    this.canvas = null;
  }
};

// web/src/render/webgpuStage.ts
var TUNNEL_WGSL = (
  /* wgsl */
  `
struct TunnelUniforms {
  time: f32,
  speed: f32,
  holdRatio: f32,
  flash: f32,
  accent: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: TunnelUniforms;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vsMain(@builtin(vertex_index) idx: u32) -> VsOut {
  var pts = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0)
  );
  var out: VsOut;
  out.pos = vec4<f32>(pts[idx], 0.0, 1.0);
  out.uv = pts[idx] * 0.5 + vec2<f32>(0.5, 0.5);
  return out;
}

@fragment
fn fsMain(in: VsOut) -> @location(0) vec4<f32> {
  // Vanishing point aligned near upper horizon (uv.y = 0.76 in bottom-up uv -> 0.24 from top)
  let horizon = vec2<f32>(0.5, 0.76);
  let p = in.uv - horizon;
  let absP = max(abs(p), vec2<f32>(0.015, 0.015));
  let depth = 0.5 / max(absP.x, absP.y);

  let scrollZ = depth + u.time * (0.9 + u.speed * 0.65);
  let ring = smoothstep(0.91, 0.99, abs(sin(scrollZ * 3.14159)));

  let angle = atan2(p.y, p.x);
  let ray = smoothstep(0.955, 0.995, abs(cos(angle * 8.0)));

  let baseBg = vec3<f32>(0.955, 0.965, 0.985);
  let gridTint = mix(vec3<f32>(0.78, 0.82, 0.89), u.accent.rgb, 0.35 + u.holdRatio * 0.5);
  let gridStrength = (ring * 0.45 + ray * 0.22) * clamp(1.15 - 0.1 * depth, 0.08, 0.85);

  var col = mix(baseBg, gridTint, gridStrength);

  if (u.flash > 0.0) {
    col = mix(col, vec3<f32>(0.39, 0.70, 0.29), u.flash * 0.42);
  } else if (u.flash < 0.0) {
    col = mix(col, vec3<f32>(0.89, 0.24, 0.19), (-u.flash) * 0.48);
  }

  return vec4<f32>(col, 1.0);
}
`
);
var QUAD_WGSL = (
  /* wgsl */
  `
struct QuadUniforms {
  rect: vec4<f32>, // centerX, centerY, halfW, halfH in NDC
  tint: vec4<f32>, // rgb + alpha multiplier
};

@group(0) @binding(0) var<uniform> q: QuadUniforms;
@group(0) @binding(1) var qSampler: sampler;
@group(0) @binding(2) var qTex: texture_2d<f32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vsMain(@builtin(vertex_index) idx: u32) -> VsOut {
  var corners = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0)
  );
  var uvs = array<vec2<f32>, 6>(
    vec2<f32>(0.0, 1.0),
    vec2<f32>(1.0, 1.0),
    vec2<f32>(0.0, 0.0),
    vec2<f32>(0.0, 0.0),
    vec2<f32>(1.0, 1.0),
    vec2<f32>(1.0, 0.0)
  );
  let c = corners[idx];
  var out: VsOut;
  out.pos = vec4<f32>(q.rect.x + c.x * q.rect.z, q.rect.y + c.y * q.rect.w, 0.0, 1.0);
  out.uv = uvs[idx];
  return out;
}

@fragment
fn fsMain(in: VsOut) -> @location(0) vec4<f32> {
  let texel = textureSample(qTex, qSampler, in.uv);
  return vec4<f32>(texel.rgb * q.tint.rgb, texel.a * q.tint.a);
}
`
);
var GPUBufferUsageFlags = {
  UNIFORM: 64,
  COPY_DST: 8
};
var GPUTextureUsageFlags = {
  TEXTURE_BINDING: 4,
  COPY_DST: 2,
  RENDER_ATTACHMENT: 16
};
var WebGPUStageRenderer = class {
  backend = "webgpu";
  sprites;
  canvas = null;
  device = null;
  context = null;
  tunnelPipeline = null;
  quadPipeline = null;
  sampler = null;
  tunnelUniformBuf = null;
  tunnelBindGroup = null;
  charUniformBuf = null;
  charTextures = /* @__PURE__ */ new Map();
  charBindGroups = /* @__PURE__ */ new Map();
  wallUniformBuf = null;
  wallTextures = /* @__PURE__ */ new Map();
  wallBindGroups = /* @__PURE__ */ new Map();
  constructor(sprites) {
    this.sprites = sprites;
  }
  uploadCanvasTexture(device, quadLayout, uniformBuf, srcCanvas) {
    const tex = device.createTexture({
      size: [
        srcCanvas.width,
        srcCanvas.height,
        1
      ],
      format: "rgba8unorm",
      usage: GPUTextureUsageFlags.TEXTURE_BINDING | GPUTextureUsageFlags.COPY_DST | GPUTextureUsageFlags.RENDER_ATTACHMENT
    });
    device.queue.copyExternalImageToTexture({
      source: srcCanvas
    }, {
      texture: tex
    }, [
      srcCanvas.width,
      srcCanvas.height
    ]);
    const bg = device.createBindGroup({
      layout: quadLayout,
      entries: [
        {
          binding: 0,
          resource: {
            buffer: uniformBuf
          }
        },
        {
          binding: 1,
          resource: this.sampler
        },
        {
          binding: 2,
          resource: tex.createView()
        }
      ]
    });
    return {
      tex,
      bg
    };
  }
  async init(canvas) {
    const nav = navigator;
    if (!nav.gpu) return false;
    try {
      const adapter = await nav.gpu.requestAdapter();
      if (!adapter) return false;
      const device = await adapter.requestDevice();
      const context = canvas.getContext("webgpu");
      if (!context) return false;
      const format = nav.gpu.getPreferredCanvasFormat ? nav.gpu.getPreferredCanvasFormat() : "bgra8unorm";
      context.configure({
        device,
        format,
        alphaMode: "premultiplied"
      });
      this.canvas = canvas;
      this.device = device;
      this.context = context;
      const tunnelMod = device.createShaderModule({
        code: TUNNEL_WGSL
      });
      const quadMod = device.createShaderModule({
        code: QUAD_WGSL
      });
      this.tunnelPipeline = device.createRenderPipeline({
        layout: "auto",
        vertex: {
          module: tunnelMod,
          entryPoint: "vsMain"
        },
        fragment: {
          module: tunnelMod,
          entryPoint: "fsMain",
          targets: [
            {
              format
            }
          ]
        },
        primitive: {
          topology: "triangle-list"
        }
      });
      this.quadPipeline = device.createRenderPipeline({
        layout: "auto",
        vertex: {
          module: quadMod,
          entryPoint: "vsMain"
        },
        fragment: {
          module: quadMod,
          entryPoint: "fsMain",
          targets: [
            {
              format,
              blend: {
                color: {
                  srcFactor: "src-alpha",
                  dstFactor: "one-minus-src-alpha",
                  operation: "add"
                },
                alpha: {
                  srcFactor: "one",
                  dstFactor: "one-minus-src-alpha",
                  operation: "add"
                }
              }
            }
          ]
        },
        primitive: {
          topology: "triangle-list"
        }
      });
      this.sampler = device.createSampler({
        magFilter: "linear",
        minFilter: "linear"
      });
      this.tunnelUniformBuf = device.createBuffer({
        size: 32,
        usage: GPUBufferUsageFlags.UNIFORM | GPUBufferUsageFlags.COPY_DST
      });
      this.tunnelBindGroup = device.createBindGroup({
        layout: this.tunnelPipeline.getBindGroupLayout(0),
        entries: [
          {
            binding: 0,
            resource: {
              buffer: this.tunnelUniformBuf
            }
          }
        ]
      });
      this.charUniformBuf = device.createBuffer({
        size: 32,
        usage: GPUBufferUsageFlags.UNIFORM | GPUBufferUsageFlags.COPY_DST
      });
      this.wallUniformBuf = device.createBuffer({
        size: 32,
        usage: GPUBufferUsageFlags.UNIFORM | GPUBufferUsageFlags.COPY_DST
      });
      const quadLayout = this.quadPipeline.getBindGroupLayout(0);
      for (const poseId of Object.keys(this.sprites.wallCanvases)) {
        const { tex, bg } = this.uploadCanvasTexture(device, quadLayout, this.wallUniformBuf, this.sprites.wallCanvases[poseId]);
        this.wallTextures.set(poseId, tex);
        this.wallBindGroups.set(poseId, bg);
      }
      for (const label of ALL_MODEL_LABELS) {
        const charCanvas = this.sprites.characterCanvases[label];
        if (!charCanvas) continue;
        const { tex, bg } = this.uploadCanvasTexture(device, quadLayout, this.charUniformBuf, charCanvas);
        this.charTextures.set(label, tex);
        this.charBindGroups.set(label, bg);
      }
      return true;
    } catch (err) {
      console.warn("WebGPU stage renderer init failed:", err);
      this.dispose();
      return false;
    }
  }
  render(lane, timeSec) {
    if (!this.device || !this.context || !this.canvas || this.canvas.width === 0 || this.canvas.height === 0 || !this.tunnelUniformBuf || !this.charUniformBuf || !this.wallUniformBuf) {
      return;
    }
    const wall = lane.wall;
    const meta = POSE_META[wall.targetPose];
    const holdRatio = Math.min(1, wall.holdElapsed / HOLD_REQUIRED_SEC);
    let flash = 0;
    if (wall.status === "passing") {
      flash = Math.max(0, 1 - wall.effectTimer / 0.4);
    } else if (wall.status === "impact") {
      flash = -Math.max(0, 1 - wall.effectTimer / 0.75);
    }
    this.device.queue.writeBuffer(this.tunnelUniformBuf, 0, new Float32Array([
      timeSec,
      lane.speedMultiplier,
      holdRatio,
      flash,
      meta.accentRgb[0],
      meta.accentRgb[1],
      meta.accentRgb[2],
      1
    ]));
    const layout = computeStageLayout(lane, this.canvas.width, this.canvas.height, timeSec);
    this.device.queue.writeBuffer(this.charUniformBuf, 0, new Float32Array([
      layout.charRect.centerX,
      layout.charRect.centerY,
      layout.charRect.halfW,
      layout.charRect.halfH,
      1,
      1,
      1,
      1
    ]));
    this.device.queue.writeBuffer(this.wallUniformBuf, 0, new Float32Array([
      layout.wallRect.centerX,
      layout.wallRect.centerY,
      layout.wallRect.halfW,
      layout.wallRect.halfH,
      layout.wallTint[0],
      layout.wallTint[1],
      layout.wallTint[2],
      layout.wallAlpha
    ]));
    const view = this.context.getCurrentTexture().createView();
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view,
          clearValue: {
            r: 0.96,
            g: 0.97,
            b: 0.99,
            a: 1
          },
          loadOp: "clear",
          storeOp: "store"
        }
      ]
    });
    pass.setPipeline(this.tunnelPipeline);
    pass.setBindGroup(0, this.tunnelBindGroup);
    pass.draw(6);
    const wallBg = this.wallBindGroups.get(wall.targetPose);
    const charBg = this.charBindGroups.get(layout.charLabel);
    pass.setPipeline(this.quadPipeline);
    if (layout.drawWallInFront) {
      if (charBg) {
        pass.setBindGroup(0, charBg);
        pass.draw(6);
      }
      if (wallBg) {
        pass.setBindGroup(0, wallBg);
        pass.draw(6);
      }
    } else {
      if (wallBg) {
        pass.setBindGroup(0, wallBg);
        pass.draw(6);
      }
      if (charBg) {
        pass.setBindGroup(0, charBg);
        pass.draw(6);
      }
    }
    pass.end();
    this.device.queue.submit([
      encoder.finish()
    ]);
  }
  dispose() {
    this.tunnelUniformBuf?.destroy();
    this.charUniformBuf?.destroy();
    this.wallUniformBuf?.destroy();
    for (const tex of this.charTextures.values()) {
      tex.destroy();
    }
    for (const tex of this.wallTextures.values()) {
      tex.destroy();
    }
    this.charTextures.clear();
    this.charBindGroups.clear();
    this.wallTextures.clear();
    this.wallBindGroups.clear();
    this.device?.destroy();
    this.device = null;
    this.context = null;
    this.canvas = null;
  }
};

// web/src/render/laneView.ts
var LaneView = class {
  root;
  canvas;
  renderBackend = "canvas2d";
  renderer = null;
  showPip;
  stageWrapEl;
  pipWrapEl;
  pipCanvas;
  pipCtx;
  heartsEl;
  streakEl;
  speedEl;
  scoreEl;
  targetImgEl;
  targetNameEl;
  targetHintEl;
  holdFillEl;
  statusBannerEl;
  constructor(playerName, sideLabel, showPip = true) {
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
          <span class="metric-pill streak-pill">Chu\u1ED7i: <strong data-role="streak">0</strong></span>
          <span class="metric-pill speed-pill">T\u1ED1c \u0111\u1ED9: <strong data-role="speed">1.00x</strong></span>
          <span class="metric-pill score-pill">\u0110i\u1EC3m: <strong data-role="score">0</strong></span>
        </div>
      </div>

      <div class="stage-wrap">
        <canvas class="stage-canvas" width="640" height="480"></canvas>
        <div class="target-overlay">
          <img class="target-sprite" alt="Target Pose" />
          <div class="target-info">
            <div class="target-name" data-role="target-name">-</div>
            <div class="target-hint" data-role="target-hint"></div>
          </div>
        </div>
        <div class="camera-pip ${showPip ? "" : "hidden"}">
          <canvas class="pip-canvas" width="256" height="256"></canvas>
        </div>
        <div class="status-banner hidden" data-role="status-banner"></div>
      </div>
      <div class="hold-overlay" aria-label="Skip s\u1EDBm">
        <div class="hold-track">
          <div class="hold-fill" data-role="hold-fill"></div>
        </div>
      </div>
    `;
    this.stageWrapEl = this.root.querySelector(".stage-wrap");
    this.pipWrapEl = this.root.querySelector(".camera-pip");
    this.canvas = this.root.querySelector(".stage-canvas");
    this.pipCanvas = this.root.querySelector(".pip-canvas");
    this.pipCtx = this.pipCanvas.getContext("2d");
    this.heartsEl = this.root.querySelector(".lane-hearts");
    this.streakEl = this.root.querySelector('[data-role="streak"]');
    this.speedEl = this.root.querySelector('[data-role="speed"]');
    this.scoreEl = this.root.querySelector('[data-role="score"]');
    this.targetImgEl = this.root.querySelector(".target-sprite");
    this.targetNameEl = this.root.querySelector('[data-role="target-name"]');
    this.targetHintEl = this.root.querySelector('[data-role="target-hint"]');
    this.holdFillEl = this.root.querySelector('[data-role="hold-fill"]');
    this.statusBannerEl = this.root.querySelector('[data-role="status-banner"]');
  }
  async initRenderer(sprites, preferWebGPU = true) {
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
  renderCameraPip(videoSource, keypoints, accentColor) {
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
    ctx.drawImage(videoSource, 0, 0, pw, ph);
    drawSkeletonInRect(ctx, keypoints, 0, 0, pw, ph, accentColor);
  }
  syncCanvasSize() {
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
  updateView(videoSource, lane, timeSec) {
    this.syncCanvasSize();
    this.renderer?.render(lane, timeSec);
    const meta = POSE_META[lane.wall.targetPose];
    this.renderCameraPip(videoSource, lane.lastPrediction.keypoints, meta.accent);
    let heartsHtml = "";
    for (let i = 0; i < lane.maxLives; i++) {
      const alive = i < lane.lives;
      heartsHtml += `<span class="heart ${alive ? "alive" : "lost"}">${alive ? "\u2665" : "\u2661"}</span>`;
    }
    this.heartsEl.innerHTML = heartsHtml;
    this.streakEl.textContent = String(lane.streak);
    this.speedEl.textContent = `${lane.speedMultiplier.toFixed(2)}x`;
    this.scoreEl.textContent = String(lane.score);
    if (this.targetImgEl.getAttribute("src") !== meta.poseSpriteUrl) {
      this.targetImgEl.src = meta.poseSpriteUrl;
    }
    this.targetNameEl.textContent = meta.displayName;
    this.targetNameEl.style.color = meta.accent;
    this.targetHintEl.textContent = meta.viHint;
    const holdRatio = Math.min(1, lane.wall.holdElapsed / HOLD_REQUIRED_SEC);
    this.holdFillEl.style.width = `${(holdRatio * 100).toFixed(1)}%`;
    this.holdFillEl.style.background = meta.accent;
    if (lane.gameOver) {
      this.statusBannerEl.className = "status-banner eliminated";
      this.statusBannerEl.textContent = "H\u1EBET TIM!";
    } else if (lane.wall.status === "passing") {
      this.statusBannerEl.className = "status-banner pass";
      this.statusBannerEl.textContent = `QUA T\u01AF\u1EDCNG! +${100 + lane.streak * 25}`;
    } else if (lane.wall.status === "impact") {
      this.statusBannerEl.className = "status-banner hit";
      this.statusBannerEl.textContent = "VA T\u01AF\u1EDCNG! -1 \u2665";
    } else {
      this.statusBannerEl.className = "status-banner hidden";
      this.statusBannerEl.textContent = "";
    }
  }
  dispose() {
    this.renderer?.dispose();
    this.renderer = null;
  }
};

// web/src/render/spriteLoader.ts
function loadImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Kh\xF4ng t\u1EA3i \u0111\u01B0\u1EE3c sprite: ${url}`));
    img.src = url;
  });
}
function rasterizeToCanvas(img, width, height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (ctx) {
    ctx.clearRect(0, 0, width, height);
    ctx.drawImage(img, 0, 0, width, height);
  }
  return canvas;
}
var cachedSpritesPromise = null;
function loadAllSprites() {
  if (cachedSpritesPromise) return cachedSpritesPromise;
  cachedSpritesPromise = (async () => {
    const [wallEntries, charEntries] = await Promise.all([
      Promise.all(ACTIVE_POSES.map(async (id) => {
        const img = await loadImage(POSE_META[id].wallSpriteUrl);
        return [
          id,
          rasterizeToCanvas(img, 640, 480)
        ];
      })),
      Promise.all(ALL_MODEL_LABELS.map(async (label) => {
        const img = await loadImage(getCharacterSpriteUrl(label));
        return [
          label,
          rasterizeToCanvas(img, 400, 400)
        ];
      }))
    ]);
    const wallCanvases = Object.fromEntries(wallEntries);
    const characterCanvases = Object.fromEntries(charEntries);
    return {
      wallCanvases,
      characterCanvases
    };
  })();
  return cachedSpritesPromise;
}

// web/src/ui/resultModal.ts
function escapeHtml(text) {
  return text.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;").replaceAll("'", "&#39;");
}
var ResultModal = class {
  modalEl = document.getElementById("result-modal");
  titleEl = document.getElementById("result-title");
  bodyEl = document.getElementById("result-body");
  constructor(callbacks) {
    document.getElementById("btn-modal-replay")?.addEventListener("click", () => {
      this.hide();
      callbacks.onReplay();
    });
    document.getElementById("btn-modal-lobby")?.addEventListener("click", () => {
      this.hide();
      callbacks.onLobby();
    });
  }
  hide() {
    this.modalEl.classList.add("hidden");
  }
  renderDebugHtml(dataUrl, metaLines, filename) {
    if (!dataUrl) return "";
    return `
      <div class="debug-snapshot-box">
        <div class="debug-snapshot-head">
          <span>DEBUG \u2022 \u1EA2NH CH\u1EE4P CU\u1ED0I C\xD9NG</span>
          <a class="btn-pixel btn-light debug-download-btn" href="${dataUrl}" download="${filename}">
            \u2B07 T\u1EA3i PNG
          </a>
        </div>
        <img class="debug-snapshot-img" src="${dataUrl}" alt="Last frame debug snapshot" />
        <div class="debug-meta">${metaLines.join("<br />")}</div>
      </div>
    `;
  }
  renderLeaderboardRow(entry, rank, isCurrent) {
    const rankLabel = rank === 1 ? "\u{1F947} 1" : rank === 2 ? "\u{1F948} 2" : rank === 3 ? "\u{1F949} 3" : `#${rank}`;
    const rowClass = isCurrent ? "is-current-player" : "";
    const badge = isCurrent ? '<span class="you-badge">B\u1EA1n</span>' : "";
    return `
      <tr class="${rowClass}">
        <td class="col-rank">${rankLabel}</td>
        <td>${escapeHtml(entry.playerName)}${badge}</td>
        <td class="col-num">${entry.wallsCleared}</td>
        <td class="col-num">${entry.bestStreak}</td>
        <td class="col-num">${entry.score}</td>
      </tr>
    `;
  }
  renderLeaderboardHtml(playerName, leaderboard) {
    if (!leaderboard) {
      return `
        <div class="rank-banner">
          Ng\u01B0\u1EDDi ch\u01A1i: <strong>${escapeHtml(playerName)}</strong>
        </div>
      `;
    }
    const currentId = leaderboard.entry.id;
    const inTop = leaderboard.top.some((item) => item.id === currentId);
    const rows = leaderboard.top.map((item, idx) => this.renderLeaderboardRow(item, idx + 1, item.id === currentId));
    if (!inTop) {
      rows.push(`<tr class="is-separator"><td colspan="5">\u2022 \u2022 \u2022</td></tr>`);
      rows.push(this.renderLeaderboardRow(leaderboard.entry, leaderboard.rank, true));
    }
    return `
      <div class="rank-banner">
        \u{1F3C6} ${escapeHtml(leaderboard.entry.playerName)} \u0111\u1EE9ng <strong>TOP ${leaderboard.rank}</strong> / ${leaderboard.totalPlayers} l\u01B0\u1EE3t ch\u01A1i!
      </div>
      <div class="leaderboard-box">
        <div class="leaderboard-head">
          <span>B\u1EA2NG X\u1EBEP H\u1EA0NG (TOP ${leaderboard.top.length})</span>
          <span>T\u1ED5ng: ${leaderboard.totalPlayers}</span>
        </div>
        <table class="leaderboard-table">
          <thead>
            <tr>
              <th class="col-rank">H\u1EA1ng</th>
              <th>T\xEAn</th>
              <th class="col-num">T\u01B0\u1EDDng</th>
              <th class="col-num">Streak</th>
              <th class="col-num">\u0110i\u1EC3m</th>
            </tr>
          </thead>
          <tbody>
            ${rows.join("")}
          </tbody>
        </table>
      </div>
    `;
  }
  showSingle(state, debugPngUrl, debugMode, leaderboard = null) {
    let debugHtml = "";
    if (debugMode) {
      const ts = (/* @__PURE__ */ new Date()).toISOString().replace(/[:.]/g, "-");
      const pred = state.lastPrediction;
      const topProbs = Object.entries(pred.probabilities).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([k, v]) => `${k}: ${(v * 100).toFixed(1)}%`).join(" | ");
      globalThis.__lastDebugSnapshot = {
        mode: "single",
        timestamp: ts,
        dataUrl: debugPngUrl,
        targetPose: state.wall.targetPose,
        prediction: pred
      };
      debugHtml = this.renderDebugHtml(debugPngUrl, [
        `T\u01B0\u1EDDng cu\u1ED1i: <strong>${state.wall.targetPose}</strong> \u2022 AI: <strong>${pred.topLabel}</strong> (${(pred.topConfidence * 100).toFixed(1)}%)`,
        topProbs ? `Top 3: ${topProbs}` : ""
      ].filter(Boolean), `human-tetris-single-${ts}.png`);
    }
    const leaderboardHtml = this.renderLeaderboardHtml(state.playerName, leaderboard);
    this.titleEl.textContent = "K\u1EBET TH\xDAC L\u01AF\u1EE2T CH\u01A0I";
    this.bodyEl.innerHTML = `
      ${leaderboardHtml}
      <div class="stat-grid">
        <div class="stat-box"><span>\u0110i\u1EC3m s\u1ED1</span><strong>${state.score}</strong></div>
        <div class="stat-box"><span>T\u01B0\u1EDDng \u0111\xE3 qua</span><strong>${state.wallsCleared}</strong></div>
        <div class="stat-box"><span>Chu\u1ED7i th\u1EAFng cao nh\u1EA5t</span><strong>${state.bestStreak}</strong></div>
      </div>
      ${debugHtml}
    `;
    this.modalEl.classList.remove("hidden");
  }
  showDuo(match, debugPngUrl, debugMode) {
    let debugHtml = "";
    if (debugMode) {
      const ts = (/* @__PURE__ */ new Date()).toISOString().replace(/[:.]/g, "-");
      globalThis.__lastDebugSnapshot = {
        mode: "duo",
        timestamp: ts,
        dataUrl: debugPngUrl,
        left: {
          targetPose: match.left.wall.targetPose,
          prediction: match.left.lastPrediction
        },
        right: {
          targetPose: match.right.wall.targetPose,
          prediction: match.right.lastPrediction
        }
      };
      debugHtml = this.renderDebugHtml(debugPngUrl, [
        `P1 t\u01B0\u1EDDng: <strong>${match.left.wall.targetPose}</strong> \u2022 AI: <strong>${match.left.lastPrediction.topLabel}</strong> (${(match.left.lastPrediction.topConfidence * 100).toFixed(1)}%)`,
        `P2 t\u01B0\u1EDDng: <strong>${match.right.wall.targetPose}</strong> \u2022 AI: <strong>${match.right.lastPrediction.topLabel}</strong> (${(match.right.lastPrediction.topConfidence * 100).toFixed(1)}%)`
      ], `human-tetris-duo-${ts}.png`);
    }
    if (match.winner === "left") {
      this.titleEl.textContent = "PLAYER 1 (TR\xC1I) CHI\u1EBEN TH\u1EAENG!";
    } else if (match.winner === "right") {
      this.titleEl.textContent = "PLAYER 2 (PH\u1EA2I) CHI\u1EBEN TH\u1EAENG!";
    } else {
      this.titleEl.textContent = "H\xD2A NHAU!";
    }
    this.bodyEl.innerHTML = `
      <div class="duo-summary">
        <div class="summary-col">
          <h4>Player 1 (Tr\xE1i)</h4>
          <p>Tim c\xF2n l\u1EA1i: <strong>${match.left.lives}/${match.left.maxLives}</strong></p>
          <p>T\u01B0\u1EDDng \u0111\xE3 qua: <strong>${match.left.wallsCleared}</strong></p>
          <p>Chu\u1ED7i cao nh\u1EA5t: <strong>${match.left.bestStreak}</strong></p>
          <p>\u0110i\u1EC3m: <strong>${match.left.score}</strong></p>
        </div>
        <div class="summary-col">
          <h4>Player 2 (Ph\u1EA3i)</h4>
          <p>Tim c\xF2n l\u1EA1i: <strong>${match.right.lives}/${match.right.maxLives}</strong></p>
          <p>T\u01B0\u1EDDng \u0111\xE3 qua: <strong>${match.right.wallsCleared}</strong></p>
          <p>Chu\u1ED7i cao nh\u1EA5t: <strong>${match.right.bestStreak}</strong></p>
          <p>\u0110i\u1EC3m: <strong>${match.right.score}</strong></p>
        </div>
      </div>
      ${debugHtml}
    `;
    this.modalEl.classList.remove("hidden");
  }
};

// web/src/main.ts
var HumanTetrisApp = class {
  sprites = null;
  sound = new SoundFX();
  camera;
  resultModal;
  mode = "single";
  singlePlayerName = DEFAULT_PLAYER_NAME;
  debugMode = false;
  confidenceThreshold = DEFAULT_CONFIDENCE_THRESHOLD;
  classifiers = [];
  laneViews = [];
  singleLane = null;
  duoController = null;
  latestPreds = [
    createNeutralPrediction(),
    createNeutralPrediction()
  ];
  running = false;
  rafId = 0;
  lastFrameMs = 0;
  aiLoopToken = 0;
  // DOM refs
  lobbyEl = document.getElementById("lobby-screen");
  gameEl = document.getElementById("game-screen");
  arenaEl = document.getElementById("arena-grid");
  duoCamDockEl = document.getElementById("duo-camera-dock");
  galleryEl = document.getElementById("sprite-gallery");
  loadingOverlayEl = document.getElementById("loading-overlay");
  loadingTextEl = document.getElementById("loading-text");
  cameraNoticeEl = document.getElementById("camera-notice");
  nameModalEl = document.getElementById("name-modal");
  nameFormEl = document.getElementById("name-form");
  nameInputEl = document.getElementById("single-player-name");
  leaderboardModalEl = document.getElementById("leaderboard-modal");
  leaderboardBodyEl = document.getElementById("leaderboard-body");
  mirrorToggleEl = document.getElementById("opt-mirror");
  muteToggleEl = document.getElementById("opt-mute");
  thresholdSliderEl = document.getElementById("opt-threshold");
  thresholdValEl = document.getElementById("opt-threshold-val");
  constructor() {
    const duoCanvas = document.getElementById("duo-camera-canvas");
    this.camera = new CameraManager(duoCanvas);
    this.resultModal = new ResultModal({
      onReplay: () => this.startMode(this.mode),
      onLobby: () => {
        this.stopMatch();
        this.showLobby();
      }
    });
    this.loadSavedPlayerName();
    this.renderSpriteGallery();
    this.bindEvents();
    this.loadRuntimeConfig();
  }
  loadSavedPlayerName() {
    try {
      const saved = localStorage.getItem("human_tetris_player_name");
      if (saved) {
        this.singlePlayerName = sanitizePlayerName(saved);
      }
    } catch {
    }
  }
  openNameModal() {
    this.nameInputEl.value = this.singlePlayerName === DEFAULT_PLAYER_NAME ? "" : this.singlePlayerName;
    this.nameModalEl.classList.remove("hidden");
    requestAnimationFrame(() => {
      this.nameInputEl.focus();
      this.nameInputEl.select();
    });
  }
  closeNameModal() {
    this.nameModalEl.classList.add("hidden");
  }
  escapeHtml(text) {
    return text.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;").replaceAll("'", "&#39;");
  }
  readLocalLeaderboardEntries() {
    const STORAGE_KEY = "human-tetris-leaderboard-v1";
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) {
          return sortLeaderboard(parsed);
        }
      }
    } catch {
    }
    return [];
  }
  async openLeaderboardModal() {
    this.leaderboardBodyEl.innerHTML = `<p class="name-modal-desc">\u0110ang t\u1EA3i b\u1EA3ng x\u1EBFp h\u1EA1ng...</p>`;
    this.leaderboardModalEl.classList.remove("hidden");
    let entries = [];
    let totalPlayers = 0;
    let loadedFromServer = false;
    try {
      const res = await fetch("./api/leaderboard", {
        cache: "no-store"
      });
      const contentType = res.headers.get("content-type") ?? "";
      if (res.ok && contentType.includes("application/json")) {
        const data = await res.json();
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
        <p class="name-modal-desc">Ch\u01B0a c\xF3 l\u01B0\u1EE3t ch\u01A1i n\xE0o. H\xE3y ch\u01A1i Single Mode \u0111\u1EC3 ghi t\xEAn l\xEAn b\u1EA3ng x\u1EBFp h\u1EA1ng!</p>
      `;
      return;
    }
    const rows = entries.map((item, idx) => {
      const rank = idx + 1;
      const rankLabel = rank === 1 ? "\u{1F947} 1" : rank === 2 ? "\u{1F948} 2" : rank === 3 ? "\u{1F949} 3" : `#${rank}`;
      return `
          <tr>
            <td class="col-rank">${rankLabel}</td>
            <td>${this.escapeHtml(item.playerName)}</td>
            <td class="col-num">${item.wallsCleared}</td>
            <td class="col-num">${item.bestStreak}</td>
            <td class="col-num">${item.score}</td>
          </tr>
        `;
    }).join("");
    this.leaderboardBodyEl.innerHTML = `
      <div class="leaderboard-box">
        <div class="leaderboard-head">
          <span>TOP ${entries.length} NG\u01AF\u1EDCI CH\u01A0I</span>
          <span>T\u1ED5ng: ${totalPlayers}</span>
        </div>
        <table class="leaderboard-table">
          <thead>
            <tr>
              <th class="col-rank">H\u1EA1ng</th>
              <th>T\xEAn</th>
              <th class="col-num">T\u01B0\u1EDDng</th>
              <th class="col-num">Streak</th>
              <th class="col-num">\u0110i\u1EC3m</th>
            </tr>
          </thead>
          <tbody>
            ${rows}
          </tbody>
        </table>
      </div>
    `;
  }
  closeLeaderboardModal() {
    this.leaderboardModalEl.classList.add("hidden");
  }
  async loadRuntimeConfig() {
    try {
      const res = await fetch("./api/config", {
        cache: "no-store"
      });
      const contentType = res.headers.get("content-type") ?? "";
      if (res.ok && contentType.includes("application/json")) {
        const cfg = await res.json();
        this.debugMode = Boolean(cfg.debug);
      }
    } catch {
      this.debugMode = false;
    }
  }
  renderSpriteGallery() {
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
  bindEvents() {
    document.getElementById("btn-start-single")?.addEventListener("click", () => {
      this.openNameModal();
    });
    this.nameFormEl.addEventListener("submit", (e) => {
      e.preventDefault();
      this.singlePlayerName = sanitizePlayerName(this.nameInputEl.value);
      try {
        localStorage.setItem("human_tetris_player_name", this.singlePlayerName);
      } catch {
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
      }
    });
    document.addEventListener("fullscreenchange", () => {
      if (fsBtn) {
        fsBtn.textContent = document.fullscreenElement ? "\u26CC Tho\xE1t to\xE0n m\xE0n h\xECnh" : "\u26F6 To\xE0n m\xE0n h\xECnh";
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
  showLobby() {
    document.body.classList.remove("in-game");
    this.gameEl.classList.add("hidden");
    this.lobbyEl.classList.remove("hidden");
  }
  showGame() {
    document.body.classList.add("in-game");
    this.lobbyEl.classList.add("hidden");
    this.gameEl.classList.remove("hidden");
  }
  setLoading(visible, text = "") {
    this.loadingTextEl.textContent = text;
    this.loadingOverlayEl.classList.toggle("hidden", !visible);
  }
  stopMatch() {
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
  async startMode(mode) {
    this.stopMatch();
    this.mode = mode;
    this.resultModal.hide();
    this.showGame();
    this.arenaEl.className = `arena-grid ${mode === "duo" ? "is-duo" : "is-single"}`;
    this.setLoading(true, "\u0110ang t\u1EA3i sprite t\u01B0\u1EDDng & nh\xE2n v\u1EADt...");
    try {
      if (!this.sprites) {
        this.sprites = await loadAllSprites();
      }
      this.setLoading(true, "\u0110ang kh\u1EDFi t\u1EA1o camera...");
      const camRes = await this.camera.start();
      if (!camRes.ok) {
        this.cameraNoticeEl.textContent = camRes.message;
        this.cameraNoticeEl.classList.remove("hidden");
        this.setLoading(false);
        return;
      }
      this.cameraNoticeEl.classList.add("hidden");
      if (mode === "single") {
        this.setLoading(true, "\u0110ang t\u1EA3i AI PoseNet + Classifier (WebGPU)...");
        const c = new PoseClassifierInstance("single");
        await c.load("./model", "webgpu");
        this.classifiers = [
          c
        ];
        this.duoCamDockEl.classList.add("hidden");
        this.singleLane = new GameLane({
          playerId: "single",
          playerName: this.singlePlayerName,
          confidenceThreshold: this.confidenceThreshold
        });
        const view = new LaneView(this.singlePlayerName, "SINGLE", true);
        this.arenaEl.appendChild(view.root);
        await view.initRenderer(this.sprites, true);
        this.laneViews = [
          view
        ];
      } else {
        this.setLoading(true, "\u0110ang t\u1EA3i 2 AI Models song song cho Duo Mode (WebGPU)...");
        const leftModel = new PoseClassifierInstance("duo-left");
        const rightModel = new PoseClassifierInstance("duo-right");
        const b1 = await leftModel.load("./model", "webgpu");
        await rightModel.load("./model", b1);
        this.classifiers = [
          leftModel,
          rightModel
        ];
        this.duoCamDockEl.classList.remove("hidden");
        this.duoController = new DuoController({
          confidenceThreshold: this.confidenceThreshold
        });
        const leftView = new LaneView("Player 1 (Tr\xE1i)", "P1", false);
        const rightView = new LaneView("Player 2 (Ph\u1EA3i)", "P2", false);
        this.arenaEl.appendChild(leftView.root);
        this.arenaEl.appendChild(rightView.root);
        await leftView.initRenderer(this.sprites, true);
        await rightView.initRenderer(this.sprites, true);
        this.laneViews = [
          leftView,
          rightView
        ];
      }
      this.latestPreds = [
        createNeutralPrediction(),
        createNeutralPrediction()
      ];
      this.running = true;
      this.lastFrameMs = performance.now();
      this.setLoading(false);
      const token = ++this.aiLoopToken;
      this.runAiLoop(token);
      this.rafId = requestAnimationFrame((now) => this.renderLoop(now));
    } catch (err) {
      console.error(err);
      this.setLoading(false);
      this.cameraNoticeEl.textContent = `L\u1ED7i kh\u1EDFi t\u1EA1o: ${err instanceof Error ? err.message : String(err)}`;
      this.cameraNoticeEl.classList.remove("hidden");
    }
  }
  async runAiLoop(token) {
    while (this.running && token === this.aiLoopToken) {
      if (this.mode === "single" && this.classifiers[0]) {
        if (this.camera.updateSingleSquare()) {
          this.latestPreds[0] = await this.classifiers[0].predict(this.camera.singleSquareCanvas);
        }
      } else if (this.mode === "duo" && this.classifiers[0] && this.classifiers[1]) {
        if (this.camera.updateDuoFrames()) {
          const [pLeft, pRight] = await Promise.all([
            this.classifiers[0].predict(this.camera.leftCropCanvas),
            this.classifiers[1].predict(this.camera.rightCropCanvas)
          ]);
          this.latestPreds[0] = pLeft;
          this.latestPreds[1] = pRight;
        }
      }
      await new Promise((r) => setTimeout(r, 8));
    }
  }
  recordLocalLeaderboard(submission) {
    const STORAGE_KEY = "human-tetris-leaderboard-v1";
    let existing = [];
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) {
          existing = sortLeaderboard(parsed);
        }
      }
    } catch {
      existing = [];
    }
    const { entries, response } = recordLeaderboardEntry(existing, submission);
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(entries));
    } catch {
    }
    return response;
  }
  async finishSingleMatch(state, debugPngUrl) {
    const submission = {
      playerName: state.playerName,
      score: state.score,
      wallsCleared: state.wallsCleared,
      bestStreak: state.bestStreak
    };
    let leaderboard = null;
    try {
      const res = await fetch("./api/leaderboard", {
        method: "POST",
        headers: {
          "content-type": "application/json"
        },
        body: JSON.stringify(submission)
      });
      const contentType = res.headers.get("content-type") ?? "";
      if (res.ok && contentType.includes("application/json")) {
        leaderboard = await res.json();
      }
    } catch {
      leaderboard = null;
    }
    if (!leaderboard) {
      leaderboard = this.recordLocalLeaderboard(submission);
    }
    this.resultModal.showSingle(state, debugPngUrl, this.debugMode, leaderboard);
  }
  handleLaneAudio(ev) {
    if (!ev) return;
    if (ev.type === "pass") this.sound.playPass(ev.streak);
    else if (ev.type === "hit") this.sound.playHit();
    else if (ev.type === "eliminated") this.sound.playGameOver();
  }
  renderLoop(nowMs) {
    if (!this.running) return;
    const dt = Math.min(0.1, Math.max(1e-3, (nowMs - this.lastFrameMs) / 1e3));
    this.lastFrameMs = nowMs;
    const timeSec = nowMs / 1e3;
    if (this.mode === "single" && this.singleLane && this.laneViews[0]) {
      const ev = this.singleLane.update(dt, this.latestPreds[0]);
      this.handleLaneAudio(ev);
      const vid = this.camera.updateSingleSquare() ? this.camera.singleSquareCanvas : null;
      this.laneViews[0].updateView(vid, this.singleLane.state, timeSec);
      if (this.singleLane.state.gameOver) {
        this.running = false;
        const debugPngUrl = this.debugMode ? this.camera.captureSingleRawPng() : null;
        void this.finishSingleMatch(this.singleLane.state, debugPngUrl);
        return;
      }
    } else if (this.mode === "duo" && this.duoController && this.laneViews[0] && this.laneViews[1]) {
      const { leftEvent, rightEvent, justFinished } = this.duoController.update(dt, this.latestPreds[0], this.latestPreds[1]);
      this.handleLaneAudio(leftEvent);
      this.handleLaneAudio(rightEvent);
      const hasDuoFrame = this.camera.updateDuoFrames();
      this.laneViews[0].updateView(null, this.duoController.left.state, timeSec);
      this.laneViews[1].updateView(null, this.duoController.right.state, timeSec);
      this.camera.renderDuoDock(this.duoController, hasDuoFrame);
      if (justFinished) {
        this.running = false;
        this.sound.playVictory();
        this.resultModal.showDuo(this.duoController.getMatchState(), this.debugMode ? this.camera.captureDuoRawPng() : null, this.debugMode);
        return;
      }
    }
    this.rafId = requestAnimationFrame((t) => this.renderLoop(t));
  }
};
new HumanTetrisApp();
