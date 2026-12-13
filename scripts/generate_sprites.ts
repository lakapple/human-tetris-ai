/**
 * Generates the Human-Tetris pixel mascot SVG, 6 crisp retro-Tetris pose SVGs,
 * and 6 punched-out bright Tetris-brick wall SVGs.
 *
 * Usage: deno run --allow-write scripts/generate_sprites.ts
 */

export {};

type PoseId =
  | "absolute_cinema"
  | "balance_left"
  | "balance_right"
  | "robot_left"
  | "robot_right"
  | "x_shaped";

type CharacterId = PoseId | "unknown";

interface Point {
  x: number;
  y: number;
}

interface PoseSpec {
  id: CharacterId;
  label: string;
  accent: string;
  accentLight: string;
  leftArm: [Point, Point, Point];
  rightArm: [Point, Point, Point];
  leftLeg: [Point, Point, Point];
  rightLeg: [Point, Point, Point];
}

// Canonical torso geometry in 400x400 pose space
const HEAD_CENTER: Point = { x: 200, y: 108 };
const HEAD_RADIUS = 24;
const SHOULDER_L: Point = { x: 162, y: 154 };
const SHOULDER_R: Point = { x: 238, y: 154 };
const HIP_L: Point = { x: 174, y: 236 };
const HIP_R: Point = { x: 226, y: 236 };

const POSES: PoseSpec[] = [
  {
    id: "absolute_cinema",
    label: "ABSOLUTE CINEMA",
    accent: "#4d8ee0",
    accentLight: "#93c5fd",
    leftArm: [SHOULDER_L, { x: 102, y: 154 }, { x: 102, y: 86 }],
    rightArm: [SHOULDER_R, { x: 298, y: 154 }, { x: 298, y: 86 }],
    leftLeg: [HIP_L, { x: 172, y: 296 }, { x: 170, y: 356 }],
    rightLeg: [HIP_R, { x: 228, y: 296 }, { x: 230, y: 356 }],
  },
  {
    id: "robot_left",
    label: "ROBOT LEFT",
    accent: "#f59223",
    accentLight: "#fdba74",
    leftArm: [SHOULDER_L, { x: 104, y: 154 }, { x: 104, y: 222 }],
    rightArm: [SHOULDER_R, { x: 296, y: 154 }, { x: 296, y: 86 }],
    leftLeg: [HIP_L, { x: 172, y: 296 }, { x: 170, y: 356 }],
    rightLeg: [HIP_R, { x: 228, y: 296 }, { x: 230, y: 356 }],
  },
  {
    id: "robot_right",
    label: "ROBOT RIGHT",
    accent: "#e43d30",
    accentLight: "#fca5a5",
    leftArm: [SHOULDER_L, { x: 104, y: 154 }, { x: 104, y: 86 }],
    rightArm: [SHOULDER_R, { x: 296, y: 154 }, { x: 296, y: 222 }],
    leftLeg: [HIP_L, { x: 172, y: 296 }, { x: 170, y: 356 }],
    rightLeg: [HIP_R, { x: 228, y: 296 }, { x: 230, y: 356 }],
  },
  {
    id: "balance_left",
    label: "BALANCE LEFT",
    accent: "#64b34a",
    accentLight: "#a7e094",
    leftArm: [SHOULDER_L, { x: 106, y: 154 }, { x: 50, y: 154 }],
    rightArm: [SHOULDER_R, { x: 238, y: 100 }, { x: 238, y: 44 }],
    leftLeg: [HIP_L, { x: 172, y: 296 }, { x: 170, y: 356 }],
    rightLeg: [HIP_R, { x: 264, y: 286 }, { x: 304, y: 336 }],
  },
  {
    id: "balance_right",
    label: "BALANCE RIGHT",
    accent: "#eab308",
    accentLight: "#fde047",
    leftArm: [SHOULDER_L, { x: 162, y: 100 }, { x: 162, y: 44 }],
    rightArm: [SHOULDER_R, { x: 294, y: 154 }, { x: 350, y: 154 }],
    leftLeg: [HIP_L, { x: 136, y: 286 }, { x: 96, y: 336 }],
    rightLeg: [HIP_R, { x: 228, y: 296 }, { x: 230, y: 356 }],
  },
  {
    id: "x_shaped",
    label: "X SHAPED",
    accent: "#29a8a8",
    accentLight: "#7ddcdc",
    leftArm: [SHOULDER_L, { x: 120, y: 112 }, { x: 78, y: 70 }],
    rightArm: [SHOULDER_R, { x: 280, y: 112 }, { x: 322, y: 70 }],
    leftLeg: [HIP_L, { x: 136, y: 286 }, { x: 98, y: 338 }],
    rightLeg: [HIP_R, { x: 264, y: 286 }, { x: 302, y: 338 }],
  },
];

function limbPath(pts: [Point, Point, Point]): string {
  return `M ${pts[0].x} ${pts[0].y} L ${pts[1].x} ${pts[1].y} L ${pts[2].x} ${pts[2].y}`;
}

function torsoPath(): string {
  return `M ${SHOULDER_L.x} ${SHOULDER_L.y} L ${SHOULDER_R.x} ${SHOULDER_R.y} L ${HIP_R.x} ${HIP_R.y} L ${HIP_L.x} ${HIP_L.y} Z`;
}

function buildSilhouetteGeometry(
  pose: PoseSpec,
  limbStrokeWidth: number,
  headR: number,
  fill: string,
  stroke: string,
): string {
  const torsoStrokeW = Math.max(14, limbStrokeWidth * 0.45);
  const headStroke = fill === "none" ? `stroke-width="${torsoStrokeW}"` : `stroke="none"`;
  return `
    <g fill="${fill}" stroke="${stroke}" stroke-linecap="square" stroke-linejoin="miter">
      <rect x="${HEAD_CENTER.x - headR}" y="${HEAD_CENTER.y - headR}" width="${headR * 2}" height="${headR * 2}" rx="4" ${headStroke} />
      <path d="${torsoPath()}" stroke-width="${torsoStrokeW}" />
      <path d="${limbPath(pose.leftArm)}" fill="none" stroke-width="${limbStrokeWidth}" />
      <path d="${limbPath(pose.rightArm)}" fill="none" stroke-width="${limbStrokeWidth}" />
      <path d="${limbPath(pose.leftLeg)}" fill="none" stroke-width="${limbStrokeWidth}" />
      <path d="${limbPath(pose.rightLeg)}" fill="none" stroke-width="${limbStrokeWidth}" />
    </g>
  `;
}

/**
 * Generates the colorful pixel-Tetris character mascot matching the top-left
 * icon from the Human-Tetris poster reference.
 */
function generateMascotSvg(): string {
  // 8 cols x 10 rows grid, cell size = 14px, padding = 4px
  const cell = 14;
  const pad = 4;
  const blocks: Array<[number, number, string, string]> = [
    // Yellow head (3x2 + neck)
    [3, 0, "#f6c927", "#fbe27d"],
    [4, 0, "#f6c927", "#fbe27d"],
    [5, 0, "#eab308", "#f6c927"],
    [3, 1, "#f6c927", "#fbe27d"],
    [4, 1, "#eab308", "#f6c927"],
    [5, 1, "#eab308", "#f6c927"],
    [4, 2, "#f6c927", "#fbe27d"],

    // Green left arm
    [1, 3, "#64b34a", "#98d682"],
    [2, 3, "#64b34a", "#98d682"],
    [1, 4, "#64b34a", "#98d682"],
    [1, 5, "#4e9836", "#64b34a"],

    // Blue torso + right arm
    [3, 3, "#4d8ee0", "#82b4f2"],
    [4, 3, "#4d8ee0", "#82b4f2"],
    [5, 3, "#3b79cc", "#4d8ee0"],
    [6, 3, "#4d8ee0", "#82b4f2"],
    [7, 3, "#4d8ee0", "#82b4f2"],
    [7, 4, "#3b79cc", "#4d8ee0"],
    [7, 5, "#3b79cc", "#4d8ee0"],
    [3, 4, "#4d8ee0", "#82b4f2"],
    [4, 4, "#3b79cc", "#4d8ee0"],
    [5, 4, "#3b79cc", "#4d8ee0"],
    [3, 5, "#4d8ee0", "#82b4f2"],
    [4, 5, "#3b79cc", "#4d8ee0"],
    [5, 5, "#3b79cc", "#4d8ee0"],

    // Red legs
    [3, 6, "#e43d30", "#f2746a"],
    [4, 6, "#e43d30", "#f2746a"],
    [5, 6, "#c92f23", "#e43d30"],
    [3, 7, "#e43d30", "#f2746a"],
    [5, 7, "#c92f23", "#e43d30"],
    [3, 8, "#c92f23", "#e43d30"],
    [5, 8, "#c92f23", "#e43d30"],

    // Orange feet
    [2, 9, "#f59223", "#fbba6a"],
    [3, 9, "#f59223", "#fbba6a"],
    [5, 9, "#f59223", "#fbba6a"],
    [6, 9, "#e07a10", "#f59223"],
  ];

  const rects = blocks
    .map(([col, row, fill, hi]) => {
      const x = pad + col * cell;
      const y = pad + row * cell;
      return `
        <rect x="${x}" y="${y}" width="${cell}" height="${cell}" fill="${fill}" stroke="#262830" stroke-width="1.4" />
        <rect x="${x + 2}" y="${y + 2}" width="${cell - 4}" height="3" fill="${hi}" opacity="0.7" />`;
    })
    .join("");

  const width = pad * 2 + 9 * cell;
  const height = pad * 2 + 10 * cell;
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}">
  ${rects}
</svg>
`;
}

const UNKNOWN_POSE_SPEC: PoseSpec = {
  id: "unknown",
  label: "UNKNOWN",
  accent: "#64748b",
  accentLight: "#cbd5e1",
  leftArm: [SHOULDER_L, { x: 152, y: 204 }, { x: 148, y: 254 }],
  rightArm: [SHOULDER_R, { x: 248, y: 204 }, { x: 252, y: 254 }],
  leftLeg: [HIP_L, { x: 172, y: 296 }, { x: 170, y: 356 }],
  rightLeg: [HIP_R, { x: 228, y: 296 }, { x: 230, y: 356 }],
};

function renderCharacterFigure(pose: PoseSpec, legColor: string): string {
  const joints = [
    pose.leftArm[1],
    pose.leftArm[2],
    pose.rightArm[1],
    pose.rightArm[2],
    pose.leftLeg[1],
    pose.leftLeg[2],
    pose.rightLeg[1],
    pose.rightLeg[2],
    SHOULDER_L,
    SHOULDER_R,
    HIP_L,
    HIP_R,
  ];

  const jointSquares = joints
    .map(
      (p) =>
        `<rect x="${p.x - 5}" y="${p.y - 5}" width="10" height="10" fill="#ffffff" stroke="#262830" stroke-width="2" />`,
    )
    .join("\n    ");

  return `
  <!-- Hard pixel drop shadow of the character -->
  <g transform="translate(6, 6)" opacity="0.18">
    ${buildSilhouetteGeometry(pose, 26, HEAD_RADIUS, "#262830", "#262830")}
  </g>

  <!-- Dark ink outer contour -->
  ${buildSilhouetteGeometry(pose, 28, HEAD_RADIUS + 3, "#262830", "#262830")}

  <!-- Bright Tetris-colored limbs and torso -->
  <g>
    <path d="${limbPath(pose.leftArm)}" fill="none" stroke="url(#blockTex_${pose.id})" stroke-width="20" stroke-linecap="square" stroke-linejoin="miter" />
    <path d="${limbPath(pose.rightArm)}" fill="none" stroke="url(#blockTex_${pose.id})" stroke-width="20" stroke-linecap="square" stroke-linejoin="miter" />
    <path d="${limbPath(pose.leftLeg)}" fill="none" stroke="${legColor}" stroke-width="20" stroke-linecap="square" stroke-linejoin="miter" />
    <path d="${limbPath(pose.rightLeg)}" fill="none" stroke="${legColor}" stroke-width="20" stroke-linecap="square" stroke-linejoin="miter" />
    <path d="${torsoPath()}" fill="url(#blockTex_${pose.id})" stroke="#262830" stroke-width="4" stroke-linejoin="miter" />
    <!-- Yellow pixel head matching mascot -->
    <rect x="${HEAD_CENTER.x - HEAD_RADIUS}" y="${HEAD_CENTER.y - HEAD_RADIUS}" width="${HEAD_RADIUS * 2}" height="${HEAD_RADIUS * 2}" rx="4" fill="#f6c927" stroke="#262830" stroke-width="4" />
    <rect x="${HEAD_CENTER.x - HEAD_RADIUS + 4}" y="${HEAD_CENTER.y - HEAD_RADIUS + 4}" width="${HEAD_RADIUS * 2 - 8}" height="6" fill="#fef08a" opacity="0.8" />
    ${jointSquares}
  </g>`;
}

function blockTextureDef(pose: PoseSpec): string {
  return `<pattern id="blockTex_${pose.id}" width="16" height="16" patternUnits="userSpaceOnUse">
      <rect width="16" height="16" fill="${pose.accent}" />
      <rect x="0" y="0" width="16" height="16" fill="none" stroke="#262830" stroke-opacity="0.22" stroke-width="1.5" />
      <rect x="2" y="2" width="12" height="3" fill="${pose.accentLight}" fill-opacity="0.45" />
    </pattern>`;
}

function generatePoseSvg(pose: PoseSpec, legColor = "#e43d30"): string {
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 400" width="400" height="400">
  <defs>
    <pattern id="grid_${pose.id}" width="20" height="20" patternUnits="userSpaceOnUse">
      <path d="M 20 0 L 0 0 0 20" fill="none" stroke="#e2e8f0" stroke-width="1" />
    </pattern>
    ${blockTextureDef(pose)}
  </defs>

  <!-- Crisp light editorial card background with Tetris grid -->
  <rect x="10" y="10" width="380" height="380" rx="14" fill="#ffffff" stroke="#262830" stroke-width="4" />
  <rect x="16" y="16" width="368" height="368" rx="10" fill="url(#grid_${pose.id})" />

  <!-- Accent corner Tetris blocks -->
  <g stroke="#262830" stroke-width="2">
    <rect x="26" y="26" width="14" height="14" fill="${pose.accent}" />
    <rect x="40" y="26" width="14" height="14" fill="${pose.accent}" />
    <rect x="26" y="40" width="14" height="14" fill="${pose.accentLight}" />
    <rect x="346" y="346" width="14" height="14" fill="#f6c927" />
    <rect x="360" y="346" width="14" height="14" fill="#f6c927" />
    <rect x="360" y="360" width="14" height="14" fill="#f59223" />
  </g>
  ${renderCharacterFigure(pose, legColor)}
</svg>
`;
}

function generateCharacterSvg(pose: PoseSpec, legColor = "#e43d30"): string {
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 400" width="400" height="400">
  <defs>
    ${blockTextureDef(pose)}
  </defs>
  ${renderCharacterFigure(pose, legColor)}
</svg>
`;
}

function buildWallSilhouette(
  pose: PoseSpec,
  expand: number,
  color: string,
): string {
  const baseLimbW = 44;
  const baseTorsoW = 20;
  const baseHeadR = HEAD_RADIUS + 11; // 35
  const neckW = 36;
  const neckTop = HEAD_CENTER.y;
  const neckH = SHOULDER_L.y - HEAD_CENTER.y + 12;

  const limbW = baseLimbW + expand * 2;
  const torsoW = baseTorsoW + expand * 2;
  const headStrokeAttr = expand > 0
    ? `stroke="${color}" stroke-width="${expand * 2}"`
    : `stroke="none"`;

  return `
    <g fill="${color}" stroke="${color}" stroke-linecap="square" stroke-linejoin="miter">
      <rect x="${HEAD_CENTER.x - baseHeadR}" y="${HEAD_CENTER.y - baseHeadR}" width="${baseHeadR * 2}" height="${baseHeadR * 2}" rx="4" ${headStrokeAttr} />
      <rect x="${HEAD_CENTER.x - neckW / 2}" y="${neckTop}" width="${neckW}" height="${neckH}" ${headStrokeAttr} />
      <path d="${torsoPath()}" stroke-width="${torsoW}" />
      <path d="${limbPath(pose.leftArm)}" fill="none" stroke-width="${limbW}" />
      <path d="${limbPath(pose.rightArm)}" fill="none" stroke-width="${limbW}" />
      <path d="${limbPath(pose.leftLeg)}" fill="none" stroke-width="${limbW}" />
      <path d="${limbPath(pose.rightLeg)}" fill="none" stroke-width="${limbW}" />
    </g>
  `;
}

function generateWallSvg(pose: PoseSpec): string {
  const transform = "translate(96, 26) scale(1.12)";
  const accentOutlineWidth = 7; // uniform colored outline width around cutout
  const inkOutlineWidth = 3; // uniform crisp dark-ink outer border

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 480" width="640" height="480">
  <defs>
    <!-- Architectural light Tetris brick grid -->
    <pattern id="brickGrid_${pose.id}" width="32" height="32" patternUnits="userSpaceOnUse">
      <rect width="32" height="32" fill="#eef2f7" />
      <rect x="0" y="0" width="32" height="32" fill="none" stroke="#cbd5e1" stroke-width="1.5" />
      <rect x="2" y="2" width="28" height="4" fill="#ffffff" fill-opacity="0.7" />
    </pattern>

    <!-- Clip wall interior to rounded panel bounds -->
    <clipPath id="wallClip_${pose.id}">
      <rect x="8" y="8" width="624" height="464" rx="14" />
    </clipPath>

    <!-- Cutout mask in full userSpaceOnUse coordinates so strokes are never clipped -->
    <mask id="cutoutMask_${pose.id}" maskUnits="userSpaceOnUse" x="0" y="0" width="640" height="480">
      <rect x="0" y="0" width="640" height="480" fill="#ffffff" />
      <g transform="${transform}">
        ${buildWallSilhouette(pose, 0, "#000000")}
      </g>
    </mask>
  </defs>

  <!-- Bright retro Tetris wall panel with actual transparent cutout hole -->
  <g mask="url(#cutoutMask_${pose.id})" clip-path="url(#wallClip_${pose.id})">
    <rect x="8" y="8" width="624" height="464" rx="14" fill="url(#brickGrid_${pose.id})" />

    <!-- Colored Tetris accent border stripes -->
    <rect x="8" y="8" width="624" height="20" fill="${pose.accent}" />
    <rect x="8" y="452" width="624" height="20" fill="${pose.accent}" />

    <!-- Decorative mini tetromino bricks on wall corners -->
    <g stroke="#262830" stroke-width="2">
      <rect x="24" y="40" width="16" height="16" fill="#64b34a" />
      <rect x="40" y="40" width="16" height="16" fill="#64b34a" />
      <rect x="40" y="56" width="16" height="16" fill="#64b34a" />

      <rect x="584" y="40" width="16" height="16" fill="#f59223" />
      <rect x="600" y="40" width="16" height="16" fill="#f59223" />
      <rect x="584" y="56" width="16" height="16" fill="#f59223" />

      <rect x="24" y="420" width="16" height="16" fill="#4d8ee0" />
      <rect x="40" y="420" width="16" height="16" fill="#4d8ee0" />
      <rect x="56" y="420" width="16" height="16" fill="#4d8ee0" />

      <rect x="568" y="420" width="16" height="16" fill="#e43d30" />
      <rect x="584" y="420" width="16" height="16" fill="#e43d30" />
      <rect x="600" y="420" width="16" height="16" fill="#e43d30" />
    </g>

    <!-- Uniform fixed-width colored outline + crisp dark-ink edge around the cutout -->
    <g transform="${transform}">
      ${buildWallSilhouette(pose, accentOutlineWidth + inkOutlineWidth, "#262830")}
      ${buildWallSilhouette(pose, accentOutlineWidth, pose.accent)}
    </g>
  </g>

  <!-- Crisp dark ink frame -->
  <rect x="8" y="8" width="624" height="464" rx="14" fill="none" stroke="#262830" stroke-width="8" />

  <!-- Retro pixel nameplate banner -->
  <g>
    <rect x="184" y="14" width="272" height="34" rx="6" fill="#262830" />
    <rect x="180" y="10" width="272" height="34" rx="6" fill="#ffffff" stroke="#262830" stroke-width="3" />
    <rect x="186" y="16" width="12" height="22" rx="2" fill="${pose.accent}" />
    <text x="322" y="33" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="800" letter-spacing="1.5" fill="#262830">${pose.label}</text>
  </g>
</svg>
`;
}

async function main() {
  const spritesDir = "web/public/sprites";
  const posesDir = `${spritesDir}/poses`;
  const wallsDir = `${spritesDir}/walls`;
  const charsDir = `${spritesDir}/characters`;
  await Deno.mkdir(posesDir, { recursive: true });
  await Deno.mkdir(wallsDir, { recursive: true });
  await Deno.mkdir(charsDir, { recursive: true });

  await Deno.writeTextFile(`${spritesDir}/mascot.svg`, generateMascotSvg());
  console.log(`Generated ${spritesDir}/mascot.svg`);

  for (const pose of POSES) {
    const posePath = `${posesDir}/${pose.id}.svg`;
    const wallPath = `${wallsDir}/${pose.id}_wall.svg`;
    const charPath = `${charsDir}/${pose.id}.svg`;
    await Deno.writeTextFile(posePath, generatePoseSvg(pose));
    await Deno.writeTextFile(wallPath, generateWallSvg(pose));
    await Deno.writeTextFile(charPath, generateCharacterSvg(pose));
    console.log(`Generated ${posePath}, ${wallPath}, and ${charPath}`);
  }

  const unknownPosePath = `${posesDir}/unknown.svg`;
  const unknownCharPath = `${charsDir}/unknown.svg`;
  await Deno.writeTextFile(
    unknownPosePath,
    generatePoseSvg(UNKNOWN_POSE_SPEC, "#475569"),
  );
  await Deno.writeTextFile(
    unknownCharPath,
    generateCharacterSvg(UNKNOWN_POSE_SPEC, "#475569"),
  );
  console.log(`Generated ${unknownPosePath} and ${unknownCharPath}`);
}

if (import.meta.main) {
  await main();
}
