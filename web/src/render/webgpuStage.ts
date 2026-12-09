import { ALL_MODEL_LABELS, POSE_META } from "../poses.ts";
import { HOLD_REQUIRED_SEC } from "../game/laneEngine.ts";
import type { ActivePoseId, LaneState, ModelLabel, StageRenderer } from "../types.ts";
import type { LoadedSpriteSet } from "./spriteLoader.ts";
import { computeStageLayout } from "./stageGeometry.ts";

// Minimal WebGPU interfaces so Deno type-checking succeeds without external @webgpu/types
interface GPUCanvasContextLike {
  configure(config: Record<string, unknown>): void;
  getCurrentTexture(): GPUTextureLike;
}

interface GPUTextureLike {
  width: number;
  height: number;
  createView(): unknown;
  destroy(): void;
}

interface GPUDeviceLike {
  createShaderModule(desc: { code: string }): unknown;
  createRenderPipeline(desc: Record<string, unknown>): unknown;
  createSampler(desc: Record<string, unknown>): unknown;
  createBuffer(desc: Record<string, unknown>): GPUBufferLike;
  createTexture(desc: Record<string, unknown>): GPUTextureLike;
  createBindGroup(desc: Record<string, unknown>): unknown;
  createCommandEncoder(): GPUCommandEncoderLike;
  queue: {
    writeBuffer(buffer: GPUBufferLike, offset: number, data: BufferSource): void;
    copyExternalImageToTexture(
      source: { source: HTMLCanvasElement; flipY?: boolean },
      destination: { texture: GPUTextureLike },
      copySize: [number, number],
    ): void;
    submit(cmds: unknown[]): void;
  };
  destroy(): void;
}

interface GPUBufferLike {
  destroy(): void;
}

interface GPUCommandEncoderLike {
  beginRenderPass(desc: Record<string, unknown>): GPURenderPassEncoderLike;
  finish(): unknown;
}

interface GPURenderPassEncoderLike {
  setPipeline(pipeline: unknown): void;
  setBindGroup(index: number, bindGroup: unknown): void;
  draw(vertexCount: number): void;
  end(): void;
}

const TUNNEL_WGSL = /* wgsl */ `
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
`;

const QUAD_WGSL = /* wgsl */ `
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
`;

const GPUBufferUsageFlags = {
  UNIFORM: 0x0040,
  COPY_DST: 0x0008,
};

const GPUTextureUsageFlags = {
  TEXTURE_BINDING: 0x0004,
  COPY_DST: 0x0002,
  RENDER_ATTACHMENT: 0x0010,
};

export class WebGPUStageRenderer implements StageRenderer {
  public readonly backend = "webgpu" as const;
  private sprites: LoadedSpriteSet;
  private canvas: HTMLCanvasElement | null = null;
  private device: GPUDeviceLike | null = null;
  private context: GPUCanvasContextLike | null = null;
  private tunnelPipeline: unknown = null;
  private quadPipeline: unknown = null;
  private sampler: unknown = null;

  private tunnelUniformBuf: GPUBufferLike | null = null;
  private tunnelBindGroup: unknown = null;

  private charUniformBuf: GPUBufferLike | null = null;
  private charTextures = new Map<ModelLabel, GPUTextureLike>();
  private charBindGroups = new Map<ModelLabel, unknown>();

  private wallUniformBuf: GPUBufferLike | null = null;
  private wallTextures = new Map<ActivePoseId, GPUTextureLike>();
  private wallBindGroups = new Map<ActivePoseId, unknown>();

  constructor(sprites: LoadedSpriteSet) {
    this.sprites = sprites;
  }

  private uploadCanvasTexture(
    device: GPUDeviceLike,
    quadLayout: unknown,
    uniformBuf: GPUBufferLike,
    srcCanvas: HTMLCanvasElement,
  ): { tex: GPUTextureLike; bg: unknown } {
    const tex = device.createTexture({
      size: [srcCanvas.width, srcCanvas.height, 1],
      format: "rgba8unorm",
      usage:
        GPUTextureUsageFlags.TEXTURE_BINDING |
        GPUTextureUsageFlags.COPY_DST |
        GPUTextureUsageFlags.RENDER_ATTACHMENT,
    });
    device.queue.copyExternalImageToTexture(
      { source: srcCanvas },
      { texture: tex },
      [srcCanvas.width, srcCanvas.height],
    );
    const bg = device.createBindGroup({
      layout: quadLayout,
      entries: [
        { binding: 0, resource: { buffer: uniformBuf } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: tex.createView() },
      ],
    });
    return { tex, bg };
  }

  public async init(canvas: HTMLCanvasElement): Promise<boolean> {
    // deno-lint-ignore no-explicit-any
    const nav = navigator as any;
    if (!nav.gpu) return false;

    try {
      const adapter = await nav.gpu.requestAdapter();
      if (!adapter) return false;

      const device = (await adapter.requestDevice()) as GPUDeviceLike;
      const context = canvas.getContext("webgpu") as unknown as GPUCanvasContextLike | null;
      if (!context) return false;

      const format = nav.gpu.getPreferredCanvasFormat
        ? nav.gpu.getPreferredCanvasFormat()
        : "bgra8unorm";

      context.configure({
        device,
        format,
        alphaMode: "premultiplied",
      });

      this.canvas = canvas;
      this.device = device;
      this.context = context;

      const tunnelMod = device.createShaderModule({ code: TUNNEL_WGSL });
      const quadMod = device.createShaderModule({ code: QUAD_WGSL });

      this.tunnelPipeline = device.createRenderPipeline({
        layout: "auto",
        vertex: { module: tunnelMod, entryPoint: "vsMain" },
        fragment: {
          module: tunnelMod,
          entryPoint: "fsMain",
          targets: [{ format }],
        },
        primitive: { topology: "triangle-list" },
      });

      this.quadPipeline = device.createRenderPipeline({
        layout: "auto",
        vertex: { module: quadMod, entryPoint: "vsMain" },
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
                  operation: "add",
                },
                alpha: {
                  srcFactor: "one",
                  dstFactor: "one-minus-src-alpha",
                  operation: "add",
                },
              },
            },
          ],
        },
        primitive: { topology: "triangle-list" },
      });

      this.sampler = device.createSampler({
        magFilter: "linear",
        minFilter: "linear",
      });

      this.tunnelUniformBuf = device.createBuffer({
        size: 32,
        usage: GPUBufferUsageFlags.UNIFORM | GPUBufferUsageFlags.COPY_DST,
      });
      this.tunnelBindGroup = device.createBindGroup({
        layout: (
          this.tunnelPipeline as { getBindGroupLayout(i: number): unknown }
        ).getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: this.tunnelUniformBuf } }],
      });

      this.charUniformBuf = device.createBuffer({
        size: 32,
        usage: GPUBufferUsageFlags.UNIFORM | GPUBufferUsageFlags.COPY_DST,
      });

      this.wallUniformBuf = device.createBuffer({
        size: 32,
        usage: GPUBufferUsageFlags.UNIFORM | GPUBufferUsageFlags.COPY_DST,
      });

      const quadLayout = (
        this.quadPipeline as { getBindGroupLayout(i: number): unknown }
      ).getBindGroupLayout(0);

      for (const poseId of Object.keys(this.sprites.wallCanvases) as ActivePoseId[]) {
        const { tex, bg } = this.uploadCanvasTexture(
          device,
          quadLayout,
          this.wallUniformBuf,
          this.sprites.wallCanvases[poseId],
        );
        this.wallTextures.set(poseId, tex);
        this.wallBindGroups.set(poseId, bg);
      }

      for (const label of ALL_MODEL_LABELS) {
        const charCanvas = this.sprites.characterCanvases[label];
        if (!charCanvas) continue;
        const { tex, bg } = this.uploadCanvasTexture(
          device,
          quadLayout,
          this.charUniformBuf,
          charCanvas,
        );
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

  public render(lane: LaneState, timeSec: number): void {
    if (
      !this.device ||
      !this.context ||
      !this.canvas ||
      this.canvas.width === 0 ||
      this.canvas.height === 0 ||
      !this.tunnelUniformBuf ||
      !this.charUniformBuf ||
      !this.wallUniformBuf
    ) {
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

    this.device.queue.writeBuffer(
      this.tunnelUniformBuf,
      0,
      new Float32Array([
        timeSec,
        lane.speedMultiplier,
        holdRatio,
        flash,
        meta.accentRgb[0],
        meta.accentRgb[1],
        meta.accentRgb[2],
        1.0,
      ]),
    );

    const layout = computeStageLayout(
      lane,
      this.canvas.width,
      this.canvas.height,
      timeSec,
    );

    this.device.queue.writeBuffer(
      this.charUniformBuf,
      0,
      new Float32Array([
        layout.charRect.centerX,
        layout.charRect.centerY,
        layout.charRect.halfW,
        layout.charRect.halfH,
        1.0,
        1.0,
        1.0,
        1.0,
      ]),
    );

    this.device.queue.writeBuffer(
      this.wallUniformBuf,
      0,
      new Float32Array([
        layout.wallRect.centerX,
        layout.wallRect.centerY,
        layout.wallRect.halfW,
        layout.wallRect.halfH,
        layout.wallTint[0],
        layout.wallTint[1],
        layout.wallTint[2],
        layout.wallAlpha,
      ]),
    );

    const view = this.context.getCurrentTexture().createView();
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view,
          clearValue: { r: 0.96, g: 0.97, b: 0.99, a: 1.0 },
          loadOp: "clear",
          storeOp: "store",
        },
      ],
    });

    // 1. Studio perspective corridor
    pass.setPipeline(this.tunnelPipeline);
    pass.setBindGroup(0, this.tunnelBindGroup);
    pass.draw(6);

    const wallBg = this.wallBindGroups.get(wall.targetPose);
    const charBg = this.charBindGroups.get(layout.charLabel);

    pass.setPipeline(this.quadPipeline);

    if (layout.drawWallInFront) {
      // Character passes through the transparent hole as wall sweeps past
      if (charBg) {
        pass.setBindGroup(0, charBg);
        pass.draw(6);
      }
      if (wallBg) {
        pass.setBindGroup(0, wallBg);
        pass.draw(6);
      }
    } else {
      // Wall approaches from upper horizon; character sprite stands in foreground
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
    this.device.queue.submit([encoder.finish()]);
  }

  public dispose(): void {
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
}
