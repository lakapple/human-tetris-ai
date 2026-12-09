import type { InferenceBackend } from "../types.ts";

// deno-lint-ignore no-explicit-any
export function getTf(): any {
  // deno-lint-ignore no-explicit-any
  const tf = (globalThis as any).tf;
  if (!tf) {
    throw new Error("TensorFlow.js chưa được tải trên trình duyệt.");
  }
  return tf;
}

// deno-lint-ignore no-explicit-any
export function getPoseNet(): any {
  // deno-lint-ignore no-explicit-any
  const posenet = (globalThis as any).posenet;
  if (!posenet) {
    throw new Error("PoseNet chưa được tải trên trình duyệt.");
  }
  return posenet;
}

export async function initInferenceBackend(
  preferredOrder: InferenceBackend[] = ["webgpu", "webgl", "cpu"],
): Promise<InferenceBackend> {
  const tf = getTf();

  for (const backend of preferredOrder) {
    if (backend === "webgpu") {
      // Check navigator.gpu availability before attempting WebGPU backend
      // deno-lint-ignore no-explicit-any
      const nav = navigator as any;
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
        return tf.getBackend() as InferenceBackend;
      }
    } catch {
      // Try next backend
    }
  }

  await tf.ready();
  return (tf.getBackend() as InferenceBackend) ?? "cpu";
}
