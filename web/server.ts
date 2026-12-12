import { extname, join, resolve } from "@std/path";

const PORT = Number(Deno.env.get("PORT") ?? "8000");
const PUBLIC_ROOT = resolve("web/public");
const MODEL_ROOT = resolve(Deno.env.get("MODEL_DIR") ?? "iterations/iteration_3/model");
const DEBUG_MODE = Deno.env.get("DEBUG") === "1" || Deno.env.get("DEBUG") === "true";
console.log(`Serving model from: ${MODEL_ROOT} (debug=${DEBUG_MODE})`);

const MIME_TYPES: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml; charset=utf-8",
  ".bin": "application/octet-stream",
  ".png": "image/png",
  ".jpg": "image/jpeg",
};

function safeResolve(root: string, relPath: string): string | null {
  const cleaned = relPath.replace(/^\/+/, "");
  const full = resolve(join(root, cleaned));
  if (full !== root && !full.startsWith(root + "/")) {
    return null;
  }
  return full;
}

async function serveFile(filePath: string): Promise<Response> {
  try {
    const stat = await Deno.stat(filePath);
    if (!stat.isFile) {
      return new Response("Not Found", { status: 404 });
    }
    const bytes = await Deno.readFile(filePath);
    const ext = extname(filePath).toLowerCase();
    const contentType = MIME_TYPES[ext] ?? "application/octet-stream";
    return new Response(bytes, {
      status: 200,
      headers: {
        "content-type": contentType,
        "cache-control": "no-store, must-revalidate",
      },
    });
  } catch (err) {
    if (err instanceof Deno.errors.NotFound) {
      return new Response("Not Found", { status: 404 });
    }
    return new Response("Internal Server Error", { status: 500 });
  }
}

Deno.serve({ port: PORT }, async (req: Request): Promise<Response> => {
  const url = new URL(req.url);
  let pathname = decodeURIComponent(url.pathname);

  if (pathname === "/api/config") {
    return new Response(JSON.stringify({ debug: DEBUG_MODE }), {
      status: 200,
      headers: {
        "content-type": "application/json; charset=utf-8",
        "cache-control": "no-store, must-revalidate",
      },
    });
  }

  if (pathname.startsWith("/model/")) {
    const modelRel = pathname.slice("/model/".length);
    const target = safeResolve(MODEL_ROOT, modelRel);
    if (!target) return new Response("Forbidden", { status: 403 });
    return await serveFile(target);
  }

  if (pathname === "/") {
    pathname = "/index.html";
  }

  const target = safeResolve(PUBLIC_ROOT, pathname);
  if (!target) return new Response("Forbidden", { status: 403 });
  return await serveFile(target);
});
