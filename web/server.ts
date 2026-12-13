import { dirname, extname, join, resolve } from "@std/path";
import {
  DEFAULT_TOP_LIMIT,
  type LeaderboardEntry,
  type LeaderboardSubmission,
  recordLeaderboardEntry,
  sortLeaderboard,
} from "./src/game/leaderboard.ts";

const PORT = Number(Deno.env.get("PORT") ?? "8000");
const PUBLIC_ROOT = resolve("web/public");
const MODEL_ROOT = resolve(Deno.env.get("MODEL_DIR") ?? "iterations/iteration_3/model");
const LEADERBOARD_FILE = resolve("web/data/leaderboard.json");
const DEBUG_MODE = Deno.env.get("DEBUG") === "1" || Deno.env.get("DEBUG") === "true";
console.log(`Serving model from: ${MODEL_ROOT} (debug=${DEBUG_MODE})`);

let leaderboardEntries: LeaderboardEntry[] = await loadLeaderboard();

async function loadLeaderboard(): Promise<LeaderboardEntry[]> {
  try {
    const raw = await Deno.readTextFile(LEADERBOARD_FILE);
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed)) {
      return sortLeaderboard(parsed as LeaderboardEntry[]);
    }
  } catch (err) {
    if (!(err instanceof Deno.errors.NotFound)) {
      console.warn("Could not load leaderboard file:", err);
    }
  }
  return [];
}

async function saveLeaderboard(entries: LeaderboardEntry[]): Promise<void> {
  try {
    await Deno.mkdir(dirname(LEADERBOARD_FILE), { recursive: true });
    await Deno.writeTextFile(LEADERBOARD_FILE, JSON.stringify(entries, null, 2));
  } catch (err) {
    if (!(err instanceof Deno.errors.PermissionDenied)) {
      console.warn("Could not persist leaderboard file:", err);
    }
  }
}

function jsonResponse(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "content-type": "application/json; charset=utf-8",
      "cache-control": "no-store, must-revalidate",
    },
  });
}

const MIME_TYPES: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml; charset=utf-8",
  ".bin": "application/octet-stream",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".otf": "font/otf",
  ".ttf": "font/ttf",
  ".woff2": "font/woff2",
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
    return jsonResponse({ debug: DEBUG_MODE });
  }

  if (pathname === "/api/leaderboard") {
    if (req.method === "GET") {
      return jsonResponse({
        entries: leaderboardEntries.slice(0, DEFAULT_TOP_LIMIT),
        totalPlayers: leaderboardEntries.length,
      });
    }
    if (req.method === "POST") {
      try {
        const body = (await req.json()) as Partial<LeaderboardSubmission>;
        const { entries, response } = recordLeaderboardEntry(leaderboardEntries, {
          playerName: body.playerName ?? "",
          score: Number(body.score ?? 0),
          wallsCleared: Number(body.wallsCleared ?? 0),
          bestStreak: Number(body.bestStreak ?? 0),
        });
        leaderboardEntries = entries;
        await saveLeaderboard(leaderboardEntries);
        return jsonResponse(response, 201);
      } catch {
        return jsonResponse({ error: "Invalid leaderboard payload" }, 400);
      }
    }
    return jsonResponse({ error: "Method Not Allowed" }, 405);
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
