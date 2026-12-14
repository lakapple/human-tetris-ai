interface LeaderboardEntry {
  id: string;
  playerName: string;
  score: number;
  wallsCleared: number;
  bestStreak: number;
  createdAt: string;
}

interface LeaderboardSubmission {
  playerName?: unknown;
  score?: unknown;
  wallsCleared?: unknown;
  bestStreak?: unknown;
}

const DEFAULT_PLAYER_NAME = "Người Chơi";
const MAX_PLAYER_NAME_LENGTH = 24;
const DEFAULT_TOP_LIMIT = 10;
const MAX_STORED_ENTRIES = 500;
const REDIS_KEY = "human-tetris:leaderboard:v1";

// Fallback in-memory store when Upstash Redis env vars are not configured yet.
let memoryEntries: LeaderboardEntry[] = [];

function getRedisConfig(): { url: string; token: string } | null {
  const url =
    process.env.UPSTASH_REDIS_REST_URL ?? process.env.KV_REST_API_URL;
  const token =
    process.env.UPSTASH_REDIS_REST_TOKEN ?? process.env.KV_REST_API_TOKEN;
  if (!url || !token) return null;
  return { url: url.replace(/\/+$/, ""), token };
}

function sanitizePlayerName(raw: unknown): string {
  if (typeof raw !== "string") return DEFAULT_PLAYER_NAME;
  const normalized = raw.replace(/\s+/g, " ").trim();
  if (!normalized) return DEFAULT_PLAYER_NAME;
  return normalized.slice(0, MAX_PLAYER_NAME_LENGTH);
}

function toNonNegativeInt(value: unknown): number {
  const num = Number(value);
  if (!Number.isFinite(num) || num < 0) return 0;
  return Math.floor(num);
}

function compareEntries(a: LeaderboardEntry, b: LeaderboardEntry): number {
  if (b.score !== a.score) return b.score - a.score;
  if (b.wallsCleared !== a.wallsCleared) return b.wallsCleared - a.wallsCleared;
  if (b.bestStreak !== a.bestStreak) return b.bestStreak - a.bestStreak;
  return a.createdAt.localeCompare(b.createdAt);
}

async function loadEntries(): Promise<{
  entries: LeaderboardEntry[];
  storage: "upstash-redis" | "memory";
}> {
  const redis = getRedisConfig();
  if (!redis) {
    return { entries: [...memoryEntries], storage: "memory" };
  }

  const res = await fetch(
    `${redis.url}/get/${encodeURIComponent(REDIS_KEY)}`,
    {
      headers: { Authorization: `Bearer ${redis.token}` },
      cache: "no-store",
    },
  );
  if (!res.ok) {
    throw new Error(`Redis GET failed with status ${res.status}`);
  }
  const payload = (await res.json()) as { result?: string | null };
  if (!payload.result) {
    return { entries: [], storage: "upstash-redis" };
  }
  const parsed = JSON.parse(payload.result);
  const entries = Array.isArray(parsed)
    ? (parsed as LeaderboardEntry[]).sort(compareEntries)
    : [];
  return { entries, storage: "upstash-redis" };
}

async function saveEntries(
  entries: LeaderboardEntry[],
): Promise<"upstash-redis" | "memory"> {
  const trimmed = entries.slice(0, MAX_STORED_ENTRIES);
  const redis = getRedisConfig();
  if (!redis) {
    memoryEntries = trimmed;
    return "memory";
  }

  const res = await fetch(`${redis.url}`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${redis.token}`,
      "content-type": "application/json",
    },
    body: JSON.stringify(["SET", REDIS_KEY, JSON.stringify(trimmed)]),
  });
  if (!res.ok) {
    throw new Error(`Redis SET failed with status ${res.status}`);
  }
  return "upstash-redis";
}

function jsonResponse(
  data: unknown,
  status = 200,
  storage?: "upstash-redis" | "memory",
): Response {
  const headers: Record<string, string> = {
    "content-type": "application/json; charset=utf-8",
    "cache-control": "no-store, must-revalidate",
  };
  if (storage) {
    headers["x-leaderboard-storage"] = storage;
  }
  return new Response(JSON.stringify(data), { status, headers });
}

export async function GET(): Promise<Response> {
  try {
    const { entries, storage } = await loadEntries();
    return jsonResponse(
      {
        entries: entries.slice(0, DEFAULT_TOP_LIMIT),
        totalPlayers: entries.length,
      },
      200,
      storage,
    );
  } catch (err) {
    console.error("Failed to load leaderboard:", err);
    return jsonResponse({ error: "Failed to load leaderboard" }, 500);
  }
}

export async function POST(request: Request): Promise<Response> {
  try {
    const body = (await request.json()) as LeaderboardSubmission;
    const { entries } = await loadEntries();

    const entry: LeaderboardEntry = {
      id: crypto.randomUUID(),
      playerName: sanitizePlayerName(body.playerName),
      score: toNonNegativeInt(body.score),
      wallsCleared: toNonNegativeInt(body.wallsCleared),
      bestStreak: toNonNegativeInt(body.bestStreak),
      createdAt: new Date().toISOString(),
    };

    const sorted = [...entries, entry].sort(compareEntries);
    const rank = sorted.findIndex((item) => item.id === entry.id) + 1;
    const storage = await saveEntries(sorted);

    return jsonResponse(
      {
        entry,
        rank,
        totalPlayers: sorted.length,
        top: sorted.slice(0, DEFAULT_TOP_LIMIT),
      },
      201,
      storage,
    );
  } catch (err) {
    console.error("Failed to record leaderboard entry:", err);
    return jsonResponse({ error: "Invalid leaderboard payload" }, 400);
  }
}
