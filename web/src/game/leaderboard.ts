export interface LeaderboardEntry {
  id: string;
  playerName: string;
  score: number;
  wallsCleared: number;
  bestStreak: number;
  createdAt: string;
}

export interface LeaderboardSubmission {
  playerName: string;
  score: number;
  wallsCleared: number;
  bestStreak: number;
}

export interface LeaderboardResponse {
  entry: LeaderboardEntry;
  rank: number;
  totalPlayers: number;
  top: LeaderboardEntry[];
}

export const DEFAULT_PLAYER_NAME = "Người Chơi";
export const MAX_PLAYER_NAME_LENGTH = 24;
export const DEFAULT_TOP_LIMIT = 10;

export function sanitizePlayerName(raw: unknown): string {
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

export function compareLeaderboardEntries(
  a: LeaderboardEntry,
  b: LeaderboardEntry,
): number {
  if (b.score !== a.score) return b.score - a.score;
  if (b.wallsCleared !== a.wallsCleared) return b.wallsCleared - a.wallsCleared;
  if (b.bestStreak !== a.bestStreak) return b.bestStreak - a.bestStreak;
  return a.createdAt.localeCompare(b.createdAt);
}

export function sortLeaderboard(entries: LeaderboardEntry[]): LeaderboardEntry[] {
  return [...entries].sort(compareLeaderboardEntries);
}

export function recordLeaderboardEntry(
  existing: LeaderboardEntry[],
  submission: LeaderboardSubmission,
  options?: { id?: string; createdAt?: string; topLimit?: number },
): { entries: LeaderboardEntry[]; response: LeaderboardResponse } {
  const entry: LeaderboardEntry = {
    id: options?.id ?? crypto.randomUUID(),
    playerName: sanitizePlayerName(submission.playerName),
    score: toNonNegativeInt(submission.score),
    wallsCleared: toNonNegativeInt(submission.wallsCleared),
    bestStreak: toNonNegativeInt(submission.bestStreak),
    createdAt: options?.createdAt ?? new Date().toISOString(),
  };

  const sorted = sortLeaderboard([...existing, entry]);
  const rank = sorted.findIndex((item) => item.id === entry.id) + 1;
  const topLimit = options?.topLimit ?? DEFAULT_TOP_LIMIT;

  return {
    entries: sorted,
    response: {
      entry,
      rank,
      totalPlayers: sorted.length,
      top: sorted.slice(0, topLimit),
    },
  };
}
