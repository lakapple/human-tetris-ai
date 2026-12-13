import { assertEquals } from "@std/assert";
import {
  DEFAULT_PLAYER_NAME,
  type LeaderboardEntry,
  MAX_PLAYER_NAME_LENGTH,
  recordLeaderboardEntry,
  sanitizePlayerName,
} from "./leaderboard.ts";

Deno.test("sanitizePlayerName trims whitespace, falls back on empty, and caps length", () => {
  assertEquals(sanitizePlayerName("   "), DEFAULT_PLAYER_NAME);
  assertEquals(sanitizePlayerName(null), DEFAULT_PLAYER_NAME);
  assertEquals(sanitizePlayerName("  Minh   Anh  "), "Minh Anh");
  const longName = "A".repeat(40);
  assertEquals(sanitizePlayerName(longName).length, MAX_PLAYER_NAME_LENGTH);
});

Deno.test("recordLeaderboardEntry sorts by score, wallsCleared, bestStreak, then createdAt", () => {
  let entries = recordLeaderboardEntry([], {
    playerName: "Alice",
    score: 500,
    wallsCleared: 4,
    bestStreak: 3,
  }, { id: "1", createdAt: "2026-01-01T00:00:01.000Z" }).entries;

  entries = recordLeaderboardEntry(entries, {
    playerName: "Bob",
    score: 800,
    wallsCleared: 6,
    bestStreak: 5,
  }, { id: "2", createdAt: "2026-01-01T00:00:02.000Z" }).entries;

  const tieRes = recordLeaderboardEntry(entries, {
    playerName: "Charlie",
    score: 500,
    wallsCleared: 5,
    bestStreak: 2,
  }, { id: "3", createdAt: "2026-01-01T00:00:03.000Z" });

  assertEquals(tieRes.response.rank, 2);
  assertEquals(tieRes.response.totalPlayers, 3);
  assertEquals(tieRes.response.top.map((e) => e.playerName), ["Bob", "Charlie", "Alice"]);
});

Deno.test("recordLeaderboardEntry returns exact rank even when outside top limit", () => {
  let entries: LeaderboardEntry[] = [];
  for (let i = 1; i <= 5; i++) {
    entries = recordLeaderboardEntry(entries, {
      playerName: `Player ${i}`,
      score: i * 100,
      wallsCleared: i,
      bestStreak: i,
    }, { id: `p${i}`, createdAt: `2026-01-01T00:00:0${i}.000Z` }).entries;
  }

  const lowRes = recordLeaderboardEntry(entries, {
    playerName: "Newbie",
    score: 50,
    wallsCleared: 0,
    bestStreak: 0,
  }, { id: "newbie", createdAt: "2026-01-01T00:00:09.000Z", topLimit: 3 });

  assertEquals(lowRes.response.rank, 6);
  assertEquals(lowRes.response.totalPlayers, 6);
  assertEquals(lowRes.response.top.length, 3);
  assertEquals(lowRes.response.top[0].playerName, "Player 5");
});
