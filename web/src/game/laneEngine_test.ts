import { assert, assertEquals, assertNotEquals } from "@std/assert";
import { ACTIVE_POSES, UNKNOWN_LABEL } from "../poses.ts";
import { DuoController } from "./duoController.ts";
import {
  BASE_WALL_DURATION_SEC,
  computeNextSpeedOnPass,
  computeSpeedOnMiss,
  computeWallDuration,
  GameLane,
  HOLD_REQUIRED_SEC,
  MAX_LIVES,
} from "./laneEngine.ts";
import type { ModelLabel, PosePrediction } from "../types.ts";

function pred(label: ModelLabel, confidence = 0.95): PosePrediction {
  return {
    topLabel: label,
    topConfidence: confidence,
    probabilities: { [label]: confidence },
  };
}

function stepLane(
  lane: GameLane,
  totalSec: number,
  stepSec: number,
  predictionFn: () => PosePrediction,
) {
  const steps = Math.round(totalSec / stepSec);
  const events = [];
  for (let i = 0; i < steps; i++) {
    const ev = lane.update(stepSec, predictionFn());
    if (ev) events.push(ev);
  }
  return events;
}

Deno.test("GameLane initializes with 3 lives, streak 0, and never spawns unknown", () => {
  const seen = new Set<string>();
  for (let i = 0; i < 60; i++) {
    const lane = new GameLane({ playerId: "p1", playerName: "P1" });
    assertEquals(lane.state.lives, MAX_LIVES);
    assertEquals(lane.state.streak, 0);
    assertNotEquals(lane.state.wall.targetPose, UNKNOWN_LABEL);
    assert(ACTIVE_POSES.includes(lane.state.wall.targetPose));
    seen.add(lane.state.wall.targetPose);
  }
  assertEquals(seen.size, ACTIVE_POSES.length);
});

Deno.test("Holding target pose < 1.5s does not skip early; >= 1.5s skips early and increases speed", () => {
  const lane = new GameLane({
    playerId: "p1",
    playerName: "P1",
    rng: () => 0.1,
  });
  const firstPose = lane.state.wall.targetPose;
  const firstDuration = lane.state.wall.duration;
  assertEquals(firstDuration, BASE_WALL_DURATION_SEC);

  // Hold 1.0s (< 1.5s) then switch to unknown beyond flicker grace (0.25s)
  stepLane(lane, 1.0, 0.05, () => pred(firstPose, 0.9));
  assertEquals(lane.state.wallsCleared, 0);
  stepLane(lane, 0.25, 0.05, () => pred(UNKNOWN_LABEL, 0.99));
  assertEquals(lane.state.wall.holdElapsed, 0);
  assertEquals(lane.state.wallsCleared, 0);

  // Now hold valid pose for >= 1.5s before wall reaches 1.0 -> skips early
  const events = stepLane(
    lane,
    HOLD_REQUIRED_SEC + 0.05,
    0.05,
    () => pred(firstPose, 0.92),
  );
  assertEquals(events.length, 1);
  assertEquals(events[0].type, "pass");
  assertEquals(lane.state.streak, 1);
  assertEquals(lane.state.wallsCleared, 1);
  assert(lane.state.speedMultiplier > 1);

  // Let passing animation finish so next wall spawns
  stepLane(lane, 0.5, 0.05, () => pred(UNKNOWN_LABEL, 0.9));
  assert(
    lane.state.wall.duration < firstDuration,
    "Next wall should move faster as streak increases",
  );
});

Deno.test("Holding target pose at the moment of wall impact passes even if held < 1.5s", () => {
  const lane = new GameLane({
    playerId: "p1",
    playerName: "P1",
    rng: () => 0.2,
  });
  const targetPose = lane.state.wall.targetPose;

  // Send unknown until just before wall arrival (5.7s of 6.0s)
  stepLane(lane, 5.7, 0.05, () => pred(UNKNOWN_LABEL, 0.95));
  assertEquals(lane.state.wallsCleared, 0);
  assertEquals(lane.state.lives, MAX_LIVES);

  // Hold correct pose for the final 0.35s across impact (progress >= 1.0)
  const events = stepLane(lane, 0.4, 0.05, () => pred(targetPose, 0.92));
  assertEquals(events.length, 1);
  assertEquals(events[0].type, "pass");
  assertEquals(lane.state.wallsCleared, 1);
  assertEquals(lane.state.lives, MAX_LIVES);
});

Deno.test("Missing wall decrements lives and resets streak, 3 misses trigger gameOver", () => {
  const lane = new GameLane({
    playerId: "p1",
    playerName: "P1",
    rng: () => 0.25,
  });

  // Build streak of 1 first
  stepLane(lane, HOLD_REQUIRED_SEC + 0.05, 0.05, () => pred(lane.state.wall.targetPose, 0.95));
  assertEquals(lane.state.streak, 1);
  stepLane(lane, 0.5, 0.05, () => pred(UNKNOWN_LABEL, 0.9));

  // Miss 3 walls in a row by sending unknown
  for (let miss = 1; miss <= 3; miss++) {
    let hitEvent = null;
    for (let step = 0; step < 200; step++) {
      const ev = lane.update(0.05, pred(UNKNOWN_LABEL, 0.95));
      if (ev) {
        hitEvent = ev;
        break;
      }
    }
    assert(hitEvent !== null, `Expected hit/eliminated event on miss #${miss}`);
    assertEquals(lane.state.streak, 0);
    assertEquals(lane.state.lives, 3 - miss);

    if (miss < 3) {
      assertEquals(hitEvent.type, "hit");
      assertEquals(lane.state.gameOver, false);
      // Advance past impact animation
      stepLane(lane, 0.85, 0.05, () => pred(UNKNOWN_LABEL, 0.95));
    } else {
      assertEquals(hitEvent.type, "eliminated");
      assertEquals(lane.state.gameOver, true);
    }
  }
});

Deno.test("DuoController declares winner immediately when one player loses all 3 hearts first", () => {
  const duo = new DuoController({ rng: () => 0.3 });
  assertEquals(duo.left.state.wall.targetPose, duo.right.state.wall.targetPose);

  // Left player always sends unknown (loses); Right player always matches its wall
  let safetyTicks = 0;
  while (!duo.finished && safetyTicks < 1000) {
    const rightPose = duo.right.state.wall.targetPose;
    duo.update(0.05, pred(UNKNOWN_LABEL, 0.95), pred(rightPose, 0.95));
    safetyTicks++;
  }

  assertEquals(duo.finished, true);
  assertEquals(duo.left.state.gameOver, true);
  assertEquals(duo.right.state.gameOver, false);
  assertEquals(duo.winner, "right");
});

Deno.test("Speed scales uncapped past 3.0x and drops by 30% (min 1.0x) when streak is lost", () => {
  // Uncapped wall duration past 3.0x (previously clamped at 2.0s)
  assertEquals(computeWallDuration(4.0), BASE_WALL_DURATION_SEC / 4.0); // 1.5s
  assertEquals(computeWallDuration(6.0), BASE_WALL_DURATION_SEC / 6.0); // 1.0s
  assertEquals(computeSpeedOnMiss(4.0), 2.8);
  assertEquals(computeSpeedOnMiss(1.14), 1.0); // floored at 1.00x
  assertEquals(computeNextSpeedOnPass(2.8), 2.94);

  const lane = new GameLane({
    playerId: "p1",
    playerName: "P1",
    rng: () => 0.15,
  });

  // Pass 22 walls -> speedMultiplier = 1 + 22 * 0.14 = 4.08x (> 3.0x)
  for (let i = 0; i < 22; i++) {
    const pose = lane.state.wall.targetPose;
    let passed = false;
    for (let s = 0; s < 200; s++) {
      const ev = lane.update(0.05, pred(pose, 0.95));
      if (ev?.type === "pass") {
        passed = true;
        break;
      }
    }
    assert(passed, `Expected pass on wall #${i + 1}`);
    stepLane(lane, 0.5, 0.05, () => pred(UNKNOWN_LABEL, 0.9));
  }

  assertEquals(lane.state.speedMultiplier, 4.08);
  assert(
    lane.state.wall.duration < 1.5,
    `Expected wall duration < 1.5s at 4.08x, got ${lane.state.wall.duration}`,
  );

  // Miss 1 wall -> streak resets to 0, speed drops by 30% (4.08 * 0.7 = 2.86)
  let hit = false;
  for (let s = 0; s < 100; s++) {
    const ev = lane.update(0.05, pred(UNKNOWN_LABEL, 0.95));
    if (ev?.type === "hit") {
      hit = true;
      break;
    }
  }
  assert(hit);
  assertEquals(lane.state.streak, 0);
  assertEquals(lane.state.speedMultiplier, 2.86);

  // Next wall spawns using the reduced 2.86x speed (not 1.0x)
  stepLane(lane, 0.85, 0.05, () => pred(UNKNOWN_LABEL, 0.95));
  assertEquals(lane.state.wall.duration, BASE_WALL_DURATION_SEC / 2.86);
});
