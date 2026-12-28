// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// A voice result as the player takes it. Run: pnpm -C frontend test
import assert from "node:assert/strict";
import { test } from "node:test";
import { voicePlayerProps } from "../src/components/test-suites/voiceResult.ts";

test("a check that could not be run, or decides nothing, reads as neither a pass nor a fail", () => {
  const voice = { mode: "local_simulated_voice", offline: true, duration_ms: 10, audio_url: null, turns: [], markers: [], dtmf_digits: "", response_ms: [], providers: {} };
  const { checks } = voicePlayerProps(voice, [
    { kind: "tool", status: "error", explanation: "no outcome", check: "tool_called", name: "find", layer: 1, verdict_role: "deciding" },
    { kind: "audio", status: "not_applicable", explanation: "fine", check: "tone", name: "tone", layer: 4, verdict_role: "observational" },
    { kind: "statement", status: "fail", explanation: "not said", text: "Told the fee", layer: 3, verdict_role: "deciding" },
  ]);
  assert.deepEqual(
    checks.map((c) => [c.check, c.name, c.status, c.passed, c.detail]),
    [
      ["tool_called", "find", "inconclusive", null, "no outcome"],
      ["tone", "tone", "inconclusive", null, "fine"],
      ["statement", "Told the fee", "fail", false, "not said"],
    ],
  );
});
