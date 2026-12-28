// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// A voice result as VoiceAudioPlayer takes it.
import type { ComponentProps } from "react";
import type { Check, Result } from "../../lib/testSuites";
import type { VoiceAudioPlayer } from "./VoiceAudioPlayer";

export function voicePlayerProps(voice: NonNullable<Result["metrics"]["voice"]>, checks: Check[]): ComponentProps<typeof VoiceAudioPlayer> {
  return {
    src: voice.audio_url,
    duration_ms: voice.duration_ms,
    turns: voice.turns,
    markers: voice.markers,
    checks: checks.map((c) => ({
      check: c.check ?? c.kind,
      name: c.name ?? c.text ?? c.kind,
      layer: c.layer ?? 3,
      verdict_role: c.verdict_role ?? "deciding",
      // a check that could not be run, or decides nothing, is neither a pass nor a fail
      status: c.status === "pass" || c.status === "fail" ? c.status : "inconclusive",
      passed: c.status === "pass" ? true : c.status === "fail" ? false : null,
      detail: c.explanation,
      measured: c.measured,
      threshold: c.threshold,
    })),
  };
}
