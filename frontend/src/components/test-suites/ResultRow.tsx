// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// One simulated conversation: who it was, its outcome, why, and each check. A call opens to its recording.
import { useState } from "react";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import type { Result } from "../../lib/testSuites";
import { CheckList, whyResult } from "./CheckList";
import { ResultPill } from "./status";
import { VoiceAudioPlayer } from "./VoiceAudioPlayer";
import { voicePlayerProps } from "./voiceResult";
import { WhoChips } from "./WhoChips";

export function ResultRow({ result, repeated }: { result: Result; repeated: boolean }) {
  const reason = whyResult(result);
  const voice = result.metrics.voice;
  const [open, setOpen] = useState(false);
  const failed = result.status === "fail" ? result.checks.find((c) => c.status === "fail" && c.verdict_role !== "observational") : undefined;
  const tones = voice && (voice.offline || voice.providers.caller_tts?.provider === "local-stub");
  return (
    <li data-testid="result-row" data-status={result.status} className="border-b border-line px-4 py-3 last:border-b-0">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <ResultPill status={result.status} />
        <span className="text-[13px]">{repeated ? `Repeat ${result.repeat}` : "Conversation"}</span>
        <WhoChips persona={result.persona_name} profile={result.profile_name} />
        <span className="flex-1" />
        {voice && (
          <Button variant="outline" size="sm" aria-expanded={open} onClick={() => setOpen(!open)}>
            {open ? "Hide call" : "Show call"}
          </Button>
        )}
        {result.call_log_id !== null && (
          <Link to={`/calls/${result.call_log_id}`} className="text-[12.5px] font-medium text-link hover:underline">
            Open conversation
          </Link>
        )}
      </div>
      {reason && <p className="mt-1 break-words text-[12.5px] text-muted-foreground">{reason}</p>}
      {tones && <p className="mt-1 text-[12.5px] text-muted-foreground">Offline voice: the recording holds marker tones, not speech.</p>}
      {voice && !open && failed && <p className="mt-1 break-words text-[12.5px]">Failed: {failed.name ?? failed.text}</p>}
      {voice && open && (
        <div className="mt-3">
          <VoiceAudioPlayer {...voicePlayerProps(voice, result.checks)} />
        </div>
      )}
      {!voice && <CheckList checks={result.checks} />}
    </li>
  );
}
