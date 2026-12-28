// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { Download, Pause, Play } from "lucide-react";
import { type ComponentProps, type RefObject, useCallback, useEffect, useRef, useState } from "react";
import { dropSession } from "../lib/auth";
import { lastTime } from "../lib/callTurns";
import { mmss } from "../lib/format";
import type { TranscriptEntry } from "../lib/types";
import { CallTimeline } from "./CallTimeline";
import { ErrorNote, Spinner, cx } from "./ui";

export interface Player {
  audioRef: RefObject<HTMLAudioElement | null>;
  time: number;
  duration: number;
  playing: boolean;
  ready: boolean;
  seek: (seconds: number, play?: boolean) => void;
  toggle: () => void;
  bind: {
    onLoadedMetadata: () => void;
    onDurationChange: () => void;
    onPlay: () => void;
    onPause: () => void;
    onEnded: () => void;
    onTimeUpdate: () => void;
    onSeeked: () => void;
  };
}

export function usePlayer(): Player {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [ready, setReady] = useState(false);

  const sync = useCallback(() => {
    const a = audioRef.current;
    if (a) setTime(a.currentTime);
  }, []);

  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    const tick = () => {
      sync();
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, sync]);

  const seek = useCallback((seconds: number, play = true) => {
    const a = audioRef.current;
    if (!a) return;
    const max = Number.isFinite(a.duration) ? a.duration : seconds;
    a.currentTime = Math.max(0, Math.min(seconds, Math.max(0, max - 0.05)));
    setTime(a.currentTime);
    if (play) void a.play().catch(() => undefined);
  }, []);

  const toggle = useCallback(() => {
    const a = audioRef.current;
    if (!a) return;
    if (a.paused) void a.play().catch(() => undefined);
    else a.pause();
  }, []);

  const onMeta = useCallback(() => {
    const a = audioRef.current;
    if (!a) return;
    if (Number.isFinite(a.duration)) setDuration(a.duration);
    setReady(true);
  }, []);

  return {
    audioRef,
    time,
    duration,
    playing,
    ready,
    seek,
    toggle,
    bind: {
      onLoadedMetadata: onMeta,
      onDurationChange: onMeta,
      onPlay: () => setPlaying(true),
      onPause: () => setPlaying(false),
      onEnded: () => setPlaying(false),
      onTimeUpdate: sync,
      onSeeked: sync,
    },
  };
}

/** URL of a protected recording for <audio src>. The browser sends the session cookie (same origin) and streams the
 * file with Range requests, so playback starts at once instead of after a full download. */
export function recordingUrl(path: string | null): string | null {
  return path ? `/api/v1${path}` : null;
}

const AUDIO_ERROR = "The recording could not be played.";

/** The <audio> element can't see why a request failed: ask the API once with a one-byte range and read its `detail`. */
async function explainAudioError(src: string): Promise<string> {
  try {
    const resp = await fetch(src, { headers: { Range: "bytes=0-0" } });
    if (resp.status === 401) {
      dropSession();
      return "Your session has ended. Sign in again.";
    }
    if (resp.ok) return `${AUDIO_ERROR} The file may be in a format this browser can't play.`;
    const detail = (await resp.json().catch(() => null))?.detail;
    return typeof detail === "string" && detail ? detail : `${AUDIO_ERROR} (${resp.status})`;
  } catch {
    return `${AUDIO_ERROR} Check your connection and try again.`;
  }
}

/** The recording as one thin bar: play, the time, who spoke when with the failures on it, speed and download. */
export function RecordingPlayer({
  player,
  src,
  transcript,
  fallbackDuration,
  downloadName,
  agentChannel,
  agentChannelSource,
  failures,
  selected,
  onFailure,
  onTurn,
}: {
  player: Player;
  src: string | null;
  transcript: TranscriptEntry[];
  fallbackDuration?: number;
  downloadName?: string;
  /** Which channel of a stereo recording is the agent (the call's metadata.agent_channel); the customer is the other. */
  agentChannel?: "left" | "right";
  /** How agentChannel was chosen: "user", or "auto:speaks_first" or "auto:bare_greeting" when transcription guessed it. */
  agentChannelSource?: string;
} & Pick<ComponentProps<typeof CallTimeline>, "failures" | "selected" | "onFailure" | "onTurn">) {
  const [rate, setRate] = useState(1);
  const [audioError, setAudioError] = useState<string | null>(null);
  useEffect(() => {
    setAudioError(null);
  }, [src]);
  const unavailable = !src || !!audioError;
  const total = Math.max(player.duration || 0, fallbackDuration || 0, lastTime(transcript), 1);

  useEffect(() => {
    if (player.audioRef.current) player.audioRef.current.playbackRate = rate;
  }, [rate, player.audioRef, src]);

  const { seek, playing } = player;
  const seekTo = useCallback((seconds: number) => seek(seconds, playing), [seek, playing]);

  const buffering = !!src && !player.ready && !audioError;
  const iconBtn = "inline-flex h-7 w-7 items-center justify-center rounded-md";

  return (
    <div
      data-testid="recording-player"
      data-ready={player.ready ? "true" : "false"}
      data-playing={player.playing ? "true" : "false"}
      data-unavailable={unavailable ? "true" : "false"}
    >
      {src && (
        <audio
          data-testid="recording-audio"
          ref={player.audioRef}
          src={src}
          preload="metadata"
          {...player.bind}
          onError={() => {
            const at = src;
            void explainAudioError(at).then((text) => {
              if (player.audioRef.current?.src.endsWith(at)) setAudioError(text);
            });
          }}
        />
      )}
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
        <button
          type="button"
          data-testid="recording-play"
          onClick={player.toggle}
          disabled={unavailable}
          aria-label={player.playing ? "Pause" : "Play"}
          className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-accent-600 text-on transition-colors hover:bg-accent-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-500 focus-visible:ring-offset-2 focus-visible:ring-offset-panel disabled:bg-zinc-300"
        >
          {buffering ? <Spinner /> : player.playing ? <Pause className="h-3.5 w-3.5" fill="currentColor" /> : <Play className="ml-0.5 h-3.5 w-3.5" fill="currentColor" />}
        </button>
        <div className="whitespace-nowrap text-[12px] tabular-nums text-ink" data-testid="recording-time">
          {mmss(player.time)} <span className="text-zinc-500">/ {mmss(total)}</span>
        </div>
        <div className="order-last min-w-[200px] flex-1 sm:order-none">
          <CallTimeline compact entries={transcript} total={total} time={player.time} seek={unavailable ? undefined : seekTo} failures={failures} selected={selected} onFailure={onFailure} onTurn={onTurn} />
        </div>
        <div className="flex items-center gap-3 text-[12px] text-zinc-500 max-lg:hidden" aria-hidden="true">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-zinc-500" />
            Agent
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-accent-500" />
            Customer
          </span>
          {failures.length > 0 && (
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-1.5 rounded-sm bg-red-500" />
              Broke a rule
            </span>
          )}
        </div>
        <div className="ml-auto flex items-center gap-1 sm:ml-0">
          <select data-testid="recording-speed" className="ctl !h-7 !w-auto !py-0 !pl-2 !pr-6 !text-[12px]" value={rate} onChange={(e) => setRate(Number(e.target.value))} aria-label="Playback speed">
            {[0.75, 1, 1.25, 1.5, 2].map((r) => (
              <option key={r} value={r}>
                {r}×
              </option>
            ))}
          </select>
          {src && audioError && (
            <span aria-disabled="true" title="Recording unavailable" className={cx(iconBtn, "cursor-not-allowed text-zinc-300")}>
              <Download className="h-3.5 w-3.5" />
            </span>
          )}
          {src && !audioError && (
            <a href={src} download={downloadName ?? "recording.wav"} data-testid="recording-download" title="Download recording" aria-label="Download recording" className={cx(iconBtn, "text-zinc-500 hover:bg-zinc-100 hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-500")}>
              <Download className="h-3.5 w-3.5" />
            </a>
          )}
        </div>
      </div>
      {buffering && (
        <p className="mt-1 text-[12px] leading-snug text-zinc-500" data-testid="recording-caption">
          Loading recording…
        </p>
      )}
      <ErrorNote error={audioError} className="mt-2" />
      {agentChannel && agentChannelSource?.startsWith("auto:") && (
        <p className="mt-2 text-[12px] text-zinc-500" data-testid="recording-channel-guess" data-agent-channel={agentChannel}>
          Agent taken to be the {agentChannel} channel, guessed because {autoReason(agentChannelSource)}. If Agent and Customer look swapped, add the
          recording again from Add conversations and choose the agent's channel.
        </p>
      )}
    </div>
  );
}

/** Why transcription took this channel for the agent (agent_channel_source "auto:<rule>"). */
function autoReason(source: string): string {
  return source === "auto:bare_greeting"
    ? "the other side only answers with a greeting (an outbound call)"
    : "it speaks first";
}
