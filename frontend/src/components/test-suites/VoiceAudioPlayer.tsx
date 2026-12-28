// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// One voice test call: the recording on a two-lane timeline, what the caller heard of it, and the checks in four layers.
import { Grid3x3, Hand, Pause, Play, Timer, VolumeX } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { cn } from "@/lib/utils";
import { Pill, type Tone } from "../ui";

export type VoiceTurn = { speaker: "caller" | "agent"; start_ms: number; end_ms: number; text: string; heard_text?: string | null; interrupted?: boolean };
export type VoiceMarkerKind = "latency" | "barge_in" | "dead_air" | "dtmf";
export type VoiceMarker = { kind: VoiceMarkerKind; at_ms: number; duration_ms?: number | null; label: string };
export type VoiceCheck = {
  check: string;
  name: string;
  layer: 1 | 2 | 3 | 4;
  verdict_role: "deciding" | "observational";
  status: "pass" | "fail" | "inconclusive";
  passed: boolean | null;
  detail: string;
  measured: unknown;
  threshold: unknown;
};

type Props = { src: string | null; duration_ms: number | null; turns: VoiceTurn[]; markers: VoiceMarker[]; checks: VoiceCheck[] };

const KINDS: Record<VoiceMarkerKind, { word: string; Icon: typeof Timer }> = {
  latency: { word: "Latency spike", Icon: Timer },
  barge_in: { word: "Barge-in", Icon: Hand },
  dead_air: { word: "Dead air", Icon: VolumeX },
  dtmf: { word: "Keypad tone", Icon: Grid3x3 },
};
const SPEEDS = [0.75, 1, 1.25, 1.5, 2];
const LANES = [
  { speaker: "caller", name: "Caller", side: "Left", fill: "bg-zinc-400 hover:bg-zinc-600" },
  { speaker: "agent", name: "Agent", side: "Right", fill: "bg-primary hover:bg-primary/80" },
] as const;
const MARKER = 24;
const TICK_STEPS = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600];

const clock = (ms: number) => {
  const s = Math.max(0, Math.floor(ms / 1000));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
};

/** Each marker's left edge in pixels, kept inside the track, and the row where it overlaps no other. */
function place(markers: VoiceMarker[], length: number, width: number) {
  const ends: number[] = [];
  const at = markers.map((m) => Math.min(Math.max((length ? m.at_ms / length : 0) * width - MARKER / 2, 0), Math.max(width - MARKER, 0)));
  const rows = new Array<number>(markers.length);
  for (const i of at.map((_, i) => i).sort((a, b) => at[a] - at[b])) {
    const free = ends.findIndex((end) => end + 2 <= at[i]);
    rows[i] = free < 0 ? ends.length : free;
    ends[rows[i]] = at[i] + MARKER;
  }
  return { at, rows, count: Math.max(ends.length, 1) };
}

function useWidth() {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(600);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const observer = new ResizeObserver(() => setWidth(el.clientWidth));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  return [ref, width] as const;
}

function Recording({ src, duration_ms, turns, markers }: Omit<Props, "checks">) {
  const audio = useRef<HTMLAudioElement>(null);
  const [own, setOwn] = useState<number | null>(null);
  const [position, setPosition] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [broken, setBroken] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [picked, setPicked] = useState<number | null>(null);
  const [track, width] = useWidth();

  const given = duration_ms !== null && Number.isFinite(duration_ms) && duration_ms >= 0 ? duration_ms : null;
  const length = own ?? given ?? Math.max(0, ...turns.map((t) => t.end_ms));
  const clamp = (ms: number) => Math.min(Math.max(ms, 0), length);
  const share = (ms: number) => (length ? (clamp(ms) / length) * 100 : 0);
  const shown = clamp(position);
  const seek = (ms: number) => {
    const to = clamp(ms);
    if (src && audio.current) audio.current.currentTime = to / 1000;
    setPosition(to);
  };
  const readLength = () => {
    const seconds = audio.current!.duration;
    setOwn(Number.isFinite(seconds) ? seconds * 1000 : null);
    audio.current!.playbackRate = speed;
  };
  const toggle = () => {
    const el = audio.current!;
    if (el.paused) el.play().catch(() => setPlaying(false));
    else el.pause();
  };

  const { at, rows, count } = place(markers, length, width);
  const seconds = length / 1000;
  const step = TICK_STEPS.find((s) => (s / seconds) * width >= 64) ?? Math.ceil(seconds / 3600) * 3600;
  const ticks = length ? Array.from({ length: Math.floor(seconds / step) + 1 }, (_, i) => i * step * 1000) : [];
  const marker = picked === null ? undefined : markers[picked];

  return (
    <Card className="gap-3 p-4">
      <audio
        data-testid="voice-audio"
        ref={audio}
        src={src ?? undefined}
        preload="metadata"
        onLoadedMetadata={readLength}
        onDurationChange={readLength}
        onTimeUpdate={(e) => setPosition(e.currentTarget.currentTime * 1000)}
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onEnded={() => setPlaying(false)}
        onError={() => {
          setBroken(true);
          setPlaying(false);
        }}
      />
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
        <Button className="w-20" disabled={!src || broken} onClick={toggle}>
          {playing ? <Pause aria-hidden /> : <Play aria-hidden />}
          {playing ? "Pause" : "Play"}
        </Button>
        <span data-testid="voice-time" className="tnum font-mono text-[12.5px]">
          {clock(shown)} / {clock(length)}
        </span>
        <Input
          type="range"
          aria-label="Seek"
          aria-valuetext={`${clock(shown)} of ${clock(length)}`}
          min={0}
          max={Math.round(length)}
          step={1}
          value={Math.round(shown)}
          onChange={(e) => seek(Number(e.target.value))}
          onKeyDown={(e) => {
            const by = e.key === "ArrowRight" || e.key === "ArrowUp" ? 1000 : e.key === "ArrowLeft" || e.key === "ArrowDown" ? -1000 : 0;
            if (!by) return;
            e.preventDefault();
            seek(shown + by);
          }}
          className="order-last basis-full border-0 bg-transparent px-0 accent-primary sm:order-none sm:flex-1 sm:basis-40"
        />
        <div className="ml-auto w-20 sm:ml-0">
          <Select
            value={String(speed)}
            disabled={!src || broken}
            onValueChange={(v) => {
              setSpeed(Number(v));
              audio.current!.playbackRate = Number(v);
            }}
          >
            <SelectTrigger aria-label="Playback speed" className="disabled:bg-secondary disabled:text-muted-foreground disabled:opacity-100">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {SPEEDS.map((s) => (
                <SelectItem key={s} value={String(s)}>
                  {s}×
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      </div>
      {(!src || broken) && <p className="text-[12.5px] text-muted-foreground">{src ? "The recording could not be loaded." : "No recording"}</p>}

      <div className="space-y-1.5">
        <div className="flex gap-2">
          <div className="w-14 shrink-0 pt-1 text-[12px] font-medium text-muted-foreground">Events</div>
          <div ref={track} className="relative min-w-0 flex-1" style={{ height: count * (MARKER + 4) }}>
            {markers.map((m, i) => {
              const { word, Icon } = KINDS[m.kind];
              return (
                <Button
                  key={i}
                  data-testid="voice-marker"
                  data-kind={m.kind}
                  variant={picked === i ? "default" : "outline"}
                  aria-pressed={picked === i}
                  aria-label={`${word} at ${clock(m.at_ms)}: ${m.label}`}
                  title={`${word} at ${clock(m.at_ms)}`}
                  onClick={() => {
                    setPicked(i);
                    seek(m.at_ms);
                  }}
                  className="absolute size-6 rounded-md p-0"
                  style={{ left: at[i], top: rows[i] * (MARKER + 4) }}
                >
                  <Icon aria-hidden />
                </Button>
              );
            })}
            {!markers.length && <p className="pt-1 text-[12px] text-muted-foreground">No events were marked on this call.</p>}
          </div>
        </div>
        <div className="relative space-y-1.5">
          {LANES.map((lane) => (
            <div key={lane.speaker} data-testid={`voice-lane-${lane.speaker}`} className="flex items-stretch gap-2">
              <div className="w-14 shrink-0 leading-tight">
                <div className="text-[12.5px] font-medium">{lane.name}</div>
                <div className="text-[11px] text-muted-foreground">{lane.side}</div>
              </div>
              <div className="relative min-h-9 min-w-0 flex-1 overflow-hidden rounded-md border border-border bg-zinc-50">
                {turns.map(
                  (t, i) =>
                    t.speaker === lane.speaker && (
                      <Button
                        key={i}
                        variant="ghost"
                        data-testid="voice-segment"
                        data-start-ms={t.start_ms}
                        aria-label={`${lane.name} turn at ${clock(t.start_ms)}: ${t.text}`}
                        title={t.text}
                        onClick={() => seek(t.start_ms)}
                        className={cn("absolute inset-y-1.5 h-auto rounded-sm p-0 focus-visible:-outline-offset-2 focus-visible:outline-ink", lane.fill)}
                        style={{ left: `min(${share(t.start_ms)}%, calc(100% - 3px))`, width: `max(3px, ${share(t.end_ms) - share(t.start_ms)}%)` }}
                      />
                    ),
                )}
              </div>
            </div>
          ))}
          {length > 0 && (
            <div aria-hidden className="flex gap-2">
              <div className="w-14 shrink-0" />
              <div className="relative h-6 min-w-0 flex-1">
                {ticks.map((ms) => (
                  <span key={ms}>
                    <span className="absolute top-0 h-1 w-px bg-control" style={{ left: `min(${share(ms)}%, calc(100% - 1px))` }} />
                    <span
                      className={cn("tnum absolute top-1 flex w-10 justify-center font-mono text-[11px] text-muted-foreground", ms === 0 && "justify-start")}
                      style={{ left: `clamp(0px, calc(${share(ms)}% - 20px), calc(100% - 40px))` }}
                    >
                      {clock(ms)}
                    </span>
                  </span>
                ))}
              </div>
            </div>
          )}
          <div aria-hidden className="pointer-events-none absolute inset-y-0 right-0 left-16">
            {marker?.duration_ms ? (
              <div className="absolute inset-y-0 border-x border-dashed border-ink/60 bg-ink/10" style={{ left: `${share(marker.at_ms)}%`, width: `${share(marker.at_ms + marker.duration_ms) - share(marker.at_ms)}%` }} />
            ) : null}
            {length > 0 && <div className="absolute inset-y-0 w-px bg-ink" style={{ left: `min(${share(shown)}%, calc(100% - 1px))` }} />}
          </div>
        </div>
      </div>

      {markers.length > 0 && (
        <>
          <ul aria-label="Event key" className="flex flex-wrap gap-x-4 gap-y-1 text-[12px] text-muted-foreground">
            {Object.values(KINDS).map(({ word, Icon }) => (
              <li key={word} className="flex items-center gap-1.5">
                <Icon aria-hidden className="size-3.5" />
                {word}
              </li>
            ))}
          </ul>
          <div data-testid="voice-marker-detail" aria-live="polite" className="min-w-0 rounded-lg border border-border bg-zinc-50 px-3 py-2.5 [overflow-wrap:anywhere]">
            {marker ? (
              <>
                <div className="flex flex-wrap items-baseline gap-x-3">
                  <span className="font-semibold">{KINDS[marker.kind].word}</span>
                  <span className="tnum font-mono text-[12.5px] text-muted-foreground">at {clock(marker.at_ms)}</span>
                  {marker.duration_ms != null && <span className="tnum text-[12.5px] text-muted-foreground">lasted {(marker.duration_ms / 1000).toFixed(1)} s</span>}
                </div>
                <p>{marker.label}</p>
              </>
            ) : (
              <p className="text-muted-foreground">Select an event above to jump to it and see what happened.</p>
            )}
          </div>
        </>
      )}
    </Card>
  );
}

function Said({ label, testId, className, children }: { label: string; testId: string; className: string; children: string }) {
  return (
    <div className="grid gap-x-3 sm:grid-cols-[7.5rem_1fr]">
      <div className="text-[12px] font-medium leading-5 text-muted-foreground">{label}</div>
      <p data-testid={testId} className={cn("min-w-0 border-l-2 pl-2.5 [overflow-wrap:anywhere]", className)}>
        {children}
      </p>
    </div>
  );
}

function HeardTurn({ turn }: { turn: VoiceTurn }) {
  const { text, heard_text: heard } = turn;
  const full = text.trim();
  const prefix = heard != null && full.startsWith(heard.trim()) ? heard.trim() : null;
  const cut = prefix === null ? "" : full.slice(prefix.length).trim();
  const planned = (
    <Said label="Agent's full line" testId="voice-planned-text" className="border-border">
      {text}
    </Said>
  );
  return (
    <li data-testid="voice-heard-turn" className="space-y-1.5 py-3 first:pt-0 last:pb-0">
      <div className="tnum font-mono text-[12px] text-muted-foreground">Agent turn at {clock(turn.start_ms)}</div>
      {heard == null ? (
        <>
          <p className="font-medium">Not measured</p>
          {planned}
        </>
      ) : prefix === null ? (
        <>
          <Said label="Heard" testId="voice-heard-text" className="border-primary">
            {heard}
          </Said>
          {planned}
        </>
      ) : (
        <>
          {prefix ? (
            <Said label="Heard" testId="voice-heard-text" className="border-primary">
              {prefix}
            </Said>
          ) : (
            <p className="font-medium">The caller heard nothing</p>
          )}
          {cut ? (
            <Said label="Cut off" testId="voice-cut-text" className="border-dashed border-control text-muted-foreground line-through decoration-1">
              {cut}
            </Said>
          ) : (
            prefix && <p className="text-[12.5px] text-muted-foreground">Nothing was cut off.</p>
          )}
        </>
      )}
    </li>
  );
}

function Heard({ turns }: { turns: VoiceTurn[] }) {
  const stopped = turns.filter((t) => t.speaker === "agent" && t.interrupted);
  return (
    <Card data-testid="voice-heard" className="gap-3 p-4">
      <h2 className="text-[15px] font-semibold">What the caller actually heard</h2>
      {stopped.length ? (
        <ul className="divide-y divide-border">
          {stopped.map((t, i) => (
            <HeardTurn key={i} turn={t} />
          ))}
        </ul>
      ) : (
        <p className="text-muted-foreground">No agent turn was interrupted.</p>
      )}
    </Card>
  );
}

const LAYERS = ["Tool & state checks", "Audio & timing checks", "Heard-text policy & goal checks", "Audio tone, pacing & clarity"];
const STATUS: Record<VoiceCheck["status"] | "none", { word: string; tone: Tone }> = {
  pass: { word: "Pass", tone: "green" },
  fail: { word: "Fail", tone: "red" },
  inconclusive: { word: "Inconclusive", tone: "amber" },
  none: { word: "Not checked", tone: "grey" },
};

/** Only an exact "pass" reads as one: any other status is not judged. */
const statusOf = (c: VoiceCheck) => (c.status === "pass" || c.status === "fail" ? c.status : "inconclusive");

function layerStatus(checks: VoiceCheck[]) {
  const found = checks.map(statusOf);
  if (!found.length) return "none";
  return found.includes("fail") ? "fail" : found.includes("inconclusive") ? "inconclusive" : "pass";
}

function shownValue(check: string, value: unknown) {
  if (typeof value === "number" && check.endsWith("_ms")) return `${value.toLocaleString("en-US")} ms`;
  return typeof value === "string" ? value : JSON.stringify(value);
}

function Check({ check, advisory }: { check: VoiceCheck; advisory: boolean }) {
  const status = STATUS[statusOf(check)];
  const measured = check.measured ?? null;
  const score = advisory && typeof measured === "number" && Number.isInteger(measured) && measured >= 1 && measured <= 5 ? measured : null;
  const limit = advisory ? null : (check.threshold ?? null);
  return (
    <li data-testid="voice-check" className="min-w-0 py-2 [overflow-wrap:anywhere] first:pt-0 last:pb-0">
      <div className="flex items-start justify-between gap-3">
        <span className="min-w-0 font-medium">{check.name}</span>
        {!advisory && <Pill tone={status.tone}>{status.word}</Pill>}
        {score !== null && (
          <Pill tone="grey" testId="voice-audio-score" className="tnum">
            {score} / 5
          </Pill>
        )}
      </div>
      <p className="text-muted-foreground">{check.detail}</p>
      {((measured !== null && score === null) || limit !== null) && (
        <p className="tnum flex flex-wrap gap-x-4 text-[12.5px]">
          {measured !== null && score === null && <span>Measured: {shownValue(check.check, measured)}</span>}
          {limit !== null && (
            <span>
              {check.check.startsWith("max_") ? "Limit" : "Expected"}: {shownValue(check.check, limit)}
            </span>
          )}
        </p>
      )}
    </li>
  );
}

function Layers({ checks }: { checks: VoiceCheck[] }) {
  return (
    <Card data-testid="voice-layers" className="gap-0 py-0">
      {LAYERS.map((title, i) => {
        const layer = i + 1;
        const advisory = layer === 4;
        const own = checks.filter((c) => c.layer === layer);
        const status = STATUS[layerStatus(own)];
        return (
          <section key={title} data-testid={`voice-layer-${layer}`} className="space-y-2 border-b border-border p-4 last:border-b-0">
            <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1.5">
              <h3 className="text-[15px] font-semibold">{title}</h3>
              <Badge variant="outline">{advisory ? "Observational" : "Deciding"}</Badge>
              {advisory ? (
                <span className="text-[12.5px] text-muted-foreground">Advisory: never changes the result.</span>
              ) : (
                <span data-testid="voice-layer-status">
                  <Pill tone={status.tone} dot={status.tone !== "grey"}>
                    {status.word}
                  </Pill>
                </span>
              )}
            </div>
            {own.length ? (
              <ul className="divide-y divide-border">
                {own.map((c, n) => (
                  <Check key={n} check={c} advisory={advisory} />
                ))}
              </ul>
            ) : (
              <p className="text-muted-foreground">{advisory ? "Nothing was observed on this call." : "No checks ran in this layer."}</p>
            )}
          </section>
        );
      })}
    </Card>
  );
}

export function VoiceAudioPlayer({ checks, ...call }: Props) {
  return (
    <div data-testid="voice-player" className="min-w-0 space-y-3">
      {/* another call starts from scratch: position, length, speed and selection. Without a recording its data tells calls apart */}
      <Recording key={call.src ?? JSON.stringify([call.duration_ms, call.turns, call.markers])} {...call} />
      <Heard turns={call.turns} />
      <Layers checks={checks} />
    </div>
  );
}
