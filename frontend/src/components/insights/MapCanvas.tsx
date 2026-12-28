import { Minus, Plus } from "lucide-react";
import { type KeyboardEvent, type PointerEvent as ReactPointerEvent, type ReactNode, type Ref, useCallback, useEffect, useImperativeHandle, useRef, useState } from "react";
import type { MapPoint } from "../../lib/insightsTypes";
import { cx } from "../ui";
import { type XY, boxOf, distanceToHull, signedArea } from "./geometry";
import { type MapPalette, alpha } from "./palette";

export interface MapHull {
  key: string;
  /** Corners of the convex outline, in map coordinates. */
  outline: XY[];
  label: string;
  colour: string;
  /** A sub-group inside the picked group: outline only. */
  minor?: boolean;
  picked?: boolean;
  faded?: boolean;
  dot?: boolean;
}

export interface MapHandle {
  fit: () => void;
  zoomTo: (points: { x: number; y: number }[]) => void;
  /** The current view as "x,y,zoom", for a link. */
  view: () => string;
}

interface View {
  cx: number;
  cy: number;
  k: number;
}

interface Props {
  points: MapPoint[];
  colourOf: (p: MapPoint) => string;
  isFaded: (p: MapPoint) => boolean;
  hulls: MapHull[];
  /** The picked conversation, ringed on the map. */
  focusId: number | null;
  palette: MapPalette;
  /** Changes when a different map is shown; the view then resets to fit it. */
  fitKey: string;
  /** "x,y,zoom" from a copied link, applied once. */
  initialView?: string | null;
  onPickPoint: (p: MapPoint | null) => void;
  onPickHull: (key: string | null) => void;
  /** Lines under the hovered point's text: group, fit, agent, time. */
  describe: (p: MapPoint) => { title: string; lines: string[] };
  showNew: boolean;
  /** A colour key or note shown as the first line of the legend. */
  corner?: ReactNode;
  ref?: Ref<MapHandle>;
  className?: string;
}

const PAD = 14; // screen pixels between a hull's corner points and its outline
const HIT = 11; // how close the pointer must be to a point to pick it
const MINI = { w: 156, h: 108 };
const TOP = 62; // screen pixels kept clear above the map when fitting it
const BOTTOM = 96;

function hullPath(ctx: CanvasRenderingContext2D, pts: XY[], pad: number): void {
  ctx.beginPath();
  if (pts.length === 1) {
    ctx.arc(pts[0][0], pts[0][1], pad, 0, Math.PI * 2);
    return;
  }
  const ordered = signedArea(pts) < 0 ? [...pts].reverse() : pts; // clockwise on screen (y grows downwards)
  const n = ordered.length;
  for (let i = 0; i < n; i++) {
    const prev = ordered[(i - 1 + n) % n];
    const here = ordered[i];
    const next = ordered[(i + 1) % n];
    // the outward side of an edge (dx, dy) of a clockwise outline is (dy, -dx)
    const inAngle = Math.atan2(-(here[0] - prev[0]), here[1] - prev[1]);
    const outAngle = Math.atan2(-(next[0] - here[0]), next[1] - here[1]);
    ctx.arc(here[0], here[1], pad, inAngle, outAngle);
  }
  ctx.closePath();
}

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number): void {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function drawMark(ctx: CanvasRenderingContext2D, p: MapPoint, x: number, y: number, r: number, colour: string, surface: string): void {
  if (p.fit === "none") {
    const d = r * 1.35;
    ctx.beginPath();
    ctx.moveTo(x, y - d);
    ctx.lineTo(x + d, y);
    ctx.lineTo(x, y + d);
    ctx.lineTo(x - d, y);
    ctx.closePath();
    ctx.fillStyle = surface;
    ctx.fill();
    ctx.lineWidth = 1.4;
    ctx.strokeStyle = colour;
    ctx.stroke();
    return;
  }
  ctx.beginPath();
  ctx.arc(x, y, p.fit === "loose" ? r - 0.4 : r, 0, Math.PI * 2);
  if (p.fit === "loose") {
    ctx.fillStyle = surface;
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = colour;
    ctx.stroke();
  } else {
    ctx.fillStyle = colour;
    ctx.fill();
    ctx.lineWidth = 0.75; // a hairline of the surface keeps touching dots apart
    ctx.strokeStyle = surface;
    ctx.stroke();
  }
}

export function MapCanvas({ points, colourOf, isFaded, hulls, focusId, palette, fitKey, initialView, onPickPoint, onPickHull, describe, showNew, corner, ref, className }: Props) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const mini = useRef<HTMLCanvasElement>(null);
  const view = useRef<View>({ cx: 0, cy: 0, k: 1 });
  const fitK = useRef(1);
  const size = useRef({ w: 0, h: 0 });
  const frame = useRef(0);
  const fitted = useRef<string | null>(null);
  const usedInitial = useRef(false);
  const drag = useRef<{ x: number; y: number; moved: boolean; id: number } | null>(null);
  const labelBoxes = useRef<{ key: string; x: number; y: number; w: number; h: number }[]>([]);
  const hovered = useRef<{ point: number | null; hull: string | null }>({ point: null, hull: null });
  const [tip, setTip] = useState<{ p: MapPoint; x: number; y: number } | null>(null);
  const [zoom, setZoom] = useState(100);
  const [pointer, setPointer] = useState<"grab" | "grabbing" | "pointer">("grab");
  const latest = useRef({ points, colourOf, isFaded, hulls, focusId, palette, showNew });
  latest.current = { points, colourOf, isFaded, hulls, focusId, palette, showNew };

  const scale = () => (Math.min(size.current.w, size.current.h) / 2.3) * view.current.k;

  const draw = useCallback(() => {
    const c = canvas.current;
    const { w, h } = size.current;
    if (!c || !w || !h) return;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    const now = latest.current;
    const pal = now.palette;
    const dpr = window.devicePixelRatio || 1;
    const v = view.current;
    const s = scale();
    const X = (x: number) => w / 2 + (x - v.cx) * s;
    const Y = (y: number) => h / 2 + (y - v.cy) * s;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const night = pal.theme === "night";

    // Groups are shown by the colour of their dots alone; their hulls only place the labels and take the clicks.
    // The one outline drawn is the dashed one round each sub-group of the group that was opened.
    const screenHulls = now.hulls.map((hull) => ({ hull, pts: hull.outline.map(([x, y]) => [X(x), Y(y)] as XY) }));
    for (const { hull, pts } of screenHulls) {
      if (pts.length === 0 || !hull.minor) continue;
      hullPath(ctx, pts, PAD - 5);
      const over = hovered.current.hull === hull.key;
      ctx.lineWidth = hull.picked ? 1.6 : 1;
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = alpha(hull.colour, hull.picked || over ? 0.85 : 0.5);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // points: the faded ones first, so the ones that matter are never hidden under them
    const r = Math.max(2.5, Math.min(6, 2.5 * Math.pow(Math.max(v.k / fitK.current, 0.2), 0.45)));
    let focus: { x: number; y: number } | null = null;
    for (const pass of [true, false]) {
      ctx.globalAlpha = pass ? 0.16 : 1;
      for (const p of now.points) {
        if (now.isFaded(p) !== pass) continue;
        const x = X(p.x);
        const y = Y(p.y);
        if (p.id === now.focusId) focus = { x, y };
        if (x < -10 || y < -10 || x > w + 10 || y > h + 10) continue;
        drawMark(ctx, p, x, y, r, now.colourOf(p), pal.surface);
        if (now.showNew && p.new && !pass) {
          ctx.beginPath();
          ctx.arc(x, y, r + 3, 0, Math.PI * 2);
          ctx.lineWidth = 1;
          ctx.strokeStyle = pal.ink;
          ctx.stroke();
        }
      }
    }
    ctx.globalAlpha = 1;
    const ring = (x: number, y: number, radius: number, width: number) => {
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.lineWidth = width;
      ctx.strokeStyle = pal.ink;
      ctx.stroke();
    };
    const over = hovered.current.point === null ? null : now.points.find((p) => p.id === hovered.current.point);
    if (over) ring(X(over.x), Y(over.y), r + 3.5, 1.5);
    if (focus) {
      ring(focus.x, focus.y, r + 4, 2);
      ring(focus.x, focus.y, r + 8, 1);
    }

    // labels: picked first, then in the order given (biggest group first); one that would cover another is left out
    ctx.font = '600 11.5px Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif';
    ctx.textBaseline = "middle";
    const boxes: { key: string; x: number; y: number; w: number; h: number }[] = [];
    const ordered = [...screenHulls].sort((a, b) => Number(!!b.hull.picked) - Number(!!a.hull.picked));
    for (const { hull, pts } of ordered) {
      if (!hull.label || pts.length === 0 || (hull.faded && !hull.picked)) continue;
      const text = hull.label.length > 34 ? `${hull.label.slice(0, 33)}…` : hull.label;
      const tw = ctx.measureText(text).width;
      const bw = tw + (hull.dot ? 30 : 16);
      const bh = 20;
      const xs = pts.map((q) => q[0]);
      const ys = pts.map((q) => q[1]);
      const mid = (Math.min(...xs) + Math.max(...xs)) / 2;
      const pad = hull.minor ? PAD - 5 : PAD;
      const spots = hull.minor
        ? [{ x: mid - bw / 2, y: (Math.min(...ys) + Math.max(...ys)) / 2 - bh / 2 }]
        : [
            { x: mid - bw / 2, y: Math.min(...ys) - pad - bh - 3 },
            { x: mid - bw / 2, y: Math.max(...ys) + pad + 3 },
          ];
      if (Math.max(...xs) < 0 || Math.min(...xs) > w || Math.max(...ys) < 0 || Math.min(...ys) > h) continue; // the group is out of view
      for (const spot of spots) spot.x = Math.max(4, Math.min(w - bw - 4, spot.x));
      const free = spots.find((spot) => !boxes.some((b) => spot.x < b.x + b.w + 4 && spot.x + bw + 4 > b.x && spot.y < b.y + b.h + 3 && spot.y + bh + 3 > b.y));
      if (!free && !hull.picked) continue;
      const spot = free ?? spots[0];
      if (spot.x + bw < 0 || spot.x > w || spot.y + bh < 0 || spot.y > h) continue;
      boxes.push({ key: hull.key, x: spot.x, y: spot.y, w: bw, h: bh });
      roundRect(ctx, spot.x, spot.y, bw, bh, 6);
      ctx.fillStyle = alpha(pal.surface, hull.minor ? 0.8 : 0.92);
      ctx.fill();
      ctx.lineWidth = 1;
      ctx.strokeStyle = hull.picked ? alpha(hull.colour, 0.9) : pal.line;
      ctx.stroke();
      if (hull.dot) {
        ctx.beginPath();
        ctx.arc(spot.x + 12, spot.y + bh / 2, 4, 0, Math.PI * 2);
        ctx.fillStyle = hull.colour;
        ctx.fill();
      }
      ctx.fillStyle = hull.minor ? pal.muted : pal.ink;
      ctx.fillText(text, spot.x + (hull.dot ? 22 : 8), spot.y + bh / 2 + 0.5);
    }
    labelBoxes.current = boxes;

    // overview: every point, and a frame for the part in view
    const m = mini.current;
    const mctx = m?.getContext("2d");
    if (m && mctx) {
      mctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      mctx.clearRect(0, 0, MINI.w, MINI.h);
      const ms = Math.min(MINI.w, MINI.h) / 2.3;
      for (const p of now.points) {
        mctx.globalAlpha = now.isFaded(p) ? 0.2 : 0.85;
        mctx.fillStyle = now.colourOf(p);
        mctx.fillRect(MINI.w / 2 + p.x * ms - 0.9, MINI.h / 2 + p.y * ms - 0.9, 1.8, 1.8);
      }
      mctx.globalAlpha = 1;
      const fw = (w / s) * ms;
      const fh = (h / s) * ms;
      const fx = MINI.w / 2 + v.cx * ms - fw / 2;
      const fy = MINI.h / 2 + v.cy * ms - fh / 2;
      mctx.fillStyle = alpha(night ? "#ffffff" : "#151a31", 0.06);
      mctx.strokeStyle = pal.ink;
      mctx.lineWidth = 1;
      const x0 = Math.max(0.5, fx);
      const y0 = Math.max(0.5, fy);
      const x1 = Math.min(MINI.w - 0.5, fx + fw);
      const y1 = Math.min(MINI.h - 0.5, fy + fh);
      if (x1 > x0 && y1 > y0) {
        mctx.fillRect(x0, y0, x1 - x0, y1 - y0);
        mctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      }
    }
  }, []);

  const redraw = useCallback(() => {
    cancelAnimationFrame(frame.current);
    frame.current = requestAnimationFrame(draw);
  }, [draw]);

  const setView = useCallback(
    (next: View) => {
      view.current = { cx: Math.max(-1.6, Math.min(1.6, next.cx)), cy: Math.max(-1.6, Math.min(1.6, next.cy)), k: Math.max(fitK.current * 0.5, Math.min(fitK.current * 40, next.k)) };
      setZoom(Math.round((view.current.k / fitK.current) * 100));
      setTip(null);
      redraw();
    },
    [redraw],
  );

  const frameFor = useCallback((pts: { x: number; y: number }[]): View => {
    const { w, h } = size.current;
    const box = boxOf(pts) ?? { x0: -1, y0: -1, x1: 1, y1: 1 };
    const unit = Math.min(w, h) / 2.3 || 1;
    const bw = Math.max(box.x1 - box.x0, 0.12);
    const bh = Math.max(box.y1 - box.y0, 0.12);
    // leave room for the controls and group labels above, and the legend below
    const k = Math.min((w - 90) / (bw * unit), (h - TOP - BOTTOM) / (bh * unit));
    return { cx: (box.x0 + box.x1) / 2, cy: (box.y0 + box.y1) / 2 - (TOP - BOTTOM) / 2 / (unit * k), k };
  }, []);

  const fitAll = useCallback(() => {
    if (!size.current.w) return;
    const next = frameFor(latest.current.points);
    fitK.current = next.k;
    setView(next);
  }, [frameFor, setView]);

  useImperativeHandle(
    ref,
    () => ({
      fit: fitAll,
      zoomTo: (pts) => {
        if (pts.length === 0) return;
        const next = frameFor(pts);
        setView({ ...next, k: Math.min(next.k, fitK.current * 3.5) });
      },
      view: () => `${view.current.cx.toFixed(3)},${view.current.cy.toFixed(3)},${(view.current.k / fitK.current).toFixed(2)}`,
    }),
    [fitAll, frameFor, setView],
  );

  // size: follow the container, and fit the map the first time there is both a size and points
  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const apply = () => {
      const w = el.clientWidth;
      const h = el.clientHeight;
      if (!w || !h) return;
      const dpr = window.devicePixelRatio || 1;
      size.current = { w, h };
      for (const [c, cw, ch] of [[canvas.current, w, h], [mini.current, MINI.w, MINI.h]] as const) {
        if (!c) continue;
        c.width = Math.round(cw * dpr);
        c.height = Math.round(ch * dpr);
        c.style.width = `${cw}px`;
        c.style.height = `${ch}px`;
      }
      redraw();
    };
    apply();
    const observer = new ResizeObserver(apply);
    observer.observe(el);
    return () => {
      observer.disconnect();
      cancelAnimationFrame(frame.current);
    };
  }, [redraw]);

  useEffect(() => {
    if (!size.current.w || points.length === 0) {
      redraw();
      return;
    }
    if (fitted.current !== fitKey) {
      fitted.current = fitKey;
      fitAll();
      const parts = (initialView ?? "").split(",").map(Number);
      if (!usedInitial.current && parts.length === 3 && parts.every(Number.isFinite)) setView({ cx: parts[0], cy: parts[1], k: parts[2] * fitK.current });
      usedInitial.current = true;
      return;
    }
    redraw();
  });

  // the wheel zooms around the pointer; it must not scroll the page, so it cannot be a passive listener
  useEffect(() => {
    const el = canvas.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = el.getBoundingClientRect();
      const px = e.clientX - rect.left;
      const py = e.clientY - rect.top;
      const v = view.current;
      const before = scale();
      const k = Math.max(fitK.current * 0.5, Math.min(fitK.current * 40, v.k * Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0016))));
      const after = (before / v.k) * k;
      const wx = v.cx + (px - size.current.w / 2) / before;
      const wy = v.cy + (py - size.current.h / 2) / before;
      setView({ cx: wx - (px - size.current.w / 2) / after, cy: wy - (py - size.current.h / 2) / after, k });
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [setView]);

  const pointAt = (px: number, py: number): MapPoint | null => {
    const { w, h } = size.current;
    const v = view.current;
    const s = scale();
    let best: MapPoint | null = null;
    let bestScore = Infinity;
    for (const p of latest.current.points) {
      const d = Math.hypot(w / 2 + (p.x - v.cx) * s - px, h / 2 + (p.y - v.cy) * s - py);
      if (d > HIT) continue;
      const score = d + (latest.current.isFaded(p) ? HIT : 0); // a point that is not faded wins
      if (score < bestScore) {
        best = p;
        bestScore = score;
      }
    }
    return best;
  };

  const hullAt = (px: number, py: number): string | null => {
    const label = labelBoxes.current.find((b) => px >= b.x && px <= b.x + b.w && py >= b.y && py <= b.y + b.h);
    if (label) return label.key;
    const { w, h } = size.current;
    const v = view.current;
    const s = scale();
    const hits = latest.current.hulls.filter((hull) => distanceToHull(hull.outline.map(([x, y]) => [w / 2 + (x - v.cx) * s, h / 2 + (y - v.cy) * s] as XY), px, py) <= (hull.minor ? PAD - 5 : PAD));
    const minor = hits.find((hull) => hull.minor);
    return (minor ?? hits[hits.length - 1])?.key ?? null;
  };

  const local = (e: ReactPointerEvent) => {
    const rect = e.currentTarget.getBoundingClientRect();
    return { x: e.clientX - rect.left, y: e.clientY - rect.top };
  };

  const onDown = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    if (e.button !== 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    drag.current = { ...local(e), moved: false, id: e.pointerId };
  };

  const onMove = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const at = local(e);
    const d = drag.current;
    if (d) {
      const dx = at.x - d.x;
      const dy = at.y - d.y;
      if (!d.moved && Math.hypot(dx, dy) < 4) return;
      d.moved = true;
      d.x = at.x;
      d.y = at.y;
      setPointer("grabbing");
      setView({ ...view.current, cx: view.current.cx - dx / scale(), cy: view.current.cy - dy / scale() });
      return;
    }
    const p = pointAt(at.x, at.y);
    const hull = p ? null : hullAt(at.x, at.y);
    if ((p?.id ?? null) !== hovered.current.point || hull !== hovered.current.hull) {
      hovered.current = { point: p?.id ?? null, hull };
      setPointer(p || hull ? "pointer" : "grab");
      const v = view.current;
      setTip(p ? { p, x: size.current.w / 2 + (p.x - v.cx) * scale(), y: size.current.h / 2 + (p.y - v.cy) * scale() } : null);
      redraw();
    }
  };

  const onUp = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const d = drag.current;
    drag.current = null;
    setPointer("grab");
    if (!d || d.moved) return;
    const at = local(e);
    const p = pointAt(at.x, at.y);
    if (p) {
      onPickPoint(p);
      return;
    }
    const hull = hullAt(at.x, at.y);
    onPickHull(hull);
    if (!hull) onPickPoint(null);
  };

  const onLeave = () => {
    if (drag.current) return;
    hovered.current = { point: null, hull: null };
    setTip(null);
    redraw();
  };

  const zoomBy = (factor: number) => setView({ ...view.current, k: view.current.k * factor });

  const onKey = (e: KeyboardEvent<HTMLDivElement>) => {
    const step = 60 / scale();
    const v = view.current;
    if (e.key === "+" || e.key === "=") zoomBy(1.3);
    else if (e.key === "-" || e.key === "_") zoomBy(1 / 1.3);
    else if (e.key === "0") fitAll();
    else if (e.key === "ArrowLeft") setView({ ...v, cx: v.cx - step });
    else if (e.key === "ArrowRight") setView({ ...v, cx: v.cx + step });
    else if (e.key === "ArrowUp") setView({ ...v, cy: v.cy - step });
    else if (e.key === "ArrowDown") setView({ ...v, cy: v.cy + step });
    else if (e.key === "Escape") {
      onPickHull(null);
      onPickPoint(null);
    } else return;
    e.preventDefault();
  };

  const miniDrag = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    if (e.type === "pointerdown") e.currentTarget.setPointerCapture(e.pointerId);
    else if (!(e.buttons & 1)) return;
    const at = local(e);
    const ms = Math.min(MINI.w, MINI.h) / 2.3;
    setView({ ...view.current, cx: (at.x - MINI.w / 2) / ms, cy: (at.y - MINI.h / 2) / ms });
  };

  const info = tip ? describe(tip.p) : null;
  const tipLeft = tip ? Math.max(8, Math.min(size.current.w - 308, tip.x + 14)) : 0;
  const tipBelow = tip ? tip.y < 150 : false;
  const btn = "inline-flex h-7 w-7 items-center justify-center text-zinc-600 transition-colors hover:bg-zinc-100 hover:text-ink";

  return (
    <div ref={wrap} tabIndex={0} onKeyDown={onKey} aria-label="Map of conversations grouped by meaning. Arrow keys move, plus and minus zoom, 0 fits everything." className={cx("relative overflow-hidden outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-accent-200", className)}>
      <canvas
        ref={canvas}
        className="block touch-none select-none"
        style={{ cursor: pointer }}
        onPointerDown={onDown}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onPointerCancel={() => (drag.current = null)}
        onPointerLeave={onLeave}
      />

      <div className="absolute left-3 top-3 flex items-center gap-2">
        <div className="flex items-center overflow-hidden rounded-lg border border-zinc-200 bg-panel shadow-[var(--shadow-card)]">
          <button type="button" className={btn} title="Zoom out" aria-label="Zoom out" onClick={() => zoomBy(1 / 1.35)}>
            <Minus className="h-3.5 w-3.5" />
          </button>
          <span className="min-w-[46px] border-x border-zinc-200 px-1.5 text-center text-[11.5px] tabular-nums text-zinc-600">{zoom}%</span>
          <button type="button" className={btn} title="Zoom in" aria-label="Zoom in" onClick={() => zoomBy(1.35)}>
            <Plus className="h-3.5 w-3.5" />
          </button>
          <button type="button" className={cx(btn, "w-auto border-l border-zinc-200 px-2.5 text-[12px] font-medium")} title="Show the whole map" onClick={fitAll}>
            Fit
          </button>
        </div>
      </div>

      <div className="pointer-events-none absolute bottom-3 left-3 rounded-lg border border-zinc-200 bg-panel/90 px-2.5 py-2 text-[11.5px] leading-none text-zinc-600 shadow-[var(--shadow-card)]">
        {corner && <div className="mb-2 border-b border-line pb-2 text-ink">{corner}</div>}
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
          <span className="inline-flex items-center gap-1.5">
            <svg width="10" height="10" aria-hidden="true">
              <circle cx="5" cy="5" r="4" fill="currentColor" />
            </svg>
            fits its group
          </span>
          <span className="inline-flex items-center gap-1.5">
            <svg width="10" height="10" aria-hidden="true">
              <circle cx="5" cy="5" r="3.4" fill="none" stroke="currentColor" strokeWidth="1.5" />
            </svg>
            loose fit
          </span>
          <span className="inline-flex items-center gap-1.5">
            <svg width="11" height="11" aria-hidden="true">
              <path d="M5.5 1 10 5.5 5.5 10 1 5.5Z" fill="none" stroke="currentColor" strokeWidth="1.3" />
            </svg>
            fits no group
          </span>
          {showNew && (
            <span className="inline-flex items-center gap-1.5">
              <svg width="13" height="13" aria-hidden="true">
                <circle cx="6.5" cy="6.5" r="2.6" fill="currentColor" />
                <circle cx="6.5" cy="6.5" r="5.5" fill="none" stroke="currentColor" strokeWidth="1" />
              </svg>
              arrived after the map was built
            </span>
          )}
        </div>
        <div className="mt-1.5 text-[11px] text-zinc-400">Scroll to zoom · drag to move · click a group or a dot</div>
      </div>

      <div className="absolute bottom-3 right-3 overflow-hidden rounded-lg border border-zinc-200 bg-panel/90 shadow-[var(--shadow-card)] max-[700px]:hidden">
        <canvas ref={mini} className="block cursor-move touch-none" onPointerDown={miniDrag} onPointerMove={miniDrag} />
        <div className="border-t border-zinc-200 px-2 py-1 text-[10.5px] text-zinc-400">Overview · drag to move</div>
      </div>

      {tip && info && (
        <div className="pop pointer-events-none absolute z-10 w-[300px] px-3 py-2.5" style={{ left: tipLeft, ...(tipBelow ? { top: tip.y + 14 } : { bottom: size.current.h - tip.y + 14 }) }}>
          <div className="line-clamp-4 text-[12.5px] leading-snug text-ink">{tip.p.text}</div>
          <div className="mt-1.5 flex items-center gap-1.5 text-[12px] font-medium text-zinc-700">
            <span className="h-[3px] w-3 shrink-0 rounded-full" style={{ background: colourOf(tip.p) }} />
            <span className="truncate">{info.title}</span>
          </div>
          {info.lines.map((line) => (
            <div key={line} className="mt-0.5 truncate text-[11.5px] text-zinc-500">
              {line}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
