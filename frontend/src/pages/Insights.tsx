// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ChartScatter, Check, Link2, RefreshCw } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { DetailPanel } from "../components/insights/DetailPanel";
import { AddFacetModal, FacetBar } from "../components/insights/FacetBar";
import { GroupList, type ListGroup } from "../components/insights/GroupList";
import { InsightsList, type Sort } from "../components/insights/InsightsList";
import { MapCanvas, type MapHandle, type MapHull } from "../components/insights/MapCanvas";
import { type XY, convexHull } from "../components/insights/geometry";
import { GROUP_COLOURS, useMapPalette } from "../components/insights/palette";
import { Button, Card, EmptyState, ErrorNote, LinkButton, Loading, Page, PageHeader, QueryState, Segmented, Select, Spinner, useCopy, cx } from "../components/ui";
import { Button as UiButton } from "@/components/ui/button";
import { del, get, patch, post } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import { fmtRelative, plural } from "../lib/format";
import type { ColourMode, FacetMap, GroupCounts, InsightFacet, InsightFacetRow, InsightJob, InsightsOverview, MapGroup, MapPoint, Selection } from "../lib/insightsTypes";
import { useAgentScope } from "../lib/prefs";

const RANGES = [
  { value: "all", label: "All time", phrase: "" },
  { value: "1", label: "Last 24 hours", phrase: " in the last 24 hours" },
  { value: "7", label: "Last 7 days", phrase: " in the last 7 days" },
  { value: "30", label: "Last 30 days", phrase: " in the last 30 days" },
];
const ZERO: GroupCounts = { count: 0, loose: 0, failed: 0, scored: 0, new: 0 };

/** Counts per group and sub-group over the points on screen, for a facet the map is only coloured by. `rated`: a metric
 * decides, so a share of failures means something (without one the only verdicts are experts' fails). */
function recount(groups: MapGroup[], members: (MapPoint | undefined)[], base: MapPoint[], rated: boolean): MapGroup[] {
  const tally = new Map<string, GroupCounts>();
  const add = (key: string, lens: MapPoint, p: MapPoint) => {
    const t = tally.get(key) ?? { ...ZERO };
    t.count += 1;
    t.loose += lens.fit === "loose" ? 1 : 0;
    t.new += lens.new ? 1 : 0;
    t.scored += rated && p.ok !== null ? 1 : 0;
    t.failed += p.ok === false ? 1 : 0;
    tally.set(key, t);
  };
  base.forEach((p, i) => {
    const lens = members[i];
    if (!lens || lens.fit === "none") return;
    add(`${lens.g}`, lens, p);
    add(`${lens.g}.${lens.s}`, lens, p);
  });
  return groups.map((g) => ({ ...g, ...(tally.get(`${g.no}`) ?? ZERO), subs: g.subs.map((s) => ({ ...s, ...(tally.get(`${g.no}.${s.no}`) ?? ZERO) })) }));
}

function CopyLink({ link }: { link: () => string }) {
  const { copied, copy, manual } = useCopy();
  return (
    <>
      <Button size="sm" icon={copied ? Check : Link2} onClick={(e) => copy(link(), e.currentTarget)}>
        {copied ? "Link copied" : "Copy link to view"}
      </Button>
      {manual}
    </>
  );
}

/** A group's colour: its own while there are enough colours to go round, otherwise the slot the server shared out. */
const slotOf = (g: { no: number; colour: number }) => (g.no >= 1 && g.no <= GROUP_COLOURS ? g.no - 1 : g.colour);

/** Whether an address shows the map. One from before the list existed (a group, a conversation or a zoom, and no view) is a link to it. */
const isMap = (p: URLSearchParams) => p.get("view") === "map" || (!p.has("view") && (p.has("g") || p.has("call") || p.has("v")));

export default function Insights() {
  const canEdit = useCanEdit();
  const qc = useQueryClient();
  const scope = useAgentScope();
  const palette = useMapPalette();
  const mapRef = useRef<MapHandle>(null);
  const [params, setParams] = useSearchParams();
  const [adding, setAdding] = useState(false);
  const [open, setOpen] = useState<Set<number>>(new Set());
  const initialView = useRef(params.get("v"));
  const view = isMap(params) ? "map" : "list";
  const sort: Sort = params.get("sort") === "failed" ? "failed" : "conversations";
  const openRow = params.get("row");

  const put = useCallback(
    (changes: Record<string, string | number | null>) =>
      setParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          if (isMap(prev)) next.set("view", "map"); // an old link says it only by what a change may take away
          for (const [k, v] of Object.entries(changes)) {
            if (v === null || v === "") next.delete(k);
            else next.set(k, String(v));
          }
          next.delete("v");
          return next;
        },
        { replace: true },
      ),
    [setParams],
  );

  const overview = useQuery({
    queryKey: ["insights"],
    queryFn: () => get<InsightsOverview>("/insights"),
    refetchInterval: (q) => (q.state.error ? false : q.state.data?.facets.some((f) => f.job?.status === "running") ? 1000 : 20_000),
  });
  const facets = overview.data?.facets ?? [];
  const facet: InsightFacet | undefined = facets.find((f) => f.key === params.get("facet")) ?? facets.find((f) => f.kind === "builtin") ?? facets[0];

  const agentParam = params.get("agent");
  const agentId = agentParam === "all" ? null : agentParam ? Number(agentParam) || null : scope;
  const range = RANGES.some((r) => r.value === params.get("range")) ? (params.get("range") as string) : "all";
  const from = useMemo(() => (range === "all" ? undefined : new Date(Date.now() - Number(range) * 86_400_000).toISOString()), [range]);
  const filters = { agent_id: agentId ?? undefined, from };

  const others = facets.filter((f) => f.id !== facet?.id && f.map);
  const wanted = params.get("colour");
  const colour: ColourMode = wanted === "result" ? "result" : wanted === "facet" && others.length > 0 ? "facet" : "meaning";
  const overlayFacet = colour === "facet" ? (others.find((f) => f.key === params.get("by")) ?? others[0]) : undefined;

  const mapQuery = useQuery({
    queryKey: ["insights", "map", facet?.id, filters],
    queryFn: () => get<FacetMap>(`/insights/facets/${facet?.id}/map`, filters),
    enabled: !!facet,
    placeholderData: keepPreviousData,
    refetchInterval: (q) => (q.state.error ? false : 20_000),
  });
  const overlayQuery = useQuery({
    queryKey: ["insights", "map", overlayFacet?.id, filters],
    queryFn: () => get<FacetMap>(`/insights/facets/${overlayFacet?.id}/map`, filters),
    enabled: !!overlayFacet,
    placeholderData: keepPreviousData,
  });

  // when a run finishes, the map it changed is fetched again
  const running = facets.filter((f) => f.job?.status === "running").map((f) => f.id).join(",");
  const wasRunning = useRef("");
  useEffect(() => {
    if (wasRunning.current !== running) qc.invalidateQueries({ queryKey: ["insights", "map"] });
    wasRunning.current = running;
  }, [running, qc]);

  const refresh = (job?: InsightJob) => {
    if (job && facet) qc.setQueryData<InsightsOverview>(["insights"], (old) => (old ? { ...old, facets: old.facets.map((f) => (f.id === facet.id ? { ...f, job } : f)) } : old));
    qc.invalidateQueries({ queryKey: ["insights"] });
  };
  const read = useMutation({ mutationFn: (limit: number | null) => post<InsightJob>(`/insights/facets/${facet?.id}/read`, limit ? { limit } : {}), onSuccess: refresh });
  const rebuild = useMutation({
    mutationFn: () => post<InsightJob>(`/insights/facets/${facet?.id}/rebuild`, {}),
    onSuccess: (job) => {
      refresh(job);
      put({ row: null }); // the groups are made again: the opened row's number would name another one
    },
  });
  const add = useMutation({
    mutationFn: (body: { name: string; instruction: string }) => post<InsightFacetRow>("/insights/facets", body),
    onSuccess: (created) => {
      setAdding(false);
      put({ facet: created.key, row: null, g: null, s: null, fit: null, call: null, colour: null, by: null });
      refresh();
    },
  });
  const remove = useMutation({
    mutationFn: () => del(`/insights/facets/${facet?.id}`),
    onSuccess: () => {
      put({ facet: null, row: null, g: null, s: null, fit: null, call: null, colour: null, by: null });
      refresh();
    },
  });
  const setAuto = useMutation({ mutationFn: (auto: boolean) => patch<InsightFacetRow>(`/insights/facets/${facet?.id}`, { auto }), onSuccess: () => refresh() });

  const data = mapQuery.data && mapQuery.data.facet.id === facet?.id ? mapQuery.data : undefined;
  const overlay = overlayFacet && overlayQuery.data?.facet.id === overlayFacet.id ? overlayQuery.data : undefined;
  const points = data?.points ?? [];
  const query = (params.get("q") ?? "").trim().toLowerCase();

  // The "lens" is the facet whose groups are listed and picked: the map's own, or the one it is coloured by.
  const lensPoints = useMemo(() => {
    if (!overlay) return points as (MapPoint | undefined)[];
    const byCall = new Map(overlay.points.map((p) => [p.id, p]));
    return points.map((p) => byCall.get(p.id));
  }, [points, overlay]);
  const lensGroups = useMemo(() => (overlay ? recount(overlay.groups, lensPoints, points, overlay.deciding_metrics > 0) : (data?.groups ?? [])), [overlay, lensPoints, points, data]);
  const lensOf = useMemo(() => {
    const at = new Map<number, MapPoint | undefined>();
    points.forEach((p, i) => at.set(p.id, lensPoints[i]));
    return (p: MapPoint) => at.get(p.id);
  }, [points, lensPoints]);
  const groupByNo = useMemo(() => new Map(lensGroups.map((g) => [g.no, g])), [lensGroups]);
  const baseGroupByNo = useMemo(() => new Map((data?.groups ?? []).map((g) => [g.no, g])), [data]);

  const selection: Selection = useMemo(() => {
    const g = Number(params.get("g"));
    const fit = params.get("fit");
    if (g && groupByNo.has(g)) return { kind: "group", no: g, sub: Number(params.get("s")) || undefined };
    if (fit === "loose" || fit === "none") return { kind: "fit", fit };
    return null;
  }, [params, groupByNo]);
  const select = (s: Selection) => {
    put({ g: s?.kind === "group" ? s.no : null, s: s?.kind === "group" ? (s.sub ?? null) : null, fit: s?.kind === "fit" ? s.fit : null });
    if (s?.kind === "group") {
      setOpen((prev) => new Set(prev).add(s.no));
      const inside = points.filter((p) => {
        const lens = lensOf(p);
        return !!lens && lens.fit !== "none" && lens.g === s.no && (!s.sub || lens.s === s.sub);
      });
      if (!overlay) mapRef.current?.zoomTo(inside);
    }
  };

  const matches = useCallback(
    (p: MapPoint) => {
      if (!query) return true;
      if (p.text.toLowerCase().includes(query)) return true;
      const lens = lensOf(p);
      const group = lens && lens.fit !== "none" ? groupByNo.get(lens.g) : undefined;
      if (!group) return false;
      const sub = group.subs.find((s) => s.no === lens?.s);
      return [group.label, ...group.keywords, sub?.label ?? "", ...(sub?.keywords ?? [])].some((word) => word.toLowerCase().includes(query));
    },
    [query, lensOf, groupByNo],
  );
  const selected = useCallback(
    (p: MapPoint) => {
      if (!selection) return true;
      const lens = lensOf(p);
      if (!lens) return false;
      if (selection.kind === "fit") return lens.fit === selection.fit;
      return lens.fit !== "none" && lens.g === selection.no && (!selection.sub || lens.s === selection.sub);
    },
    [selection, lensOf],
  );
  // a dot the colouring facet has no answer for stays faint, so the ones that have one stand out
  const isFaded = useCallback((p: MapPoint) => !(selected(p) && matches(p) && lensOf(p)), [selected, matches, lensOf]);

  const colourOf = useCallback(
    (p: MapPoint) => {
      if (colour === "result") return p.ok === true ? palette.passed : p.ok === false ? palette.failed : palette.neutral;
      const lens = lensOf(p);
      const group = lens && lens.fit !== "none" ? groupByNo.get(lens.g) : undefined;
      return group ? palette.group(slotOf(group)) : palette.neutral;
    },
    [colour, palette, lensOf, groupByNo],
  );

  const listGroups: ListGroup[] = useMemo(() => {
    const hits = new Map<number, number>();
    if (query) {
      for (const p of points) {
        const lens = lensOf(p);
        if (lens && lens.fit !== "none" && matches(p)) hits.set(lens.g, (hits.get(lens.g) ?? 0) + 1);
      }
    }
    return lensGroups.map((g) => ({ ...g, dotColour: colour === "result" ? palette.neutral : palette.group(slotOf(g)), matches: query ? (hits.get(g.no) ?? 0) : null }));
  }, [lensGroups, points, lensOf, matches, query, colour, palette]);

  // outlines always follow the map's own groups, because they are what decides where a point sits
  const hulls: MapHull[] = useMemo(() => {
    if (!data) return [];
    const own = colour === "meaning";
    const picked = !overlay && selection?.kind === "group" ? selection : null;
    const corners = new Map<string, XY[]>();
    for (const p of points) {
      if (p.fit === "none") continue;
      for (const key of [`g${p.g}`, `g${p.g}s${p.s}`]) {
        const list = corners.get(key);
        if (list) list.push([p.x, p.y]);
        else corners.set(key, [[p.x, p.y]]);
      }
    }
    const out: MapHull[] = [];
    for (const g of data.groups) {
      const outline = convexHull(corners.get(`g${g.no}`) ?? []);
      if (outline.length === 0) continue;
      const tint = own ? palette.group(slotOf(g)) : palette.neutral;
      out.push({ key: `g${g.no}`, outline, label: `${g.no} · ${g.label}`, colour: tint, dot: own, picked: picked?.no === g.no && !picked.sub, faded: !!picked && picked.no !== g.no });
      if (picked?.no === g.no) {
        for (const s of g.subs) {
          const inner = convexHull(corners.get(`g${g.no}s${s.no}`) ?? []);
          if (inner.length) out.push({ key: `g${g.no}s${s.no}`, outline: inner, label: s.label, colour: tint, minor: true, picked: picked.sub === s.no });
        }
      }
    }
    return out;
  }, [data, points, colour, overlay, selection, palette]);

  const agentNames = useMemo(() => new Map((data?.agents ?? []).map((a) => [a.id, a.name])), [data]);
  const agentName = (id: number | null) => (id ? (agentNames.get(id) ?? "") : "");
  const where = (p: MapPoint, groups: Map<number, MapGroup>) => {
    const g = groups.get(p.g);
    if (!g) return "";
    const s = g.subs.find((x) => x.no === p.s);
    return `${g.no} · ${g.label}${s ? ` › ${s.label}` : ""}`;
  };
  const describe = (p: MapPoint) => {
    const lens = lensOf(p);
    const title = !lens ? `No answer yet for ${overlayFacet?.name ?? "this question"}` : lens.fit === "none" ? "Fits no group" : where(lens, groupByNo);
    const lines: string[] = [];
    if (overlay && lens) lines.push(`${overlayFacet?.name}: ${lens.text}`);
    if (overlay) lines.push(p.fit === "none" ? "On this map: fits no group" : `On this map: ${where(p, baseGroupByNo)}`);
    if (lens?.fit === "loose") lines.push("A loose fit for this group");
    if (lens?.fit === "none") lines.push(`Nearest group: ${where(lens, groupByNo)}`);
    lines.push([agentName(p.agent_id), p.at ? fmtRelative(p.at) : "", p.ok === true ? "Passed" : p.ok === false ? "Failed" : "Not scored"].filter(Boolean).join(" · "));
    return { title, lines };
  };
  const describeFit = (p: MapPoint) => {
    const place = where(p, baseGroupByNo);
    if (p.fit === "none") return `Fits no group. The nearest is ${place}.`;
    return `${p.fit === "loose" ? "A loose fit for" : "Sits in"} ${place}.${p.new ? " Placed when it arrived, after the map was built." : ""}`;
  };
  const noteFor = overlay ? (p: MapPoint) => (lensOf(p) ? `${overlayFacet?.name}: ${lensOf(p)?.text}` : null) : undefined;

  const focusId = Number(params.get("call")) || null;
  const focus = focusId ? (points.find((p) => p.id === focusId) ?? null) : null;
  const rows = useMemo(() => (selection || query ? points.filter((p) => selected(p) && matches(p)) : []), [points, selection, query, selected, matches]);
  const answered = useMemo(() => lensPoints.filter(Boolean).length, [lensPoints]);
  // drawn in this order: failed conversations last when colouring by result, so a few failures are not buried
  const drawn = useMemo(() => (colour === "result" ? [...points].sort((a, b) => Number(a.ok === false) - Number(b.ok === false)) : points), [points, colour]);
  const noGroup = useMemo(() => lensPoints.filter((p) => p?.fit === "none").length, [lensPoints]);
  const listTitle = overlay ? (overlayFacet?.name ?? "") : "Groups by meaning";

  const rebuildLabel = view === "map" ? "Rebuild map" : "Rebuild groups";
  const header = (
    <PageHeader
      kicker="Production"
      title="Insights"
      accent="what conversations are about."
      subtitle={view === "map" ? "Every conversation is a dot next to the ones that mean the same thing. Groups show what people ask for most, and the dots that fit nowhere show what is new." : "What customers ask for, most common first. Open a row to read its conversations."}
      actions={
        <>
          <div role="group" aria-label="View" className="inline-flex items-center gap-0.5 rounded-xl border border-line bg-zinc-100 p-[3px]">
            {(["list", "map"] as const).map((v) => (
              <UiButton
                key={v}
                variant="ghost"
                aria-pressed={view === v}
                data-testid={`insights-view-${v}`}
                title={v === "map" ? "Every conversation as a dot on a map, next to the ones that mean the same" : undefined}
                onClick={() => (v === "list" ? put({ view: null, g: null, s: null, fit: null, call: null }) : put({ view: "map" }))}
                className={cx("h-7 rounded-md px-3 text-[12.5px] font-medium", view === v ? "bg-panel font-semibold text-accent-600 shadow-sm hover:bg-panel hover:text-accent-600" : "text-zinc-600 hover:bg-transparent hover:text-ink")}
              >
                {v === "list" ? "List" : "Map"}
              </UiButton>
            ))}
          </div>
          <Select className="!h-8 !w-auto !py-0 !text-[12.5px]" value={agentId ?? "all"} onChange={(e) => put({ agent: e.target.value, g: null, s: null, call: null })} aria-label="Agent">
            <option value="all">All agents</option>
            {(data?.agents ?? []).map((a) => (
              <option key={a.id} value={a.id}>
                {a.name}
              </option>
            ))}
          </Select>
          <Select className="!h-8 !w-auto !py-0 !text-[12.5px]" value={range} onChange={(e) => put({ range: e.target.value === "all" ? null : e.target.value })} aria-label="Time range">
            {RANGES.map((r) => (
              <option key={r.value} value={r.value}>
                {r.label}
              </option>
            ))}
          </Select>
          {canEdit && facet?.map && (
            <Button
              icon={RefreshCw}
              busy={rebuild.isPending}
              disabled={facet.job?.status === "running"}
              onClick={() => rebuild.mutate()}
              title={`Groups everything again from scratch.${overview.data?.judge.ok ? ` One request to ${overview.data.judge.using} names the groups.` : ""}`}
            >
              {rebuildLabel}
            </Button>
          )}
        </>
      }
    />
  );

  return (
    <Page width="wide">
      {header}
      <QueryState query={overview} label="Loading insights">
        {(o) => {
          if (!facet) return null;
          const busy = facet.job?.status === "running";
          const body = () => {
            if (!facet.map) {
              if (busy) {
                return (
                  <Card>
                    <Loading label={facet.job?.stage || "Working"} />
                  </Card>
                );
              }
              if (o.conversations === 0) {
                return (
                  <Card>
                    <EmptyState icon={ChartScatter} title="No conversations" accent="to group yet." action={canEdit && <LinkButton to="/calls" variant="primary">Send or sync conversations</LinkButton>}>
                      Once conversations arrive, what each caller asked for is grouped with similar requests.
                    </EmptyState>
                  </Card>
                );
              }
              if (!canEdit) {
                return (
                  <Card>
                    <EmptyState icon={ChartScatter} title="No groups yet">
                      The groups appear here once an admin builds them.
                    </EmptyState>
                  </Card>
                );
              }
              return (
                <Card>
                  {facet.kind === "builtin" ? (
                    <EmptyState
                      icon={ChartScatter}
                      title="No groups yet"
                      accent="for what callers ask for."
                      action={
                        <Button variant="primary" busy={read.isPending} onClick={() => read.mutate(null)}>
                          Group {plural(facet.pending, "conversation")}
                        </Button>
                      }
                    >
                      This reads each caller's request and groups similar ones, on this machine. To name the groups, a few sample requests from each group are sent to your judge model. It takes a few seconds per thousand conversations. The first run also downloads a small
                      model once.
                    </EmptyState>
                  ) : (
                    <EmptyState icon={ChartScatter} title="Nothing read yet" accent="for this question.">
                      {facet.answered > 0
                        ? `The conversations read so far have answers but no groups. Press ${rebuildLabel} above.`
                        : "Choose how many conversations to read, above. The map appears when the first batch is done."}
                      {facet.answered > 0 && (
                        <div className="mt-3">
                          <Button variant="primary" busy={rebuild.isPending} onClick={() => rebuild.mutate()}>
                            Build the groups
                          </Button>
                        </div>
                      )}
                    </EmptyState>
                  )}
                </Card>
              );
            }
            if (!data) {
              return <Card>{mapQuery.isError ? <ErrorNote error={mapQuery.error} /> : <Loading label={view === "map" ? "Loading the map" : "Loading the list"} />}</Card>;
            }
            if (view === "list") {
              // the numbers of the last agent or period never stand under the new one's label
              if (mapQuery.isPlaceholderData) return <Card><Loading label="Loading the list" /></Card>;
              return (
                <InsightsList
                  data={data}
                  sort={sort}
                  onSort={(next) => put({ sort: next })}
                  open={openRow}
                  onOpen={(id) => put({ row: id })}
                  agentName={agentName}
                  periodLabel={RANGES.find((r) => r.value === range)?.phrase ?? ""}
                />
              );
            }
            return (
              <div className="grid gap-4 min-[1000px]:grid-cols-[272px_minmax(0,1fr)] min-[1480px]:h-[max(620px,calc(100vh-330px))] min-[1480px]:grid-cols-[272px_minmax(0,1fr)_324px]">
                <div className="flex max-h-[420px] min-h-0 flex-col min-[1000px]:h-[620px] min-[1000px]:max-h-none min-[1480px]:h-auto">
                  <GroupList
                    title={listTitle}
                    groups={listGroups}
                    selection={selection}
                    onSelect={select}
                    open={open}
                    onToggle={(no) =>
                      setOpen((prev) => {
                        const next = new Set(prev);
                        if (next.has(no)) next.delete(no);
                        else next.add(no);
                        return next;
                      })
                    }
                    onCollapseAll={() => setOpen(new Set())}
                    query={params.get("q") ?? ""}
                    onQuery={(q) => put({ q })}
                    noGroup={noGroup}
                    showFailed={colour === "result"}
                  />
                </div>

                <section className="card flex h-[620px] min-w-0 flex-col overflow-hidden min-[1480px]:h-auto">
                  <header className="flex flex-wrap items-center justify-between gap-2 border-b border-line px-3 py-2">
                    <div className="flex min-w-0 items-center gap-2">
                      <Segmented<ColourMode>
                        size="sm"
                        value={colour}
                        onChange={(v) => put({ colour: v === "meaning" ? null : v, g: null, s: null, fit: null })}
                        options={[
                          { value: "meaning", label: "Groups by meaning", title: "Colour each dot by the group it sits in" },
                          {
                            value: "facet",
                            label: others.length === 1 ? others[0].name : "Another question",
                            disabled: others.length === 0,
                            title: others.length === 0 ? canEdit ? "Add a custom question and read some conversations to colour this map by it" : "There is no other question to colour this map by" : "Keep the dots where they are and colour them by another question's groups",
                          },
                          { value: "result", label: "Passed or failed", title: "Colour each dot by whether the conversation passed its metrics" },
                        ]}
                      />
                      {colour === "facet" && others.length > 1 && (
                        <Select className="!h-7 !w-auto !py-0 !text-[12px]" value={overlayFacet?.key ?? ""} onChange={(e) => put({ by: e.target.value, g: null, s: null })} aria-label="Question to colour by">
                          {others.map((f) => (
                            <option key={f.id} value={f.key}>
                              {f.name}
                            </option>
                          ))}
                        </Select>
                      )}
                      {(mapQuery.isFetching || overlayQuery.isFetching) && <Spinner className="h-3.5 w-3.5 text-zinc-400" />}
                    </div>
                    <div className="flex items-center gap-3">
                      <CopyLink
                        link={() => {
                          const next = new URLSearchParams(params);
                          const view = mapRef.current?.view();
                          if (view) next.set("v", view);
                          if (facet.kind !== "builtin") next.set("facet", facet.key);
                          return `${window.location.origin}/insights?${next.toString()}`;
                        }}
                      />
                    </div>
                  </header>
                  <div className={`relative min-h-0 flex-1 transition-opacity ${mapQuery.isPlaceholderData ? "opacity-60" : ""}`}>
                      <MapCanvas
                        ref={mapRef}
                        className="!absolute inset-0"
                        points={drawn}
                        colourOf={colourOf}
                        isFaded={isFaded}
                        hulls={hulls}
                        focusId={focus?.id ?? null}
                        palette={palette}
                        fitKey={`${facet.id}:${data.map?.built_at ?? ""}:${agentId ?? "all"}:${range}`}
                        initialView={initialView.current}
                        onPickPoint={(p) => put({ call: p?.id ?? null })}
                        onPickHull={(key) => {
                          if (overlay) return;
                          const m = key ? /^g(\d+)(?:s(\d+))?$/.exec(key) : null;
                          select(m ? { kind: "group", no: Number(m[1]), sub: m[2] ? Number(m[2]) : undefined } : null);
                        }}
                        describe={describe}
                        showNew={data.totals.new > 0}
                        corner={
                          colour === "result" ? (
                            <span className="flex items-center gap-3">
                              {[
                                ["Passed", palette.passed],
                                ["Failed", palette.failed],
                                ["Not scored", palette.neutral],
                              ].map(([label, tint]) => (
                                <span key={label} className="inline-flex items-center gap-1.5">
                                  <span className="h-2 w-2 rounded-full" style={{ background: tint }} />
                                  {label}
                                </span>
                              ))}
                            </span>
                          ) : colour === "facet" && overlay ? (
                            `${answered.toLocaleString()} of ${points.length.toLocaleString()} dots have an answer; the rest are faint`
                          ) : undefined
                        }
                      />
                    {points.length === 0 && (
                      <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
                        <p className="max-w-xs text-center text-[13px] text-zinc-500">No conversations match this view. Try another agent or a longer time range.</p>
                      </div>
                    )}
                  </div>
                  {(data.totals.unplaced > 0 || data.map?.stale_model || data.totals.shown < data.totals.items) && (
                    <div className="border-t border-line px-3 py-2 text-[12px] text-zinc-600">
                      {data.map?.stale_model
                        ? "This map was drawn with an older version of the grouping. New conversations wait until it is rebuilt. "
                        : data.totals.unplaced > 0
                          ? `${plural(data.totals.unplaced, "conversation")} read but not on the map yet. ${canEdit ? `Rebuild the map to place ${data.totals.unplaced === 1 ? "it" : "them"}. ` : ""}`
                          : ""}
                      {data.totals.shown < data.totals.items ? `Showing the newest ${data.totals.shown.toLocaleString()} of ${data.totals.items.toLocaleString()} dots; the counts cover all of them.` : ""}
                    </div>
                  )}
                </section>

                <div className="flex max-h-[640px] min-h-0 flex-col min-[1000px]:col-span-2 min-[1480px]:col-span-1 min-[1480px]:max-h-none">
                  <DetailPanel
                    data={data}
                    groups={listGroups}
                    listTitle={overlay ? (overlayFacet?.name ?? "") : facet.name}
                    selection={selection}
                    search={query}
                    onSelect={select}
                    rows={rows}
                    focus={focus}
                    onFocus={(p, locate) => {
                      put({ call: p?.id ?? null });
                      if (p && locate) mapRef.current?.zoomTo([p, { x: p.x - 0.12, y: p.y - 0.12 }, { x: p.x + 0.12, y: p.y + 0.12 }]);
                    }}
                    agentName={agentName}
                    noteFor={noteFor}
                    describeFit={describeFit}
                  />
                </div>
              </div>
            );
          };
          return (
            <>
              <FacetBar
                overview={o}
                facet={facet}
                onPick={(key) => put({ facet: key === "request" ? null : key, row: null, g: null, s: null, fit: null, call: null, colour: null, by: null, q: null })}
                onAddClick={() => {
                  add.reset();
                  setAdding(true);
                }}
                onRead={(limit) => read.mutate(limit)}
                onDelete={() => remove.mutate()}
                onAuto={(on) => setAuto.mutate(on)}
                busy={read.isPending}
                error={read.error ?? rebuild.error ?? remove.error ?? setAuto.error}
              />
              {body()}
              {canEdit && <AddFacetModal key={adding ? "open" : "closed"} open={adding} onClose={() => setAdding(false)} onAdd={(name, instruction) => add.mutate({ name, instruction })} busy={add.isPending} error={add.error} judge={o.judge} />}
            </>
          );
        }}
      </QueryState>
    </Page>
  );
}
