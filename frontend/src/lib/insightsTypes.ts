// Shapes returned by /api/v1/insights (see backend/app/insights.py).

import type { components } from "./api.gen";

type Schemas = components["schemas"];

export type Fit = Schemas["Fit"];
export type InsightJob = Schemas["InsightJob"];
/** The built map of a facet, as the overview summarises it. `named_by` is "" when groups carry keyword labels only, else the judge model that named them. */
export type FacetMapInfo = Schemas["MapInfo"];
/** A facet as the overview sends it: its row, how much it has read, its map and its job. POST and PATCH answer the row alone (`InsightFacetRow`). */
export type InsightFacet = Schemas["FacetSummary"];
export type InsightFacetRow = Schemas["InsightFacetRow"];
export type InsightsOverview = Schemas["InsightsOverview"];
/** What a group or sub-group counts. `new`: placed since the map was built. */
export type GroupCounts = Pick<Schemas["MapSub"], "count" | "loose" | "failed" | "scored" | "new">;
export type MapSub = Schemas["MapSub"];
export type MapGroup = Schemas["MapGroup"];
export type MapPoint = Schemas["MapPoint"];
export type FacetMap = Schemas["FacetMap"];

/** What is picked on the page. Group and sub-group numbers refer to the facet whose groups are listed on the left. */
export type Selection =
  | { kind: "group"; no: number; sub?: number }
  | { kind: "fit"; fit: "loose" | "none" }
  | null;

export type ColourMode = "meaning" | "facet" | "result";
