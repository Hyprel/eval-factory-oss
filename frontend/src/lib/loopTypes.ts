// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import type { components } from "./api.gen";

type Schemas = components["schemas"];

/** Where one issue stands, in one word (the Loop page's status chip). */
export type IssueState = Schemas["LedgerIssue"]["state"];

/** A station an issue can reach on the loop. */
export type IssueStation = Schemas["LedgerIssue"]["reached"][number];

/** The loop headline, counted in root causes (issues), plus the conversations that feed it. */
export type IssueSummary = Schemas["LedgerIssueSummary"];

/** The period the summary's conversation counts cover: `days` (the tiles' window) or, without `days`, any date. */
export type LoopWindow = Schemas["LoopWindow"];

export type LoopSummary = Schemas["LoopSummary"];

export type LoopIssue = Schemas["LedgerIssue"];

export type LoopIssueList = Schemas["LoopIssueList"];
