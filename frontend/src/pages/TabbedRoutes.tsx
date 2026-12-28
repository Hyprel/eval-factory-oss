// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { PageTabs, type PageTab, TabPanel, useTab } from "../components/PageTabs";
import { useFeatureCheck } from "../lib/features";
import Calls from "./Calls";
import Monitor from "./Monitor";
import Overview from "./Overview";
import TracesPage from "./Traces";

/** Overview, with Trends as its second tab. A tab whose feature is off is absent. */
export function OverviewRoute() {
  const on = useFeatureCheck();
  const tabs: PageTab[] = [...(on("overview") ? [{ id: "overview", label: "Overview" }] : []), ...(on("online_evals") ? [{ id: "trends", label: "Trends" }] : [])];
  const tab = useTab(tabs);
  const strip = <PageTabs tabs={tabs} testId="overview-tabs" />;
  return <TabPanel tabs={tabs} testId="overview-tabs">{tab === "trends" ? <Monitor tabs={strip} /> : <Overview tabs={strip} />}</TabPanel>;
}

/** Conversations, with Traces as its second tab. A tab whose feature is off is absent. */
export function CallsRoute() {
  const on = useFeatureCheck();
  const tabs: PageTab[] = [...(on("conversations") ? [{ id: "conversations", label: "Conversations" }] : []), ...(on("traces") ? [{ id: "traces", label: "Traces" }] : [])];
  const tab = useTab(tabs);
  const strip = <PageTabs tabs={tabs} testId="calls-tabs" />;
  return <TabPanel tabs={tabs} testId="calls-tabs">{tab === "traces" ? <TracesPage tabs={strip} /> : <Calls tabs={strip} />}</TabPanel>;
}
