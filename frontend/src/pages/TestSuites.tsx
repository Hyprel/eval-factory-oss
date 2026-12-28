// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useLocation } from "react-router-dom";
import { type PageTab, PageTabs, TabPanel, useTab } from "../components/PageTabs";
import { PersonasTab } from "../components/test-suites/PersonasTab";
import { ProfilesTab } from "../components/test-suites/ProfilesTab";
import { RunsTab } from "../components/test-suites/RunsTab";
import { SuitesTab } from "../components/test-suites/SuitesTab";
import { Page } from "../components/ui";

const TABS: PageTab[] = [
  { id: "suites", label: "Suites", to: "/test-suites" },
  { id: "runs", label: "Runs", to: "/test-suites/runs" },
  { id: "personas", label: "Personas", to: "/test-suites/personas" },
  { id: "profiles", label: "Test profiles", to: "/test-suites/profiles" },
];
const BODY = { suites: SuitesTab, runs: RunsTab, personas: PersonasTab, profiles: ProfilesTab };

export default function TestSuites() {
  const { pathname } = useLocation();
  const tab = useTab(TABS) as keyof typeof BODY;
  const Body = BODY[tab];
  return (
    <Page>
      <TabPanel tabs={TABS} testId="test-suites-tabs">
        <Body key={pathname} tabs={<PageTabs tabs={TABS} testId="test-suites-tabs" />} />
      </TabPanel>
    </Page>
  );
}
