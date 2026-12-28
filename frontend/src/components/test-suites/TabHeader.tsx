// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import type { ReactNode } from "react";
import { PageHeader } from "../ui";

/** The title every tab shares, its one line, its action and the tabs under it. */
export function TabHeader({ about, actions, tabs }: { about: string; actions?: ReactNode; tabs: ReactNode }) {
  return (
    <>
      <PageHeader title="Test suites" subtitle={about} actions={actions} />
      {tabs}
    </>
  );
}
