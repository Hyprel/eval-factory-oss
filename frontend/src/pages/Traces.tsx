// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import type { ReactNode } from "react";
import { Traces } from "../components/Traces";
import { Page, PageHeader } from "../components/ui";

/** Project-wide traces: customers' production OTLP traces and the platform's own AI work. The Traces tab of Conversations. */
export default function TracesPage({ tabs }: { tabs?: ReactNode }) {
  return (
    <Page width="wide">
      <PageHeader
        kicker="Production"
        title="Conversations"
        subtitle="Every model and tool call: your agents' production traces and the platform's own AI work (evals, loop, replays, simulations, insights)."
      />
      {tabs}
      <Traces />
    </Page>
  );
}
