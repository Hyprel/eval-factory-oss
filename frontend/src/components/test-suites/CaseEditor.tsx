// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// The case editor: four steps in any order. It saves from any step once the case is whole.
import { useQueryClient } from "@tanstack/react-query";
import { ChevronLeft, ChevronRight } from "lucide-react";
import { useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { patch, post } from "../../lib/api";
import { useMutationOnce } from "../../lib/hooks";
import { emptyScript, scriptOf, suiteKey, type SuiteDetail, type TestCase } from "../../lib/testSuites";
import { ErrorNote } from "../ui";
import { basicsProblem, type CaseForm, configProblem, formProblem, newStatement, scenarioProblem, toBody, toForm, toScript, triggerProblem, withPhrases } from "./caseForm";
import { BasicsStep } from "./BasicsStep";
import { ConfigStep } from "./ConfigStep";
import { CreateHeader } from "./CreateHeader";
import { CriteriaStep } from "./CriteriaStep";
import { ScenarioStep } from "./ScenarioStep";
import { useLeaveGuard } from "./useLeaveGuard";
import { useVariableInsert, VariableBar } from "./variables";
import { WizardStepper } from "./WizardStepper";

const STEPS = [
  { id: "scenario", title: "Scenario Input", subtitle: "What to test" },
  { id: "basics", title: "Basics", subtitle: "Name, persona & profile" },
  { id: "criteria", title: "Criteria", subtitle: "Pass criteria, optional" },
  { id: "config", title: "Configuration", subtitle: "Exit rules & limits, optional" },
] as const;
type Step = (typeof STEPS)[number]["id"];

/** Everything written, a script left behind by switching to Goal too: leaving would lose it. */
const written = (f: CaseForm) => JSON.stringify([toBody(f), toScript(f.script)]);

export function CaseEditor({ suite, testCase, onClose }: { suite: SuiteDetail; testCase?: TestCase; onClose: () => void }) {
  const qc = useQueryClient();
  const [form, setForm] = useState<CaseForm>(() => toForm(testCase, testCase ? scriptOf(testCase.script) : emptyScript()));
  const [start] = useState(() => written(form));
  const [step, setStep] = useState<Step>("scenario");
  // the limits have defaults, so their step counts as done only once someone has looked
  const [seenConfig, setSeenConfig] = useState(!!testCase);
  const [newProfile, setNewProfile] = useState(false);
  const set = (change: Partial<CaseForm>) => setForm((f) => ({ ...f, ...change }));
  const go = (to: Step) => {
    setForm((f) => ({ ...f, exit_phrases: withPhrases(f.exit_phrases, [f.exit_draft]), exit_draft: "" }));
    setStep(to);
    if (to === "config") setSeenConfig(true);
    window.scrollTo({ top: 0 });
  };
  const heading = useRef<HTMLHeadingElement>(null);
  // the button pressed can be gone on the next step, and the keyboard's place with it
  const turnTo = (to: Step) => {
    go(to);
    heading.current?.focus({ preventScroll: true });
  };
  const save = useMutationOnce({
    mutationFn: () => (testCase ? patch(`/test-cases/${testCase.id}`, toBody(form, testCase)) : post(`/test-suites/${suite.id}/cases`, toBody(form))),
    onSuccess: async () => {
      await qc.invalidateQueries({ queryKey: suiteKey(suite.id) });
      void qc.invalidateQueries({ queryKey: ["test-suites"], exact: true });
      leave.release();
      onClose();
    },
  });
  const dirty = newProfile || written(form) !== start;
  const leave = useLeaveGuard(dirty && !save.isSuccess, "The changes to this case are not saved. If you leave now, they are lost.");
  const insert = useVariableInsert();

  const bar = (onInsert: (name: string) => void) => <VariableBar value={form.profile_id} onChange={(profile_id) => set({ profile_id })} onInsert={onInsert} />;
  // with no statement on screen to put it in, the variable starts one
  const intoStatement = (name: string) => insert.insert(name) || set({ expected_outcome: [...form.expected_outcome, newStatement(`{{${name}}}`)] });

  const done: Record<Step, boolean> = {
    scenario: !scenarioProblem(form),
    basics: !basicsProblem(form),
    criteria: form.expected_outcome.some((s) => s.text.trim()) || form.metric_ids.length > 0,
    config: seenConfig && !configProblem(form) && !triggerProblem(form),
  };
  const at = STEPS.findIndex((s) => s.id === step);
  const lastStep = at === STEPS.length - 1;
  const problem = formProblem(form);
  const sentence = newProfile
    ? "Save or cancel the new test profile first."
    : save.isPending
      ? "Saving…"
      : problem || (lastStep ? "" : "The remaining steps are optional and already have defaults.");

  return (
    <div data-testid="case-editor" className="mx-auto max-w-[1080px]">
      {leave.dialog}
      <CreateHeader suite={suite} title={testCase ? "Edit test case" : "Create test case"} mode={testCase ? undefined : "manual"} />
      <div className="flex flex-col gap-4 lg:flex-row lg:items-start">
        <WizardStepper steps={STEPS.map((s) => ({ ...s, done: done[s.id] }))} current={step} disabled={newProfile} onGo={go} />
        <section className="card min-w-0 flex-1">
          <div className="flex items-baseline justify-between gap-3 border-b border-line px-5 py-3">
            <h2 ref={heading} tabIndex={-1} className="font-display text-[15px] font-semibold outline-none">{STEPS[at].title}</h2>
            <span className="tnum text-[12px] text-muted-foreground">
              Step {at + 1} of {STEPS.length}
            </span>
          </div>
          {/* what is typed while it saves would be lost */}
          <div className="p-5" inert={save.isPending}>
            {step === "scenario" ? (
              <ScenarioStep form={form} set={set} agentName={suite.agent_name} track={insert.track} variables={bar(insert.insert)} />
            ) : step === "basics" ? (
              <BasicsStep form={form} set={set} savedLanguage={testCase?.language ?? ""} newProfile={newProfile} onNewProfile={setNewProfile} />
            ) : step === "criteria" ? (
              <CriteriaStep form={form} set={set} track={insert.track} variables={bar(intoStatement)} />
            ) : (
              <ConfigStep form={form} set={set} />
            )}
          </div>
          {/* a press here keeps the focus where it is: leaving the exit phrase field would add a chip and move the button */}
          <div className="sticky bottom-0 z-10 flex flex-wrap items-center gap-x-3 gap-y-2 rounded-b-[7px] border-t border-line bg-zinc-50 px-5 py-3" onMouseDown={(e) => e.preventDefault()}>
            <ErrorNote error={save.error} className="w-full" />
            {at > 0 && (
              <Button variant="outline" disabled={newProfile} onClick={() => turnTo(STEPS[at - 1].id)}>
                <ChevronLeft aria-hidden />
                Back
              </Button>
            )}
            <p className="min-w-0 flex-1 basis-48 text-[12.5px] text-muted-foreground">{sentence}</p>
            <span className="ml-auto flex gap-2">
              {/* on the last step this button takes the place of Next: the second click of a double click on Next is not a save */}
              <Button variant={lastStep ? "default" : "outline"} disabled={!!problem || newProfile || save.isPending} onClick={(e) => e.detail < 2 && save.mutate()}>
                {testCase ? "Save changes" : "Create test case"}
              </Button>
              {!lastStep && (
                <Button disabled={newProfile} onClick={() => turnTo(STEPS[at + 1].id)}>
                  Next
                  <ChevronRight aria-hidden />
                </Button>
              )}
            </span>
          </div>
        </section>
      </div>
    </div>
  );
}
