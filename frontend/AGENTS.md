# Frontend

Read `../DESIGN.md` first. `scripts/check-ui-primitives.sh` (unit tests and the ratchet) must pass before you hand work over.

## Components

- Use the shadcn/ui components in `src/components/ui/`, imported from `@/components/ui/<name>`. A missing primitive is
  installed from shadcn/ui (`components.json`), not hand-rolled. Theme tokens for night and paper are in `src/index.css`.
- `components/ui/legacy.tsx` (re-exported by `components/ui`) is the older kit. For `Button`, `Input`, `Textarea`, `Select`,
  `Card` and `Tabs` import the shadcn file instead of the barrel. Page, PageHeader, Pill, Modal and the rest exist only there.

## The UI ratchet

`scripts/check-ui.mjs` counts violations per file and rule (raw form elements, old-kit imports, off-theme colours, other
fonts, side forms, stacked code blocks, clear-text secrets, JSON fields, `window.confirm`) against `scripts/ui-baseline.json`.
A new violation fails with file, line, rule and fix. Fixing one fails until you lower the baseline:
`node scripts/check-ui.mjs --update`, then commit it. It does not check text sizes.

One line may break a rule with a reason, on it or the line above: `// ui-ok(<rule>): <reason>`. A reviewer reads each one.

## Never / always

- Never a permanent create or edit form beside a list. Always a button that opens a Dialog or a drawer.
- Never ask for JSON to configure something. Always one labelled field per key.
- Never show a secret as text. Always `type="password"`, one per secret, then a hint and "Replace".
- Never add a field nothing reads. `tests/test_no_dead_inputs.py` fails for a request field the backend never reads.
- Never stack code blocks. Always tabs, one visible, each with Copy.
- Never pick green, red or amber for a result yourself. Always `src/lib/evalRules.ts` or the verdict pills.
- Never replace a page people like with a flatter one. Fix what is wrong and keep the rest.
- Never make the user visit another page for something the form needs. Create it inline and come back.
- Never a select of internal ids. Always names.
- Never show a capability that does not work yet.
- Never `window.confirm`. Always the Dialog, saying what will be lost.
- Never leave a blank, a spinner for a whole page, or a bare error: empty state with one action, skeleton, error with Retry.

## Design skills and visual QA

- `scripts/setup-frontend-skills.sh` (`pnpm -C frontend run setup:skills`) installs the user-level `impeccable`, `shadcn`
  and `web-design-guidelines` skills. `scripts/check-frontend-skills.sh` runs before every push and fails when one is missing.
- Before handing UI work over, follow `.agents/skills/ui-visual-qa/SKILL.md`.
