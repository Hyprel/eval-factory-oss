# Eval Factory design

Eval Factory is an operating tool. Someone opens it to learn whether their agent is safe to ship, and what to fix.
Scanning and honesty beat decoration. Tokens live in `frontend/src/index.css`; this file says how to use them and never repeats values.

## Themes
`paper` (light) is the default, `night` the other. Every screen works in both; the navigation is dark in both. The accent is
cobalt. Colour comes from a token, never a raw
Tailwind family (`bg-blue-500`), so it follows the theme.

## Type
Three fonts, served by the app itself: Space Grotesk (`font-display`) for page titles, section headings and big numbers, Inter
for everything else, JetBrains Mono (`font-mono`) only for IDs, code and transcript times. No fourth. Page title 26px, big
number 30px, section headings 15 to 17px; body and tables as they are. Add no new `text-[..px]` size. Secondary text is
`muted-foreground`. Numbers in columns use `tnum`. Text is at least 4.5:1 on what it sits on, disabled and placeholder text too:
never fade text or a card with opacity.

## Space and shape
Root size is 14.5px. Card body `p-4`; table cells come from `.tbl`. Radius: buttons and fields 7px, cards and popovers 8px,
badges 6px. Shadow: `shadow-card` (paper only) on cards, `shadow-pop` on floating things.

## Colour
Neutrals: `canvas` page, `panel` card, `raised` dialog and menu, `field` control, `line` hairline, `ink` text,
`muted-foreground` secondary text, `link` links. `primary` is the one main action, selection and focus.
Green, red and amber mean a result, never decoration. No other colour families.
A metric's role (deciding, observational, informational) is a filter on the metrics table, not a group.

## Results
Only a certain pass is green. Never green for no data, a disabled metric, or a judge error. A judge error is neither pass
nor fail; `cannot_tell` is never a pass. No result is `–` (`fmtRate`), never `0` or `100%`. Say what happened in counts
(`5 of 571 failed`); never show a range ("between 1% and 100%") and never write "Cannot measure". Use `frontend/src/lib/evalRules.ts` and `VerdictPill` / `ScorePill`; a page never picks the colour
itself. Colour is never the only signal: the word is there too.

## Layout
Page widths: narrow 860, default 1240, wide 1560 (`Page`). Header: title, one line of context, actions on the right
(`PageHeader`). One primary button per view. One column by default; two only for a list plus the selected item, or
comparing two things. Never a permanent create or edit form beside a list.

## Tables
`.tbl`. The name is the first column and is the link; a list ordered by time puts the time first (conversations: time, then a short copyable ID). Numbers right-aligned. Row actions last and visible, not hover-only.
No rows: show the empty state, not an empty table. Narrow screens scroll the table, never the page.

## Dialog, drawer or page
- Dialog (`components/ui/dialog.tsx`): create or edit up to 6 fields; confirm something destructive.
- Drawer (shadcn Sheet, not installed yet: add it when first needed): look into a row without losing the list.
- Page: has a URL someone would share, or more than one section.
- Never a dialog on a dialog. Never `window.confirm`.

## Forms
Every field has a visible label. The hint says what the value changes. If nothing reads it, the field does not exist.
Errors sit under the field. A disabled Save always has its reason on screen. Delete says what is lost.

## Secrets and connections
One labelled password field per secret, named from the connector's `secret_names`. Never a JSON box. After saving show
only a hint and "Replace". A connection shows what uses it, on both ends.

## Code snippets
One block on screen; alternatives are tabs, each with Copy and real values filled in.

## Empty, loading, error
Empty: what this is, why it is empty, one action. Loading: a skeleton in the final shape. Error: what failed, what to do,
Retry. A failed load never looks like zero or empty.

## Words
Sentence case. Buttons are verb + noun ("Add source"). Use the sidebar's names. One word per thing: conversation (not call
or chat log), metric (not eval or check), root cause (not issue), customer (not caller). No slogans in titles.
