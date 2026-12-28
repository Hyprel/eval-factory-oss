// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// "Add to suite": profiles first, then cases, through the ordinary routes. Pressing again adds only what is missing.
import { errorText, get, post } from "../../lib/api";
import type { Persona, Profile, Proposal, SuiteDetail, TestCase } from "../../lib/testSuites";

export interface Added { added: string[]; failed: string[]; notes: string[] }
export interface Progress {
  /** Proposal profile name to the id it has in the project. */
  profiles: Map<string, number>;
  /** The cases the suite had before the first press: a later one with a proposed name is ours. */
  before: Set<number> | null;
}
export const newProgress = (): Progress => ({ profiles: new Map(), before: null });

/** A saved profile is used for a proposed one of the same name when it has every variable the proposal needs. */
export function reusable(existing: Profile[], proposed: Proposal["profiles"][number]): Profile | undefined {
  const names = (p: Proposal["profiles"][number]) => [...Object.keys(p.main_agent_variables ?? {}), ...Object.keys(p.testing_agent_variables ?? {})];
  return existing.find((e) => e.name === proposed.name && names(proposed).every((n) => names(e).includes(n)));
}

export async function addProposal(suiteId: number, proposal: Proposal, progress: Progress): Promise<Added> {
  const out: Added = { added: [], failed: [], notes: [] };
  const [existing, personas, suite] = await Promise.all([get<Profile[]>("/test-profiles"), get<Persona[]>("/test-personas"), get<SuiteDetail>(`/test-suites/${suiteId}`)]);
  progress.before ??= new Set(suite.cases.map((c) => c.id));

  for (const p of proposal.profiles) {
    if (progress.profiles.has(p.name)) {
      out.added.push(`test profile "${p.name}"`);
      continue;
    }
    const same = reusable(existing, p);
    if (same) {
      progress.profiles.set(p.name, same.id);
      out.notes.push(`Your saved test profile "${p.name}" was used as it is.`);
      continue;
    }
    // the name is taken by a profile that lacks some variable: the new one gets the next free name
    let name = p.name;
    for (let n = 2; existing.some((e) => e.name === name); n++) name = `${p.name} (${n})`;
    try {
      const made = await post<Profile>("/test-profiles", { ...p, name });
      progress.profiles.set(p.name, made.id);
      existing.push(made);
      out.added.push(`test profile "${name}"`);
    } catch (err) {
      out.failed.push(`test profile "${p.name}" (${errorText(err)})`);
    }
  }

  const ours = suite.cases.filter((c) => !progress.before!.has(c.id));
  for (const c of proposal.cases) {
    const at = ours.findIndex((x) => x.name === c.name);
    if (at >= 0) {
      ours.splice(at, 1);
      out.added.push(`case "${c.name}"`);
      continue;
    }
    let profileId: number | null = null;
    if (c.profile_name) {
      profileId = progress.profiles.get(c.profile_name) ?? (proposal.profiles.some((p) => p.name === c.profile_name) ? null : (existing.find((e) => e.name === c.profile_name)?.id ?? null));
      if (profileId === null) {
        out.failed.push(`case "${c.name}" (its test profile "${c.profile_name}" is not there)`);
        continue;
      }
    }
    const persona = c.persona_name ? personas.find((p) => p.name === c.persona_name) : undefined;
    if (c.persona_name && !persona) out.notes.push(`Case "${c.name}": there is no persona "${c.persona_name}", so it has none.`);
    const { persona_name: _persona, profile_name: _profile, script, ...body } = c;
    try {
      await post<TestCase>(`/test-suites/${suiteId}/cases`, { ...body, ...(c.mode === "script" ? { script } : {}), persona_id: persona?.id ?? null, profile_id: profileId });
      out.added.push(`case "${c.name}"`);
    } catch (err) {
      out.failed.push(`case "${c.name}" (${errorText(err)})`);
    }
  }
  return out;
}
