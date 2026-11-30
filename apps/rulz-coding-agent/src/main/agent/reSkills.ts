// Skills in RE tasks: which tasks get them, the part of the system prompt that lists them, and the load_skill tool.
// The skills themselves (SKILL.md methods) live in RulZ LLM Suite 0.44.0 and later; this app reads them over its API.
import type { ReOverview, ReSkillsStatus } from '@shared/types'
import { ServerError } from '../rulz/client'
import { SKILL_NAME, type ReSkillList, type ReSkillSummary, type ReSkillText } from '../rulz/skills'
import type { ToolOutcome } from './fileTools'
import { SKILL_TOOL } from './tools'

/** What a read of the skills came to: the list, or why there is none (an older LLM Suite, or a failed read). */
export type SkillsRead = { ok: true; offer: boolean; skills: ReSkillSummary[] } | { ok: false; reason: string }

export const SKILLS_OLD = 'Update RulZ LLM Suite to 0.44.0 or later to use skills.'
export const SKILLS_NONE = 'RulZ LLM Suite has no skills.'

/** Reads the skill list. Never throws: a 404 is an LLM Suite older than 0.44.0, anything else a failed read. */
export async function readSkills(client: { reSkills(): Promise<ReSkillList> }): Promise<SkillsRead> {
  try {
    const r = await client.reSkills()
    return { ok: true, offer: r.offer, skills: r.skills }
  } catch (e) {
    if (e instanceof ServerError && e.status === 404) return { ok: false, reason: SKILLS_OLD }
    return { ok: false, reason: `Could not read the skills from RulZ LLM Suite: ${e instanceof Error ? e.message : String(e)}` }
  }
}

/** What the RE overview tells the windows and the phone app about skills. */
export function skillsStatus(r: SkillsRead): ReSkillsStatus {
  if (!r.ok) return { available: false, count: 0, offer: false, reason: r.reason }
  return r.skills.length ? { available: true, count: r.skills.length, offer: r.offer } : { available: false, count: 0, offer: r.offer, reason: SKILLS_NONE }
}

/** The RE overview with the skills status added. The skills read runs beside it and never fails it. */
export async function reOverviewWithSkills(
  client: { reOverview(model?: string): Promise<ReOverview>; reSkills(): Promise<ReSkillList> },
  model?: string
): Promise<ReOverview> {
  const [overview, skills] = await Promise.all([client.reOverview(model), readSkills(client)])
  return { ...overview, skills: skillsStatus(skills) }
}

export type SkillsDecision = { skills: boolean } | { refuse: string }

/**
 * Whether a task gets skills, decided when it starts and never changed after.
 * - Analyse and clone tasks: yes when LLM Suite offers skills and has at least one; otherwise quietly no.
 * - Practice tasks (alone or in a batch run): only when asked for. Asked for but not possible is refused, because a
 *   practice task without skills would not be comparable with the others of its kind.
 */
export async function decideSkills(client: { reSkills(): Promise<ReSkillList> }, kind: 'analyse' | 'clone' | 'practice', asked: boolean): Promise<SkillsDecision> {
  if (kind === 'practice' && !asked) return { skills: false }
  const r = await readSkills(client)
  if (kind === 'practice') {
    if (r.ok && r.skills.length) return { skills: true }
    return { refuse: `Skills are turned on for this practice, but they cannot be offered. ${r.ok ? SKILLS_NONE : r.reason} Nothing was started: turn skills off to practise without them.` }
  }
  return { skills: r.ok && r.offer && r.skills.length > 0 }
}

/**
 * The part of the system prompt that lists the skills and says how to use them (the tool's name is the real one).
 * Empty when there are none, so a task without skills gets exactly the prompt it always had.
 */
export function skillsPromptSection(skills: ReSkillSummary[]): string {
  if (!skills.length) return ''
  return `## Skills
You have skills: written methods for kinds of reverse-engineering work, with ready-made prompt templates. Available skills:
${skills.map((s) => `- ${s.name} — ${s.description}`).join('\n')}

How to use them:
- When the task matches a skill, call ${SKILL_TOOL} with its name before you start. Load only the skills you need, usually one.
- Follow the method it gives. Its prompt templates were written for a person directing an agent: adapt each one to your current target and fill in every <placeholder> yourself from what you find.
- The skills' rules about authorization and about static analysis first still apply. They do not replace the rules above.`
}

/** The tool's answer for a skill that is not there: the names it can be called with. */
export function unknownSkillText(asked: unknown, names: string[]): string {
  const shown = names.slice(0, 80).join(', ')
  const more = names.length > 80 ? `, and ${names.length - 80} more` : ''
  const what = typeof asked === 'string' && asked.trim() ? `There is no skill "${asked.trim().slice(0, 80)}".` : 'A skill name is required.'
  return names.length ? `${what} Available skills: ${shown}${more}.` : `${what} No skills are available.`
}

/** A skill as the model sees it: its name and description as a heading, then the method. */
export function skillResultText(s: ReSkillText): string {
  return `# Skill: ${s.name}\n${s.description}\n\n${s.body}`
}

/**
 * load_skill: the text of one skill, read from RulZ LLM Suite. It only returns text (no file is touched, nothing is
 * run), so it never asks for approval. An unknown name, or a skill that cannot be read, is the tool's result, not an
 * exception.
 */
export async function runLoadSkill(
  args: Record<string, unknown>,
  skills: ReSkillSummary[],
  client: { reSkill(name: string): Promise<ReSkillText> }
): Promise<ToolOutcome> {
  const names = skills.map((s) => s.name)
  const asked = typeof args.name === 'string' ? args.name.trim() : ''
  if (!asked || !SKILL_NAME.test(asked) || !names.includes(asked)) return { text: unknownSkillText(args.name, names), isError: true }
  try {
    return { text: skillResultText(await client.reSkill(asked)), isError: false }
  } catch (e) {
    // A 404 or 400 from LLM Suite carries its own sentence (with the skills there are).
    return { text: `The skill "${asked}" could not be loaded: ${e instanceof Error ? e.message : String(e)}`, isError: true }
  }
}
