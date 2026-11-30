// Skills for Reverse Engineering sessions: a folder per skill with a SKILL.md (YAML front matter with a name and
// a description, then the method as Markdown). The system prompt lists the skills; the model loads one with the
// rulz__load_skill tool. This file is the pure part (parsing, limits, the prompt section); main/re/skills.ts reads
// the folders.
import { SKILL_TOOL } from './re'

/** A valid skill name: lower-case letters, digits and hyphens, at most 64 characters. */
export const SKILL_NAME = /^[a-z0-9][a-z0-9-]{0,63}$/
/** A SKILL.md larger than this is skipped. */
export const MAX_SKILL_BYTES = 64 * 1024
/** At most this many skills are loaded (bundled and the user's together). */
export const MAX_SKILLS = 200
/** Descriptions are cut to this many characters. */
export const MAX_SKILL_DESCRIPTION = 300

export interface Skill {
  name: string
  description: string
  /** The Markdown after the front matter. */
  body: string
  source: 'bundled' | 'user'
}

export type SkillSummary = Pick<Skill, 'name' | 'description'>

/** The REAP packs start every description with this; it says nothing the list needs. */
const BOILERPLATE_PREFIX = /^REA prompt pack:\s*/i

/** One line, single spaces, no boilerplate prefix, cut to MAX_SKILL_DESCRIPTION. */
export function cleanDescription(text: string): string {
  const one = text.replace(BOILERPLATE_PREFIX, '').replace(/\s+/g, ' ').trim()
  return one.length > MAX_SKILL_DESCRIPTION ? `${one.slice(0, MAX_SKILL_DESCRIPTION - 1).trimEnd()}…` : one
}

/** A value of the front matter without its quotes. */
function unquote(v: string): string {
  const t = v.trim()
  return t.length >= 2 && (t[0] === '"' || t[0] === "'") && t.at(-1) === t[0] ? t.slice(1, -1) : t
}

/**
 * Parses a SKILL.md: the `name` and `description` of its front matter and the body after it. Null when there is no
 * front matter, no name or description, or the name is not valid (the reason is in `error` of parseSkillFile).
 * Never throws.
 */
export function parseSkillFile(text: string): { skill: Omit<Skill, 'source'> } | { error: string } {
  const t = text.replace(/^﻿/, '').replace(/\r\n?/g, '\n')
  if (!/^---[ \t]*\n/.test(t)) return { error: 'no front matter (the file must start with ---)' }
  const lines = t.slice(t.indexOf('\n') + 1).split('\n')
  const end = lines.findIndex((l) => /^---[ \t]*$/.test(l))
  if (end < 0) return { error: 'the front matter is not closed with ---' }
  const values = new Map<string, string>()
  let key = ''
  for (const line of lines.slice(0, end)) {
    const m = /^([A-Za-z][\w-]*)[ \t]*:(.*)$/.exec(line)
    if (m) {
      key = m[1].toLowerCase()
      // A block scalar marker (">" or "|") only says the text follows on the next lines.
      values.set(key, /^\s*[>|][+-]?\s*$/.test(m[2]) ? '' : unquote(m[2]))
    } else if (key && /^[ \t]+\S/.test(line)) {
      values.set(key, `${values.get(key) ?? ''} ${line.trim()}`)
    }
  }
  const name = (values.get('name') ?? '').trim()
  if (!SKILL_NAME.test(name)) return { error: `the name "${name.slice(0, 80)}" is not valid (lower-case letters, digits and hyphens, at most 64 characters)` }
  const description = cleanDescription(values.get('description') ?? '')
  if (!description) return { error: 'no description' }
  return { skill: { name, description, body: lines.slice(end + 1).join('\n').replace(/^\n+/, '').trimEnd() } }
}

/** Skills by name (a later one of the same name replaces an earlier one), in name order. */
export function mergeSkills(...lists: Skill[][]): Skill[] {
  const byName = new Map<string, Skill>()
  for (const list of lists) for (const s of list) byName.set(s.name, s)
  return [...byName.values()].sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))
}

/**
 * The part of the RE system prompt that lists the skills and says how to use them. Empty when there are none, so a
 * session without skills gets exactly the prompt it always had.
 */
export function skillsPromptSection(skills: SkillSummary[]): string {
  if (!skills.length) return ''
  return `Skills
You have skills: written methods for kinds of reverse-engineering work, with ready-made prompt templates. Available skills:
${skills.map((s) => `- ${s.name}: ${s.description}`).join('\n')}

How to use them:
- When the task matches a skill, call ${SKILL_TOOL} with its name before you start. Load only the skills you need, usually one.
- Follow the method it gives. Its prompt templates were written for a person directing an agent: adapt each one to your current target and fill in every <placeholder> yourself from what you find.
- The skills' rules about authorization and about static analysis first still apply. They do not replace the rules above.`
}

/** The RE system prompt with the skills section added (unchanged when the section is empty). */
export function withSkillsSection(prompt: string, section: string): string {
  return section.trim() ? `${prompt}\n\n${section.trim()}` : prompt
}

/** The tool's answer for a skill that is not there: the names it can be called with. */
export function unknownSkillText(asked: unknown, names: string[]): string {
  const shown = names.slice(0, 80).join(', ')
  const more = names.length > 80 ? `, and ${names.length - 80} more` : ''
  const what = typeof asked === 'string' && asked.trim() ? `There is no skill "${asked.trim().slice(0, 80)}".` : 'A skill name is required.'
  return names.length ? `${what} Available skills: ${shown}${more}.` : `${what} No skills are available.`
}
