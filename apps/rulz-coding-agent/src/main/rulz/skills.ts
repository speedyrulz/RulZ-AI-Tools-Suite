// Skills of RulZ LLM Suite's Reverse Engineering sessions (LLM Suite 0.44.0: GET /v1/re/skills and
// GET /v1/re/skills/{name}): the parts that read what it sends, with the limits this app puts on it.

/** A valid skill name: lower-case letters, digits and hyphens, at most 64 characters. Others are dropped. */
export const SKILL_NAME = /^[a-z0-9][a-z0-9-]{0,63}$/
/** At most this many skills are taken from the list. */
export const MAX_SKILLS = 200
/** Descriptions are cut to this many characters. */
export const MAX_SKILL_DESCRIPTION = 300
/** A skill's text is cut to this many bytes. */
export const MAX_SKILL_BODY_BYTES = 64 * 1024
/** Added to the end of a skill that was cut. */
export const SKILL_CUT_NOTE = '\n\n[The rest of this skill was cut: it is longer than 64 KB.]'

export interface ReSkillSummary {
  name: string
  description: string
  source: 'bundled' | 'user'
}

/** GET /v1/re/skills: whether RulZ LLM Suite offers skills to analyse and clone tasks, and the skills there are. */
export interface ReSkillList {
  offer: boolean
  skills: ReSkillSummary[]
}

/** GET /v1/re/skills/{name}. `cut` is true when the text was longer than the limit. */
export interface ReSkillText {
  name: string
  description: string
  body: string
  cut: boolean
}

/** One line, single spaces, cut to MAX_SKILL_DESCRIPTION characters. */
export function cleanSkillDescription(text: unknown): string {
  const one = typeof text === 'string' ? text.replace(/\s+/g, ' ').trim() : ''
  return one.length > MAX_SKILL_DESCRIPTION ? `${one.slice(0, MAX_SKILL_DESCRIPTION - 1).trimEnd()}…` : one
}

/** Reads a GET /v1/re/skills body. Throws a sentence when it is not a skills list at all. */
export function parseReSkills(json: unknown): ReSkillList {
  const j = json as { offer?: unknown; skills?: unknown } | null
  if (!j || typeof j !== 'object' || !Array.isArray(j.skills)) throw new Error('RulZ LLM Suite sent a list of skills I could not read.')
  const seen = new Set<string>()
  const skills: ReSkillSummary[] = []
  for (const raw of j.skills) {
    if (skills.length >= MAX_SKILLS) break
    const s = raw as { name?: unknown; description?: unknown; source?: unknown } | null
    if (!s || typeof s.name !== 'string' || !SKILL_NAME.test(s.name) || seen.has(s.name)) continue
    seen.add(s.name)
    skills.push({ name: s.name, description: cleanSkillDescription(s.description), source: s.source === 'user' ? 'user' : 'bundled' })
  }
  return { offer: j.offer === true, skills }
}

/** The text cut to at most `maxBytes` of UTF-8, never in the middle of a character. */
function cutBytes(text: string, maxBytes: number): string {
  const buf = Buffer.from(text, 'utf8')
  if (buf.length <= maxBytes) return text
  return buf.subarray(0, maxBytes).toString('utf8').replace(/�+$/, '')
}

/** Reads a GET /v1/re/skills/{name} body (`asked` names the skill when the body does not). */
export function parseReSkill(json: unknown, asked: string): ReSkillText {
  const j = json as { name?: unknown; description?: unknown; body?: unknown } | null
  if (!j || typeof j !== 'object' || typeof j.body !== 'string') throw new Error('RulZ LLM Suite sent a skill I could not read.')
  const name = typeof j.name === 'string' && SKILL_NAME.test(j.name) ? j.name : asked
  const room = MAX_SKILL_BODY_BYTES - Buffer.byteLength(SKILL_CUT_NOTE, 'utf8')
  const cut = Buffer.byteLength(j.body, 'utf8') > MAX_SKILL_BODY_BYTES
  return { name, description: cleanSkillDescription(j.description), body: cut ? `${cutBytes(j.body, room)}${SKILL_CUT_NOTE}` : j.body, cut }
}
