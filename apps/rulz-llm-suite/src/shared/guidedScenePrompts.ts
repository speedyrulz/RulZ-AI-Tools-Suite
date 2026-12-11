// The scene loop's prompts, schemas and parsers (docs/guided-writing-design.md 11.4). Desktop-only: main's scene jobs
// use it, the phone never does (sync-shared.mjs does not copy it). The task texts, schemas and parsers are copied from
// the S0 probe (_research/guided-s0/guided-prompts.ts) with the S0 wording kept; lines are only added around it.
// Reply names refer to bible entries by NAME: the jobs map them with resolveEntryRef / resolveSceneRefs.
import type { BibleEntry } from './novel'
import type { GuidedAnswer, GuidedRound, GuidedScenePlan } from './guidedScene'
import { GUIDED_SCENE_LIMITS } from './guidedScene'

export type Checked<T> = { ok: true; value: T } | { ok: false; error: string }

const STR = { type: 'string' }
const strList = { type: 'array', items: STR }

/** The JSON of a reply: the whole text, a ```json fence, or the outermost braces. */
export function extractJson(raw: string): { ok: true; value: unknown } | { ok: false; error: string } {
  const cands = [raw.trim()]
  const fence = raw.match(/```(?:json)?[ \t]*\r?\n?([\s\S]*?)```/i)
  if (fence) cands.push(fence[1].trim())
  const a = raw.indexOf('{')
  const b = raw.lastIndexOf('}')
  if (a >= 0 && b > a) cands.push(raw.slice(a, b + 1))
  for (const c of cands) {
    try {
      return { ok: true, value: JSON.parse(c) }
    } catch {
      /* next */
    }
  }
  return { ok: false, error: 'The reply is not valid JSON.' }
}

const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v)
const text = (v: unknown): string => (typeof v === 'string' ? v.trim() : '')
const list = (v: unknown): string[] | null => (Array.isArray(v) && v.every((x) => typeof x === 'string') ? (v as string[]).map((x) => x.trim()).filter(Boolean) : null)

// ---------------------------------------------------------------------------------------------
// Q&A before a scene
// ---------------------------------------------------------------------------------------------

export interface QaReply {
  recap: string
  questions: { question: string; suggestions: string[] }[]
}

export function qaTask(maxQuestions = 5): string {
  return [
    'You are about to write the scene described under "This scene". First check your understanding with the author.',
    '1. Write a recap of 3 to 5 plain sentences: what you plan for this scene, and the facts from the story so far that matter for it (where each character is, what they know or carry, how they stand with each other).',
    `2. Ask up to ${maxQuestions} questions about choices that would change how the scene is written and that the beats and the story so far do not already settle. Prefer concrete choices (how someone reacts, what is found, how the scene ends) over open-ended ones. Never ask about something the beats already decide. No yes/no questions. Ask fewer questions when little is open.`,
    '3. Give each question 2 or 3 short suggested answers the author could tap: each a complete answer of a few words up to one sentence, and clearly different from the others.',
    'Reply as JSON: {"recap": "...", "questions": [{"question": "...", "suggestions": ["...", "..."]}]}.'
  ].join('\n\n')
}

export const QA_SCHEMA = (maxQuestions = 5): object => ({
  type: 'object',
  additionalProperties: false,
  required: ['recap', 'questions'],
  properties: {
    recap: STR,
    questions: {
      type: 'array',
      minItems: 0,
      maxItems: maxQuestions,
      items: {
        type: 'object',
        additionalProperties: false,
        required: ['question', 'suggestions'],
        properties: { question: STR, suggestions: { type: 'array', minItems: 2, maxItems: 3, items: STR } }
      }
    }
  }
})

export function parseQa(raw: string, maxQuestions = 5): Checked<QaReply> {
  const j = extractJson(raw)
  if (!j.ok) return j
  if (!isObj(j.value)) return { ok: false, error: 'Not an object.' }
  const recap = text(j.value.recap)
  if (!recap) return { ok: false, error: 'The recap is empty.' }
  if (!Array.isArray(j.value.questions)) return { ok: false, error: 'questions is not a list.' }
  if (j.value.questions.length > maxQuestions) return { ok: false, error: `More than ${maxQuestions} questions.` }
  const questions: QaReply['questions'] = []
  for (const q of j.value.questions) {
    if (!isObj(q)) return { ok: false, error: 'A question is not an object.' }
    const question = text(q.question)
    const suggestions = list(q.suggestions)
    if (!question) return { ok: false, error: 'A question is empty.' }
    if (!suggestions || suggestions.length < 2 || suggestions.length > 3) return { ok: false, error: `"${question.slice(0, 40)}" needs 2 or 3 suggestions.` }
    questions.push({ question, suggestions })
  }
  return { ok: true, value: { recap, questions } }
}

/** The answer as the prompts give it: typed text, "(left to you)" for You decide, "(no answer)" for a blank. */
export function answerText(a: GuidedAnswer | undefined): string {
  if (!a || a.kind === 'blank') return '(no answer)'
  if (a.kind === 'youDecide') return '(left to you)'
  return a.text.trim() || '(no answer)'
}

/** Every submitted round's questions with their answers, in order, and the extra boxes ("Anything else: ..."). */
export function answeredQuestions(rounds: readonly GuidedRound[]): { answers: { question: string; answer: string }[]; extras: string[] } {
  const answers: { question: string; answer: string }[] = []
  const extras: string[] = []
  for (const r of rounds) {
    if (!r.answers) continue
    r.questions.forEach((q, i) => answers.push({ question: q.question, answer: answerText(r.answers?.[i]) }))
    if (r.extra.trim()) extras.push(r.extra.trim())
  }
  return { answers, extras }
}

/** Ask me more and Retry (11.4): qaTask plus the questions already asked, with the author's answers. */
export function qaMoreTask(rounds: readonly GuidedRound[], maxQuestions = 5): string {
  const { answers, extras } = answeredQuestions(rounds)
  if (answers.length === 0 && extras.length === 0) return qaTask(maxQuestions)
  const qa = answers.map((a, i) => `${i + 1}. ${a.question}\n   Answer: ${a.answer}`)
  for (const e of extras) qa.push(`Anything else: ${e}`)
  return [qaTask(maxQuestions), `Questions already asked, with the author's answers (do not ask them again):\n${qa.join('\n')}`].join('\n\n')
}

// ---------------------------------------------------------------------------------------------
// Scene plan
// ---------------------------------------------------------------------------------------------

export interface ScenePlanReply {
  beats: string[]
  pov: string
  present: string[]
  where: string
  mood: string
  mustInclude: string[]
  avoid: string[]
  targetWords: number
  ending: string
}

export function planTask(answers: { question: string; answer: string }[]): string {
  const qa = answers.map((a, i) => `${i + 1}. ${a.question}\n   Answer: ${a.answer}`).join('\n')
  return [
    'Make the plan for the scene under "This scene", using the story so far, the story bible and the author\'s answers below. Where an answer differs from the existing beats, the answer wins. Do not add events the author did not ask for.',
    `The author's answers:\n${qa}`,
    'The plan has: "beats" (3 to 7 short items, in order, each one concrete thing that happens), "pov" (the name of the point-of-view character), "present" (the names of everyone in the scene, a new character by the name the author gave), "where" (the place or places, one line), "mood" (a few words), "mustInclude" (details the scene must contain, from the answers), "avoid" (things it must not do, including resolving the scene early), "targetWords" (a whole number between 800 and 4000, matching the target length if one is given), and "ending" (one sentence: how the scene ends).',
    'Reply as JSON: {"beats": ["..."], "pov": "...", "present": ["..."], "where": "...", "mood": "...", "mustInclude": ["..."], "avoid": ["..."], "targetWords": 2000, "ending": "..."}.'
  ].join('\n\n')
}

/** The plan task of 11.4: answers / retry / redo over the submitted rounds, skip with no questions. */
export function planFromRoundsTask(rounds: readonly GuidedRound[]): string {
  const { answers, extras } = answeredQuestions(rounds)
  const parts = [planTask(answers)]
  if (answers.length === 0) parts.push('No questions were asked: plan from the beats and the story so far.')
  for (const e of extras) parts.push(`Anything else: ${e}`)
  return parts.join('\n\n')
}

/** Change something (11.4): the current plan as text and the note. */
export function planChangeTask(current: string, note: string): string {
  return [planTask([]), `The current plan:\n${current}`, `Change only what this note asks: ${note.trim()}`].join('\n\n')
}

export const PLAN_SCHEMA = {
  type: 'object',
  additionalProperties: false,
  required: ['beats', 'pov', 'present', 'where', 'mood', 'mustInclude', 'avoid', 'targetWords', 'ending'],
  properties: {
    beats: { type: 'array', minItems: 3, maxItems: 7, items: STR },
    pov: STR,
    present: strList,
    where: STR,
    mood: STR,
    mustInclude: strList,
    avoid: strList,
    // S3 widens S0's 300-6,000 to the story size limits (11.4).
    targetWords: { type: 'integer', minimum: GUIDED_SCENE_LIMITS.targetWordsMin, maximum: GUIDED_SCENE_LIMITS.targetWordsMax },
    ending: STR
  }
}

export function parsePlan(raw: string): Checked<ScenePlanReply> {
  const j = extractJson(raw)
  if (!j.ok) return j
  const o = j.value
  if (!isObj(o)) return { ok: false, error: 'Not an object.' }
  const beats = list(o.beats)
  const present = list(o.present)
  const mustInclude = list(o.mustInclude)
  const avoid = list(o.avoid)
  if (!beats || beats.length < 3 || beats.length > 7) return { ok: false, error: 'beats must be 3 to 7 items.' }
  if (!present) return { ok: false, error: 'present is not a list of names.' }
  if (!mustInclude || !avoid) return { ok: false, error: 'mustInclude or avoid is not a list.' }
  const targetWords = typeof o.targetWords === 'number' ? Math.round(o.targetWords) : NaN
  if (!Number.isFinite(targetWords) || targetWords < GUIDED_SCENE_LIMITS.targetWordsMin || targetWords > GUIDED_SCENE_LIMITS.targetWordsMax) {
    return { ok: false, error: 'targetWords out of range.' }
  }
  const pov = text(o.pov)
  const ending = text(o.ending)
  if (!pov || !ending) return { ok: false, error: 'pov or ending is empty.' }
  return { ok: true, value: { beats, pov, present, where: text(o.where), mood: text(o.mood), mustInclude, avoid, targetWords, ending } }
}

/** A plan as plain text for Change something (names, not ids). */
export function planAsText(plan: GuidedScenePlan, nameOf: (id: string) => string): string {
  const lines = plan.beats.map((b, i) => `${i + 1}. ${b}`)
  const pov = plan.pov ? nameOf(plan.pov) : plan.missingPov
  if (pov) lines.push(`POV: ${pov}`)
  const present = [...plan.present.map(nameOf), ...plan.missingPresent]
  if (present.length) lines.push(`Present: ${present.join('; ')}`)
  if (plan.where) lines.push(`Where: ${plan.where}`)
  if (plan.mood) lines.push(`Mood: ${plan.mood}`)
  if (plan.mustInclude.length) lines.push(`Must include: ${plan.mustInclude.join('; ')}`)
  if (plan.avoid.length) lines.push(`Avoid: ${plan.avoid.join('; ')}`)
  lines.push(`Target words: ${plan.targetWords}`)
  if (plan.ending) lines.push(`Ending: ${plan.ending}`)
  return lines.join('\n')
}

// ---------------------------------------------------------------------------------------------
// New entities in a scene
// ---------------------------------------------------------------------------------------------

export interface NewEntity {
  name: string
  kind: 'character' | 'place' | 'group' | 'item'
  aliases: string[]
  description: string
}

export function newEntitiesTask(known: string[]): string {
  return [
    'Read "The scene text" and list the named characters, places, groups and important items that this scene introduces and that are NOT already in the story bible.',
    `Already known (never list these, or any other name for them): ${known.join('; ')}.`,
    'Include a thing only if it has a proper name or a clear, lasting role in the story (a person who speaks or acts, a place where the action happens, an organisation, an object that matters to the plot). Leave out passing mentions, crowds, ordinary objects used once and anything only imagined or compared to something ("like a heron"). Use the name as the scene gives it. "aliases" are other names the scene uses for it. "description" is one sentence, using only what the scene says. If nothing is new, reply with an empty list.',
    'Reply as JSON: {"newEntities": [{"name": "...", "kind": "character", "aliases": [], "description": "..."}]}, where kind is one of character, place, group, item.'
  ].join('\n\n')
}

/** Every entry's name and aliases, for newEntitiesTask. */
export function knownNames(bible: readonly Pick<BibleEntry, 'name' | 'aliases'>[]): string[] {
  const out: string[] = []
  for (const e of bible) for (const n of [e.name, ...e.aliases]) if (n.trim() && !out.includes(n.trim())) out.push(n.trim())
  return out
}

export const NEW_ENTITIES_SCHEMA = {
  type: 'object',
  additionalProperties: false,
  required: ['newEntities'],
  properties: {
    newEntities: {
      type: 'array',
      minItems: 0,
      items: {
        type: 'object',
        additionalProperties: false,
        required: ['name', 'kind', 'aliases', 'description'],
        properties: { name: STR, kind: { type: 'string', enum: ['character', 'place', 'group', 'item'] }, aliases: strList, description: STR }
      }
    }
  }
}

export function parseNewEntities(raw: string): Checked<NewEntity[]> {
  const j = extractJson(raw)
  if (!j.ok) return j
  if (!isObj(j.value) || !Array.isArray(j.value.newEntities)) return { ok: false, error: 'newEntities is not a list.' }
  const out: NewEntity[] = []
  for (const e of j.value.newEntities) {
    if (!isObj(e)) return { ok: false, error: 'An entity is not an object.' }
    const name = text(e.name)
    const kind = text(e.kind).toLowerCase()
    if (!name) return { ok: false, error: 'An entity has no name.' }
    if (!['character', 'place', 'group', 'item'].includes(kind)) return { ok: false, error: `Unknown kind "${kind}".` }
    out.push({ name, kind: kind as NewEntity['kind'], aliases: list(e.aliases) ?? [], description: text(e.description) })
  }
  return { ok: true, value: out }
}

/**
 * The new-entries rule of 11.5: every entity is kept, in reply order, except a name or alias already in the bible
 * (named in `inBible`, for the note "Already in the story bible: Oskar"), a name repeated within the reply, and an
 * empty name or description.
 */
export function keptNewEntities(found: readonly NewEntity[], bible: readonly Pick<BibleEntry, 'name' | 'aliases'>[]): { kept: NewEntity[]; inBible: string[] } {
  const known = new Set(knownNames(bible).map((n) => n.toLowerCase()))
  const seen = new Set<string>()
  const kept: NewEntity[] = []
  const inBible: string[] = []
  for (const e of found) {
    const name = e.name.trim()
    if (!name || !e.description.trim()) continue
    const key = name.toLowerCase()
    if (known.has(key) || e.aliases.some((a) => known.has(a.trim().toLowerCase()))) {
      if (!inBible.includes(name)) inBible.push(name)
      continue
    }
    if (seen.has(key)) continue
    seen.add(key)
    kept.push({ ...e, name })
  }
  return { kept, inBible }
}

// ---------------------------------------------------------------------------------------------
// Whole-scene targeted change
// ---------------------------------------------------------------------------------------------

export interface ChangeReply {
  changes: { paragraph: number; newText: string }[]
}

export function numberedParagraphs(paragraphs: string[]): string {
  return paragraphs.map((p, i) => `[${i + 1}] ${p}`).join('\n\n')
}

export function changeTask(paragraphs: string[], note: string): string {
  return [
    'The scene below is split into numbered paragraphs. Apply the author\'s note by rewriting ONLY the paragraphs that need to change.',
    `The author's note: ${note}`,
    `The scene:\n\n${numberedParagraphs(paragraphs)}`,
    `Rules: "paragraph" is the number in square brackets (1 to ${paragraphs.length}); "newText" replaces that whole paragraph and has no number or brackets. Keep the voice, tense, point of view and every plot fact that the note does not touch. Do not merge, split, add or delete paragraphs, and do not list a paragraph you leave as it is. Order the list by paragraph number.`,
    'Reply as JSON: {"changes": [{"paragraph": 1, "newText": "..."}]}.'
  ].join('\n\n')
}

export const CHANGE_SCHEMA = {
  type: 'object',
  additionalProperties: false,
  required: ['changes'],
  properties: {
    changes: {
      type: 'array',
      minItems: 0,
      items: { type: 'object', additionalProperties: false, required: ['paragraph', 'newText'], properties: { paragraph: { type: 'integer', minimum: 1 }, newText: STR } }
    }
  }
}

export function parseChange(raw: string, paragraphCount: number): Checked<ChangeReply> {
  const j = extractJson(raw)
  if (!j.ok) return j
  if (!isObj(j.value) || !Array.isArray(j.value.changes)) return { ok: false, error: 'changes is not a list.' }
  const changes: ChangeReply['changes'] = []
  const seen = new Set<number>()
  for (const c of j.value.changes) {
    if (!isObj(c)) return { ok: false, error: 'A change is not an object.' }
    const paragraph = typeof c.paragraph === 'number' ? Math.round(c.paragraph) : NaN
    const newText = text(c.newText)
    if (!Number.isFinite(paragraph) || paragraph < 1 || paragraph > paragraphCount) return { ok: false, error: `Paragraph ${String(c.paragraph)} is out of range.` }
    if (seen.has(paragraph)) return { ok: false, error: `Paragraph ${paragraph} appears twice.` }
    if (!newText) return { ok: false, error: `Paragraph ${paragraph} has no new text.` }
    seen.add(paragraph)
    changes.push({ paragraph, newText })
  }
  return { ok: true, value: { changes } }
}

// ---------------------------------------------------------------------------------------------
// Job messages (11.4 failure rules)
// ---------------------------------------------------------------------------------------------

export const GUIDED_DECLINED = {
  questions: 'The model declined to write the questions. Try again, change the plan, or use another model.',
  plan: 'The model declined to write the plan. Try again, change your answers, or use another model.',
  change: 'The model declined to make the change. Try again, change the note, or use another model.',
  /** S4 (12.6). */
  check: 'The model declined to check the scene. Try again, or use another model.'
} as const

/** S4 (12.11): the questions job's reply budget for n questions per round: 1536 + 256 × max(0, n - 5). */
export function qaReplyTokens(questionsPerRound: number): number {
  return 1536 + 256 * Math.max(0, questionsPerRound - 5)
}

export const GUIDED_UNUSABLE = 'The reply could not be used.'
export const GUIDED_CUT_OFF = 'The reply was cut off before it was complete. Try again, or give the model a longer context.'
