// Guided writing: prompts, reply schemas and reply parsers for the AI help in the wizards, and the packer that
// fits the story context into the model's window. Pure; main runs the job (gate, model, request), this file only
// builds the text and reads the reply. Desktop only. Design: docs/guided-writing-design.md, section 6.
//
// Every request runs with thinking off and a JSON schema (except `sample`, which is prose). A reply that does not
// parse is an error with the raw text; nothing is ever written to a file by a job.
import type { BibleEntry } from './novel'
import type {
  GuidedAssistKind,
  GuidedAssistRequest,
  GuidedExtraBlock,
  GuidedFillResult,
  GuidedInterviewResult,
  GuidedOptionsResult,
  GuidedResult,
  GuidedSampleResult,
  GuidedSuggestResult,
  GuidedTemplateId,
  GuidedValues
} from './guided'
import { cleanValue, fieldOf, GUIDED_TEMPLATES, type GuidedField } from './guidedTemplates'

// ---------------------------------------------------------------------------------------------
// Story context and the packer
// ---------------------------------------------------------------------------------------------

/** One block of the story context at several lengths, longest first. */
export interface ContextPart {
  id: string
  /** At least one text. The packer moves to the next one when the context is too long. */
  levels: string[]
  /** Never dropped (the overview and the style). */
  protect: boolean
}

export interface PackedContext {
  text: string
  /** Sum of the counted parts (the blank lines between parts are not counted). */
  tokens: number
  /** Ids of parts that were cut to a shorter text. */
  shortened: string[]
  /** Ids of parts that were left out. */
  dropped: string[]
  /** false when even the protected parts alone are over the limit. */
  fits: boolean
}

const ENTRY_LEVELS = [
  { lines: 12, chars: 1200 },
  { lines: 3, chars: 300 }
]

/** The first `max` characters, without half an emoji at the end (the model server refuses a request that holds one). */
export function cutText(text: string, max: number): string {
  return text.slice(0, max).replace(/[\uD800-\uDBFF]$/, '').trimEnd()
}

function firstLines(body: string, lines: number, chars: number): string {
  const kept = body
    .replace(/\r\n/g, '\n')
    .split('\n')
    .map((l) => l.trimEnd())
    .filter((l) => l.trim() !== '')
    .slice(0, lines)
    .join('\n')
  return kept.length > chars ? cutText(kept, chars) + '…' : kept
}

/**
 * The parts of the story context: the overview and the style (kept whole, never dropped), then every other bible
 * entry's name, kind and first lines, which the packer shortens first (to 3 lines, then to the name alone).
 */
export function storyContextParts(input: {
  overview: BibleEntry | null | undefined
  style: string
  povTense?: string
  entries: BibleEntry[]
  /** The entry being edited: its form is in the prompt already. */
  excludeId?: string | null
}): ContextPart[] {
  const parts: ContextPart[] = []
  const overview = input.overview?.body.trim() ?? ''
  if (overview) parts.push({ id: 'overview', levels: [`## Story overview\n${overview}`], protect: true })
  const style = [input.style.trim(), input.povTense?.trim() ? `Point of view and tense: ${input.povTense.trim()}` : '']
    .filter(Boolean)
    .join('\n')
  if (style) parts.push({ id: 'style', levels: [`## Writing style\n${style}`], protect: true })
  const lines: ContextPart[] = []
  for (const e of input.entries) {
    if (e.id === input.overview?.id || e.id === input.excludeId || e.id === 'story-overview') continue
    const head = `### ${e.name} (${e.kind})`
    const levels = ENTRY_LEVELS.map((l) => firstLines(e.body, l.lines, l.chars)).map((t) => (t ? `${head}\n${t}` : head))
    levels.push(head)
    lines.push({ id: e.id, levels: [...new Set(levels)], protect: false })
  }
  return [...parts, ...lines]
}

/**
 * Joins the parts into one block of at most `limit` tokens. While it is too long, the part that is largest now moves
 * to its next shorter text; when nothing can be shortened, the largest part that is not protected is left out.
 * `countTokens` is injected (and may be async); results are cached per text.
 */
export async function packStoryContext(
  parts: ContextPart[],
  countTokens: (text: string) => number | Promise<number>,
  limit: number
): Promise<PackedContext> {
  const cache = new Map<string, number>()
  const count = async (text: string): Promise<number> => {
    const hit = cache.get(text)
    if (hit !== undefined) return hit
    const n = Math.max(0, Math.ceil(await countTokens(text)))
    cache.set(text, n)
    return n
  }
  const live = parts.filter((p) => p.levels.length > 0 && p.levels[0] !== '')
  const level = live.map(() => 0)
  const tokens = await Promise.all(live.map((p) => count(p.levels[0])))
  const gone = live.map(() => false)
  const shortened = new Set<string>()
  let total = tokens.reduce((a, b) => a + b, 0)
  while (total > limit) {
    let best = -1
    for (let i = 0; i < live.length; i++) {
      if (gone[i] || level[i] + 1 >= live[i].levels.length) continue
      if (best < 0 || tokens[i] > tokens[best]) best = i
    }
    if (best < 0) break
    level[best]++
    shortened.add(live[best].id)
    const n = await count(live[best].levels[level[best]])
    total += n - tokens[best]
    tokens[best] = n
  }
  const dropped: string[] = []
  while (total > limit) {
    let best = -1
    for (let i = 0; i < live.length; i++) {
      if (gone[i] || live[i].protect) continue
      if (best < 0 || tokens[i] > tokens[best]) best = i
    }
    if (best < 0) break
    gone[best] = true
    dropped.push(live[best].id)
    shortened.delete(live[best].id)
    total -= tokens[best]
  }
  const text = live
    .map((p, i) => (gone[i] ? '' : p.levels[level[i]]))
    .filter((t) => t !== '')
    .join('\n\n')
  return { text, tokens: total, shortened: [...shortened], dropped, fits: total <= limit }
}

// ---------------------------------------------------------------------------------------------
// Prompts
// ---------------------------------------------------------------------------------------------

export interface AssistPrompt {
  system: string
  user: string
  /** JSON schema for the reply; null for `sample` (prose). */
  schema: object | null
  /** Reply budget: 1,024, or 2,048 for Interview answers and Describe my style. */
  maxTokens: number
}

export interface AssistPromptInput {
  req: GuidedAssistRequest
  /** The packed story context (see packStoryContext); may be empty for a new story. */
  context: string
  /** Names and aliases already in the bible (Suggest asks for new ones). */
  taken?: string[]
  /** 0.59.0 (14): the story's canon rules (canonRulesOf); every kind but Describe my style gets canonBlock(). */
  canon?: readonly string[]
}

/**
 * 0.59.0 (guided-writing-design.md 14): the canon rules block of every guided planning and writing request, or '' with
 * no rules (the request is then exactly what it was). A rule cannot end the block: a <canon_rules> or </canon_rules>
 * tag inside one is written with square brackets.
 */
export function canonBlock(rules: readonly string[]): string {
  if (rules.length === 0) return ''
  const safe = (rule: string): string => rule.replace(/<\s*(\/?)\s*canon_rules\s*>/gi, (_m, slash: string) => `[${slash}canon_rules]`)
  return [
    '## Canon rules',
    'The author has established these rules for this story. Follow every rule when planning or writing. Do not invent an ' +
      'exception. If the task asks for a check, report a supported conflict with a rule instead of changing the rule.',
    '',
    '<canon_rules>',
    ...rules.map((r, i) => `${i + 1}. ${safe(r)}`),
    '</canon_rules>'
  ].join('\n')
}

/** 0.59.0 (14): what a guided scene Check adds after its task when there are canon rules. */
export const SCENE_CHECK_CANON_TASK =
  'Check the scene against every canon rule. For an apparent break, quote the relevant scene text, explain the conflict, ' +
  'and put the exact rule in conflictsWith. Report only supported conflicts.'

const PASTED_WORDS = 3000

const BASE_SYSTEM =
  'You help an author plan a story before it is written. Stay consistent with the story notes you are given and ' +
  'do not contradict text the author wrote. Answer only with JSON that matches the schema, with no commentary.'

const STRING = { type: 'string' }

function capWords(text: string, words: number): string {
  const t = text.trim()
  const parts = t.split(/(\s+)/)
  let n = 0
  let end = 0
  for (let i = 0; i < parts.length; i++) {
    if (i % 2 === 0 && parts[i] !== '') {
      n++
      if (n > words) return t.slice(0, end).trimEnd()
    }
    end += parts[i].length
  }
  return t
}

function sizeWord(f: GuidedField): string {
  return f.size === 'line' ? 'one short line' : 'two to four sentences'
}

function filled(values: GuidedValues | undefined, id: string): boolean {
  return cleanValue(values?.[id] ?? '') !== ''
}

/** Fields with no text in the form now and none saved. */
export function emptyFieldsOf(req: Pick<GuidedAssistRequest, 'template' | 'values' | 'before'>): GuidedField[] {
  return GUIDED_TEMPLATES[req.template].fields.filter((f) => !filled(req.values, f.id) && !filled(req.before, f.id))
}

function formText(req: GuidedAssistRequest): string {
  const tpl = GUIDED_TEMPLATES[req.template]
  const lines = [`## The form the author is filling in: ${tpl.label}${req.name?.trim() ? ` "${req.name.trim()}"` : ''}`]
  for (const f of tpl.fields) {
    const v = cleanValue(req.values[f.id] ?? '')
    lines.push(v ? `${f.label}: ${v.includes('\n') ? '\n' + v : v}` : `${f.label}: (empty)`)
  }
  const extra: GuidedExtraBlock[] = req.extra ?? []
  if (extra.length > 0) {
    lines.push('', 'Other sections in the same file (written by the author):')
    for (const b of extra) lines.push(`### ${b.heading}`, b.text)
  }
  return lines.join('\n')
}

function fieldList(fields: GuidedField[]): string {
  return fields.map((f) => `- ${f.id} (${f.label}; ${sizeWord(f)}): ${f.hint}`).join('\n')
}

function joinBlocks(...blocks: string[]): string {
  return blocks.filter((b) => b.trim() !== '').join('\n\n')
}

const SUGGEST_NOUN: Record<GuidedTemplateId, string> = {
  overview: 'story ideas',
  style: 'style ideas',
  character: 'characters',
  place: 'places',
  world: 'world rules and ideas',
  group: 'groups (factions, families, organisations)',
  item: 'important items'
}

/** The schema of a reply (no schema for `sample`). */
export function assistSchema(kind: GuidedAssistKind, template: GuidedTemplateId, fieldIds?: string[]): object | null {
  const tpl = GUIDED_TEMPLATES[template]
  switch (kind) {
    case 'fill':
    case 'interviewFill':
    case 'describeStyle': {
      const ids = fieldIds ?? tpl.fields.map((f) => f.id)
      return {
        type: 'object',
        additionalProperties: false,
        required: ['values'],
        properties: {
          values: {
            type: 'object',
            additionalProperties: false,
            required: ids,
            properties: Object.fromEntries(ids.map((id) => [id, STRING]))
          }
        }
      }
    }
    case 'options':
      return {
        type: 'object',
        additionalProperties: false,
        required: ['options'],
        properties: { options: { type: 'array', minItems: 3, maxItems: 3, items: STRING } }
      }
    case 'interview':
      return {
        type: 'object',
        additionalProperties: false,
        required: ['questions'],
        properties: {
          questions: {
            type: 'array',
            minItems: 1,
            maxItems: 5,
            items: {
              type: 'object',
              additionalProperties: false,
              required: ['question', 'suggestion'],
              properties: { question: STRING, suggestion: STRING }
            }
          }
        }
      }
    case 'suggest':
      return {
        type: 'object',
        additionalProperties: false,
        required: ['cards'],
        properties: {
          cards: {
            type: 'array',
            minItems: 1,
            maxItems: 6,
            items: {
              type: 'object',
              additionalProperties: false,
              required: ['name', 'line'],
              properties: { name: STRING, line: STRING }
            }
          }
        }
      }
    case 'sample':
      return null
  }
}

/** The system and user text, the reply schema and the reply budget for one AI help request. */
export function buildAssistPrompt(input: AssistPromptInput): AssistPrompt {
  const { req, context } = input
  const tpl = GUIDED_TEMPLATES[req.template]
  const form = formText(req)
  // 0.59.0 (14): the canon rules follow the story notes ('' without rules, so the text is what it was).
  const notes = joinBlocks(context.trim() ? `Story notes:\n\n${context.trim()}` : 'Story notes: none yet.', req.kind === 'describeStyle' ? '' : canonBlock(input.canon ?? []))
  switch (req.kind) {
    case 'fill': {
      const empty = emptyFieldsOf(req)
      return {
        system: BASE_SYSTEM,
        user: joinBlocks(
          notes,
          form,
          `Fill in these empty fields:\n${fieldList(empty)}`,
          'Do not repeat or change fields that already have text. Write each answer in plain text without headings. ' +
            'If you have nothing good for a field, use an empty string.'
        ),
        schema: assistSchema('fill', req.template, empty.map((f) => f.id)),
        maxTokens: 1024
      }
    }
    case 'options': {
      const f = fieldOf(req.template, req.fieldId ?? '')
      if (!f) throw new Error(`Unknown field "${req.fieldId ?? ''}" for the ${tpl.label} form.`)
      const current = cleanValue(req.values[f.id] ?? '')
      return {
        system: BASE_SYSTEM,
        user: joinBlocks(
          notes,
          form,
          `Write 3 different options for the field "${f.label}" (${f.hint}). Each option is ${sizeWord(f)}, stands on its own, ` +
            `fits the story notes and differs clearly from the other two.` +
            (current ? ` The author's text so far, which the options may build on: ${current}` : '')
        ),
        schema: assistSchema('options', req.template),
        maxTokens: 1024
      }
    }
    case 'interview': {
      const empty = emptyFieldsOf(req)
      return {
        system: BASE_SYSTEM,
        user: joinBlocks(
          notes,
          form,
          `Ask the author 3 to 5 short questions that would let you fill in these empty fields:\n${fieldList(empty)}`,
          'Ask about the most important gaps first. Give each question a suggested answer that fits the story notes, ' +
            'which the author can accept or change.'
        ),
        schema: assistSchema('interview', req.template),
        maxTokens: 1024
      }
    }
    case 'interviewFill': {
      const empty = emptyFieldsOf(req)
      const qs = req.questions ?? []
      const qa = qs.map((q, i) => `Question: ${q}\nAnswer: ${(req.answers?.[i] ?? '').trim() || '(no answer)'}`).join('\n\n')
      return {
        system: BASE_SYSTEM,
        user: joinBlocks(
          notes,
          form,
          `The author answered these questions:\n\n${qa}`,
          `Use the answers to fill in these empty fields, keeping the author's wording where you can:\n${fieldList(empty)}`,
          'Do not repeat or change fields that already have text. If the answers say nothing about a field, use an empty string.'
        ),
        schema: assistSchema('interviewFill', req.template, empty.map((f) => f.id)),
        maxTokens: 2048
      }
    }
    case 'suggest': {
      const taken = (input.taken ?? []).filter((n) => n.trim() !== '')
      return {
        system: BASE_SYSTEM,
        user: joinBlocks(
          notes,
          `Suggest up to 6 ${SUGGEST_NOUN[req.template]} for this story. Give each a name and one line saying who or what it is ` +
            'and why the story needs it. Make them different from each other.',
          taken.length > 0 ? `These names are already in the story, so do not suggest them: ${taken.join(', ')}.` : ''
        ),
        schema: assistSchema('suggest', req.template),
        maxTokens: 1024
      }
    }
    case 'sample':
      return {
        system:
          'You are a fiction writer. Write only the story text: no title, no commentary, no quotation marks around it. ' +
          'Follow the writing style notes exactly.',
        user: joinBlocks(
          notes,
          form,
          'Write about 150 words of a scene from this story in the style described by the form. Pick a moment that fits ' +
            'the story notes; make it concrete rather than a summary.'
        ),
        schema: null,
        maxTokens: 1024
      }
    case 'describeStyle': {
      const pasted = capWords(req.pasted ?? '', PASTED_WORDS)
      return {
        system: BASE_SYSTEM,
        user: joinBlocks(
          'Here is a piece of writing the author likes:\n\n```\n' + pasted + '\n```',
          `Describe how it is written as style notes for these fields:\n${fieldList(GUIDED_TEMPLATES.style.fields)}`,
          'Describe the style; do not retell the text or copy its sentences. If the text shows nothing about a field, ' +
            'use an empty string.'
        ),
        schema: assistSchema('describeStyle', 'style'),
        maxTokens: 2048
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Replies
// ---------------------------------------------------------------------------------------------

export interface ParseContext {
  template: GuidedTemplateId
  /** The form as it is now and as last saved: a field with text in either is never overwritten by fill. */
  current?: GuidedValues
  before?: GuidedValues
  /** Suggest: names and aliases already in the bible (compared ignoring case and extra spaces). */
  taken?: string[]
}

export type ParsedAssist =
  | { ok: true; result: GuidedResult; warnings: string[] }
  | { ok: false; error: string; raw: string }

const MAX_QUESTIONS = 5
const MAX_CARDS = 6

// The JSON may be the whole reply, inside a ```json fence, or after some leading text.
function jsonCandidates(raw: string): string[] {
  const candidates: string[] = [raw.trim()]
  const fence = raw.match(/```(?:json)?[ \t]*\r?\n?([\s\S]*?)```/i)
  if (fence) candidates.push(fence[1].trim())
  const start = raw.indexOf('{')
  const end = raw.lastIndexOf('}')
  if (start >= 0 && end > start) candidates.push(raw.slice(start, end + 1))
  return candidates
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v)
}

function readObject(raw: string): { value: Record<string, unknown> } | { error: string } {
  for (const c of jsonCandidates(raw)) {
    try {
      const v: unknown = JSON.parse(c)
      if (isRecord(v)) return { value: v }
    } catch {
      /* try the next candidate */
    }
  }
  return { error: 'The reply is not valid JSON.' }
}

function wrongShape(where: string, what: string): string {
  return `The reply has the wrong shape (${where}: ${what}).`
}

/** Text from a model for one field: LF, `##` lines demoted (they would split the section), one line for line fields. */
function fieldText(field: GuidedField | undefined, text: string): string {
  let v = cleanValue(text).replace(/^## /gm, '### ')
  if (field?.size === 'line') v = v.replace(/\s*\n\s*/g, ' ')
  return v.trim()
}

function oneLine(text: string): string {
  return text.replace(/\s+/g, ' ').trim()
}

function normName(name: string): string {
  return oneLine(name).toLowerCase()
}

function parseValues(
  obj: Record<string, unknown>,
  ctx: ParseContext,
  keepFilled: boolean
): { ok: true; values: GuidedValues; warnings: string[] } | { ok: false; error: string } {
  const raw = obj.values
  if (!isRecord(raw)) return { ok: false, error: wrongShape('values', 'expected an object') }
  const values: GuidedValues = {}
  const warnings: string[] = []
  for (const [id, v] of Object.entries(raw)) {
    const field = fieldOf(ctx.template, id)
    if (!field) {
      warnings.push(`The reply had a field the form does not have ("${id}"); it was left out.`)
      continue
    }
    if (typeof v !== 'string') continue
    const text = fieldText(field, v)
    if (text === '') continue
    if (!keepFilled && (filled(ctx.current, id) || filled(ctx.before, id))) {
      warnings.push(`${field.label} already has text, so the suggestion for it was left out.`)
      continue
    }
    values[id] = text
  }
  return { ok: true, values, warnings }
}

export function parseFillReply(raw: string, ctx: ParseContext): ParsedAssist {
  const o = readObject(raw)
  if ('error' in o) return { ok: false, error: o.error, raw }
  const p = parseValues(o.value, ctx, false)
  if (!p.ok) return { ok: false, error: p.error, raw }
  return { ok: true, result: { values: p.values } satisfies GuidedFillResult, warnings: p.warnings }
}

/** Describe my style: only the style form's field ids; the author reviews each value, so filled fields are not dropped. */
export function parseDescribeStyleReply(raw: string): ParsedAssist {
  const o = readObject(raw)
  if ('error' in o) return { ok: false, error: o.error, raw }
  const p = parseValues(o.value, { template: 'style' }, true)
  if (!p.ok) return { ok: false, error: p.error, raw }
  return { ok: true, result: { values: p.values } satisfies GuidedFillResult, warnings: p.warnings }
}

export function parseOptionsReply(raw: string, ctx: ParseContext & { fieldId?: string }): ParsedAssist {
  const o = readObject(raw)
  if ('error' in o) return { ok: false, error: o.error, raw }
  const list = o.value.options
  if (!Array.isArray(list)) return { ok: false, error: wrongShape('options', 'expected a list'), raw }
  if (list.length !== 3) return { ok: false, error: `The reply has ${list.length} options instead of 3.`, raw }
  const field = ctx.fieldId ? fieldOf(ctx.template, ctx.fieldId) : undefined
  const options: string[] = []
  for (const item of list) {
    const text = typeof item === 'string' ? fieldText(field, item) : ''
    if (text === '') return { ok: false, error: 'An option is empty.', raw }
    options.push(text)
  }
  if (new Set(options.map(normName)).size !== options.length) return { ok: false, error: 'Two of the options are the same.', raw }
  return { ok: true, result: { options } satisfies GuidedOptionsResult, warnings: [] }
}

export function parseInterviewReply(raw: string): ParsedAssist {
  const o = readObject(raw)
  if ('error' in o) return { ok: false, error: o.error, raw }
  const list = o.value.questions
  if (!Array.isArray(list)) return { ok: false, error: wrongShape('questions', 'expected a list'), raw }
  const questions: GuidedInterviewResult['questions'] = []
  for (const item of list) {
    if (typeof item === 'string') {
      if (oneLine(item)) questions.push({ question: oneLine(item), suggestion: '' })
    } else if (isRecord(item) && typeof item.question === 'string' && oneLine(item.question)) {
      questions.push({
        question: oneLine(item.question),
        suggestion: typeof item.suggestion === 'string' ? cleanValue(item.suggestion) : ''
      })
    }
  }
  if (questions.length === 0) return { ok: false, error: 'The reply has no questions.', raw }
  const warnings: string[] = []
  if (questions.length > MAX_QUESTIONS) {
    warnings.push(`The reply had ${questions.length} questions; the first ${MAX_QUESTIONS} are shown.`)
    questions.length = MAX_QUESTIONS
  }
  return { ok: true, result: { questions } satisfies GuidedInterviewResult, warnings }
}

export function parseSuggestReply(raw: string, ctx: Pick<ParseContext, 'taken'>): ParsedAssist {
  const o = readObject(raw)
  if ('error' in o) return { ok: false, error: o.error, raw }
  const list = o.value.cards
  if (!Array.isArray(list)) return { ok: false, error: wrongShape('cards', 'expected a list'), raw }
  const taken = new Set((ctx.taken ?? []).map(normName))
  const seen = new Set<string>()
  const cards: GuidedSuggestResult['cards'] = []
  const warnings: string[] = []
  for (const item of list) {
    if (!isRecord(item) || typeof item.name !== 'string') continue
    const name = oneLine(item.name)
    if (name === '') continue
    const key = normName(name)
    if (taken.has(key)) {
      warnings.push(`"${name}" is already in the story, so it was left out.`)
      continue
    }
    if (seen.has(key)) continue
    seen.add(key)
    cards.push({ name, line: typeof item.line === 'string' ? oneLine(item.line) : '' })
  }
  if (cards.length === 0) return { ok: false, error: 'The reply has no new names.', raw }
  if (cards.length > MAX_CARDS) {
    warnings.push(`The reply had ${cards.length} suggestions; the first ${MAX_CARDS} are shown.`)
    cards.length = MAX_CARDS
  }
  return { ok: true, result: { cards } satisfies GuidedSuggestResult, warnings }
}

/** A sample is prose: an optional ``` fence and quotes around the whole text are removed. */
export function parseSampleReply(raw: string): ParsedAssist {
  let text = raw.trim()
  const fence = /^```[a-z]*[ \t]*\r?\n([\s\S]*?)\r?\n?```$/i.exec(text)
  if (fence) text = fence[1].trim()
  if (/^"[\s\S]*"$/.test(text) && !text.slice(1, -1).includes('"')) text = text.slice(1, -1).trim()
  if (text === '') return { ok: false, error: 'The sample is empty.', raw }
  return { ok: true, result: { text } satisfies GuidedSampleResult, warnings: [] }
}

/** Reads the reply of one AI help job; `ctx.fieldId` is the field of an `options` job. */
export function parseAssistReply(kind: GuidedAssistKind, raw: string, ctx: ParseContext & { fieldId?: string }): ParsedAssist {
  switch (kind) {
    case 'fill':
    case 'interviewFill':
      return parseFillReply(raw, ctx)
    case 'options':
      return parseOptionsReply(raw, ctx)
    case 'interview':
      return parseInterviewReply(raw)
    case 'suggest':
      return parseSuggestReply(raw, ctx)
    case 'sample':
      return parseSampleReply(raw)
    case 'describeStyle':
      return parseDescribeStyleReply(raw)
  }
}

/** Names and aliases of the bible entries, for Suggest's prompt and parser. */
export function takenNames(entries: Pick<BibleEntry, 'name' | 'aliases'>[]): string[] {
  return entries.flatMap((e) => [e.name, ...e.aliases]).filter((n) => n.trim() !== '')
}
