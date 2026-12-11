// Guided writing S2: prompts, reply schemas and parsers of the planning jobs (Plan chapters, Redo a chapter, Plan
// scenes, Plan all remaining, Story check), and the Story check's Open targets. Pure and desktop only; main runs the
// jobs (src/main/guided/planRuns.ts). Design: docs/guided-writing-design.md, section 10.3.
//
// The prompts reuse what S0 ran: systemText('outlineChapters' | 'outlineScenes', ...) and the taskText wording, the
// OUTLINE_*_SCHEMA schemas and the parseOutline* parsers, with guided lines added around them.
import { z } from 'zod'
import { GUIDED_OVERVIEW_ID, GUIDED_PLAN_LIMITS, type GuidedDocRef, type GuidedOpenTarget, type GuidedSceneRange, type GuidedScenesProposal } from './guided'
import type { ContextPart } from './guidedPrompts'
import { splitEnding, templateOfKind } from './guidedTemplates'
import type { BibleEntry, NovelChapter, NovelOutline } from './novel'
import { isBlankChapter } from './novelOutline'
import { OUTLINE_CHAPTERS_SCHEMA, OUTLINE_SCENES_SCHEMA, resolveEntryRef, systemText, taskText } from './novelPrompts'
import { entryIdList } from './novelRun'

// ---------------------------------------------------------------------------------------------
// Budgets, schemas, refusals
// ---------------------------------------------------------------------------------------------

const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v))

/**
 * Reply budget of Plan chapters: clamp(256 + 110 x count, 1024, 11264), about 110 tokens a chapter up to the
 * 100-chapter limit (the cap was 4096 while the limit was 40, which already pinched a 40-chapter plan).
 */
export const chaptersBudget = (count: number): number => clamp(256 + 110 * count, 1024, 11_264)
/** Reply budget of Plan scenes (and of each chapter of Plan all remaining): clamp(256 + 220 x count, 1024, 3072). */
export const scenesBudget = (count: number): number => clamp(256 + 220 * count, 1024, 3072)
export const REDO_BUDGET = 1024
export const STORY_CHECK_BUDGET = 2048

/** OUTLINE_CHAPTERS_SCHEMA with one chapter: the redo reply. */
export const REDO_CHAPTER_SCHEMA = {
  ...OUTLINE_CHAPTERS_SCHEMA,
  properties: { chapters: { ...OUTLINE_CHAPTERS_SCHEMA.properties.chapters, maxItems: 1 } }
}

export const STORY_CHECK_SCHEMA = {
  type: 'object',
  additionalProperties: false,
  required: ['findings'],
  properties: {
    findings: {
      type: 'array',
      maxItems: GUIDED_PLAN_LIMITS.findings,
      items: {
        type: 'object',
        additionalProperties: false,
        required: ['kind', 'text', 'where'],
        properties: {
          kind: { type: 'string', enum: ['gap', 'contradiction'] },
          text: { type: 'string' },
          where: { type: 'string' }
        }
      }
    }
  }
}

export { OUTLINE_CHAPTERS_SCHEMA, OUTLINE_SCENES_SCHEMA }

export const PLAN_REFUSAL_MESSAGE = 'The model declined to plan this. Try again, change the note, or use another model.'

/** A reply with no JSON whose start reads like a refusal ("I can't", "I cannot", "I'm sorry" ...). */
export function looksLikeRefusal(raw: string): boolean {
  if (raw.includes('{')) return false
  const start = raw.trim().slice(0, 300)
  return /\b(i can['’]?t|i cannot|i can not|i['’]m sorry|i am sorry|i won['’]?t|i will not|i['’]m unable|i am unable|i['’]m not able)\b/i.test(start)
}

// ---------------------------------------------------------------------------------------------
// Story check reply
// ---------------------------------------------------------------------------------------------

export interface StoryCheckItem {
  kind: 'gap' | 'contradiction'
  text: string
  where: string
}

const checkReply = z.object({
  findings: z.array(
    z.object({
      kind: z.string().optional(),
      text: z.string().optional(),
      where: z.string().nullable().optional()
    })
  )
})

function jsonCandidates(raw: string): string[] {
  const out: string[] = [raw.trim()]
  const fence = raw.match(/```(?:json)?[ \t]*\r?\n?([\s\S]*?)```/i)
  if (fence) out.push(fence[1].trim())
  const start = raw.indexOf('{')
  const end = raw.lastIndexOf('}')
  if (start >= 0 && end > start) out.push(raw.slice(start, end + 1))
  return out
}

/**
 * Reads a Story check reply: findings with empty text and repeats (same text, ignoring case and spaces) are dropped,
 * an unknown kind reads as 'gap', texts are cut to 2,000 characters and at most 10 are kept.
 */
export function parseStoryCheck(raw: string): { ok: true; value: StoryCheckItem[] } | { ok: false; error: string } {
  let firstError = ''
  for (const candidate of jsonCandidates(raw)) {
    let json: unknown
    try {
      json = JSON.parse(candidate)
    } catch {
      continue
    }
    const r = checkReply.safeParse(json)
    if (!r.success) {
      firstError ||= 'The reply has the wrong shape (it needs a list of findings).'
      continue
    }
    const seen = new Set<string>()
    const out: StoryCheckItem[] = []
    for (const f of r.data.findings) {
      const text = (f.text ?? '').trim().slice(0, 2000)
      if (!text) continue
      const key = text.toLowerCase().replace(/\s+/g, ' ')
      if (seen.has(key)) continue
      seen.add(key)
      out.push({ kind: f.kind === 'contradiction' ? 'contradiction' : 'gap', text, where: (f.where ?? '').trim().slice(0, 300) })
      if (out.length >= GUIDED_PLAN_LIMITS.findings) break
    }
    return { ok: true, value: out }
  }
  return { ok: false, error: firstError || 'The reply is not valid JSON.' }
}

/**
 * Where a Story check finding points, resolved on the PC (10.3): "overview" / "story overview", "style" / "writing
 * style", "chapter N, scene M", "chapter N", an entry's name, alias or id, or a chapter title. Anything else: null
 * (no Open button).
 */
export function resolveCheckTarget(where: string, ctx: { bible: BibleEntry[]; outline: NovelOutline; docs: GuidedDocRef[] }): GuidedOpenTarget | null {
  const w = where.trim().replace(/[.!?:;]+$/, '').trim()
  if (!w) return null
  const low = w.toLowerCase().replace(/\s+/g, ' ')
  const overview = ctx.bible.find((e) => e.id === GUIDED_OVERVIEW_ID) ?? null
  if (low === 'overview' || low === 'story overview' || low === 'the story overview' || low === 'the overview') {
    return { kind: 'wizard', template: 'overview', entryId: overview ? overview.id : null, fieldId: null }
  }
  if (low === 'style' || low === 'writing style' || low === 'the writing style' || low === 'the style') {
    return { kind: 'wizard', template: 'style', entryId: null, fieldId: null }
  }
  const chapters = ctx.outline.chapters
  const sm = low.match(/^chapter (\d+)\s*[,/-]?\s*scene (\d+)$/)
  if (sm) {
    const c = chapters[Number(sm[1]) - 1]
    const s = c?.scenes[Number(sm[2]) - 1]
    return c && s ? { kind: 'scene', chapterId: c.id, sceneId: s.id } : null
  }
  const cm = low.match(/^chapter (\d+)$/)
  if (cm) {
    const c = chapters[Number(cm[1]) - 1]
    return c ? { kind: 'chapter', chapterId: c.id, action: null } : null
  }
  const id = resolveEntryRef(ctx.bible, w)
  if (id) {
    if (id === GUIDED_OVERVIEW_ID) return { kind: 'wizard', template: 'overview', entryId: id, fieldId: null }
    const entry = ctx.bible.find((e) => e.id === id)
    const template = ctx.docs.find((d) => d.entryId === id)?.template ?? (entry ? templateOfKind(entry.kind) : null)
    if (template && template !== 'style' && template !== 'overview') return { kind: 'wizard', template, entryId: id, fieldId: null }
  }
  const byTitle = chapters.find((c) => c.title.trim().toLowerCase() === low)
  return byTitle ? { kind: 'chapter', chapterId: byTitle.id, action: null } : null
}

// ---------------------------------------------------------------------------------------------
// Text blocks
// ---------------------------------------------------------------------------------------------

function chapterLine(c: Pick<NovelChapter, 'title' | 'act' | 'summary'>, n: number, mark?: string): string {
  const head = `Chapter ${n}: ${c.title.trim() || 'Untitled'}${c.act.trim() ? ` (${c.act.trim()})` : ''}${mark ? ` ${mark}` : ''}`
  return c.summary.trim() ? `${head}\n${c.summary.trim()}` : head
}

/**
 * The chapter guide as text: every chapter's title, act and synopsis, blank placeholders left out, numbered by their
 * place in the outline. `mark` adds a note after one chapter's heading; `beats` lists each chapter's scenes with
 * their beats (Story check; pending proposals are not in the outline, so they are left out).
 */
export function chapterGuideText(
  outline: NovelOutline,
  words: Record<string, number>,
  opts: { mark?: { chapterId: string; text: string }; beats?: boolean } = {}
): string {
  const lines: string[] = []
  outline.chapters.forEach((c, i) => {
    if (isBlankChapter(c, words) && c.id !== opts.mark?.chapterId) return
    let block = chapterLine(c, i + 1, opts.mark?.chapterId === c.id ? opts.mark.text : undefined)
    if (opts.beats) {
      const scenes = c.scenes.filter((s) => s.beats.trim() || s.summary.trim())
      if (scenes.length) block += '\n' + scenes.map((s, j) => `  Scene ${j + 1}: ${s.title.trim()}: ${(s.summary.trim() || s.beats.trim()).replace(/\s*\n\s*/g, ' ')}`).join('\n')
    }
    lines.push(block)
  })
  return lines.join('\n\n')
}

type SceneLine = { title: string; beats: string }

function listText(scenes: SceneLine[], full: boolean): string {
  return scenes.map((s) => (full && s.beats.trim() ? `- ${s.title.trim()}: ${s.beats.trim().replace(/\s*\n\s*/g, ' ')}` : `- ${s.title.trim()}`)).join('\n')
}

/**
 * The scene lists of the chapters before `chapterIndex`, as context parts the packer may shorten: a pending
 * proposal's list when there is one (it is what the author is about to accept), else the outline's planned scenes.
 * The previous chapter is given in full (shortened to titles first), older ones as titles only. Returns the ids of
 * the pending proposals used (GuidedScenesProposal.usedPending).
 */
export function earlierListParts(
  outline: NovelOutline,
  chapterIndex: number,
  pending: GuidedScenesProposal[]
): { parts: ContextPart[]; usedPending: string[] } {
  const parts: ContextPart[] = []
  const usedPending: string[] = []
  outline.chapters.slice(0, chapterIndex).forEach((c, i) => {
    const p = pending.find((x) => x.chapterId === c.id)
    const scenes: SceneLine[] = p ? p.scenes : c.scenes.filter((s) => s.beats.trim() !== '')
    if (!scenes.length) return
    if (p) usedPending.push(p.id)
    const head = `### Chapter ${i + 1}: ${c.title.trim()} - scene list${p ? ' (waiting for approval)' : ''}`
    const titles = `${head}\n${listText(scenes, false)}`
    const levels = i === chapterIndex - 1 ? [`${head}\n${listText(scenes, true)}`, titles] : [titles]
    parts.push({ id: `list:${c.id}`, levels: [...new Set(levels)], protect: false })
  })
  return { parts, usedPending }
}

/** The story so far (collectSummaries' items) as one context part: all of it, then only the last three items. */
export function storySoFarPart(items: { label: string; content: string }[]): ContextPart | null {
  if (!items.length) return null
  const text = (list: typeof items): string => `## The story so far\n${list.map((s) => `### ${s.label}\n${s.content.trim()}`).join('\n\n')}`
  const levels = [text(items)]
  if (items.length > 3) levels.push(text(items.slice(-3)))
  return { id: 'story-so-far', levels, protect: false }
}

// ---------------------------------------------------------------------------------------------
// Prompts
// ---------------------------------------------------------------------------------------------

export interface PlanPrompt {
  system: string
  user: string
  schema: object
  maxTokens: number
}

interface Common {
  style: string
  povTense: string
  /** The packed story context (the overview, the bible entries, and for scenes the earlier lists and story so far). */
  context: string
  note: string
}

const join = (...parts: (string | false | null | undefined)[]): string => parts.filter((p): p is string => typeof p === 'string' && p.trim() !== '').join('\n\n')

/** Plan chapters. `existing`: the chapters that are not blank placeholders, in order. */
export function planChaptersPrompt(input: Common & { existing: NovelChapter[]; endingValue: string; count: number }): PlanPrompt {
  const { choice, text } = splitEnding(input.endingValue)
  const ending =
    choice === 'suggest'
      ? 'The author wants you to choose an ending that fits the story.'
      : choice === 'later'
        ? ''
        : text.trim()
          ? `The story ends like this: ${text.trim()}`
          : ''
  const existing = input.existing.length
    ? `The story already has these chapters. Keep them; the new chapters come after them and carry the story on from where they end.\n\n${input.existing.map((c, i) => chapterLine(c, i + 1)).join('\n\n')}`
    : 'Plan the whole story from beginning to end.'
  return {
    system: systemText('outlineChapters', input.style, input.povTense),
    user: join(input.context, '## Chapters', existing, ending, taskText('outlineChapters', { count: input.count, note: input.note })),
    schema: OUTLINE_CHAPTERS_SCHEMA,
    maxTokens: chaptersBudget(input.count)
  }
}

/** Redo one chapter: the whole guide with that chapter marked, its scene list if any, and the author's note. */
export function redoChapterPrompt(input: Common & { guide: string; chapterNumber: number; sceneList: string }): PlanPrompt {
  const task =
    `Write chapter ${input.chapterNumber} again (it is marked in the chapter guide). Give only that one chapter: a new title, ` +
    'an act label and a summary of one to three sentences, so that it fits between the chapters around it. ' +
    'Reply as JSON: {"chapters": [{"title": "...", "act": "...", "summary": "..."}]}.'
  return {
    system: systemText('outlineChapters', input.style, input.povTense),
    user: join(
      input.context,
      `## Chapter guide\n${input.guide}`,
      input.sceneList.trim() && `## Scenes of chapter ${input.chapterNumber}\n${input.sceneList.trim()}`,
      task,
      input.note.trim() && `The author's note: ${input.note.trim()}`
    ),
    schema: REDO_CHAPTER_SCHEMA,
    maxTokens: REDO_BUDGET
  }
}

/**
 * 0.58.0 (guided-writing-design.md 13): OUTLINE_SCENES_SCHEMA with this run's min and max number of scenes. A copy
 * made per request; the shared schema (the Editor's) is never changed.
 */
export function scenesRangeSchema(range: GuidedSceneRange) {
  const scenes = OUTLINE_SCENES_SCHEMA.properties.scenes
  return {
    ...OUTLINE_SCENES_SCHEMA,
    properties: { ...OUTLINE_SCENES_SCHEMA.properties, scenes: { ...scenes, minItems: range.min, maxItems: range.max } }
  }
}

/**
 * Plan scenes for one chapter. `guide` has this chapter marked; `entryIds` is entryIdList(bible). `count` n is the range
 * n-n. An exact range (min = max) gives the prompt, schema and budget of before 0.58.0; min < max (13) asks for
 * "between min and max" scenes, sends scenesRangeSchema(range) and budgets for max.
 */
export function planScenesPrompt(
  input: Common & { guide: string; chapterNumber: number; chapterTitle: string; entryIds: string } & ({ count: number; range?: undefined } | { range: GuidedSceneRange; count?: undefined })
): PlanPrompt {
  const range = input.range ?? { min: input.count as number, max: input.count as number }
  const exact = range.min >= range.max
  return {
    system: systemText('outlineScenes', input.style, input.povTense),
    user: join(
      input.context,
      `## Chapter guide\n${input.guide}`,
      input.entryIds,
      `Plan only chapter ${input.chapterNumber}: ${input.chapterTitle.trim()}. Later chapters are listed so you do not use their events.`,
      exact ? taskText('outlineScenes', { count: range.min, note: input.note }) : taskText('outlineScenes', { sceneRange: range, note: input.note })
    ),
    schema: exact ? OUTLINE_SCENES_SCHEMA : scenesRangeSchema(range),
    maxTokens: scenesBudget(exact ? range.min : range.max)
  }
}

/** Story check: the story context and the chapter guide with scene beats. */
export function storyCheckPrompt(input: Omit<Common, 'note'> & { guide: string }): PlanPrompt {
  const task =
    'Check the story plan above (the story overview, the story bible and the chapter guide) for gaps and contradictions. ' +
    'A gap is something the story needs that is missing (a setup that is never paid off, a character with no part to play, ' +
    'a step the plot skips). A contradiction is two parts of the plan that cannot both be true. ' +
    `Report only real problems, at most ${GUIDED_PLAN_LIMITS.findings}, most important first. For each, "kind" is "gap" or ` +
    '"contradiction", "text" says what is wrong in one or two sentences, and "where" names the place: "overview", "style", ' +
    'the name of a story bible entry, "chapter N" or "chapter N, scene M". If there are no problems, reply with an empty list. ' +
    'Reply as JSON: {"findings": [{"kind": "gap", "text": "...", "where": "..."}]}.'
  return {
    system: systemText('outlineChapters', input.style, input.povTense),
    user: join(input.context, input.guide.trim() ? `## Chapter guide\n${input.guide}` : '## Chapter guide\n(no chapters yet)', task),
    schema: STORY_CHECK_SCHEMA,
    maxTokens: STORY_CHECK_BUDGET
  }
}

export { entryIdList }
