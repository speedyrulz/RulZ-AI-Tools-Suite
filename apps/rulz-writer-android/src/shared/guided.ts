// Guided writing: the contract shared by the main process, the desktop window and Writer for Android.
// Design: docs/guided-writing-design.md (sections 4 to 7). Pure; the phone copies this file with its
// sync-shared script, so it may import only type-only from ./novel (and other files the phone already syncs),
// never types.ts, frontMatter.ts or a Node-only module.
import type { BibleEntry, BibleKind, NovelProjectState } from './novel'

// ---------------------------------------------------------------------------------------------
// Story file (<project>/.rulz/guided/guided.json)
// ---------------------------------------------------------------------------------------------

export const GUIDED_FORMAT = 1

export type GuidedPlanning = 'chapters' | 'full'
export type GuidedLength = 'short' | 'novella' | 'novel'

export interface GuidedSetup {
  /** chapters = plan chapters up front, scenes one chapter at a time; full = everything up front. */
  planning: GuidedPlanning
  length: GuidedLength
  /** Model id, or null for the project's model. */
  continuityModelId: string | null
}

export const DEFAULT_GUIDED_SETUP: GuidedSetup = { planning: 'chapters', length: 'novel', continuityModelId: null }

/** guided.json. Unknown keys (also inside `setup`) are kept when the file is written again. */
export interface GuidedStory {
  format: number
  /** Rises by one on every write; every changing call carries the rev it was based on. */
  rev: number
  createdAt: string
  setup: GuidedSetup
  [unknownKey: string]: unknown
}

export const GUIDED_STALE_MESSAGE = 'This guided story was changed on another screen. It has been reloaded.'

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function cleanSetup(raw: unknown): GuidedSetup & Record<string, unknown> {
  const o = isRecord(raw) ? raw : {}
  const model = typeof o.continuityModelId === 'string' && o.continuityModelId.trim() ? o.continuityModelId : null
  return {
    ...o,
    planning: o.planning === 'full' || o.planning === 'chapters' ? o.planning : DEFAULT_GUIDED_SETUP.planning,
    length: o.length === 'short' || o.length === 'novella' || o.length === 'novel' ? o.length : DEFAULT_GUIDED_SETUP.length,
    continuityModelId: model
  }
}

/** Reads guided.json. A file that does not parse is reported (never reset); a missing or wrong setup is defaulted. */
export function parseGuidedStory(text: string): { story: GuidedStory } | { damaged: string } {
  let json: unknown
  try {
    json = JSON.parse(text.replace(/^\uFEFF/, ''))
  } catch {
    return { damaged: 'The guided story file is not valid JSON.' }
  }
  if (!isRecord(json)) return { damaged: 'The guided story file is not a JSON object.' }
  const format = json.format
  if (typeof format !== 'number' || !Number.isInteger(format) || format < 1) {
    return { damaged: 'The guided story file has no valid "format".' }
  }
  if (format > GUIDED_FORMAT) {
    return { damaged: 'The guided story file was made by a newer version of RulZ LLM Suite.' }
  }
  const rev = json.rev
  if (typeof rev !== 'number' || !Number.isInteger(rev) || rev < 0) {
    return { damaged: 'The guided story file has no valid "rev".' }
  }
  return {
    story: {
      ...json,
      format,
      rev,
      createdAt: typeof json.createdAt === 'string' ? json.createdAt : '',
      setup: cleanSetup(json.setup)
    }
  }
}

/** The file text: format, rev, createdAt, setup first, then the unknown keys in their order. LF, trailing newline. */
export function serializeGuidedStory(story: GuidedStory): string {
  const { format, rev, createdAt, setup, ...rest } = story
  const out = { format, rev, createdAt, setup: cleanSetup(setup), ...rest }
  return JSON.stringify(out, null, 2) + '\n'
}

// ---------------------------------------------------------------------------------------------
// Templates (the fields live in guidedTemplates.ts)
// ---------------------------------------------------------------------------------------------

export type GuidedTemplateId = 'overview' | 'style' | 'character' | 'place' | 'world' | 'group' | 'item'

export const GUIDED_TEMPLATE_IDS: readonly GuidedTemplateId[] = [
  'overview',
  'style',
  'character',
  'place',
  'world',
  'group',
  'item'
]

export function isGuidedTemplateId(value: unknown): value is GuidedTemplateId {
  return typeof value === 'string' && (GUIDED_TEMPLATE_IDS as readonly string[]).includes(value)
}

/** Field id → text. The summary field has the id "summary". Missing ids mean empty. */
export type GuidedValues = Record<string, string>

/** A section of a file that no field of the template matches (shown read-only). */
export interface GuidedExtraBlock {
  heading: string
  text: string
}

/** The overview is the bible entry with this id. */
export const GUIDED_OVERVIEW_ID = 'story-overview'

/** Entry id + the wizard it belongs to (the front-matter key `template:`), as the PC lists them. */
export interface GuidedDocRef {
  entryId: string
  template: GuidedTemplateId
}

// ---------------------------------------------------------------------------------------------
// AI help jobs (section 6)
// ---------------------------------------------------------------------------------------------

export type GuidedAssistKind = 'fill' | 'options' | 'interview' | 'interviewFill' | 'suggest' | 'sample' | 'describeStyle'

export interface GuidedAssistRequest {
  folder: string
  kind: GuidedAssistKind
  template: GuidedTemplateId
  /** The form as it is now (unsaved text included). */
  values: GuidedValues
  /** The values as last saved. A field filled in `values` or in `before` is never overwritten by fill. */
  before?: GuidedValues
  /** The entry's name (character, place, group, item, world), for the prompt. */
  name?: string
  /** The entry being edited, so the story context leaves it out. */
  entryId?: string | null
  /** The file's sections that no field matches. */
  extra?: GuidedExtraBlock[]
  /** options: the field the options are for. */
  fieldId?: string
  /** interviewFill: the questions that were asked and the author's answers, same order and length. */
  questions?: string[]
  answers?: string[]
  /** describeStyle: the pasted text (about 3,000 words at most). */
  pasted?: string
}

export interface GuidedFillResult {
  values: GuidedValues
}
export interface GuidedOptionsResult {
  options: string[]
}
export interface GuidedInterviewQuestion {
  question: string
  suggestion: string
}
export interface GuidedInterviewResult {
  questions: GuidedInterviewQuestion[]
}
export interface GuidedSuggestCard {
  name: string
  line: string
}
export interface GuidedSuggestResult {
  cards: GuidedSuggestCard[]
}
export interface GuidedSampleResult {
  text: string
}

/** The result type of each kind (`fill`, `interviewFill` and `describeStyle` all give values). */
export interface GuidedResultByKind {
  fill: GuidedFillResult
  options: GuidedOptionsResult
  interview: GuidedInterviewResult
  interviewFill: GuidedFillResult
  suggest: GuidedSuggestResult
  sample: GuidedSampleResult
  describeStyle: GuidedFillResult
}

export type GuidedResult = GuidedResultByKind[GuidedAssistKind]

export type GuidedJobStatus = 'queued' | 'waiting' | 'writing' | 'done' | 'stopped' | 'error'

export interface GuidedJob {
  id: string
  folder: string
  kind: GuidedAssistKind
  template: GuidedTemplateId
  /** options: the field the options are for; null otherwise. */
  fieldId: string | null
  status: GuidedJobStatus
  /** The reply as it streams; after a reply that did not parse, the raw reply. */
  text: string
  result: GuidedResult | null
  error: string | null
  /** Notes worth showing (values dropped because the field was already filled, questions cut to 5). */
  warnings: string[]
  startedAt: number
  endedAt: number | null
}

// ---------------------------------------------------------------------------------------------
// Saving a form (section 5, "guided:saveDoc")
// ---------------------------------------------------------------------------------------------

export type GuidedSaveTarget =
  /**
   * An existing entry. `template` is the wizard it was opened in: needed for an entry without a `template:` key whose
   * kind names no wizard (lore, other: "Other entries"); the save adds the key. An entry whose file names a wizard is
   * saved in that wizard, and a different `template` is refused.
   */
  | { kind: 'entry'; id: string; template?: GuidedTemplateId }
  | { kind: 'new'; template: GuidedTemplateId; requestId: string }
  | { kind: 'style' }

export interface GuidedSaveDocRequest {
  folder: string
  target: GuidedSaveTarget
  /** The values the form was based on (what was last loaded or saved). */
  before: GuidedValues
  values: GuidedValues
  /** Hash of the Markdown file the form was based on; '' for a new file. */
  baseHash: string
  /** The guided rev the form was based on. Required when `setupPatch` is set. */
  rev?: number
  /** The entry's name (new entries and renames). */
  name?: string
  /** Overview and style: project.json keys. */
  projectPatch?: { title?: string; povTense?: string }
  /** Overview: guided.json keys. */
  setupPatch?: Partial<Pick<GuidedSetup, 'length' | 'planning'>>
}

export type GuidedSaveDocResult =
  | { ok: true; hash: string; entryId: string | null; rev: number | null }
  /**
   * Nothing was written. cause 'file': the Markdown file changed on disk (diskHash/diskText are its current hash and
   * text). cause 'project': the title or point of view in project.json is no longer the form's `before` value; re-read
   * the project state. diskHash/diskText are then the file's current hash and text, both '' for a file not made yet.
   * entryId: the entry the conflict is about (the existing entry; for a new-entry retry the entry its guided_request
   * found; 'story-overview' for an overview that exists already); null for style.md and for a new entry not made yet.
   * With it, "Keep my changes" can switch a new-entry form to { kind: 'entry', id } with diskHash as its base.
   */
  | { ok: false; reason: 'conflict'; cause: 'file' | 'project'; entryId: string | null; diskHash: string; diskText: string }
  | { ok: false; reason: 'stale'; message: string }
  | {
      ok: false
      reason: 'error'
      error: string
      /** Set when the Markdown file was written before the failure: the form keeps its values and Save retries the rest. */
      hash?: string
      entryId?: string | null
      /** What was not saved (after the file): 'project' = project.json keys, 'setup' = guided.json keys. */
      notSaved?: ('project' | 'setup')[]
    }

export interface GuidedGetResult {
  story: GuidedStory | null
  /** Set when guided.json exists but does not parse. */
  damaged: string | null
  docs: GuidedDocRef[]
}

/** Event `guided:changed`. */
export interface GuidedChange {
  folder: string
  /** null when the project is no longer a guided story. */
  story: GuidedStory | null
}

// ---------------------------------------------------------------------------------------------
// Channels (section 7)
// ---------------------------------------------------------------------------------------------

export interface GuidedIpcInvoke {
  'guided:get': (folder: string) => GuidedGetResult
  /** Makes the project a guided story (creates guided.json). Refused when it already is one. */
  'guided:start': (folder: string, setup: GuidedSetup) => GuidedStory
  /** Refused with GUIDED_STALE_MESSAGE when `rev` is not the file's. */
  'guided:setSetup': (folder: string, rev: number, patch: Partial<GuidedSetup>) => GuidedStory
  'guided:saveDoc': (req: GuidedSaveDocRequest) => GuidedSaveDocResult
  /** Starts an AI help job; refused while another model job runs anywhere on the computer. */
  'guided:assist': (req: GuidedAssistRequest) => GuidedJob
  'guided:jobs': (folder: string) => GuidedJob[]
  'guided:abort': (jobId: string) => void
  /** Forgets a finished job. */
  'guided:dismiss': (jobId: string) => void
}

export interface GuidedIpcEvents {
  'guided:job': GuidedJob
  'guided:changed': GuidedChange
}

/** The channels a phone may call (all of them; the folder is checked against the projects the phone opened). */
export const PHONE_GUIDED_CHANNELS = [
  'guided:get',
  'guided:start',
  'guided:setSetup',
  'guided:saveDoc',
  'guided:assist',
  'guided:jobs',
  'guided:abort',
  'guided:dismiss'
] as const satisfies readonly (keyof GuidedIpcInvoke)[]

export const GUIDED_PHONE_UPDATE_MESSAGE = 'Update RulZ LLM Suite on the computer to use guided writing from the phone.'

/** An older PC answers a channel it does not know with "That is not available from the phone." / "... yet." */
export function isGuidedRefusal(message: string): boolean {
  return /That is not available (from the phone|yet)\./i.test(message)
}

// ---------------------------------------------------------------------------------------------
// Checklist (which entry belongs to which wizard)
// ---------------------------------------------------------------------------------------------

export type GuidedItemId =
  | 'overview'
  | 'style'
  | 'characters'
  | 'places'
  | 'world'
  | 'groups'
  | 'items'
  | 'chapterGuide'
  | 'write'

export type GuidedItemStatus = 'done' | 'missing' | 'optional' | 'later'

export interface GuidedChecklistItem {
  id: GuidedItemId
  label: string
  /** The wizard the item opens; null for the stages that come later. */
  template: GuidedTemplateId | null
  status: GuidedItemStatus
  /** done / optional / missing: entries (or 1 or 0 for overview and style). */
  count: number
  /** Bible entry ids listed under the item (empty for style, overview has its id, later items none). */
  entryIds: string[]
}

export interface GuidedChecklist {
  items: GuidedChecklistItem[]
  /** Lore and other entries without a `template:` key (open them in a chosen wizard). */
  otherEntries: string[]
}

function fallbackTemplate(kind: BibleKind): GuidedTemplateId | null {
  return kind === 'character' ? 'character' : kind === 'place' ? 'place' : null
}

/**
 * The checklist for a project. An entry belongs to a wizard by its `template:` key (`docs`); an entry without the
 * key is listed under Characters (kind character) or Places (kind place); lore and other entries without the key are
 * `otherEntries`. The overview is the entry `story-overview`, found by id; it is done when it has text. The style is
 * done when style.md has text. `story` is accepted for later stages (planning and length decide the next items).
 */
export function guidedChecklist(
  state: Pick<NovelProjectState, 'bible' | 'style'>,
  docs: GuidedDocRef[],
  story?: GuidedStory | null
): GuidedChecklist {
  void story
  const keyOf = new Map<string, GuidedTemplateId>()
  for (const d of docs) keyOf.set(d.entryId, d.template)
  const lists: Record<'character' | 'place' | 'world' | 'group' | 'item', string[]> = {
    character: [],
    place: [],
    world: [],
    group: [],
    item: []
  }
  const otherEntries: string[] = []
  let overview: BibleEntry | null = null
  for (const entry of state.bible) {
    if (entry.id === GUIDED_OVERVIEW_ID) {
      overview = entry
      continue
    }
    const key = keyOf.get(entry.id) ?? null
    const template = key ?? fallbackTemplate(entry.kind)
    if (template && template !== 'overview' && template !== 'style') lists[template].push(entry.id)
    else otherEntries.push(entry.id)
  }
  const overviewDone = overview !== null && overview.body.trim() !== ''
  const styleDone = state.style.text.trim() !== ''
  const list = (
    id: GuidedItemId,
    label: string,
    template: GuidedTemplateId,
    entryIds: string[],
    ifEmpty: GuidedItemStatus
  ): GuidedChecklistItem => ({
    id,
    label,
    template,
    status: entryIds.length > 0 ? 'done' : ifEmpty,
    count: entryIds.length,
    entryIds
  })
  return {
    items: [
      {
        id: 'overview',
        label: 'Story overview',
        template: 'overview',
        status: overviewDone ? 'done' : 'missing',
        count: overviewDone ? 1 : 0,
        entryIds: overview ? [overview.id] : []
      },
      {
        id: 'style',
        label: 'Writing style',
        template: 'style',
        status: styleDone ? 'done' : 'missing',
        count: styleDone ? 1 : 0,
        entryIds: []
      },
      list('characters', 'Characters', 'character', lists.character, 'missing'),
      list('places', 'Places', 'place', lists.place, 'missing'),
      list('world', 'World and rules', 'world', lists.world, 'optional'),
      list('groups', 'Groups', 'group', lists.group, 'optional'),
      list('items', 'Important items', 'item', lists.item, 'optional'),
      { id: 'chapterGuide', label: 'Chapter guide', template: null, status: 'later', count: 0, entryIds: [] },
      { id: 'write', label: 'Write', template: null, status: 'later', count: 0, entryIds: [] }
    ],
    otherEntries
  }
}
