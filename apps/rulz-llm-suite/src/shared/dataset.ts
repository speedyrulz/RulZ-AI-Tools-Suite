// Dataset generator (0.74.0): runs one prompt template over a list of inputs with one or more models, lets the user keep
// or reject (and edit) each output, and exports the kept ones as training data for RulZ LLM Trainer (train.jsonl,
// pairs.jsonl, manifest.json, the shapes the chat export writes). Pure functions shared by main and the window.

import { GRADE_REASON_MAX } from './judge'
import { cutAt } from './tools'

export const DATASET_ID_RE = /^[A-Za-z0-9_-]{1,64}$/
export const MAX_DATASET_INPUTS = 5000
export const MAX_DATASET_MODELS = 4
export const MAX_DATASET_SAMPLES = 4
/** The most outputs a run can have. */
export const MAX_DATASET_ITEMS = MAX_DATASET_INPUTS * MAX_DATASET_MODELS * MAX_DATASET_SAMPLES
export const MAX_INPUT_CHARS = 20000
export const MAX_TEMPLATE_CHARS = 20000

/** One input row: column name to text. A plain list of lines has the single column "input". */
export type DatasetInput = Record<string, string>

export interface DatasetModel {
  modelId: string
  /** 0 to 2. */
  temperature: number
  topP: number | null
  /** Reply length in tokens. */
  maxTokens: number
}

export interface DatasetConfig {
  /** The user message, with {{column}} fields from the input rows. */
  template: string
  /** '' = none. */
  systemPrompt: string
  models: DatasetModel[]
  /** Outputs per input and model, 1 to 4 (each with its own seed). */
  samples: number
  /** Ask the template to skip thinking. */
  thinkingOff: boolean
}

export type DatasetItemState = 'pending' | 'running' | 'done' | 'error' | 'stopped'
export type DatasetVerdict = 'keep' | 'reject' | null

/** What the judge model suggests for an output. Never a verdict: only the user sets those. */
export interface DatasetJudged {
  pick: 'keep' | 'reject'
  /** One line, may be ''. */
  reason: string
  /** The judge's model id. */
  model: string
  /** Hash of the criteria it was judged by (datasetJudge.ts); it is out of date when the run's criteria are others. */
  criteria: string
  /** ISO time. */
  at: string
}

export interface DatasetItem {
  id: string
  /** Index into `inputs`. */
  input: number
  modelId: string
  /** 0-based sample number. */
  sample: number
  seed: number
  state: DatasetItemState
  /** The model's text (without its thinking). */
  output: string
  /** The user's text, when edited; the export uses it in place of `output`. */
  edited: string | null
  verdict: DatasetVerdict
  error: string | null
  /** 'length' = cut at the reply limit. */
  stopReason: string | null
  tokens: number | null
  tokensPerSecond: number | null
  /** Absent: not judged. */
  judged?: DatasetJudged
}

export type DatasetRunStatus = 'idle' | 'running' | 'waiting' | 'done'

export interface DatasetRun {
  id: string
  title: string
  createdAt: number
  updatedAt: number
  config: DatasetConfig
  inputs: DatasetInput[]
  /** Model-major order: every input with the first model, then the second, so a model loads once. */
  items: DatasetItem[]
  status: DatasetRunStatus
  /** Why it waits or why it stopped; null otherwise. */
  note: string | null
  /** The judge used last; its criteria decide which suggestions are out of date. */
  judge?: { modelId: string; criteria: string }
  /** The judge at work, or how its last job ended. Not kept when the app closes. */
  judging?: DatasetJudging
}

export interface DatasetJudging {
  modelId: string
  done: number
  total: number
  /** Null while it works. */
  ended: 'done' | 'stopped' | 'error' | null
  /** What it waits for, or what went wrong. */
  note: string | null
}

export interface DatasetJudgeRequest {
  modelId: string
  criteria: string
  /** Also outputs with an up-to-date suggestion from another model. */
  again?: boolean
  /** An OpenRouter judge only: how many outputs the user agreed to send. */
  agreed?: number
}

/** The list entry of a run (without the items). */
export interface DatasetSummary {
  id: string
  title: string
  createdAt: number
  updatedAt: number
  status: DatasetRunStatus
  total: number
  done: number
  kept: number
  rejected: number
  models: string[]
}

export interface DatasetCreate {
  title: string
  config: DatasetConfig
  inputs: DatasetInput[]
}

// ---------- Inputs ----------

/** Splits a CSV text into rows (quotes, doubled quotes and line breaks inside quotes). */
export function parseCsv(text: string): string[][] {
  const rows: string[][] = []
  let row: string[] = []
  let cell = ''
  let quoted = false
  const s = text.replace(/^\uFEFF/, '')
  for (let i = 0; i < s.length; i++) {
    const c = s[i]
    if (quoted) {
      if (c === '"' && s[i + 1] === '"') {
        cell += '"'
        i++
      } else if (c === '"') quoted = false
      else cell += c
    } else if (c === '"' && cell === '') quoted = true
    else if (c === ',') {
      row.push(cell)
      cell = ''
    } else if (c === '\n' || c === '\r') {
      if (c === '\r' && s[i + 1] === '\n') i++
      row.push(cell)
      rows.push(row)
      row = []
      cell = ''
    } else cell += c
  }
  if (cell !== '' || row.length) {
    row.push(cell)
    rows.push(row)
  }
  return rows.filter((r) => r.some((c) => c.trim()))
}

/** The longest name a {{field}} may have (FIELD_RE). */
const MAX_COLUMN_CHARS = 40

const columnName = (raw: string, i: number): string => {
  const n = raw.trim().replace(/[^A-Za-z0-9 _-]/g, '').trim().slice(0, MAX_COLUMN_CHARS).trim()
  return /^[A-Za-z]/.test(n) ? n : `column${i + 1}`
}

/**
 * A name of its own for each header. "price (€)" and "price ($)" both clean to "price": the second becomes "price 2". A
 * header that needs no cleaning keeps its name, wherever it stands.
 */
function columnNames(heads: string[]): string[] {
  const names = heads.map(columnName)
  const used = new Set<string>()
  const settled = names.map((n, i) => {
    if (n !== heads[i].trim() || used.has(n)) return false
    used.add(n)
    return true
  })
  return names.map((n, i) => {
    if (settled[i]) return n
    let name = n
    for (let k = 2; used.has(name); k++) name = `${n.slice(0, MAX_COLUMN_CHARS - ` ${k}`.length).trim()} ${k}`
    used.add(name)
    return name
  })
}

/**
 * Input rows from a file's text: JSONL (one object per line; string values become columns, a bare string becomes
 * "input"), CSV with a header row, or plain text with one input per line. Empty rows are left out.
 */
export function parseInputs(text: string, kind: 'jsonl' | 'csv' | 'lines'): DatasetInput[] {
  const body = text.replace(/^\uFEFF/, '')
  const out: DatasetInput[] = []
  const push = (r: DatasetInput): void => {
    const clean: DatasetInput = {}
    for (const [k, v] of Object.entries(r)) if (typeof v === 'string' && v.trim()) clean[k] = v.slice(0, cutAt(v, MAX_INPUT_CHARS))
    if (Object.keys(clean).length) out.push(clean)
  }
  if (kind === 'lines') {
    for (const line of body.split(/\r?\n/)) if (line.trim()) push({ input: line.trim() })
  } else if (kind === 'csv') {
    const [head, ...rows] = parseCsv(body)
    if (!head) return []
    const names = columnNames(head)
    for (const r of rows) push(Object.fromEntries(names.map((n, i) => [n, r[i] ?? ''])))
  } else {
    const rows: (string | Record<string, unknown>)[] = []
    body.split(/\r?\n/).forEach((line, i) => {
      if (!line.trim()) return
      let v: unknown
      try {
        v = JSON.parse(line)
      } catch {
        throw new Error(`Line ${i + 1} is not JSON.`)
      }
      if (typeof v === 'string') rows.push(v)
      else if (v && typeof v === 'object' && !Array.isArray(v)) rows.push(v as Record<string, unknown>)
    })
    // A key keeps one column name in every line, whatever other keys a line has.
    const keys = [...new Set(rows.flatMap((r) => (typeof r === 'string' ? [] : Object.keys(r))))]
    const heads = columnNames(keys)
    const names = new Map(keys.map((k, i) => [k, heads[i]]))
    for (const r of rows) {
      if (typeof r === 'string') push({ input: r })
      else push(Object.fromEntries(Object.entries(r).map(([k, x]) => [names.get(k)!, typeof x === 'string' ? x : typeof x === 'number' || typeof x === 'boolean' ? String(x) : ''])))
    }
  }
  if (out.length > MAX_DATASET_INPUTS) throw new Error(`At most ${MAX_DATASET_INPUTS.toLocaleString()} inputs per run.`)
  return out
}

/** Pasted text, one input per line; too many lines are a problem to show, not an error (the form parses while it draws). */
export function parsePasted(text: string): { rows: DatasetInput[]; problem: string | null } {
  try {
    return { rows: parseInputs(text, 'lines'), problem: null }
  } catch (e) {
    return { rows: [], problem: (e as Error).message }
  }
}

/** Every column name in the rows, in first-seen order. */
export function inputColumns(inputs: DatasetInput[]): string[] {
  const out: string[] = []
  for (const r of inputs) for (const k of Object.keys(r)) if (!out.includes(k)) out.push(k)
  return out
}

const FIELD_RE = /\{\{\s*([A-Za-z][A-Za-z0-9 _-]{0,39}?)\s*\}\}/g

/** The template's {{fields}}, each once. */
export function templateFields(template: string): string[] {
  const out: string[] = []
  for (const m of template.matchAll(FIELD_RE)) if (!out.includes(m[1].trim())) out.push(m[1].trim())
  return out
}

/** The user message for one input. A field the row lacks becomes ''. */
export function fillTemplate(template: string, row: DatasetInput): string {
  return template.replace(FIELD_RE, (_a, name: string) => row[name.trim()] ?? '')
}

/** Problems with a new run, as sentences; empty when it can start. */
export function datasetProblems(c: DatasetCreate): string[] {
  const p: string[] = []
  if (!c.title.trim()) p.push('Give the run a name.')
  if (!c.inputs.length) p.push('Add some inputs.')
  if (!c.config.template.trim()) p.push('Write the prompt.')
  if (!c.config.models.length) p.push('Choose at least one model.')
  const cols = inputColumns(c.inputs)
  const missing = templateFields(c.config.template).filter((f) => !cols.includes(f))
  if (missing.length && c.inputs.length) p.push(`The inputs have no column ${missing.map((m) => `"${m}"`).join(', ')}.`)
  if (!templateFields(c.config.template).length && c.inputs.length) p.push('The prompt has no {{field}}, so every input would get the same prompt. Add {{input}} (or a column name).')
  return p
}

// ---------- Items ----------

/** The items of a new run, model-major, each with its own seed. */
export function planItems(inputs: DatasetInput[], config: DatasetConfig, newId: () => string, random: () => number = Math.random): DatasetItem[] {
  const items: DatasetItem[] = []
  for (const m of config.models) {
    for (let i = 0; i < inputs.length; i++) {
      for (let s = 0; s < config.samples; s++) {
        items.push({
          id: newId(),
          input: i,
          modelId: m.modelId,
          sample: s,
          seed: Math.floor(random() * 2_000_000_000),
          state: 'pending',
          output: '',
          edited: null,
          verdict: null,
          error: null,
          stopReason: null,
          tokens: null,
          tokensPerSecond: null
        })
      }
    }
  }
  return items
}

export function summarize(run: DatasetRun): DatasetSummary {
  return {
    id: run.id,
    title: run.title,
    createdAt: run.createdAt,
    updatedAt: run.updatedAt,
    status: run.status,
    total: run.items.length,
    done: run.items.filter((i) => i.state === 'done' || i.state === 'error').length,
    kept: run.items.filter((i) => i.verdict === 'keep').length,
    rejected: run.items.filter((i) => i.verdict === 'reject').length,
    models: [...new Set(run.config.models.map((m) => m.modelId))]
  }
}

/** The text an item contributes: the user's edit, else the model's output. */
export const itemText = (i: Pick<DatasetItem, 'output' | 'edited'>): string => (i.edited ?? i.output).trim()

/** Whether an item can be training data at all: finished, not cut off, not empty. */
export function usable(i: DatasetItem): boolean {
  return i.state === 'done' && !i.error && i.stopReason !== 'length' && !!itemText(i)
}

export interface DatasetTrainRow {
  messages: { role: 'system' | 'user' | 'assistant'; content: string }[]
  tools: unknown[]
  meta: Record<string, unknown>
}

export interface DatasetPairRow {
  prompt: { role: 'system' | 'user'; content: string }[]
  chosen: string
  rejected: string
  meta: { id: string; source: 'dataset' | 'edit'; rejectedId?: string }
}

const whyUnusable = (i: DatasetItem): string => (i.stopReason === 'length' ? 'cutOff' : i.state !== 'done' ? 'notFinished' : i.error ? 'error' : 'empty')

/**
 * The training rows of a run. Train: every kept item (its edited text if edited); with `undecided`, also finished items
 * not rejected. Pairs: for each input, every kept item over every rejected one, and an edit over the model's own text.
 *
 * Texts are compared within one input only, and exactly (trimmed): the same short answer to many inputs is good data. A
 * text is one train row per input, the kept item's if there is one. A text the user kept is never the rejected side of a
 * pair, and an undecided copy of a text the user rejected is not exported. No pair is written twice.
 *
 * `dropped` counts outputs by the reason they were left out, and under 'badPair' the edits that gave no pair.
 *
 * `asWritten` is what the export does to a text when it writes it: texts are compared after it, the rows hold them before.
 */
export function datasetRows(run: DatasetRun, opts: { undecided: boolean }, asWritten: (text: string) => string = (t) => t): { train: DatasetTrainRow[]; pairs: DatasetPairRow[]; dropped: Record<string, number> } {
  const train: DatasetTrainRow[] = []
  const pairs: DatasetPairRow[] = []
  const dropped: Record<string, number> = {}
  const drop = (k: string): void => void (dropped[k] = (dropped[k] ?? 0) + 1)
  const promptOf = (input: number): DatasetPairRow['prompt'] => [
    ...(run.config.systemPrompt.trim() ? [{ role: 'system' as const, content: run.config.systemPrompt }] : []),
    { role: 'user' as const, content: fillTemplate(run.config.template, run.inputs[input] ?? {}) }
  ]
  const keyOf = (i: DatasetItem): string => asWritten(itemText(i))
  const byInput = new Map<number, DatasetItem[]>()
  for (const i of run.items) byInput.set(i.input, [...(byInput.get(i.input) ?? []), i])
  for (const [input, items] of [...byInput.entries()].sort((a, b) => a[0] - b[0])) {
    const prompt = promptOf(input)
    const written = new Set<string>()
    const addPair = (chosen: string, rejected: string, meta: DatasetPairRow['meta']): void => {
      const key = JSON.stringify([asWritten(chosen), asWritten(rejected)])
      if (written.has(key)) return
      written.add(key)
      pairs.push({ prompt, chosen, rejected, meta })
    }
    const rejected = items.filter((x) => x.verdict === 'reject')
    const rejectedTexts = new Set(rejected.map(keyOf))
    const wanted: DatasetItem[] = []
    /** The one item that is exported for each text. */
    const byText = new Map<string, DatasetItem>()
    /** Texts the user kept or wrote: never the worse side of a pair. */
    const good = new Set<string>()
    for (const it of items) {
      if (it.verdict !== 'keep' && !(opts.undecided && it.verdict === null)) continue
      if (!usable(it)) {
        drop(whyUnusable(it))
        continue
      }
      const key = keyOf(it)
      if (it.verdict === null && rejectedTexts.has(key)) {
        drop('rejectedCopy')
        continue
      }
      wanted.push(it)
      const first = byText.get(key)
      if (!first || (first.verdict !== 'keep' && it.verdict === 'keep')) byText.set(key, it)
      if (it.verdict === 'keep' || it.edited !== null) good.add(key)
    }
    for (const it of wanted) {
      const text = itemText(it)
      if (byText.get(keyOf(it)) === it) train.push({ messages: [...prompt, { role: 'assistant', content: text }], tools: [], meta: { id: it.id, run: run.id, model: it.modelId, sample: it.sample, edited: it.edited !== null, verdict: it.verdict ?? 'undecided' } })
      else drop('duplicate')
      const own = it.output.trim()
      if (it.edited !== null && own && text !== own) {
        if (good.has(asWritten(own))) drop('badPair')
        else addPair(text, own, { id: it.id, source: 'edit' })
      }
    }
    const kept = wanted.filter((x) => x.verdict === 'keep' && byText.get(keyOf(x)) === x)
    if (!kept.length) continue
    for (const bad of rejected) {
      if (!usable(bad)) drop(whyUnusable(bad))
      // The user kept this very text elsewhere, so it is no bad example.
      else if (good.has(keyOf(bad))) drop('samePair')
      else for (const k of kept) addPair(itemText(k), itemText(bad), { id: k.id, source: 'dataset', rejectedId: bad.id })
    }
  }
  return { train, pairs, dropped }
}

const DROP_WORDS: Record<string, string> = {
  cutOff: 'cut off at the reply limit',
  notFinished: 'not finished',
  error: 'failed',
  empty: 'without text',
  duplicate: 'with the same text as another one',
  rejectedCopy: 'with a text you rejected',
  samePair: 'rejected with a text you also kept'
}

/** What an export left out, in words; '' when nothing. */
export function droppedText(dropped: Record<string, number>): string {
  const { badPair = 0, ...outputs } = dropped
  const parts = Object.entries(outputs).filter(([, n]) => n > 0)
  const total = parts.reduce((n, [, x]) => n + x, 0)
  const out: string[] = []
  if (total) out.push(`Left out ${total.toLocaleString()} output${total === 1 ? '' : 's'}: ${parts.map(([k, n]) => `${n.toLocaleString()} ${DROP_WORDS[k] ?? k}`).join(', ')}.`)
  if (badPair) out.push(`Left out ${badPair.toLocaleString()} pair${badPair === 1 ? '' : 's'}: you kept both texts, or they came out the same.`)
  return out.join(' ')
}

/** A stored suggestion checked; undefined when it is not one. */
function cleanJudged(v: unknown): DatasetJudged | undefined {
  const j = (v ?? {}) as Record<string, unknown>
  if ((j.pick !== 'keep' && j.pick !== 'reject') || typeof j.reason !== 'string' || typeof j.model !== 'string' || !j.model || typeof j.criteria !== 'string' || !j.criteria || typeof j.at !== 'string') return undefined
  return { pick: j.pick, reason: j.reason.slice(0, cutAt(j.reason, GRADE_REASON_MAX)), model: j.model, criteria: j.criteria, at: j.at }
}

/** A run read from disk, or null when it does not look like one. */
export function cleanRun(raw: unknown): DatasetRun | null {
  const r = (raw ?? {}) as Record<string, unknown>
  if (typeof r.id !== 'string' || !DATASET_ID_RE.test(r.id) || typeof r.title !== 'string') return null
  const c = (r.config ?? {}) as Record<string, unknown>
  if (typeof c.template !== 'string' || !Array.isArray(c.models) || !Array.isArray(r.inputs) || !Array.isArray(r.items)) return null
  const config: DatasetConfig = {
    template: c.template,
    systemPrompt: typeof c.systemPrompt === 'string' ? c.systemPrompt : '',
    models: (c.models as Record<string, unknown>[])
      .filter((m) => m && typeof m.modelId === 'string')
      .map((m) => ({
        modelId: m.modelId as string,
        temperature: typeof m.temperature === 'number' ? Math.min(2, Math.max(0, m.temperature)) : 0.8,
        topP: typeof m.topP === 'number' ? Math.min(1, Math.max(0, m.topP)) : null,
        maxTokens: typeof m.maxTokens === 'number' ? Math.min(32768, Math.max(16, Math.round(m.maxTokens))) : 1024
      })),
    samples: typeof c.samples === 'number' ? Math.min(MAX_DATASET_SAMPLES, Math.max(1, Math.round(c.samples))) : 1,
    thinkingOff: c.thinkingOff !== false
  }
  const inputs = (r.inputs as unknown[]).map((x) => Object.fromEntries(Object.entries((x ?? {}) as Record<string, unknown>).filter(([, v]) => typeof v === 'string')) as DatasetInput)
  const states: DatasetItemState[] = ['pending', 'running', 'done', 'error', 'stopped']
  const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null)
  const items: DatasetItem[] = []
  for (const x of r.items as Record<string, unknown>[]) {
    if (!x || typeof x.id !== 'string' || typeof x.modelId !== 'string' || typeof x.input !== 'number' || x.input < 0 || x.input >= inputs.length) continue
    const state = states.includes(x.state as DatasetItemState) ? (x.state as DatasetItemState) : 'pending'
    const judged = state === 'done' ? cleanJudged(x.judged) : undefined
    items.push({
      id: x.id,
      input: x.input,
      modelId: x.modelId,
      sample: num(x.sample) ?? 0,
      seed: num(x.seed) ?? 0,
      // A run that was writing when the app closed continues from that item.
      state: state === 'running' ? 'pending' : state,
      output: typeof x.output === 'string' ? x.output : '',
      edited: typeof x.edited === 'string' ? x.edited : null,
      verdict: x.verdict === 'keep' || x.verdict === 'reject' ? x.verdict : null,
      error: typeof x.error === 'string' ? x.error : null,
      stopReason: typeof x.stopReason === 'string' ? x.stopReason : null,
      tokens: num(x.tokens),
      tokensPerSecond: num(x.tokensPerSecond),
      ...(judged ? { judged } : {})
    })
  }
  const at = num(r.createdAt) ?? 0
  const j = (r.judge ?? {}) as Record<string, unknown>
  const judge = typeof j.modelId === 'string' && typeof j.criteria === 'string' ? { modelId: j.modelId, criteria: j.criteria } : null
  return { id: r.id, title: r.title, createdAt: at, updatedAt: num(r.updatedAt) ?? at, config, inputs, items, status: r.status === 'done' ? 'done' : 'idle', note: null, ...(judge ? { judge } : {}) }
}

export interface DatasetIpcInvoke {
  'dataset:list': () => DatasetSummary[]
  'dataset:get': (id: string) => DatasetRun
  'dataset:create': (req: DatasetCreate) => DatasetRun
  /** Starts or continues the pending items. */
  'dataset:start': (id: string) => DatasetRun
  /** Stops after the item being written (now = also stops that one). */
  'dataset:stop': (id: string, now: boolean) => void
  /** Sets a verdict and/or an edit (null edit = back to the model's text). */
  'dataset:mark': (id: string, itemId: string, patch: { verdict?: DatasetVerdict; edited?: string | null }) => DatasetItem
  /** Gives the finished items among `itemIds` whose verdict is `from` the verdict `to`; the ids of those it changed. */
  'dataset:markMany': (id: string, itemIds: string[], from: DatasetVerdict, to: DatasetVerdict) => string[]
  /** Writes the item again (new seed), keeping nothing of the old output. A judge at work on the run is stopped first. */
  'dataset:retry': (id: string, itemIds: string[]) => DatasetRun
  'dataset:delete': (id: string) => void
  /** A model suggests Keep or Reject for the undecided outputs that have no up-to-date suggestion. dataset:stop ends it. */
  'dataset:judge': (id: string, req: DatasetJudgeRequest) => DatasetRun
  /** Asks for a new folder and writes train.jsonl, pairs.jsonl and manifest.json. Null when cancelled. */
  'dataset:export': (id: string, opts: { undecided: boolean }) => { outDir: string; train: number; pairs: number; dropped: Record<string, number> } | null
  /** Asks for a .jsonl, .csv or .txt file and reads its rows. Null when cancelled. */
  'dataset:importInputs': () => { inputs: DatasetInput[]; file: string } | null
}

/** One changed item, and its run's new numbers. */
export interface DatasetItemEvent {
  item: DatasetItem
  summary: DatasetSummary
  /** The judge's progress, when it is or was at work on the run. */
  judging?: DatasetJudging
}

export interface DatasetIpcEvents {
  /** A run changed as a whole (started, waiting, finished, items written again). */
  'dataset:changed': DatasetRun
  /** One item changed (being written, finished, a verdict or an edit). Streaming text arrives as dataset:delta. */
  'dataset:item': DatasetItemEvent
  'dataset:delta': { id: string; itemId: string; text: string }
}
