// Practice batch runs: practice tasks run one after another with nobody watching, and a score per
// run, so two models (or a model before and after fine-tuning) can be compared on the same tasks.
import { cleanBatchTarget, MAX_LANES, type BatchTarget } from './remote'
import type { Conversation, RePracticeTask } from './types'

export type BatchItemStatus =
  | 'pending'
  | 'running'
  /** The final ANSWER line passed the task's check. */
  | 'solved'
  /** An ANSWER line that did not pass. */
  | 'wrong'
  /** A final reply without an ANSWER line. */
  | 'no-answer'
  /** Still calling tools at the round limit. */
  | 'rounds'
  /** Still working at the time limit. */
  | 'timeout'
  /** The model's reply was cut off at the token limit (the context was full, or the reply limit was reached) while it carried a tool call. */
  | 'cutoff'
  /** It could not run or be graded (model failed to load, request error, task missing). */
  | 'error'
  /** The user stopped this session in the chat; the run went on to the next task. */
  | 'stopped'

export const BATCH_ITEM_STATUSES: readonly BatchItemStatus[] = [
  'pending',
  'running',
  'solved',
  'wrong',
  'no-answer',
  'rounds',
  'timeout',
  'cutoff',
  'error',
  'stopped'
]

export interface BatchItem {
  taskId: string
  family: string
  tier: string
  /** 1 for the first try of this task in the run. */
  attempt: number
  status: BatchItemStatus
  /** The chat it ran in. */
  conversationId?: string
  startedAt?: number
  ms?: number
  /** Model replies that called tools. */
  toolRounds?: number
  /** Largest prompt of the session: how full the context got. */
  promptTokens?: number
  /** Tokens the model wrote over the whole session. */
  outputTokens?: number
  /** Tool calls refused because they needed approval and nobody was there to give it. */
  denied?: number
  /** Times it went back to pending because its instance was lost. */
  lost?: number
  /** Where it ran last: the host's label ("This PC", "RTX 4090 (12345)"). */
  host?: string
  answer?: string
  error?: string
  /**
   * A run with several models only (BatchRun.models): in 'all' the model that must run it, in 'share' the model that
   * took it (absent while nobody has). Absent in single-model runs.
   */
  modelId?: string
}

/** How a run with several models splits the tasks: 'all' every model runs every task, 'share' one list taken by whichever lane is free. */
export type BatchSplit = 'all' | 'share'

/** One model of a run with several models on this PC. */
export interface BatchRunModel {
  modelId: string
  modelName: string
  contextLength: number | null
  /** Adapters it had loaded when the run started; absent = none. */
  adapters?: { name: string; scale: number }[]
}

/** Most models one run may use at once (all on this PC). */
export const MAX_BATCH_MODELS = 4

export interface BatchOptions {
  /** Only this task family; '' = every family. */
  family: string
  /** Leave out tasks the run's model already solved. */
  onlyUnsolved: boolean
  /** At most this many tasks, spread over the families; 0 = all. */
  maxTasks: number
  /** Tries per task. */
  attempts: number
  /** A task still running after this long is stopped; 0 = no limit. */
  minutesPerTask: number
  /** The sessions list the RE skills in their system prompt and have the skill tool. Absent = off (runs from before skills had none). */
  skills?: boolean
  /** The sessions have function triage (rulz__rank_functions and a line in the system prompt). Absent = off (0.111.0). */
  triage?: boolean
}

export const DEFAULT_BATCH_OPTIONS: BatchOptions = { family: '', onlyUnsolved: false, maxTasks: 0, attempts: 1, minutesPerTask: 30 }

export interface BatchRun {
  id: string
  /** The user's note for telling runs apart ("base", "lora v2"). */
  label: string
  createdAt: number
  finishedAt?: number
  /** 'running' in a saved run that is not running means the app closed during it. */
  status: 'running' | 'done' | 'stopped'
  modelId: string | null
  modelName: string
  contextLength: number | null
  maxToolRounds: number
  kitDir: string
  options: BatchOptions
  items: BatchItem[]
  /** Where it ran last. Absent in runs from before 0.29. */
  target?: BatchTarget
  /** "This PC", "RTX 4090 (12345)"; one entry per host used. */
  hosts?: { label: string; dollarsPerHour: number }[]
  /** Estimated rental cost of the run in dollars (all its running periods); absent = none. */
  cost?: number
  /** Why the run stopped by itself (the spending limit is used up, the key or credits are refused, OpenRouter rate limits); cleared when it is resumed. */
  stopReason?: string
  /** Adapters the model had loaded when the run started, with the strengths its sessions used. Absent = none or an older run. */
  adapters?: { name: string; scale: number }[]
  /**
   * Several models on this PC in one run, the first being modelId / modelName above (so older readers still see it).
   * Absent in single-model runs and in older runs.
   */
  models?: BatchRunModel[]
  /** With `models`: how the tasks are split between them. */
  split?: BatchSplit
  /**
   * Started over the API (POST /v1/re/batches). Its `adapters` are then a per-run override the pool applied when it
   * loaded the model (never saved to the model's load settings), and a resume applies them again. Absent = started in the window.
   */
  source?: 'api'
  /** The task set an API run was started with (the set's id in the kit). */
  setId?: string
}

/** How a turn in the chat ended: 'done' a final reply (graded by then), 'stopped' by the user or the run, 'error' the request failed, 'rounds' the tool round limit, 'cutoff' a reply with a tool call was cut off at the token limit, 'failed' it never started. */
export type TurnEndReason = 'done' | 'stopped' | 'error' | 'rounds' | 'cutoff' | 'failed'

/**
 * The end of the sentence main refuses a window's save of a pool chat with. The error crosses IPC as plain text
 * (its class is lost), so the window recognises it by this.
 */
export const STALE_COPY_TEXT = 'this copy was not saved.'
export const isStaleChatError = (message: string): boolean => message.includes(STALE_COPY_TEXT)

/** 'after': finish the tasks in progress, then stop. 'now': stop them too (they go back to pending). */
export type BatchStop = 'after' | 'now'

/** The adapters a run records of a running instance's adapters; undefined when it has none. */
export function batchAdapters(loaded: { name: string; scale: number }[] | undefined): { name: string; scale: number }[] | undefined {
  return loaded?.length ? loaded.map((a) => ({ name: a.name, scale: a.scale })) : undefined
}

/** Whether a run's recorded adapters are the ones the model has loaded now: same names and strengths, same order; both absent = equal. */
export function sameBatchAdapters(a: { name: string; scale: number }[] | undefined, b: { name: string; scale: number }[] | undefined): boolean {
  const x = a ?? []
  const y = b ?? []
  return x.length === y.length && x.every((e, i) => e.name === y[i].name && e.scale === y[i].scale)
}

/** Result text of a tool call refused in an unattended session; the model reads it and carries on. */
export const UNATTENDED_DENIAL =
  'Not run: this tool needs the user’s approval and this session runs unattended. Continue with the tools that read the target.'

/** The same for a call by a model that does not run on this PC: on a rented instance or at OpenRouter. */
export const REMOTE_DENIAL =
  'Not run: without asking, a model that does not run on this PC (a rented instance or OpenRouter) may only use static analysis, on absolute paths in this task’s folder. Continue with the given target.'

/** What REMOTE_DENIAL said before OpenRouter models: saved chats carry it, and they still count as denied calls. */
const OLD_REMOTE_DENIALS: readonly string[] = [
  'Not run: without asking, a model on a rented instance may only use static analysis, on absolute paths in this task’s folder. Continue with the given target.'
]

/** The result text of a call the fence refused (the current wording or an older one). */
export const isRemoteDenial = (result: unknown): boolean => result === REMOTE_DENIAL || (typeof result === 'string' && OLD_REMOTE_DENIALS.includes(result))

const clampInt = (v: unknown, min: number, max: number, fallback: number): number => {
  const n = typeof v === 'number' && Number.isFinite(v) ? Math.round(v) : fallback
  return Math.min(max, Math.max(min, n))
}

export function cleanBatchOptions(o: Partial<BatchOptions> | null | undefined): BatchOptions {
  const d = DEFAULT_BATCH_OPTIONS
  return {
    family: typeof o?.family === 'string' ? o.family : d.family,
    onlyUnsolved: typeof o?.onlyUnsolved === 'boolean' ? o.onlyUnsolved : d.onlyUnsolved,
    maxTasks: clampInt(o?.maxTasks, 0, 100000, d.maxTasks),
    attempts: clampInt(o?.attempts, 1, 10, d.attempts),
    minutesPerTask: clampInt(o?.minutesPerTask, 0, 1440, d.minutesPerTask),
    // Only written when on, so a run without skills reads the same as one saved before the option existed.
    ...(o?.skills === true ? { skills: true } : {}),
    ...(o?.triage === true ? { triage: true } : {})
  }
}

/**
 * The run's items, in the order they run. With a task limit the tasks are taken family by family
 * in turn, so a short run still covers every family. Every task gets its first try before any
 * gets a second, so a run stopped early has tried as many tasks as it could.
 */
export function planBatch(tasks: RePracticeTask[], options: BatchOptions, solved: ReadonlySet<string>): BatchItem[] {
  const o = cleanBatchOptions(options)
  const byFamily = new Map<string, RePracticeTask[]>()
  const seen = new Set<string>()
  for (const t of tasks) {
    if (seen.has(t.id)) continue
    seen.add(t.id)
    if (o.family && t.family !== o.family) continue
    if (o.onlyUnsolved && solved.has(t.id)) continue
    const list = byFamily.get(t.family) ?? []
    list.push(t)
    byFamily.set(t.family, list)
  }
  const families = [...byFamily.keys()].sort((a, b) => a.localeCompare(b))
  for (const f of families) byFamily.get(f)!.sort((a, b) => a.id.localeCompare(b.id, undefined, { numeric: true }))
  const total = families.reduce((n, f) => n + byFamily.get(f)!.length, 0)
  const want = o.maxTasks > 0 ? Math.min(o.maxTasks, total) : total
  const picked: RePracticeTask[] = []
  for (let row = 0; picked.length < want; row++) {
    for (const f of families) {
      const t = byFamily.get(f)![row]
      if (t && picked.length < want) picked.push(t)
    }
  }
  const items: BatchItem[] = []
  for (let attempt = 1; attempt <= o.attempts; attempt++) {
    for (const t of picked) items.push({ taskId: t.id, family: t.family, tier: t.tier, attempt, status: 'pending' })
  }
  return items
}

/**
 * The items of a run with several models. 'all': planBatch once per model (with that model's solved tasks), each
 * copy's items tagged with the model. 'share': one list, untagged until a lane takes an item; with `onlyUnsolved` a
 * task is left out only when every model has solved it.
 */
export function planMultiBatch(
  tasks: RePracticeTask[],
  options: BatchOptions,
  models: { modelId: string; solved: ReadonlySet<string> }[],
  split: BatchSplit
): BatchItem[] {
  if (split === 'all') return models.flatMap((m) => planBatch(tasks, options, m.solved).map((i) => ({ ...i, modelId: m.modelId })))
  const solvedByAll = new Set([...(models[0]?.solved ?? [])].filter((id) => models.every((m) => m.solved.has(id))))
  return planBatch(tasks, options, solvedByAll)
}

/** Why a run cannot use these models on this target (a sentence), or null. Several models run on this PC only. */
export function multiModelProblem(hosts: readonly { kind: string }[], modelCount: number, sessionsPerHost = 1): string | null {
  if (modelCount <= 1) return null
  if (modelCount > MAX_BATCH_MODELS) return `A run can use at most ${MAX_BATCH_MODELS} models at once.`
  if (hosts.length !== 1 || hosts[0].kind !== 'local') return 'Several models can only run on this PC. Leave out the rentals and OpenRouter, or use one model.'
  if (modelCount * sessionsPerHost > MAX_LANES) return `At most ${MAX_LANES} tasks at once in all: ${modelCount} models × ${sessionsPerHost} tasks at once is too many.`
  return null
}

/**
 * A task that has not had its try goes back to pending. In a 'share' run its model stamp is cleared too, so any lane
 * may take it again; in an 'all' run it stays with its model.
 */
export function backToPending(item: BatchItem, split: BatchSplit | undefined): BatchItem {
  const { modelId, conversationId, ...rest } = item
  const back: BatchItem = { ...rest, status: 'pending', startedAt: undefined }
  // In a 'share' run the chat of the unfinished try belongs to the model that had it: a lane of another model must not
  // inherit it (it would count for the wrong model if that lane's try failed before it made a chat of its own).
  if (split === 'share') return back
  const kept = conversationId === undefined ? back : { ...back, conversationId }
  return modelId === undefined ? kept : { ...kept, modelId }
}

/** Most items a run may plan (a saved run is read back with at most this many). */
export const MAX_BATCH_ITEMS = 100000

/** Numbers read off a finished session's chat. */
export function sessionStats(conv: Pick<Conversation, 'messages'>): Pick<BatchItem, 'toolRounds' | 'promptTokens' | 'outputTokens' | 'denied'> {
  let toolRounds = 0
  let promptTokens = 0
  let outputTokens = 0
  let denied = 0
  for (const m of conv.messages) {
    if (m.role !== 'assistant') continue
    if (m.toolCalls?.length) toolRounds++
    promptTokens = Math.max(promptTokens, m.stats?.promptTokens ?? 0)
    outputTokens += m.stats?.predictedTokens ?? 0
    for (const c of m.toolCalls ?? []) if (c.status === 'denied' && (c.result === UNATTENDED_DENIAL || isRemoteDenial(c.result))) denied++
  }
  return { toolRounds, promptTokens, outputTokens, denied }
}

/**
 * What became of one task. `end` is how its turn ended; `timedOut` says the run stopped it at
 * the time limit. A session that ended on its own is read from its grade.
 */
export function itemResult(
  conv: Pick<Conversation, 'messages' | 're'> | null | undefined,
  end: TurnEndReason | null,
  flags: { timedOut?: boolean } = {}
): Pick<BatchItem, 'status' | 'answer' | 'error'> {
  if (flags.timedOut) return { status: 'timeout' }
  if (!conv) return { status: 'error', error: 'The session’s chat could not be read.' }
  const lastError = conv.messages.findLast((m) => m.role === 'assistant')?.error
  switch (end) {
    case 'rounds':
      return { status: 'rounds' }
    case 'cutoff':
      return { status: 'cutoff' }
    case 'stopped':
      return { status: 'stopped' }
    case 'error':
    case 'failed':
    case null:
      return { status: 'error', error: lastError ?? (end === 'failed' ? 'The session could not start (no model, or it failed to load).' : 'The session ended without a reply.') }
    case 'done': {
      const re = conv.re
      const answer = re?.practice?.answer
      if (re?.outcome === 'solved') return { status: 'solved', answer }
      if (re?.outcome === 'failed' && re.autoGraded) return answer ? { status: 'wrong', answer } : { status: 'no-answer' }
      return { status: 'error', error: 'The final reply could not be graded.' }
    }
  }
}

/** Counts toward the score: the model had its chance. Errors and stops say nothing about the model. */
export function isScored(status: BatchItemStatus): boolean {
  return status === 'solved' || status === 'wrong' || status === 'no-answer' || status === 'rounds' || status === 'timeout' || status === 'cutoff'
}

export function isFinished(status: BatchItemStatus): boolean {
  return status !== 'pending' && status !== 'running'
}

export function median(values: number[]): number | null {
  const v = values.filter((x) => Number.isFinite(x)).sort((a, b) => a - b)
  if (!v.length) return null
  const mid = v.length >> 1
  return v.length % 2 ? v[mid] : (v[mid - 1] + v[mid]) / 2
}

export interface BatchScore {
  solved: number
  /** Tries that count (see isScored). */
  scored: number
  /** solved / scored, or null before anything counted. */
  rate: number | null
}

export interface BatchSummary extends BatchScore {
  total: number
  finished: number
  /** Tasks solved in at least one try, of the tasks with a try that counted. */
  tasksSolved: number
  tasksScored: number
  counts: Record<BatchItemStatus, number>
  /** Of solved tries. */
  medianRounds: number | null
  medianMs: number | null
  outputTokens: number
  denied: number
  families: { family: string; score: BatchScore }[]
}

const score = (items: BatchItem[]): BatchScore => {
  const scored = items.filter((i) => isScored(i.status)).length
  const solved = items.filter((i) => i.status === 'solved').length
  return { solved, scored, rate: scored ? solved / scored : null }
}

export function summarize(run: Pick<BatchRun, 'items'>): BatchSummary {
  const items = run.items
  const counts = Object.fromEntries(BATCH_ITEM_STATUSES.map((s) => [s, 0])) as Record<BatchItemStatus, number>
  for (const i of items) counts[i.status]++
  const solvedItems = items.filter((i) => i.status === 'solved')
  const tasksScored = new Set(items.filter((i) => isScored(i.status)).map((i) => i.taskId))
  const tasksSolved = new Set(solvedItems.map((i) => i.taskId))
  const families = [...new Set(items.map((i) => i.family))]
    .sort((a, b) => a.localeCompare(b))
    .map((family) => ({ family, score: score(items.filter((i) => i.family === family)) }))
  return {
    ...score(items),
    total: items.length,
    finished: items.filter((i) => isFinished(i.status)).length,
    tasksSolved: tasksSolved.size,
    tasksScored: tasksScored.size,
    counts,
    medianRounds: median(solvedItems.flatMap((i) => (i.toolRounds === undefined ? [] : [i.toolRounds]))),
    medianMs: median(solvedItems.flatMap((i) => (i.ms === undefined ? [] : [i.ms]))),
    outputTokens: items.reduce((n, i) => n + (i.outputTokens ?? 0), 0),
    denied: items.reduce((n, i) => n + (i.denied ?? 0), 0),
    families
  }
}

/**
 * One summary per model of a run with several models, in the run's model order; empty for a single-model run. In a
 * 'share' run an item counts for the model that took it (items nobody took yet count for none).
 */
export function summarizeByModel(run: Pick<BatchRun, 'items' | 'models'>): { modelId: string; modelName: string; summary: BatchSummary }[] {
  if (!run.models?.length) return []
  return run.models.map((m) => ({ modelId: m.modelId, modelName: m.modelName, summary: summarize({ items: run.items.filter((i) => i.modelId === m.modelId) }) }))
}

/** A run as saved: one left 'running' by a closed app is shown as stopped, its running item as pending. */
export function settleRun(run: BatchRun): BatchRun {
  if (run.status !== 'running') return run
  const back = (i: BatchItem): BatchItem => (run.split === 'share' ? backToPending(i, 'share') : { ...i, status: 'pending' })
  return { ...run, status: 'stopped', items: run.items.map((i) => (i.status === 'running' ? back(i) : i)) }
}

const str = (v: unknown, max: number): string => (typeof v === 'string' ? v.slice(0, max) : '')
const optNum = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : undefined)

/** A run read from disk or from the renderer, with anything unexpected dropped; null if unusable. */
export function cleanBatchRun(raw: unknown): BatchRun | null {
  if (!raw || typeof raw !== 'object') return null
  const r = raw as Record<string, unknown>
  if (typeof r.id !== 'string' || !/^[\w-]{1,64}$/.test(r.id) || !Array.isArray(r.items)) return null
  const items: BatchItem[] = []
  for (const x of r.items.slice(0, MAX_BATCH_ITEMS)) {
    if (!x || typeof x !== 'object') continue
    const i = x as Record<string, unknown>
    if (typeof i.taskId !== 'string' || !i.taskId) continue
    const status = BATCH_ITEM_STATUSES.includes(i.status as BatchItemStatus) ? (i.status as BatchItemStatus) : 'pending'
    const conversationId = str(i.conversationId, 80)
    const answer = str(i.answer, 500)
    const error = str(i.error, 2000)
    items.push({
      taskId: i.taskId.slice(0, 80),
      family: str(i.family, 80),
      tier: str(i.tier, 80),
      attempt: clampInt(i.attempt, 1, 10, 1),
      status,
      ...(conversationId ? { conversationId } : {}),
      ...(optNum(i.startedAt) !== undefined ? { startedAt: optNum(i.startedAt) } : {}),
      ...(optNum(i.ms) !== undefined ? { ms: optNum(i.ms) } : {}),
      ...(optNum(i.toolRounds) !== undefined ? { toolRounds: optNum(i.toolRounds) } : {}),
      ...(optNum(i.promptTokens) !== undefined ? { promptTokens: optNum(i.promptTokens) } : {}),
      ...(optNum(i.outputTokens) !== undefined ? { outputTokens: optNum(i.outputTokens) } : {}),
      ...(optNum(i.denied) !== undefined ? { denied: optNum(i.denied) } : {}),
      ...(optNum(i.lost) !== undefined ? { lost: optNum(i.lost) } : {}),
      ...(str(i.host, 200) ? { host: str(i.host, 200) } : {}),
      ...(answer ? { answer } : {}),
      ...(error ? { error } : {}),
      ...(str(i.modelId, 500) ? { modelId: str(i.modelId, 500) } : {})
    })
  }
  const status = r.status === 'done' || r.status === 'stopped' || r.status === 'running' ? r.status : 'stopped'
  // Several models: kept only as a whole (two or more, distinct ids, with a known split); otherwise the run reads as a
  // single-model run and its item tags are dropped.
  const models: BatchRunModel[] = []
  for (const x of Array.isArray(r.models) ? r.models.slice(0, MAX_BATCH_MODELS) : []) {
    const m = x as { modelId?: unknown; modelName?: unknown; contextLength?: unknown } | null
    const id = str(m?.modelId, 500)
    if (!id || models.some((y) => y.modelId === id)) continue
    models.push({ modelId: id, modelName: str(m?.modelName, 300), contextLength: optNum(m?.contextLength) ?? null })
  }
  const split: BatchSplit | null = r.split === 'all' || r.split === 'share' ? r.split : null
  const multi = models.length >= 2 && split !== null
  if (!multi) for (const i of items) delete i.modelId
  return {
    id: r.id,
    label: str(r.label, 80),
    createdAt: optNum(r.createdAt) ?? 0,
    ...(optNum(r.finishedAt) !== undefined ? { finishedAt: optNum(r.finishedAt) } : {}),
    status,
    modelId: typeof r.modelId === 'string' && r.modelId ? r.modelId.slice(0, 500) : null,
    modelName: str(r.modelName, 300),
    contextLength: optNum(r.contextLength) ?? null,
    maxToolRounds: clampInt(r.maxToolRounds, 1, 2000, 80),
    kitDir: str(r.kitDir, 1000),
    options: cleanBatchOptions(r.options as Partial<BatchOptions> | undefined),
    items,
    ...(r.target ? { target: cleanBatchTarget(r.target) } : {}),
    ...(Array.isArray(r.hosts)
      ? {
          hosts: r.hosts.slice(0, 32).flatMap((h: { label?: unknown; dollarsPerHour?: unknown } | null) =>
            typeof h?.label === 'string' ? [{ label: h.label.slice(0, 200), dollarsPerHour: optNum(h.dollarsPerHour) ?? 0 }] : []
          )
        }
      : {}),
    ...(optNum(r.cost) !== undefined ? { cost: optNum(r.cost) } : {}),
    ...(str(r.stopReason, 500) && status !== 'done' ? { stopReason: str(r.stopReason, 500) } : {}),
    ...(multi ? { models, split } : {}),
    ...(r.source === 'api' ? { source: 'api' as const } : {}),
    ...(str(r.setId, 40) ? { setId: str(r.setId, 40) } : {})
  }
}
