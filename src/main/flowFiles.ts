import { timingSafeEqual } from 'node:crypto'
import { open, readFile, realpath, stat } from 'node:fs/promises'
import { extname, join, sep } from 'node:path'
import { obj, type JobItem, type JobResult } from '@shared/flow/contract'
import { cleanError, cleanLines } from '@shared/flow/redact'
import { attemptName, newState, nextStep, readState, readWorkflow, shownStatus, type JobStep, type RunState, type Workflow } from '@shared/flow/run'
import { RUN_ID, type ItemView, type LogLine, type RowMachine, type RunId, type RunRow, type StepReport, type StepResult } from '@shared/flow/window'
import { runIdOf as idOfFolder } from '../runner/files'
import { wasBegun } from '../runner/ledger'
import { insideRoot, readResult } from '../runner/result'

// The run folders as the Workflows window sees them (src/shared/flow/window.ts): a RunId for each folder of runs.json,
// the rows of the Runs page, one run, its log, its results and its pictures. Nothing the window sends is used as a path:
// a run is found again only among the folders of runs.json, a step's folder only through its state, a picture only
// through its result.json. No Electron here, so that the tests can load it.

const ids = new Map<string, RunId>()

/** The RunId of a run folder. Kept: every look at the list of runs asks for all of them, and a folder never leaves it. */
export function runIdOf(folder: string): RunId {
  let id = ids.get(folder)
  if (id === undefined) ids.set(folder, (id = idOfFolder(folder)))
  return id
}

/** The folder of a RunId, only among the run folders the launcher made; null for any other. */
export function folderOf(id: unknown, folders: string[]): string | null {
  if (typeof id !== 'string' || !RUN_ID.test(id)) return null
  return folders.find((f) => runIdOf(f) === id) ?? null
}

export const STEP_ID = /^[a-z0-9][a-z0-9-]{0,39}$/
export const ITEM_ID = /^[A-Za-z0-9_-]{1,64}$/

/** The JSON value in a file; undefined when it is not there, too large, or not JSON. */
async function readJsonFile(file: string, max: number): Promise<unknown> {
  try {
    if ((await stat(file)).size > max) return undefined
    return JSON.parse(await readFile(file, 'utf8')) as unknown
  } catch {
    return undefined
  }
}

export interface LoadedRun {
  folder: string
  workflow: Workflow
  /** Null when the runner never took the start, or it cannot be read. */
  state: RunState | null
  /** state.json cannot be used (damaged or newer), or is not there although a workflow that may rent was begun. */
  damaged: boolean
}

/** The files of a run folder; null when it holds no workflow this version can show. */
export async function loadRun(folder: string): Promise<LoadedRun | null> {
  const workflow = readWorkflow(await readJsonFile(join(folder, 'workflow.json'), 64 * 1024 * 1024))
  if (!workflow) return null
  let x: unknown
  let there: boolean
  try {
    x = JSON.parse(await readFile(join(folder, 'state.json'), 'utf8')) as unknown
    there = true
  } catch (e) {
    there = (e as NodeJS.ErrnoException).code !== 'ENOENT' || wasBegun(folder, workflow)
    x = undefined
  }
  const state = x === undefined ? null : readState(x, workflow)
  return { folder, workflow, state: typeof state === 'string' ? null : state, damaged: there && (x === undefined ? true : typeof state === 'string') }
}

/**
 * The state the window is given. A run the runner never took has none: it is shown as stopped with nothing begun, which
 * offers Start and Close as `offersOf` does for none. One whose state cannot be read is shown as failed, with why.
 */
export function stateOf(run: LoadedRun): RunState {
  if (run.state) return run.state
  const s = newState(run.workflow)
  if (!run.damaged) return { ...s, status: 'stopped' }
  const first = s.steps[s.step]
  first.state = 'failed'
  first.error = { code: 'failed', message: 'The files of this workflow are damaged or missing, or from a newer version of the launcher.' }
  return { ...s, status: 'failed' }
}

const OVER = ['stopped', 'failed', 'done', 'closed']

/** The row of the Runs page. */
export function rowOf(run: LoadedRun, alive: boolean, machine?: RowMachine): RunRow {
  const s = stateOf(run)
  const n = run.workflow.steps.findIndex((x) => x.id === s.step)
  const steps = Object.values(s.steps)
  const starts = steps.flatMap((x) => (x.startedAt === null ? [] : [x.startedAt]))
  const ends = steps.flatMap((x) => (x.endedAt === null ? [] : [x.endedAt]))
  const shown = shownStatus(s, alive)
  return {
    id: runIdOf(run.folder),
    name: run.workflow.name,
    shown,
    step: s.step,
    stepNumber: n + 1,
    steps: run.workflow.steps.length,
    ...(nextStep(run.workflow, s) === null ? { allDone: true as const } : {}),
    progress: s.steps[s.step]?.progress ?? null,
    startedAt: starts.length ? Math.min(...starts) : null,
    endedAt: OVER.includes(shown) && ends.length ? Math.max(...ends) : null,
    label: run.folder,
    ...(machine ? { machine } : {})
  }
}

// ---------- The log ----------

/** At most this much of the end of events.jsonl is read (it may hold 20 MB). */
const LOG_TAIL = 256 * 1024
const LEVELS: Record<string, LogLine['level']> = { info: 'info', waiting: 'info', warning: 'warning', error: 'error' }

/** The newest lines of what happened, newest first. A file that cannot be read gives none. */
export async function readLog(folder: string, most = 200): Promise<LogLine[]> {
  let text: string
  let whole: boolean
  try {
    const f = await open(join(folder, 'events.jsonl'), 'r')
    try {
      const { size } = await f.stat()
      const length = Math.min(size, LOG_TAIL)
      const buffer = Buffer.alloc(length)
      await f.read(buffer, 0, length, size - length)
      whole = length === size
      text = buffer.toString('utf8')
    } finally {
      await f.close()
    }
  } catch {
    return []
  }
  const lines = text.split('\n')
  // (the first line of a tail is cut off)
  if (!whole) lines.shift()
  const out: LogLine[] = []
  for (let i = lines.length - 1; i >= 0 && out.length < most; i--) {
    let x: unknown
    try {
      x = JSON.parse(lines[i])
    } catch {
      continue
    }
    if (!obj(x) || typeof x.at !== 'number' || !Number.isFinite(x.at) || typeof x.text !== 'string' || !Object.hasOwn(LEVELS, String(x.level))) continue
    out.push({ at: x.at, level: LEVELS[String(x.level)], text: x.text.slice(0, 2000), step: typeof x.step === 'string' ? x.step : null })
  }
  return out
}

// ---------- Why a step stopped ----------

/** At most this much of the end of a step's log and of runner.log is read (a log may hold 20 MB). */
export const REPORT_TAIL = 64 * 1024
export const REPORT_LINES = 60
export const RUNNER_LINES = 40

interface Tail {
  text: string
  /** The file goes on before `text`. */
  cut: boolean
}

/**
 * The end of a file of the run folder: 'none' when there is none, 'unreadable' when it cannot be read or is no plain file
 * inside the run folder (a link must not show a file from somewhere else). One byte more than REPORT_TAIL is read, so
 * that dropping the first line never drops a whole one.
 */
async function tailOf(file: string, folder: string): Promise<Tail | 'none' | 'unreadable'> {
  try {
    const real = await realpath(file)
    if (!(await insideReal(real, folder)) || !(await stat(real)).isFile()) return 'unreadable'
    const f = await open(real, 'r')
    try {
      const { size } = await f.stat()
      const from = Math.max(0, size - REPORT_TAIL - 1)
      const buffer = Buffer.alloc(size - from)
      // (the file may grow or shrink meanwhile: only what was really read is used)
      let got = 0
      while (got < buffer.length) {
        const { bytesRead } = await f.read(buffer, got, buffer.length - got, from + got)
        if (!bytesRead) break
        got += bytesRead
      }
      return { text: buffer.toString('utf8', 0, got), cut: from > 0 }
    } finally {
      await f.close()
    }
  } catch (e) {
    return (e as NodeJS.ErrnoException).code === 'ENOENT' ? 'none' : 'unreadable'
  }
}

/** Of a progress bar, which writes over itself with a lone \r, only the last state of the line stays. */
const lastState = (row: string): string => row.split('\r').filter((x) => x.trim() !== '').pop() ?? ''

/** The whole lines of a tail. `endOnly`: one line is longer than all that was read, and this is its end. */
function linesOf({ text, cut }: Tail): { lines: string[]; endOnly: boolean } {
  const rows = text.split(/\r\n|\n/)
  if (cut) {
    // the first line is only the end of one; what a progress bar wrote after its first \r is whole
    const r = rows[0].indexOf('\r')
    if (r >= 0) rows[0] = rows[0].slice(r + 1)
    else rows.shift()
  }
  const lines = rows.map(lastState)
  while (lines.length && !lines[lines.length - 1].trim()) lines.pop()
  if (lines.length || !cut) return { lines, endOnly: false }
  return { lines: [lastState(text.replace(/[\r\n]+$/, '').split('\n').pop() ?? '')], endOnly: true }
}

const ENTRY = /^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z) /

/** The runner's lines from `since` on; a line without a time belongs to the entry above it. */
function runnerSince(lines: string[], since: number): string[] {
  let wanted = false
  return lines.filter((line) => {
    const at = ENTRY.exec(line)
    if (at) wanted = Date.parse(at[1]) >= since
    return wanted
  })
}

/** What a begun job step left behind, cleaned for the window; a sentence when it has nothing of that kind. */
export async function stepReportOf(run: LoadedRun, step: string, home: string): Promise<StepReport | string> {
  const def = run.workflow.steps.find((x) => x.id === step)
  if (!def) return 'There is no such step in this workflow.'
  if (def.type !== 'job') return 'A review step has no log.'
  const at = stateOf(run).steps[step]
  if (!at || at.attempt < 1) return 'This step has not begun yet.'
  // A step made again keeps its number until it really begins: without this, an error from before that ("Update the app
  // first") would be shown with the log of the attempt before.
  const begun = at.out !== null
  const [log, runner] = await Promise.all([
    begun ? tailOf(join(run.folder, 'logs', `${attemptName(step, at.attempt)}.log`), run.folder) : ('none' as const),
    tailOf(join(run.folder, 'runner.log'), run.folder)
  ])
  const found = typeof log === 'string' ? null : linesOf(log)
  const error = at.error?.message || at.verdict?.reasons.join(' ') || null
  return {
    step,
    attempt: begun ? at.attempt : at.attempt + 1,
    error: error === null ? null : cleanError(error, home),
    log: found ? cleanLines(found.lines, home, REPORT_LINES, found.endOnly) : [],
    logCut: typeof log !== 'string' && (log.cut || (found?.lines.length ?? 0) > REPORT_LINES),
    logState: typeof log === 'string' ? log : 'ok',
    runner: typeof runner === 'string' || at.startedAt === null ? [] : cleanLines(runnerSince(linesOf(runner).lines, at.startedAt), home, RUNNER_LINES)
  }
}

// ---------- Results ----------

/** The result folder of a step, inside the run folder; null until the step was begun. */
export function outOf(folder: string, state: RunState, step: string): string | null {
  const out = state.steps[step]?.out
  // (readState accepts only `steps/<name>`)
  return out ? join(folder, ...out.split('/')) : null
}

/** The real path of `dir` lies inside the real path of `folder` (links followed). */
export async function insideReal(dir: string, folder: string): Promise<boolean> {
  try {
    const [d, f] = await Promise.all([realpath(dir), realpath(folder)])
    return d.toLowerCase().startsWith(f.toLowerCase().replace(/[\\/]+$/, '') + sep)
  } catch {
    return false
  }
}

/** Accepted results by folder, read again only when result.json changed. */
export class ResultCache {
  private readonly kept = new Map<string, { key: string; result: JobResult | null }>()

  async get(out: string): Promise<JobResult | null> {
    let key: string
    try {
      const st = await stat(join(out, 'result.json'))
      key = `${st.mtimeMs} ${st.size}`
    } catch {
      this.kept.delete(out)
      return null
    }
    const was = this.kept.get(out)
    if (was?.key === key) return was.result
    const result = readResult(out)
    // (it may only have been held for a moment: read again the next time)
    if (!result) return null
    if (this.kept.size > 200) this.kept.clear()
    this.kept.set(out, { key, result })
    return result
  }

  /** Forgets every result (the Workflows window was closed). */
  clear(): void {
    this.kept.clear()
  }
}

export function stepResult(r: JobResult | null): StepResult | null {
  if (!r) return null
  const done = r.items.filter((i) => i.state === 'done').length
  return { done, leftOut: r.items.length - done, summary: r.summary }
}

// ---------- Pictures ----------

export const PICTURE_TYPES: Record<string, string> = {
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
  '.bmp': 'image/bmp'
}

export const CAPTION_MAX = 4000
/** Enough bytes for CAPTION_MAX characters of any kind. */
const CAPTION_BYTES = CAPTION_MAX * 4

interface CaptionText {
  text: string
  /** The caption goes on after `text`. */
  cut: boolean
}

/** The beginning of a text file, at most CAPTION_MAX characters; null when it cannot be read. */
async function captionText(file: string): Promise<CaptionText | null> {
  try {
    const f = await open(file, 'r')
    try {
      const buffer = Buffer.alloc(CAPTION_BYTES + 1)
      const { bytesRead } = await f.read(buffer, 0, CAPTION_BYTES + 1, 0)
      return cut(buffer.subarray(0, bytesRead).toString('utf8'))
    } finally {
      await f.close()
    }
  } catch {
    return null
  }
}

/** How many captions are read at once: each has a file open and a buffer, and a step can have thousands. */
const READS_AT_ONCE = 32

/** What `work` makes of each item, in their order; only READS_AT_ONCE are worked on at a time. */
export async function eachOf<T, R>(items: readonly T[], work: (item: T) => Promise<R>): Promise<R[]> {
  const made = new Array<R>(items.length)
  let next = 0
  const worker = async (): Promise<void> => {
    while (next < items.length) {
      const at = next++
      made[at] = await work(items[at])
    }
  }
  await Promise.all(Array.from({ length: Math.min(READS_AT_ONCE, items.length) }, worker))
  return made
}

function cut(t: string): CaptionText {
  const characters = [...t]
  return { text: characters.slice(0, CAPTION_MAX).join(''), cut: characters.length > CAPTION_MAX }
}

/** The URL of a picture's small copy: run, step, attempt and item, behind the token of this launcher session. */
function thumbUrl(token: string, id: RunId, step: string, attempt: number, item: JobItem): string {
  // (?v: a new file under the same name is fetched again; the server never reads it)
  return `rulz://flow/${token}/${id}/${step}/${attempt}/${item.id}/thumb?v=${item.sha256.slice(0, 12)}`
}

/** What a check found wrong with an item's caption (`caption.problems`, checked by resultOk for the kinds that have it). */
function problemsOf(i: JobItem): string[] {
  const p = (i.caption as { problems?: unknown } | undefined)?.problems
  return Array.isArray(p) ? p.filter((x): x is string => typeof x === 'string') : []
}

/** The real place of a result folder, or null when there is none. */
function realRoot(out: string): Promise<string | null> {
  return realpath(out).catch(() => null)
}

/**
 * The real place of a name inside `out`, whose real path is `root`; null when there is no such file or a link leads out
 * of the folder (also when the folder was swapped since). The runner's realFile, without holding the window up.
 */
async function realFileOf(root: string, out: string, name: string): Promise<string | null> {
  try {
    const file = await realpath(join(out, ...name.split('/')))
    return insideRoot(root, file) && (await stat(file)).isFile() ? file : null
  } catch {
    return null
  }
}

const SHOWN_FIELDS = new Set(['id', 'state', 'reason', 'from', 'caption', 'file', 'sha256'])

/** The items of a step's result for the window; a sentence when there are none to show. */
export async function itemsOf(run: LoadedRun, step: string, token: string, results: ResultCache): Promise<ItemView[] | string> {
  const s = stateOf(run)
  const def = run.workflow.steps.find((x) => x.id === step)
  if (!def || def.type !== 'job') return 'There is no such step.'
  const out = outOf(run.folder, s, step)
  if (!out || !(await insideReal(out, run.folder))) return 'This step has no result yet.'
  const result = await results.get(out)
  if (!result) return 'This step has no result yet.'
  const fixed = s.corrections[step]?.captions ?? {}
  const id = runIdOf(run.folder)
  const attempt = s.steps[step].attempt
  const root = await realRoot(out)
  return eachOf(
    result.items,
    async (i): Promise<ItemView> => {
      let caption: CaptionText | null = null
      if (Object.hasOwn(fixed, i.id)) caption = cut(fixed[i.id])
      else if (i.caption) {
        const file = root && (await realFileOf(root, out, i.caption.file))
        caption = file ? await captionText(file) : null
      }
      const more = Object.fromEntries(Object.entries(i).filter(([k]) => !SHOWN_FIELDS.has(k)))
      return {
        id: i.id,
        state: i.state,
        reason: i.reason ?? null,
        from: i.from,
        caption: caption?.text ?? null,
        captionCut: caption?.cut ?? false,
        problems: problemsOf(i),
        thumb: i.state === 'done' ? thumbUrl(token, id, step, attempt, i) : '',
        more
      }
    }
  )
}

/** A picture to send: the file, or a smaller copy made of it. */
export type Picture = { status: 404 } | { status: 200; type: string; file: string; body?: Buffer }

export interface PictureDeps {
  token: string
  runs(): Promise<string[]>
  results: ResultCache
  /** The runs read before, by the times of their files; each request reads them anew without it. */
  loaded?: RunCache
  /** A copy at most 512 pixels on its longer side; null when it cannot be made of this file (the original is sent). */
  thumb(file: string, type: string): Promise<{ type: string; body: Buffer } | null>
}

function sameToken(a: string, b: string): boolean {
  const x = Buffer.from(a)
  const y = Buffer.from(b)
  return x.length === y.length && timingSafeEqual(x, y)
}

const NOT_FOUND: Picture = { status: 404 }

/**
 * `rulz://flow/<token>/<run id>/<step>/<attempt>/<item id>/<thumb|full>`: a picture of a step's result. Every part is
 * checked by its rule and none is joined into a path: the run is found among the run folders of runs.json, its step's
 * folder through its state, the file through result.json. The file's real path must lie inside the real path of the
 * step's folder, which must lie inside the run folder, and be a PNG, JPEG, WebP, GIF or BMP. Anything else is a 404.
 */
export async function findPicture(url: URL, d: PictureDeps): Promise<Picture> {
  try {
    if (url.host !== 'flow') return NOT_FOUND
    const parts = url.pathname.split('/').filter((p) => p !== '')
    if (parts.length !== 6) return NOT_FOUND
    const [token, id, step, attemptText, item, size] = parts
    if (!/^[0-9a-f]{32}$/.test(token) || !sameToken(token, d.token)) return NOT_FOUND
    if (!RUN_ID.test(id) || !STEP_ID.test(step) || !/^[1-9]\d{0,5}$/.test(attemptText) || !ITEM_ID.test(item)) return NOT_FOUND
    if (size !== 'thumb' && size !== 'full') return NOT_FOUND
    const folder = folderOf(id, await d.runs())
    const run = folder ? await (d.loaded ? d.loaded.get(folder) : loadRun(folder)) : null
    if (!run?.state) return NOT_FOUND
    const def = run.workflow.steps.find((x): x is JobStep => x.id === step && x.type === 'job')
    const at = run.state.steps[step]
    if (!def || !at || at.attempt !== Number(attemptText)) return NOT_FOUND
    const out = outOf(run.folder, run.state, step)
    if (!out || !(await insideReal(out, run.folder))) return NOT_FOUND
    const result = await d.results.get(out)
    const found = result?.items.find((i) => i.id === item && i.state === 'done')
    if (!found) return NOT_FOUND
    const root = await realRoot(out)
    const file = root && (await realFileOf(root, out, found.file))
    const type = file ? PICTURE_TYPES[extname(file).toLowerCase()] : undefined
    if (!file || !type || !PICTURE_TYPES[extname(found.file).toLowerCase()]) return NOT_FOUND
    // (the bytes must be of the kind the name says: a page never gets anything else under a picture's type)
    if (!(await looksLike(file, type))) return NOT_FOUND
    if (size === 'full') return { status: 200, type, file }
    const small = await d.thumb(file, type).catch(() => null)
    return small ? { status: 200, type: small.type, file, body: small.body } : { status: 200, type, file }
  } catch {
    return NOT_FOUND
  }
}

/** Whether the first bytes of a file are those of a picture of this type. */
export async function looksLike(file: string, type: string): Promise<boolean> {
  let head: Buffer
  try {
    const f = await open(file, 'r')
    try {
      head = Buffer.alloc(12)
      const { bytesRead } = await f.read(head, 0, 12, 0)
      head = head.subarray(0, bytesRead)
    } finally {
      await f.close()
    }
  } catch {
    return false
  }
  const ascii = (from: number, text: string): boolean => head.subarray(from, from + text.length).toString('latin1') === text
  switch (type) {
    case 'image/png':
      return head.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))
    case 'image/jpeg':
      return head.length >= 3 && head[0] === 0xff && head[1] === 0xd8 && head[2] === 0xff
    case 'image/gif':
      return ascii(0, 'GIF87a') || ascii(0, 'GIF89a')
    case 'image/webp':
      return ascii(0, 'RIFF') && ascii(8, 'WEBP')
    case 'image/bmp':
      return ascii(0, 'BM')
    default:
      return false
  }
}

type Thumb = { type: string; body: Buffer }

/**
 * A small cache of the copies made for the grid, by real path, time and size of the file. Two requests for one picture
 * share one making, and only a few are made at a time: a grid asks for hundreds at once.
 */
export class ThumbCache {
  private readonly kept = new Map<string, Thumb>()
  private readonly making = new Map<string, Promise<Thumb | null>>()
  private bytes = 0
  /** Goes up with each clear: a copy asked for before it is handed out, but not kept. */
  private round = 0
  private active = 0
  private readonly queue: (() => void)[] = []

  constructor(
    private readonly most = 64 * 1024 * 1024,
    private readonly atOnce = 4
  ) {}

  /** The bytes kept now. */
  get size(): number {
    return this.bytes
  }

  async get(file: string, make: () => Promise<Thumb | null>): Promise<Thumb | null> {
    const st = await stat(file)
    const key = `${file.toLowerCase()} ${st.mtimeMs} ${st.size}`
    const was = this.kept.get(key)
    if (was) {
      // (the newest last: the oldest go first)
      this.kept.delete(key)
      this.kept.set(key, was)
      return was
    }
    let pending = this.making.get(key)
    if (!pending) {
      const round = this.round
      pending = this.inTurn(make)
        .then((made) => {
          if (made && round === this.round) this.keep(key, made)
          return made
        })
        .finally(() => this.making.delete(key))
      this.making.set(key, pending)
    }
    return pending
  }

  /** Forgets every copy (the Workflows window was closed). The ones being made go on, for who asked, and are not kept. */
  clear(): void {
    this.round++
    this.kept.clear()
    this.bytes = 0
  }

  private keep(key: string, made: Thumb): void {
    const old = this.kept.get(key)
    if (old) {
      this.kept.delete(key)
      this.bytes -= old.body.length
    }
    this.kept.set(key, made)
    this.bytes += made.body.length
    for (const [k, v] of this.kept) {
      if (this.bytes <= this.most) break
      this.kept.delete(k)
      this.bytes -= v.body.length
    }
  }

  private async inTurn<T>(work: () => Promise<T>): Promise<T> {
    // (a place that comes free is handed to the next one waiting)
    if (this.active >= this.atOnce) await new Promise<void>((go) => this.queue.push(go))
    else this.active++
    try {
      return await work()
    } finally {
      const next = this.queue.shift()
      if (next) next()
      else this.active--
    }
  }
}

/**
 * How long after its last change a file may change again without its times showing it: Windows' clock moves in steps of up
 * to 16 ms, and FAT keeps times to 2 s. Two saves of one size within a step look the same.
 */
export const SETTLED_AFTER_MS = 3000

/**
 * The runs read before, each read again only when its workflow.json or state.json changed. A run is kept only once both
 * files have rested for SETTLED_AFTER_MS: until then a change might not show, so it is read each time. A run it hands
 * out is shared: nobody may change it. At most `most` runs are kept; the one used longest ago goes first, so that a list
 * of more runs than that does not empty the cache at every pass.
 */
export class RunCache {
  private readonly kept = new Map<string, { key: string; run: LoadedRun }>()

  constructor(
    private readonly most = 500,
    /** Tests only: counts the reads. */
    private readonly load: (folder: string) => Promise<LoadedRun | null> = loadRun,
    /** Tests only: the clock the times of the files are compared with. */
    private readonly now: () => number = Date.now
  ) {}

  async get(folder: string): Promise<LoadedRun | null> {
    const parts: string[] = []
    // (taken before the files are looked at: whatever is saved after that gets a later time)
    const asked = this.now()
    let settled = true
    for (const name of ['workflow.json', 'state.json']) {
      const st = await stat(join(folder, name)).catch(() => null)
      // (ctime too: it also moves when a file is put back with an old mtime)
      parts.push(st ? `${st.mtimeMs}:${st.ctimeMs}:${st.size}` : '-')
      if (st && asked - Math.max(st.mtimeMs, st.ctimeMs) < SETTLED_AFTER_MS) settled = false
    }
    const key = parts.join(' ')
    const was = this.kept.get(folder)
    if (was?.key === key) {
      // (the newest last: the oldest go first)
      this.kept.delete(folder)
      this.kept.set(folder, was)
      return was.run
    }
    const run = await this.load(folder)
    // (it may only have been held for a moment: read again the next time; a run that is gone, damaged or just changed keeps nothing)
    if (!run || run.damaged || !settled) {
      this.kept.delete(folder)
      return run
    }
    this.kept.delete(folder)
    for (const k of this.kept.keys()) {
      if (this.kept.size < this.most) break
      this.kept.delete(k)
    }
    this.kept.set(folder, { key, run })
    return run
  }

  /** Forgets every run (the Workflows window was closed). */
  clear(): void {
    this.kept.clear()
  }
}

