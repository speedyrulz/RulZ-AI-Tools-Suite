// The Datasets place and the dataset page (phase 5): the types of the API (docs/new-ui-contract.md, "Phase 5: Datasets"),
// and the rules that need no browser: the caption saver (one save in flight per caption, the latest text queued), the
// upload in 8 MiB pieces with retries, the bulk form, ids and addresses. Every shape the server sends is declared here
// and nowhere else, so a change of the API is a change of this file.
import { ApiError } from './api'

// ---------------------------------------------------------------- the API's shapes

/** "drive": a dataset with a zip in Google Drive whose folder is not on this PC. */
export type DatasetSource = 'folder' | 'registry' | 'hf' | 'drive' | 'draft'

export interface DatasetCheckInfo {
  warnings: number
  stale: boolean
}

export interface DatasetHf {
  name: string
  has_password: boolean
  downloaded: boolean
  link: string
  /** "Save cache for reuse" (a vast.ai run saves the dataset's cache next to the zip); absent from an older server. */
  save_cache?: boolean
  /** The cache saved next to the zip (bytes, Hugging Face commit, unix time or null), or null when none. */
  cache?: DatasetHfCache | null
}

export interface DatasetHfCache {
  size: number
  commit: string
  saved: number | null
}

/** A dataset's zip in Google Drive (docs/drive-to-rentals-contract.md, section 14). */
export interface DatasetDrive {
  name: string
  uid: string
  size: number
  encrypted: boolean
  has_password: boolean
  missing_password: boolean
  /** False: a zip of the person's own, not made from the folder here. */
  packed: boolean
  /** A send uploads the folder from this PC instead of the zip. */
  changed_here: boolean
  save_cache: boolean
  cache: { size: number; saved: number | null } | null
  note: string
}

/** What saving to Drive would be: a first zip, the folder changed since, nothing changed, or not offered (null). */
export type DriveSave = 'save' | 'again' | 'same' | null

/** The `drive` key of the dataset list: whether a dataset can go to Google Drive now. */
export interface DriveView {
  /** False on an instance. */
  available: boolean
  connected: boolean
  /** Why it is not connected ('' when it is). */
  line: string
  /** The saves, newest first. */
  jobs: Job[]
}

/** What Save, Save again and a zip of this PC answer. */
export interface DriveJobAnswer {
  job: string | { id: string }
  remote_note?: string
}

export interface DriveRemovePlan extends Plan {
  id: string
  name: string
  /** The folder is on this PC. */
  folder: boolean
  size: number
  cache_size: number | null
  changed_here: boolean
  message: string
}

export interface DriveRemoveAnswer {
  id: string
  name: string
  deleted_file: boolean
  message: string
  draft_rev: number | null
}

export interface DatasetItem {
  id: string
  name: string
  path: string
  source: DatasetSource
  owned: boolean
  deletable: boolean
  network: boolean
  exists: boolean
  /** Null for a network folder of the settings that is never looked at. */
  images: number | null
  captions: number | null
  videos: number | null
  /** Sound recordings (MiniMax H3 learns a voice from them); absent from an older server. */
  recordings?: number | null
  thumbs: string[]
  /** Ticked in the draft. */
  training: boolean
  /** Indexes in the draft's `datasets` list of the rows the server counts as this dataset. */
  draft_rows?: number[]
  check: DatasetCheckInfo | null
  hf: DatasetHf | null
  /** Absent from an older server, as is `drive_save`. */
  drive?: DatasetDrive | null
  drive_save?: DriveSave
  /** What long work runs on it now ("A copy"), or null. */
  in_use: string | null
  /** The server's note for the row ("Network folder: add it to use it."). */
  note?: string | null
}

export interface DatasetList {
  datasets: DatasetItem[]
  root?: string
  drive?: DriveView
}

export interface CaptionInfo {
  file: string
  kind: 'txt' | 'json'
  text: string
  /** First 16 hex of the sha256 of the caption file, or "none" when there is no caption file. */
  stamp: string
  /** The caption cannot be read (a link out of the dataset, locked): a sentence; the box is then read-only. */
  error?: string
}

export interface PictureLook {
  score: number | null
  marked: boolean
  baseline: boolean
}

export interface Picture {
  name: string
  bytes: number
  caption: CaptionInfo
  refs: { face: boolean; body: boolean }
  look: PictureLook | null
  /** The kinds of the saved check's findings this picture is in; absent from an older server. */
  flags?: string[]
  /** A set aside picture: its name is its name inside excluded_by_look, and nothing writes to it. */
  moved?: boolean
  /** The share (0..1) painted over to be ignored in training, null for none; absent from an older server. */
  ignored?: number | null
  /** There are painted areas that a run would not use, and why. */
  ignored_problem?: string
}

/** The Show filter of the pictures: everything, no caption, in a Check finding, or set aside. */
export type ShowFilter = 'all' | 'no_caption' | 'flagged' | 'moved'
export const SHOW_FILTERS: { id: ShowFilter; label: string; hint: string }[] = [
  { id: 'all', label: 'All', hint: 'Every picture that trains.' },
  { id: 'no_caption', label: 'No caption', hint: 'Pictures with no caption file, or an empty one.' },
  { id: 'flagged', label: 'Flagged by Check', hint: 'Pictures with a face, size or near-duplicate finding from the last check. Run it on the Check tab.' },
  { id: 'moved', label: 'Set aside', hint: 'Pictures in excluded_by_look. They never train.' }
]

export interface PicturePairs {
  control_dir: string
  missing: number | string[]
  duplicates: number | string[]
}

export interface PicturesAnswer {
  total: number
  /** How many pictures pass the filter (the pages are of these); absent from an older server. */
  matching?: number
  offset: number
  pictures: Picture[]
  pairs: PicturePairs | null
  videos: number
  recordings?: number
  json_captions: boolean
  family: string
  /** A sentence about the control folder of an edit dataset. */
  control_note?: string
  /** A folder named like a control folder that is not set as the dataset's control folder: its pictures train as ordinary ones. */
  control_hint?: string
  /** The pictures of a type the Trainer does not read (.heic, .tif ...), counted and named; absent when there are none. */
  left_out?: string
}

export type JobKind = 'copy' | 'hf' | 'drive' | 'check' | 'look'
export type JobState = 'running' | 'done' | 'failed' | 'cancelled'

export interface Job {
  id: string
  dataset_id: string
  kind: JobKind
  state: JobState
  /** Null while the work cannot say how far it is. */
  progress: number | null
  text: string
  result?: Record<string, unknown> | null
  error?: string | null
  /** Of a failed "drive" job: "password", "disk", "zip" or Google's. */
  error_kind?: string | null
  /** The dataset's name, of a "drive" job. */
  name?: string
}

/** What a two-call destructive action answers on its first call. Only `token` is always there; the rest is shown when present. */
export interface Plan {
  token: string
  images?: number
  captions?: number
  bytes?: number
  disposal?: 'recycle' | 'permanent'
  why?: string
  count?: number
  text?: string
  message?: string
  /** A forget plan: files changed here since the zip was unzipped. */
  warning?: string
  [more: string]: unknown
}

export interface BulkForm {
  find: string
  replace: string
  match_case: boolean
  whole_word: boolean
  trigger: string
  where: 'start' | 'end'
}

export interface BulkChange {
  name: string
  before: string
  after: string
}

export interface BulkPreview {
  count: number
  changes: BulkChange[]
  json_skipped: number
  no_caption: number
  /** Captions that cannot be read or hold the new text: left alone. */
  unreadable?: number
  note?: string
  token: string
}

export interface UndoInfo {
  available: boolean
  count?: number
  time?: number | string | null
}

export interface UndoAnswer {
  restored: number
  skipped: string[]
  /** Writes that failed (the old file stays whole). */
  failed?: string[]
}

/** The words for writes that failed: names shown up to five. */
export function failedText(failed: string[] | undefined, undo = false): string {
  if (!failed || failed.length === 0) return ''
  const names = `${failed.slice(0, 5).join(', ')}${failed.length > 5 ? ', ...' : ''}`
  return `${plural(failed.length, 'caption')} could not be written: ${names}.${undo ? ' The undo copy is kept: try Undo again.' : ''}`
}

export interface CheckFinding {
  kind: string
  text: string
  pictures: string[]
}

export interface NearDupGroup {
  pictures: string[]
  score: number
}

export interface CheckReport {
  report: unknown | null
  stale: boolean
  findings: CheckFinding[]
  /** `buckets`: the number of aspect buckets; `sizes`: {"<w>x<h>": count} at the largest resolution. */
  resolutions: { buckets?: number; sizes?: Record<string, number>; target_mp?: number; upscaled?: number | [string, number][] } | null
  near_dups: NearDupGroup[]
  /** Worked out at every read, saved report or not; absent from an older server. */
  captions?: CaptionFindings
}

export interface CaptionFindings {
  /** How many tokens of a caption the model reads, or null when the model is not known. */
  limit: number | null
  repeated: { text: string; pictures: string[] }[]
  too_long: { name: string; tokens: number }[]
  common: { word: string; count: number; of: number; pictures: string[] }[]
}

/** What setting pictures aside answers once applied: `places` is each one's name inside excluded_by_look. */
export interface AsideAnswer extends MoveAnswer {
  places: Record<string, string>
}

/** What bringing set aside pictures back answers: `gone` were not set aside any more. */
export interface BackAnswer extends MoveAnswer {
  gone?: string[]
}

export interface LookData {
  mode: 'face' | 'body' | null
  scores: Record<string, number | null>
  marks: string[]
  baselines: string[]
  device: string
  median?: number | null
  cutoff?: number | null
  /** What is in excluded_by_look (a count, or the names). */
  excluded?: number | string[]
  suggested?: string[]
}

export type LookMode = 'face' | 'body'

/** What a move (near-dups, look move-out) answers once applied. */
export interface MoveAnswer {
  moved: string[]
  errors?: unknown
  draft_rev?: number | null
}

/** The words of the errors a move answered (a list of texts or of {name, message}), or ''. */
export function moveErrors(e: unknown): string {
  if (!Array.isArray(e) || e.length === 0) return ''
  return e.map((x) => (typeof x === 'string' ? x : x && typeof x === 'object' ? [(x as { name?: string }).name, (x as { message?: string; error?: string }).message ?? (x as { error?: string }).error].filter(Boolean).join(': ') : String(x))).join('; ')
}

// ---------------------------------------------------------------- addresses

/** The dataset page's address: "/app/datasets/<id>" (an id is 16 hex; it never carries a path). */
export function parseDatasetPath(path: string): string | null {
  const m = /^\/app\/datasets\/([^/]+)\/?$/i.exec(path)
  if (!m) return null
  try {
    return decodeURIComponent(m[1])
  } catch {
    return m[1]
  }
}

export const dsPath = (id: string, rest = ''): string => `/api/v1/datasets/${encodeURIComponent(id)}${rest}`

/** A picture's name ("sub/a b.png") as a path: each part encoded, the slashes kept. */
export const nameUrlPart = (name: string): string => name.split('/').map(encodeURIComponent).join('/')
/** `moved`: the name of a set aside picture, inside excluded_by_look. */
export const thumbUrl = (id: string, name: string, moved?: boolean): string => dsPath(id, `/thumb/${nameUrlPart(name)}${moved ? '?moved=1' : ''}`)
export const imageUrl = (id: string, name: string, moved?: boolean): string => dsPath(id, `/image/${nameUrlPart(name)}${moved ? '?moved=1' : ''}`)

/** The address of one page of pictures: the filter is left out when there is none. */
export function picturesPath(id: string, offset: number, limit: number, q = '', show: ShowFilter = 'all'): string {
  return dsPath(id, `/pictures?offset=${offset}&limit=${limit}${q ? `&q=${encodeURIComponent(q)}` : ''}${show !== 'all' ? `&show=${show}` : ''}`)
}
export const hfPath = (name: string, rest = ''): string => `/api/v1/datasets/hf/${encodeURIComponent(name)}${rest}`

export const PAGE_SIZE = 24
export const COLUMN_CHOICES = [2, 3, 4, 5, 6]
export const DEFAULT_COLUMNS = 4
export const PHONE_COLUMNS = 2

/** The classic words for a page that runs on another machine (webui.HF_REMOTE_PAGE_NOTE). */
export const HF_REMOTE_NOTE = 'This page runs on another machine: the password is saved there, on its disk.'

export const SOURCE_LABEL: Record<DatasetSource, string> = {
  folder: 'Datasets folder', registry: 'Added folder', hf: 'Hugging Face zip', drive: 'Google Drive zip', draft: 'Only in the settings'
}

/** The words for a check finding's kind (a warning has none: its text stands alone). */
export const FINDING_LABEL: Record<string, string> = {
  no_face: 'No face found', ambiguous: 'More than one face', too_small: 'Face too small', cut_off: 'Face cut off', upscaled: 'Upscaled a lot', unreadable: 'Cannot be read', warning: ''
}

/** The words on a picture card for the check findings it is in. */
export const flagText = (flags: string[]): string => flags.map((f) => (f === 'near_duplicate' ? 'Near-duplicate' : FINDING_LABEL[f] || f)).join(', ')

/** Does a line of the settings' reference list name this picture? An absolute line matches the dataset's listed (maybe relative) path by its end. */
export function refLineMatches(line: string, datasetPath: string, name: string): boolean {
  const norm = (p: string) => p.replace(/\\/g, '/').replace(/\/+$/, '').toLowerCase()
  const have = norm(line)
  const want = `${norm(datasetPath).replace(/^\.\//, '')}/${name.toLowerCase()}`
  return have === want || have.endsWith(`/${want}`)
}

export const NETWORK_NOTE = 'Network folder: add it to use it.'

export function countOf(v: number | unknown[] | null | undefined): number {
  return Array.isArray(v) ? v.length : typeof v === 'number' ? v : 0
}

export function plural(n: number, one: string, many = `${one}s`): string {
  return `${n.toLocaleString('en-US')} ${n === 1 ? one : many}`
}

export function errText(e: unknown, fallback = 'The request failed'): string {
  return e instanceof ApiError ? e.message : e instanceof Error ? e.message : fallback
}

/** A draft-only row can be listed but not opened. */
export const canOpen = (d: DatasetItem): boolean => d.source !== 'draft'

/** The full path of a picture, as a draft list writes it (the dataset's own path and the name, with "/"). */
export function picturePath(datasetPath: string, name: string): string {
  return `${datasetPath.replace(/[\\/]+$/, '')}/${name}`
}

/** The words of a plan, one line each: why, what goes, where it goes. */
export function planLines(p: Plan, what = 'pictures'): string[] {
  const out: string[] = []
  if (p.why) out.push(p.why)
  if (p.text) out.push(p.text)
  if (p.message) out.push(p.message)
  const parts: string[] = []
  if (typeof p.images === 'number') parts.push(plural(p.images, 'picture'))
  if (typeof p.captions === 'number') parts.push(plural(p.captions, 'caption file'))
  if (parts.length) out.push(`${parts.join(' and ')}${typeof p.bytes === 'number' ? ` (${bytesText(p.bytes)})` : ''}.`)
  else if (typeof p.count === 'number') out.push(`${plural(p.count, what.replace(/s$/, ''))}.`)
  if (p.warning) out.push(p.warning)
  if (p.disposal === 'recycle') out.push('They go to the Recycle Bin, so you can bring them back from there.')
  if (p.disposal === 'permanent') out.push('They are deleted for good. This cannot be undone.')
  return out
}

export function bytesText(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return '-'
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MB`
  return `${(bytes / 1024 ** 3).toFixed(2)} GB`
}

/** "Saved cache: 1.2 GB, 2026-12-17" (the date is omitted when the server does not know it). */
export function cacheText(c: Pick<DatasetHfCache, 'size' | 'saved'>): string {
  const day = c.saved == null ? '' : new Date(c.saved * 1000).toISOString().slice(0, 10)
  return `Saved cache: ${bytesText(c.size)}${day ? `, ${day}` : ''}`
}

/** Pictures worst first (lowest score), those without a score last; ties by name. */
export function worstFirst(scores: Record<string, number | null>, names: string[]): string[] {
  const s = (n: string): number => (typeof scores[n] === 'number' ? (scores[n] as number) : Number.POSITIVE_INFINITY)
  return [...names].sort((a, b) => s(a) - s(b) || a.localeCompare(b))
}

// ---------------------------------------------------------------- the caption saver

export type SaveState = 'saved' | 'dirty' | 'saving' | 'changed' | 'target' | 'error'

export interface CaptionBody {
  text: string
  stamp: string
  file: string
  force?: boolean
}

export interface SaverEnv {
  put(body: CaptionBody): Promise<{ stamp: string; warning?: string }>
  setTimer(fn: () => void, ms: number): unknown
  clearTimer(h: unknown): void
}

export interface CaptionView {
  text: string
  state: SaveState
  /** What is on disk now, after a 409 `changed`. */
  theirs: { text: string; stamp: string } | null
  /** Why the state is `error` or `target`. */
  message: string
  /** The server's warning for the last save (invalid JSON is saved, with a warning). */
  warning: string | null
}

export const SAVE_MS = 600

/** A clock for ordering: a save's answer against a pictures request (a request made before the save must not overwrite it). */
let clock = 0
export const tick = (): number => ++clock

/**
 * One caption box's saving. The text is saved 600 ms after the last key. Never two saves are out for one caption: a change
 * made while one is out is sent after it, with the stamp that answer brought (the latest text only). A 409 `changed` stops
 * the saving: "Use mine" sends again with `force`, "Load theirs" takes the text and stamp of the file. A 409 `target` says
 * the caption file changed (the dataset must be reloaded).
 */
export class CaptionSaver {
  private text: string
  private stamp: string
  private file: string
  /** The text the disk is known to hold (the last one saved or loaded). */
  private savedText: string
  private inflight = false
  private timer: unknown = null
  private state: SaveState = 'saved'
  private theirs: { text: string; stamp: string } | null = null
  private message = ''
  private warning: string | null = null
  private listeners = new Set<() => void>()
  private snap: CaptionView | null = null
  /** How many saves were sent (tests). */
  sent = 0
  /** The tick of the last save answer, load or reset. */
  savedAt = 0

  constructor(private env: SaverEnv, initial: { text: string; stamp: string; file: string }) {
    this.text = initial.text
    this.savedText = initial.text
    this.stamp = initial.stamp
    this.file = initial.file
  }

  subscribe = (l: () => void): (() => void) => {
    this.listeners.add(l)
    return () => this.listeners.delete(l)
  }

  getSnapshot = (): CaptionView => {
    this.snap ??= { text: this.text, state: this.state, theirs: this.theirs, message: this.message, warning: this.warning }
    return this.snap
  }

  private emit(): void {
    this.snap = null
    this.listeners.forEach((l) => l())
  }

  /** Something is waiting or on its way (the page does not drop this saver then). */
  get busy(): boolean {
    return this.inflight || this.timer != null || this.state === 'dirty'
  }

  /** A save is out or waits for its timer. */
  get pending(): boolean {
    return this.inflight || this.timer != null
  }

  /** The box holds text the disk does not (waiting, out, refused or failed): leaving would lose it. */
  get unsaved(): boolean {
    return this.inflight || this.timer != null || this.text !== this.savedText
  }

  /** The save was refused or failed: it needs the person. */
  get blocking(): boolean {
    return this.state === 'changed' || this.state === 'error' || this.state === 'target'
  }

  /** Resolves when no save is out or waiting. */
  idle(): Promise<void> {
    return new Promise((resolve) => {
      if (!this.pending) { resolve(); return }
      const off = this.subscribe(() => { if (!this.pending) { off(); resolve() } })
    })
  }

  edit(text: string): void {
    if (text === this.text) return
    this.text = text
    if (this.state === 'changed' || this.state === 'target') {
      this.emit()
      return
    }
    this.state = this.inflight ? 'saving' : 'dirty'
    this.warning = null
    this.message = ''
    this.arm()
    this.emit()
  }

  private arm(): void {
    if (this.timer != null) this.env.clearTimer(this.timer)
    this.timer = this.env.setTimer(() => { this.timer = null; this.run() }, SAVE_MS)
  }

  /** Send what waits now (the box lost the focus, or the page goes). */
  flush(): void {
    if (this.timer != null) this.env.clearTimer(this.timer)
    this.timer = null
    this.run()
  }

  private run(): void {
    if (this.state === 'changed' || this.state === 'target') return
    // one in flight: the answer sends the latest text
    if (this.inflight) return
    if (this.text === this.savedText) {
      if (this.state === 'dirty' || this.state === 'error') this.state = 'saved'
      this.emit()
      return
    }
    void this.send(false)
  }

  private async send(force: boolean): Promise<void> {
    this.inflight = true
    const text = this.text
    this.state = 'saving'
    this.message = ''
    this.sent++
    this.emit()
    try {
      const body: CaptionBody = { text, stamp: this.stamp, file: this.file }
      if (force) body.force = true
      const r = await this.env.put(body)
      this.stamp = r.stamp
      this.savedText = text
      this.savedAt = tick()
      this.warning = r.warning ?? null
      this.inflight = false
      if (this.text !== text) {
        // typed while this one was out: the latest text goes now, on the new stamp
        if (this.timer != null) this.env.clearTimer(this.timer)
        this.timer = null
        void this.send(false)
        return
      }
      this.state = 'saved'
      this.emit()
    } catch (e) {
      this.inflight = false
      if (e instanceof ApiError && e.status === 409 && e.code === 'changed') {
        const b = (e.body ?? {}) as { theirs?: string; stamp?: string }
        this.theirs = { text: b.theirs ?? '', stamp: b.stamp ?? 'none' }
        this.state = 'changed'
      } else if (e instanceof ApiError && e.status === 409 && e.code === 'target') {
        this.state = 'target'
        this.message = e.message
      } else {
        this.state = 'error'
        this.message = errText(e, 'The caption could not be saved')
      }
      if (this.timer != null) this.env.clearTimer(this.timer)
      this.timer = null
      this.emit()
    }
  }

  /** "Use mine": the text in the box is sent again over theirs, on their stamp, with `force`. */
  useMine(): void {
    if (this.state !== 'changed' || !this.theirs || this.inflight) return
    this.stamp = this.theirs.stamp
    this.theirs = null
    void this.send(true)
  }

  /** "Load theirs": the box takes what is on disk. */
  loadTheirs(): void {
    if (this.state !== 'changed' || !this.theirs) return
    this.text = this.theirs.text
    this.savedText = this.theirs.text
    this.stamp = this.theirs.stamp
    this.theirs = null
    this.savedAt = tick()
    this.state = 'saved'
    this.emit()
  }

  /** After an error: try again with the text now. */
  retry(): void {
    if (this.state !== 'error') return
    this.state = 'dirty'
    this.flush()
  }

  /** The caption this box holds, for a page that read the file again (bulk change, undo). */
  reset(initial: { text: string; stamp: string; file: string }): void {
    if (this.timer != null) this.env.clearTimer(this.timer)
    this.timer = null
    this.text = initial.text
    this.savedText = initial.text
    this.stamp = initial.stamp
    this.file = initial.file
    this.theirs = null
    this.savedAt = tick()
    this.state = 'saved'
    this.message = ''
    this.warning = null
    this.emit()
  }
}

// ---------------------------------------------------------------- upload

export const UPLOAD_PIECE = 8 * 1024 * 1024
export const UPLOAD_RETRIES = 3

export interface UploadSource {
  name: string
  size: number
  slice(start: number, end: number): Blob
}

export interface UploadEnv {
  put(name: string, offset: number, total: number, piece: Blob, uid: string): Promise<{ replaced?: boolean } | null>
  sleep(ms: number): Promise<void>
  onProgress(sent: number): void
  /** The person stopped this file. */
  cancelled?(): boolean
  /** The file goes on under another uid (a restart). */
  uidChanged?(uid: string): void
  /** Before a restart: is a file of this name and size there already (the last piece's answer was lost)? */
  alreadyThere?(name: string, size: number): Promise<boolean>
}

export class UploadCancelled extends Error {
  constructor() {
    super('Cancelled.')
  }
}

export class UploadFailed extends Error {
  constructor(message: string, public readonly offset: number) {
    super(message)
  }
}

/** A refusal (400-499 other than 408/429) is the same on every try: it is not retried. A lasting write error (`fatal`) is not either. */
export function retryable(e: unknown): boolean {
  if (e instanceof ApiError) {
    if ((e.body as { fatal?: boolean } | undefined)?.fatal) return false
    return e.status >= 500 || e.status === 408 || e.status === 429
  }
  return true
}

/** A file's own id for the server (6 to 40 letters and digits): kept across retries and a resume, new for a restart. */
export function newUid(): string {
  const a = 'abcdefghijklmnopqrstuvwxyz0123456789'
  let s = ''
  for (let i = 0; i < 16; i++) s += a[Math.floor(Math.random() * a.length)]
  return s
}

const MAX_RESTARTS = 3

/**
 * Send one file in pieces of 8 MiB (offset, total and the file's uid with each). A piece that fails is tried again up to 3
 * times; when it still fails, UploadFailed names its offset, and calling again with `from` = that offset and the same uid
 * resumes there. A 409 `offset` says where the server's part file ends (`have`): the file goes on from there; `have` 0 (a
 * finished file's last piece sent again) starts the file again under a new uid. The last piece's answer says whether the
 * file replaced one of the same name.
 */
export async function uploadFile(file: UploadSource, env: UploadEnv, from = 0, uid0: string = newUid()): Promise<{ replaced: boolean }> {
  let offset = from
  let uid = uid0
  let restarts = 0
  let replaced = false
  const total = file.size
  for (;;) {
    if (env.cancelled?.()) throw new UploadCancelled()
    const end = Math.min(offset + UPLOAD_PIECE, total)
    const piece = file.slice(offset, end)
    let answer: { replaced?: boolean } | null = null
    let moved = false
    for (let attempt = 0; ; attempt++) {
      try {
        answer = await env.put(file.name, offset, total, piece, uid)
        break
      } catch (e) {
        if (env.cancelled?.()) throw new UploadCancelled()
        if (e instanceof ApiError && e.status === 409 && e.code === 'offset' && restarts < MAX_RESTARTS) {
          const have = (e.body as { have?: number } | undefined)?.have
          restarts++
          if (typeof have !== 'number' || have <= 0) {
            // the last piece was resent after the file finished: the answer was lost, so the file may be there whole
            if (offset > 0 && env.alreadyThere && (await env.alreadyThere(file.name, total))) return { replaced }
            offset = 0
            uid = newUid()
            env.uidChanged?.(uid)
          } else offset = Math.min(have, total)
          moved = true
          break
        }
        if (!retryable(e) || attempt >= UPLOAD_RETRIES) throw new UploadFailed(errText(e, 'The upload failed'), offset)
        await env.sleep(500 * (attempt + 1))
      }
    }
    if (moved) {
      env.onProgress(offset)
      continue
    }
    if (answer?.replaced) replaced = true
    offset = end
    env.onProgress(offset)
    if (offset >= total) return { replaced }
  }
}

// ---------------------------------------------------------------- bulk

export const EMPTY_BULK: BulkForm = { find: '', replace: '', match_case: false, whole_word: false, trigger: '', where: 'start' }

export function bulkBody(f: BulkForm, apply: boolean, token?: string): Record<string, unknown> {
  const body: Record<string, unknown> = { find: f.find, replace: f.replace, match_case: f.match_case, whole_word: f.whole_word, trigger: f.trigger.trim(), where: f.where, apply }
  if (apply && token) body.token = token
  return body
}

/** Something to do: a text to find or a trigger word to add. */
export const bulkReady = (f: BulkForm): boolean => f.find !== '' || f.trigger.trim() !== ''

export function skippedText(p: { json_skipped: number; no_caption: number; unreadable?: number }): string {
  const parts: string[] = []
  if (p.json_skipped) parts.push(`${plural(p.json_skipped, 'JSON caption')} left alone`)
  if (p.no_caption) parts.push(`${plural(p.no_caption, 'picture')} without a caption skipped`)
  if (p.unreadable) parts.push(`${plural(p.unreadable, 'caption')} that cannot be read or changed left alone`)
  return parts.join('; ')
}

export function undoText(r: UndoAnswer): string {
  const restored = `Restored ${plural(r.restored, 'caption')}.`
  const base = r.skipped.length ? `${restored} Skipped ${plural(r.skipped.length, 'caption')} that changed since.` : restored
  const failed = failedText(r.failed, true)
  return failed ? `${base} ${failed}` : base
}

// ---------------------------------------------------------------- jobs

export const JOB_POLL_MS = 1000
export const jobDone = (j: Job | null): boolean => j != null && j.state !== 'running'
