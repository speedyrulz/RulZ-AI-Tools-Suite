import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { NovelProjectState, NovelSaveRequest } from '../src/shared/novel'

// Replace all and Undo against a pretend computer, driven by a seeded random sequence, with the real editor, project,
// ui and search stores. Every request, answer and Preferences write waits until the sequence lets it happen, so any
// order can occur: replace runs, undo runs, Stop, previews, searches, typing and moving between scenes in the editor,
// drafts on the phone, the desktop changing files or keeping unsaved changes (journals), answers lost before or after
// the computer ran the request, timeouts, reconnects, a switch to another computer with the same project, and kills
// (the app restarts from Preferences as they were at that moment; what the old process sent may still run).
//
// The pretend computer checks every write it accepts that changes a file:
// - A write of a replace run is on the run's computer, to a scene ticked in its preview, on the text that preview
//   showed, and its new text is that text with the replace done by the oracle's own matcher. One per scene per run.
// - A write of an undo puts back exactly the text from before a replace write whose text after is what the file holds.
// - No write of a run makes a file that is not there (the desktop may delete a scene at any time, and restore it).
// - No write ever drops a marker that was on the computer (typed on the phone, or written on the desktop).
// A replace that changed nothing (every scene skipped) leaves the undo of the replace before it as it was.
// The undo of the replace before is never out of reach: after a restart it is not hidden behind a record with nothing
// left to undo, and at the end Undo, tapped again and again, tries every scene it can put back unless a later replace
// still has that scene, or one that is not deleted, to undo.
// After each run that ends (not killed): every scene reported written was written by it, and none reported skipped or
// not undone was. When everything has settled, a last Undo runs and is checked the same way, and a record left
// running by a killed app shows as interrupted after the restart.
//
// FUZZ_COUNT (runs, default 40), FUZZ_FROM (the first seed, default 1), FUZZ_SEED (one seed), FUZZ_STEPS (default 200, stacked ones twice that), FUZZ_LOG (lines shown, default 80),
// FUZZ_STATS (a file to write what the runs reported to).

interface FakeFile {
  text: string
  hash: string
  journal?: string
}
type W = {
  connected: boolean
  linked: string
  invoke: (channel: string, args: unknown[]) => Promise<unknown>
  savePref: (key: string, value: unknown) => Promise<boolean>
  removePref: (key: string) => Promise<boolean>
  loadPref: (key: string, fallback: unknown) => unknown
  onState: (fn: (s: { kind: string }) => void) => void
  on: (fn: (c: unknown) => void) => void
}
const h = vi.hoisted(() => ({ w: null as unknown as W }))

vi.mock('../src/lib/native', () => ({
  isNative: false,
  loadPref: async (key: string, fallback: unknown) => h.w.loadPref(key, fallback),
  savePref: (key: string, value: unknown) => h.w.savePref(key, value),
  removePref: (key: string) => h.w.removePref(key)
}))
vi.mock('sonner', () => ({ toast: { error: () => undefined, success: () => undefined } }))
vi.mock('../src/stores/link', () => ({
  currentComputer: () => ({ id: h.w.linked, name: h.w.linked }),
  linkedComputerId: () => h.w.linked
}))
vi.mock('../src/lib/remote', () => ({
  RemoteError: class RemoteError extends Error {},
  link: {
    get connected() {
      return h.w.connected
    },
    onState: (fn: (s: { kind: string }) => void) => {
      h.w.onState(fn)
      return () => undefined
    },
    on: (_channel: string, fn: (c: unknown) => void) => {
      h.w.on(fn)
      return () => undefined
    },
    invoke: (channel: string, ...args: unknown[]) => h.w.invoke(channel, args)
  }
}))

// ---- the oracle's own pieces (independent of src/lib/search.ts) -----------------------------------------------------

function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}
const hashOf = (text: string): string => {
  let x = 2166136261
  for (let i = 0; i < text.length; i++) x = Math.imul(x ^ text.charCodeAt(i), 16777619) >>> 0
  return `h${x.toString(16)}:${text.length}`
}
const computerText = (t: string): string => t.replace(/\r\n/g, '\n').replace(/[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/g, '\uFFFD')
const isWordChar = (c: string | undefined): boolean => c !== undefined && /[\p{L}\p{M}\p{N}_]/u.test(c)
/** A plain scan: literal, left to right, not overlapping (the fuzz texts are ASCII). */
function oracleReplace(text: string, q: string, matchCase: boolean, wholeWord: boolean, rep: string): string {
  let out = ''
  let i = 0
  while (i < text.length) {
    const piece = text.slice(i, i + q.length)
    const same = piece.length === q.length && (matchCase ? piece === q : piece.toLowerCase() === q.toLowerCase())
    const bounded = !wholeWord || (!isWordChar(text[i - 1]) && !isWordChar(text[i + q.length]))
    if (q && same && bounded) {
      out += rep
      i += q.length
    } else {
      out += text[i]
      i++
    }
  }
  return out
}
const markers = (t: string): string[] => t.match(/\b[QD]\d+\b/g) ?? []

// ---- the world --------------------------------------------------------------------------------------------------

const FOLDER = 'C:\\Novels\\Ferry'
const PCS = ['pc1', 'pc2']
const SCENES = [
  { chapter: 'c1', id: 's1', file: 'a.md', title: 'Dock', text: 'The cat sat on the mat.\n' },
  { chapter: 'c1', id: 's2', file: 'b.md', title: 'Ferry', text: 'Cat and cat.\nthe end\n' },
  { chapter: 'c2', id: 's3', file: 'c.md', title: 'Gull', text: 'No pets here.\n' },
  { chapter: 'c2', id: 's4', file: 'd.md', title: 'Night', text: 'catcat the cat, sat on\n' }
]
const P = (file: string): string => `manuscript/${file}`
const QUERIES = ['cat', 'Cat', 'the', 'sat on', 'at']
const REPLACEMENTS = ['dog', '$&', '', 'Cat', 'the cat', 'x\r\ny', '$1 cat']
const LOG_LINES = Number(process.env.FUZZ_LOG ?? 80)

function projectState(): NovelProjectState {
  const chapters = ['c1', 'c2'].map((id) => ({
    id,
    title: id === 'c1' ? 'Arrival' : 'Storm',
    act: '',
    summary: '',
    summaryOf: '',
    scenes: SCENES.filter((s) => s.chapter === id).map((s) => ({ id: s.id, title: s.title, file: s.file, beats: '', summary: '', summaryOf: '', status: 'draft', pov: null, present: [], sticky: [], targetWords: null }))
  }))
  return { folder: FOLDER, outline: { format: 1, chapters } } as unknown as NovelProjectState
}

interface Req {
  pc: string
  conn: number
  channel: string
  args: unknown[]
  tag: Tag
  processed: boolean
  orphan: boolean
  outcome?: { ok: true; value: unknown } | { ok: false; error: Error }
  resolve: (v: unknown) => void
  reject: (e: Error) => void
}
type Tag = { kind: 'replace' | 'undo'; runId: number } | null
interface Run {
  id: number
  kind: 'replace' | 'undo'
  proc: number
  computerId: string
  ticked: Map<string, { textBefore: string }>
  query: string
  matchCase: boolean
  wholeWord: boolean
  replacement: string
  written: Set<string>
  status: 'running' | 'finished' | 'killed'
}
type Mods = {
  editor: typeof import('../src/stores/editor')
  project: typeof import('../src/stores/project')
  ui: typeof import('../src/stores/ui')
  search: typeof import('../src/stores/search')
}

class Sim {
  rnd: () => number
  log: string[] = []
  problems: string[] = []
  computers: Record<string, Map<string, FakeFile>> = {}
  connected = false
  conn = 0
  linked = 'pc1'
  proc = 0
  stateListeners: ((s: { kind: string }) => void)[] = []
  eventListeners: ((c: unknown) => void)[] = []
  requests: Req[] = []
  prefs: Record<string, string> = {}
  /** `raw` null: the key is removed. */
  prefOps: { key: string; raw: string | null; resolve: (ok: boolean) => void }[] = []
  runs: Run[] = []
  /** The run the app is doing now (requests it sends are tagged with it). */
  activeRun: Run | null = null
  replaceWrites: { pc: string; path: string; before: string; after: string; runId: number }[] = []
  /** Markers that were on the computer, per computer and path. */
  seen = new Map<string, Set<string>>()
  marker = 0
  step = 0
  /** Scenes deleted while a replace had left them empty. */
  deletedEmpty = 0
  /** Files the desktop deleted, as they were (its trash). */
  trash: { pc: string; path: string; file: FakeFile }[] = []

  /**
   * Every fourth sequence has scenes that hold only the query and mostly deletes the matches, so a replace empties
   * them: an empty file must not be taken for a missing one, nor the other way round.
   */
  emptying: boolean
  /**
   * Another fourth has few edits and, while a replace or an undo runs, more lost answers, deletions and restarts: a
   * replace on top of one that can still be undone (it starts with one) then often ends unsure, killed, or with only deleted scenes.
   */
  stacked: boolean

  constructor(seed: number) {
    this.rnd = mulberry32(seed)
    this.emptying = seed % 4 === 0
    this.stacked = seed % 4 === 1
    const text = (t: string): string => (this.emptying ? 'cat' : t)
    for (const pc of PCS) this.computers[pc] = new Map(SCENES.map((s) => [P(s.file), { text: text(s.text), hash: hashOf(text(s.text)) }]))
  }
  pick<T>(list: readonly T[]): T {
    return list[Math.floor(this.rnd() * list.length)]
  }
  chance(p: number): boolean {
    return this.rnd() < p
  }
  note(line: string): void {
    this.log.push(`${this.step}: ${line}`)
    if (this.log.length > LOG_LINES) this.log.shift()
  }
  problem(why: string): void {
    this.problems.push(`step ${this.step}: ${why}`)
  }

  // ---- the mocks call these ----
  loadPref = (key: string, fallback: unknown): unknown => (key in this.prefs ? JSON.parse(this.prefs[key]) : fallback)
  savePref = (key: string, value: unknown): Promise<boolean> => {
    const raw = JSON.stringify(value)
    return new Promise((resolve) => this.prefOps.push({ key, raw, resolve }))
  }
  removePref = (key: string): Promise<boolean> => new Promise((resolve) => this.prefOps.push({ key, raw: null, resolve }))
  keep(op: { key: string; raw: string | null }): void {
    if (op.raw === null) delete this.prefs[op.key]
    else this.prefs[op.key] = op.raw
  }
  onState = (fn: (s: { kind: string }) => void): void => void this.stateListeners.push(fn)
  on = (fn: (c: unknown) => void): void => void this.eventListeners.push(fn)
  invoke = (channel: string, args: unknown[]): Promise<unknown> => {
    if (!this.connected) return Promise.reject(new Error(`Not connected to ${this.linked}.`))
    const tag: Tag = this.activeRun && this.activeRun.proc === this.proc ? { kind: this.activeRun.kind, runId: this.activeRun.id } : null
    return new Promise((resolve, reject) => {
      this.requests.push({ pc: this.linked, conn: this.conn, channel, args: structuredClone(args), tag, processed: false, orphan: false, resolve, reject })
    })
  }

  emit(pc: string, change: unknown): void {
    if (this.connected && this.linked === pc) for (const l of [...this.eventListeners]) l(change)
  }
  /** Every change of a file passes here: no marker that was on the computer may go. */
  checkMarkers(pc: string, path: string, before: string, after: string, who: string): void {
    const key = `${pc}\n${path}`
    let set = this.seen.get(key)
    if (!set) this.seen.set(key, (set = new Set(markers(before))))
    for (const m of markers(before)) set.add(m)
    const now = new Set(markers(after))
    for (const m of set) if (!now.has(m)) this.problem(`${who} on ${pc} ${path} dropped ${m}: ${JSON.stringify(before)} -> ${JSON.stringify(after)}`)
    for (const m of now) set.add(m)
  }

  /** Every text the owner typed, in order, with its computer and path. */
  readonly typed: string[] = []
  /** A write the computer accepted that changes the file: checked against what the request was allowed to do. */
  checkWrite(r: Req, req: NovelSaveRequest, before: string, after: string): void {
    const tag = r.tag
    // A run asks for a snapshot in every write (through the open editor without the journal check). Typing asks for one
    // only when the computer turned out to hold an earlier text of the owner's whose answer was lost: the owner typed
    // both texts then, the new one later.
    const typed = (text: string): number => this.typed.lastIndexOf(`${r.pc}\n${req.path}\n${text}`)
    const ownAgain = !req.refuseIfJournal && !!req.snapshot && typed(before) >= 0 && typed(after) > typed(before)
    const isRun = !ownAgain && (!!req.refuseIfJournal || !!req.snapshot)
    this.checkMarkers(r.pc, req.path, before, after, tag ? `${tag.kind} run ${tag.runId}` : 'typing')
    if (!isRun) return
    if (!tag) return this.problem(`a write with a snapshot or a journal check outside any run: ${req.path}`)
    const run = this.runs.find((x) => x.id === tag.runId)!
    if (r.pc !== run.computerId) return this.problem(`${run.kind} run ${run.id} of ${run.computerId} wrote on ${r.pc}: ${req.path}`)
    if (tag.kind === 'replace') {
      const t = run.ticked.get(req.path)
      if (!t) return this.problem(`replace run ${run.id} wrote ${req.path}, which was not ticked`)
      if (before !== t.textBefore) return this.problem(`replace run ${run.id} wrote ${req.path} over ${JSON.stringify(before)}, not the previewed ${JSON.stringify(t.textBefore)}`)
      const want = computerText(oracleReplace(before, run.query, run.matchCase, run.wholeWord, computerText(run.replacement)))
      if (after !== want) return this.problem(`replace run ${run.id} wrote ${JSON.stringify(after)} to ${req.path}, the oracle says ${JSON.stringify(want)}`)
      if (run.written.has(req.path)) return this.problem(`replace run ${run.id} wrote ${req.path} twice`)
      run.written.add(req.path)
      this.replaceWrites.push({ pc: r.pc, path: req.path, before, after, runId: run.id })
    } else {
      const ok = this.replaceWrites.some((w) => w.pc === r.pc && w.path === req.path && w.after === before && w.before === after)
      if (!ok) return this.problem(`undo run ${run.id} wrote ${JSON.stringify(after)} over ${JSON.stringify(before)} in ${req.path}: no replace wrote that`)
      run.written.add(req.path)
    }
  }

  /** The computer runs a request (as the desktop's NovelStore would). */
  run(r: Req): void {
    const files = this.computers[r.pc]
    let value: unknown
    try {
      if (r.channel === 'novel:readFile') {
        const path = String(r.args[1])
        const f = files.get(path)
        value = f
          ? { path, text: f.text, hash: f.hash, meta: { bom: false, eol: 'lf' }, readOnly: false, journal: f.journal !== undefined ? { text: f.journal, baseHash: f.hash, savedAt: '' } : null }
          : { path, text: '', hash: '', meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null }
      } else if (r.channel === 'novel:saveFile') {
        const req = r.args[0] as NovelSaveRequest
        const f = files.get(req.path)
        if (!f) {
          if (req.baseHash !== '') value = { ok: false, reason: 'conflict', diskHash: '', diskText: '' }
          else {
            // Typing in a scene whose file is gone makes it again (the owner's own doing); a run never may.
            if (r.tag && (req.refuseIfJournal || req.snapshot)) this.problem(`${r.tag.kind} run ${r.tag.runId} made the deleted ${req.path} again: ${JSON.stringify(req.text)}`)
            const text = computerText(req.text)
            this.checkMarkers(r.pc, req.path, '', text, 'typing')
            files.set(req.path, { text, hash: hashOf(text) })
            this.emit(r.pc, { kind: 'text', folder: FOLDER, path: req.path, hash: hashOf(text) })
            value = { ok: true, hash: hashOf(text) }
          }
        } else if (req.refuseIfJournal && f.journal !== undefined && f.journal !== f.text) value = { ok: false, reason: 'journal' }
        else if (f.hash !== req.baseHash) value = { ok: false, reason: 'conflict', diskHash: f.hash, diskText: f.text }
        else {
          const text = computerText(req.text)
          if (text === f.text) value = { ok: true, hash: f.hash }
          else {
            this.checkWrite(r, req, f.text, text)
            const next = { text, hash: hashOf(text) }
            files.set(req.path, next)
            this.emit(r.pc, { kind: 'text', folder: FOLDER, path: req.path, hash: next.hash })
            value = { ok: true, hash: next.hash }
          }
        }
      } else throw new Error(`unexpected ${r.channel}`)
      r.outcome = { ok: true, value }
    } catch (e) {
      r.outcome = { ok: false, error: e as Error }
    }
    r.processed = true
    const what = r.channel === 'novel:saveFile' ? `save ${(r.args[0] as NovelSaveRequest).path}${r.tag ? ` (${r.tag.kind} ${r.tag.runId})` : ''}` : `${r.channel} ${String(r.args[1])}`
    this.note(`  ${r.pc} ran ${what}: ${JSON.stringify(r.outcome.ok ? r.outcome.value : r.outcome.error.message).slice(0, 90)}`)
  }

  processOne(): boolean {
    const r = this.requests.find((x) => !x.processed)
    if (!r) return false
    this.run(r)
    if (r.orphan) this.requests.splice(this.requests.indexOf(r), 1)
    return true
  }
  answerOne(lose = false): boolean {
    const r = this.requests.find((x) => x.processed && !x.orphan)
    if (!r) return false
    this.requests.splice(this.requests.indexOf(r), 1)
    if (lose) {
      this.note(`  answer to ${r.channel} lost`)
      r.reject(new Error('Your computer took too long to answer.'))
    } else if (r.outcome!.ok) r.resolve(r.outcome!.value)
    else r.reject(r.outcome!.error)
    return true
  }
  /** The phone gives up on a request the computer has not run yet; the computer may still run it, in order. */
  timeoutOne(): boolean {
    const r = this.requests.find((x) => !x.processed && !x.orphan)
    if (!r) return false
    r.orphan = true
    this.note(`  ${r.channel} timed out before the computer ran it`)
    r.reject(new Error('Your computer took too long to answer.'))
    return true
  }
  prefOne(ok = true): boolean {
    const op = this.prefOps.shift()
    if (!op) return false
    if (ok) this.keep(op)
    else this.note(`  pref ${op.key} failed`)
    op.resolve(ok)
    return true
  }
  /** The Preferences write under way says that a scene has nothing left to undo: a kill right after it matters. */
  settling(): boolean {
    const op = this.prefOps[0]
    const open = (raw: string | undefined): number => (raw?.match(/"state":"(sending|written|unknown)"/g) ?? []).length
    return op?.key === 'searchReplace' && open(op.raw ?? '') < open(this.prefs.searchReplace)
  }
  disconnect(dead = false): void {
    for (const r of [...this.requests]) {
      if (!r.processed && this.chance(0.5)) this.run(r)
      if (!dead && !r.orphan) r.reject(new Error(`Lost the connection to ${r.pc}.`))
    }
    this.requests = []
    const was = this.connected
    this.connected = false
    if (was && !dead) for (const l of [...this.stateListeners]) l({ kind: 'connecting' })
  }
  desktopEdit(): void {
    const pc = this.pick(PCS)
    const path = P(this.pick(SCENES).file)
    const f = this.computers[pc].get(path)
    if (!f) return
    const text = `${f.text.replace(/\n$/, '')} D${++this.marker}${this.chance(0.4) ? ' cat' : ''}\n`
    this.checkMarkers(pc, path, f.text, text, 'desktop')
    this.computers[pc].set(path, { text, hash: hashOf(text) })
    this.note(`desktop on ${pc} edits ${path}`)
    this.emit(pc, { kind: 'text', folder: FOLDER, path, hash: hashOf(text) })
  }
  /** Deletes a file, more often one a replace wrote last. What was in it is meant to be gone. */
  desktopDelete(): void {
    const emptied = this.replaceWrites.find((w) => w.after === '' && this.computers[w.pc].get(w.path)?.text === '')
    const last = emptied ?? this.replaceWrites[this.replaceWrites.length - 1]
    const [pc, path] = last && this.chance(0.6) ? [last.pc, last.path] : [this.linked, P(this.pick(SCENES).file)]
    const file = this.computers[pc].get(path)
    if (!file) return
    this.computers[pc].delete(path)
    this.seen.delete(`${pc}\n${path}`)
    this.trash.push({ pc, path, file })
    if (file.text === '') this.deletedEmpty++
    this.note(`desktop on ${pc} deletes ${path} (${JSON.stringify(file.text)})`)
    this.emit(pc, { kind: 'deleted', folder: FOLDER, path })
  }
  desktopRestore(): void {
    const t = this.trash.pop()
    if (!t || this.computers[t.pc].has(t.path)) return
    this.checkMarkers(t.pc, t.path, '', t.file.text, 'desktop')
    this.computers[t.pc].set(t.path, t.file)
    this.note(`desktop on ${t.pc} restores ${t.path}`)
    this.emit(t.pc, { kind: 'text', folder: FOLDER, path: t.path, hash: t.file.hash })
  }
  quiet(): boolean {
    return this.requests.length === 0 && this.prefOps.length === 0
  }
}

// ---- one run ------------------------------------------------------------------------------------------------------

const reasons = new Map<string, number>()
/** Runs that wrote and then had their computer switched away (checked against the record instead of the outcomes). */
let hidden = 0
/** Undo runs started while the replace before could be undone too. */
let stackedUndos = 0
const tick = (): Promise<void> => new Promise((r) => setImmediate(r))
const ticks = async (n = 3): Promise<void> => {
  for (let i = 0; i < n; i++) await tick()
}

async function boot(sim: Sim): Promise<Mods> {
  sim.proc++
  // Nothing of the old process runs again: its timers and listeners go, its requests are never answered.
  vi.clearAllTimers()
  sim.stateListeners = []
  sim.eventListeners = []
  vi.resetModules()
  const editor = await import('../src/stores/editor')
  const project = await import('../src/stores/project')
  const ui = await import('../src/stores/ui')
  const search = await import('../src/stores/search')
  editor.listenForFileChanges()
  ui.useUi.setState({ view: 'workspace', tab: 'write', sceneId: null })
  project.useProject.setState({ state: projectState() })
  await ticks()
  return { editor, project, ui, search }
}

async function runOnce(seed: number, steps: number): Promise<string | null> {
  const sim = new Sim(seed)
  h.w = sim as unknown as W
  let m = await boot(sim)
  const connect = (): void => {
    if (sim.connected) return
    sim.connected = true
    sim.conn++
    sim.note('connect')
    for (const l of [...sim.stateListeners]) l({ kind: 'connected' })
    // App.tsx: after every connection the project is opened again (until then nothing of it is asked of the computer),
    // and the editors send what is unsaved or pick up what changed.
    m.project.useProject.setState({ state: projectState() })
    m.editor.resyncEditors()
  }
  connect()
  let runSeq = 0
  const start = (kind: 'replace' | 'undo'): void => {
    const s = m.search.useSearch.getState()
    if (s.run) return
    let run: Run
    if (kind === 'replace') {
      const p = s.preview
      if (!p) return
      run = {
        id: ++runSeq,
        kind,
        proc: sim.proc,
        computerId: p.computerId,
        ticked: new Map(p.scenes.filter((x) => x.ticked).map((x) => [x.path, { textBefore: x.textBefore }])),
        query: p.query,
        matchCase: p.options.matchCase,
        wholeWord: p.options.wholeWord,
        replacement: p.replacement,
        written: new Set(),
        status: 'running'
      }
    } else {
      const rec = s.record
      if (!rec || !m.search.canUndoReplace(rec)) return
      if (rec.previous) stackedUndos++
      run = { id: ++runSeq, kind, proc: sim.proc, computerId: rec.computerId, ticked: new Map(), query: '', matchCase: false, wholeWord: false, replacement: '', written: new Set(), status: 'running' }
    }
    sim.runs.push(run)
    sim.activeRun = run
    sim.note(`${kind} run ${run.id} starts${kind === 'replace' ? ` (${JSON.stringify(run.query)} -> ${JSON.stringify(run.replacement)}, ${[...run.ticked.keys()].join(' ')})` : ''}`)
    const store = m.search.useSearch
    /** What Undo could still put back, and of which replace. */
    const canUndo = (): string => {
      const r = store.getState().record
      return r && m.search.canUndoReplace(r) ? `${r.id}: ${r.entries.map((e) => `${e.path} ${e.state}`).join(', ')}` : 'nothing'
    }
    const undoBefore = canUndo()
    const shown = store.getState().record
    /** The replace an undo is of, and whether its record is the only one. */
    const undoOf = kind === 'undo' ? { id: m.search.undoOffer(shown)!.record.id, alone: !shown!.previous } : null
    const done = kind === 'replace' ? store.getState().replace() : store.getState().undo()
    void done.then(() => {
      if (run.status !== 'running') return
      run.status = 'finished'
      if (sim.activeRun === run) sim.activeRun = null
      const o = store.getState().outcomes
      sim.note(`${kind} run ${run.id} ends: ${o?.list.map((x) => `${x.ref.path.slice(11)}=${x.status}`).join(' ')}${o?.note ? ` (${o.note.slice(0, 40)})` : ''}`)
      // No outcomes: refused at the start (then it wrote nothing), or another computer is open by now. Then nothing is
      // shown, so the record kept for the old computer must still name every scene it wrote, for Undo to find there.
      if (!o || o.kind !== kind) {
        if (!run.written.size) return
        if (sim.linked === run.computerId) return sim.problem(`${kind} run ${run.id} was refused but wrote ${[...run.written].join(' ')}`)
        type Kept = { id: string; entries: { path: string; state: string }[]; previous?: Kept }
        const top = (JSON.parse(sim.prefs.searchReplace ?? '{}') as Record<string, Kept>)[`${run.computerId}\n${FOLDER}`]
        // A replace's record is the last one. An undo can be of a replace before it: its scenes are in that record,
        // which is gone only when another one was kept beside it and nothing was left to undo in it.
        let mine: Kept | undefined = top
        if (undoOf) while (mine && mine.id !== undoOf.id) mine = mine.previous
        if (undoOf && !mine && top && !undoOf.alone) return void hidden++
        const entries = mine?.entries ?? []
        for (const path of run.written) {
          const e = entries.find((x) => x.path === path)
          if (!e || (kind === 'replace' && (e.state === 'undone' || e.state === 'kept'))) sim.problem(`${kind} run ${run.id} wrote ${path} before the switch, but its record says ${e ? e.state : 'nothing'}`)
        }
        hidden++
        return
      }
      for (const x of o.list) {
        const wrote = run.written.has(x.ref.path)
        // A request of an earlier run that the phone gave up on may have made the same change.
        const byOther = sim.runs.some((r) => r !== run && r.kind === kind && r.computerId === run.computerId && r.written.has(x.ref.path))
        if ((x.status === 'written' || (x.status === 'undone' && !x.reason)) && !wrote && !byOther) sim.problem(`${kind} run ${run.id} reported ${x.ref.path} ${x.status}, but did not write it`)
        // A write can still land later only from a request the phone gave up on (that one is unconfirmed, not skipped).
        if ((x.status === 'skipped' || x.status === 'notUndone') && wrote) sim.problem(`${kind} run ${run.id} reported ${x.ref.path} ${x.status} (${x.reason}), but wrote it`)
      }
      if (kind === 'replace' && o.list.every((x) => x.status === 'skipped') && canUndo() !== undoBefore) sim.problem(`replace run ${run.id} changed nothing, but Undo had ${undoBefore} and now has ${canUndo()}`)
      ;(run as Run & { outcomes?: typeof o.list }).outcomes = o.list
      if (process.env.FUZZ_STATS) for (const x of o.list) reasons.set(`${kind} ${x.status} ${x.reason ?? ''}`.slice(0, 90), (reasons.get(`${kind} ${x.status} ${x.reason ?? ''}`.slice(0, 90)) ?? 0) + 1)
      if (process.env.FUZZ_STATS && o.note) reasons.set(`note ${o.note}`.slice(0, 90), (reasons.get(`note ${o.note}`.slice(0, 90)) ?? 0) + 1)
    })
  }

  // The weights follow the state, so the sequences reach the runs they are meant to check: a preview is made when
  // none is on its way, a run starts soon after a preview is ready, and Undo is tried when there is something to undo.
  const weights = (): [string, number][] => {
    const s = m.search.useSearch.getState()
    const idle = !s.run
    // An emptied scene is the one a missing file can be taken for: its answers get lost and it gets deleted more.
    const empty = sim.replaceWrites.some((w) => w.after === '' && sim.computers[w.pc].get(w.path)?.text === '')
    // A run while a replace before it can still be undone.
    const again = sim.stacked && !!s.run && !!s.record && (s.run.kind === 'replace' ? m.search.canUndoReplace(s.record) : !!s.record.previous)
    // Its first save is out: lost or killed now, that replace does not know whether it changed anything.
    const unsure = again && s.run?.kind === 'replace' && sim.requests.some((r) => r.channel === 'novel:saveFile' && r.tag && !r.orphan)
    return [
      ['type', sim.emptying ? 1 : sim.stacked ? 0.5 : 6],
      ['navigate', 4],
      ['use-disk', 1],
      ['restore-draft', 1],
      ['discard-draft', 0.5],
      ['desktop-edit', sim.emptying || sim.stacked ? 0.5 : 3],
      ['desktop-delete', empty ? 6 : again ? 4 : 1],
      ['desktop-restore', sim.trash.length ? 1 : 0],
      ['journal', 1.5],
      ['search', 1],
      ['preview', idle && !s.previewing ? (s.preview ? 1 : 6) : 0],
      ['untick', s.preview && idle ? 1.5 : 0],
      ['replace', s.preview && idle ? (s.record?.previous ? 3 : 14) : 0],
      ['undo', idle && m.search.canUndoReplace(s.record) ? (s.record?.previous ? (sim.connected ? 16 : 1) : 4) : 0],
      ['stop', s.run ? 0.8 : 0],
      ['process', 24],
      ['answer', 22],
      ['lose-answer', empty || again ? 10 : 2],
      ['timeout', unsure ? 8 : 0.6],
      ['pref', 16],
      ['pref-fail', 0.4],
      ['time', 5],
      ['disconnect', s.run ? 0.4 : 1],
      ['connect', sim.connected ? 0 : 6],
      ['switch', s.run ? 0.15 : 0.4],
      ['kill', unsure ? 12 : again ? (s.run?.kind === 'undo' && sim.settling() ? 25 : 0.3) : s.run ? 0.3 : 0.6]
    ]
  }
  const choose = (): string => {
    const ops = weights()
    let x = sim.rnd() * ops.reduce((t, [, w]) => t + w, 0)
    for (const [name, weight] of ops) {
      x -= weight
      if (x < 0) return name
    }
    return 'process'
  }
  const fail = (why: string): string => {
    return `seed ${seed}: ${why}\n${sim.log.join('\n')}`
  }

  /** Every request and write is answered, the editor's timers run, until nothing happens any more. */
  const drain = async (): Promise<void> => {
    for (let idle = 0, n = 0; idle < 6 && n < 4000; n++) {
      if (sim.prefOne() || sim.processOne() || sim.answerOne()) idle = 0
      else {
        idle++
        vi.advanceTimersByTime(6000)
      }
      await ticks(2)
    }
  }
  if (sim.stacked) {
    // Starts with a finished replace, so every later one is on top of it.
    const st = m.search.useSearch.getState()
    st.setQuery('cat')
    st.setReplacement('dog')
    void st.buildPreview()
    await drain()
    start('replace')
    await drain()
  }
  for (sim.step = 0; sim.step < (sim.stacked ? steps * 2 : steps); sim.step++) {
    const op = choose()
    const scene = m.editor.useScene
    switch (op) {
      case 'type': {
        const b = scene.getState().buffer
        if (!b) break
        const n = ++sim.marker
        sim.note(`type Q${n} in ${b.path}`)
        const text = `${b.text.replace(/\n$/, '')} Q${n}${sim.chance(0.3) ? ' the cat' : ''}\n`
        scene.getState().edit(text)
        if (scene.getState().buffer?.text === text) sim.typed.push(`${sim.linked}\n${b.path}\n${computerText(text)}`)
        break
      }
      case 'navigate': {
        const s = sim.pick(SCENES)
        sim.note(`open ${s.file}`)
        m.ui.useUi.getState().setScene(s.id)
        const mods = m
        void scene
          .getState()
          .open(FOLDER, P(s.file))
          .then((ok) => {
            // The Workspace goes back to a scene whose conflict needs an answer first.
            const b = mods.editor.useScene.getState().buffer
            if (!ok && b?.conflict && b.path !== P(s.file)) {
              const back = SCENES.find((x) => P(x.file) === b.path)
              if (back) mods.ui.useUi.getState().setScene(back.id)
            }
          })
        break
      }
      case 'use-disk':
        if (scene.getState().buffer?.conflict) {
          sim.note('use the computer’s text')
          scene.getState().useDisk()
        }
        break
      case 'restore-draft':
        if (scene.getState().offer) {
          sim.note('restore the draft')
          scene.getState().restoreDraft()
        }
        break
      case 'discard-draft':
        if (scene.getState().offer) {
          sim.note('discard the draft')
          scene.getState().discardDraft()
        }
        break
      case 'desktop-edit':
        sim.desktopEdit()
        break
      case 'desktop-delete':
        sim.desktopDelete()
        break
      case 'desktop-restore':
        sim.desktopRestore()
        break
      case 'journal': {
        const pc = sim.pick(PCS)
        const f = sim.computers[pc].get(P(sim.pick(SCENES).file))
        if (!f) break
        f.journal = f.journal === undefined ? `${f.text}desktop typing\n` : undefined
        sim.note(`journal ${f.journal === undefined ? 'off' : 'on'} on ${pc}`)
        break
      }
      case 'search': {
        const st = m.search.useSearch.getState()
        st.setQuery(sim.pick(QUERIES))
        void st.search()
        break
      }
      case 'preview': {
        const st = m.search.useSearch.getState()
        if (st.run) break
        const empties = sim.emptying && sim.chance(0.8)
        st.setQuery(empties ? 'cat' : sim.pick(QUERIES))
        st.setReplacement(empties ? '' : sim.pick(REPLACEMENTS))
        st.setMatchCase(sim.chance(0.5))
        st.setWholeWord(sim.chance(0.5))
        const now = m.search.useSearch.getState()
        sim.note(`preview ${JSON.stringify(now.query)} -> ${JSON.stringify(now.replacement)}${now.matchCase ? ' case' : ''}${now.wholeWord ? ' word' : ''}`)
        void m.search.useSearch.getState().buildPreview()
        break
      }
      case 'untick': {
        const p = m.search.useSearch.getState().preview
        if (!p?.scenes.length) break
        const s = sim.pick(p.scenes)
        m.search.useSearch.getState().tick(s.path, !s.ticked)
        break
      }
      case 'replace':
        start('replace')
        break
      case 'undo':
        start('undo')
        break
      case 'stop':
        m.search.useSearch.getState().stop()
        break
      case 'process':
        sim.processOne()
        break
      case 'answer':
        sim.answerOne()
        break
      case 'lose-answer':
        sim.answerOne(true)
        break
      case 'timeout':
        sim.timeoutOne()
        break
      case 'pref':
        sim.prefOne()
        break
      case 'pref-fail':
        sim.prefOne(false)
        break
      case 'time':
        vi.advanceTimersByTime(Math.floor(sim.rnd() * 3000))
        break
      case 'disconnect':
        if (sim.connected) {
          sim.note('disconnect')
          sim.disconnect()
        }
        break
      case 'connect':
        connect()
        break
      case 'switch': {
        sim.disconnect()
        sim.linked = sim.linked === 'pc1' ? 'pc2' : 'pc1'
        sim.note(`switch to ${sim.linked}`)
        for (const l of [...sim.stateListeners]) l({ kind: 'idle' })
        // App.tsx: another computer starts from a clean slate; then the owner opens the same project there.
        m.editor.useScene.getState().drop()
        m.editor.useEntry.getState().drop()
        m.project.useProject.setState({ state: null })
        m.ui.useUi.setState({ sceneId: null })
        m.project.useProject.setState({ state: projectState() })
        break
      }
      case 'kill': {
        const keep = Math.floor(sim.rnd() * (sim.prefOps.length + 1))
        for (const p of sim.prefOps.slice(0, keep)) sim.keep(p)
        sim.prefOps = []
        sim.disconnect(true)
        for (const r of sim.runs) if (r.status === 'running') r.status = 'killed'
        sim.activeRun = null
        sim.note('kill')
        m = await boot(sim)
        await m.search.useSearch.getState().loadRecord()
        const back = m.search.useSearch.getState().record
        if (back?.previous && !m.search.canUndoReplace(back)) sim.problem('after the restart the undo of the replace before is hidden behind a record with nothing to undo')
        // A record left running or undoing by the dead app shows as interrupted.
        const heads = sim.prefs.searchReplace ? (JSON.parse(sim.prefs.searchReplace) as Record<string, { status: string }>) : {}
        const head = heads[`${sim.linked}\n${FOLDER}`]
        if (head && head.status !== 'done' && !m.search.isInterrupted(m.search.useSearch.getState())) sim.problem('a record left running is not shown as interrupted after the restart')
        break
      }
    }
    await ticks()
    if (sim.problems.length) return fail(sim.problems[0])
  }

  // ---- settle: connected, every request and write answered, the editor's timers run, every run ended -------------
  connect()
  await drain()
  if (m.search.useSearch.getState().run) return fail('a run never ended after everything settled')
  // A last Undo, checked like every other.
  const rec = m.search.useSearch.getState().record
  let final: (Run & { outcomes?: { ref: { path: string }; status: string; reason?: string }[] }) | null = null
  if (rec && m.search.canUndoReplace(rec)) {
    start('undo')
    final = sim.runs[sim.runs.length - 1]
    await drain()
    if (m.search.useSearch.getState().run) return fail('the last undo never ended')
  }
  // Undo again and again: whatever can be put back is tried, also of a replace before the last one.
  const tried = new Set<string>()
  const left = (r: { entries: { path: string; state: string; hashAfter?: string }[] }) => r.entries.filter((e) => e.state === 'sending' || e.state === 'written' || e.state === 'unknown')
  for (let i = 0; i < 5 && m.search.canUndoReplace(m.search.useSearch.getState().record); i++) {
    start('undo')
    await drain()
    for (const o of m.search.useSearch.getState().outcomes?.list ?? []) tried.add(o.ref.path)
  }
  const files = sim.computers[sim.linked]
  const later = new Set<string>()
  for (let r = m.search.useSearch.getState().record; r; r = r.previous ?? null) {
    for (const e of left(r)) if (r !== m.search.useSearch.getState().record && !later.has(e.path) && e.hashAfter && files.get(e.path)?.hash === e.hashAfter && !tried.has(e.path)) sim.problem(`${e.path} can be put back by the undo of the replace before, but Undo never got to it`)
    // A later replace that still has a scene that exists (busy, a draft, a journal) is rightly first.
    if (left(r).some((e) => files.has(e.path))) break
    for (const e of left(r)) later.add(e.path)
  }
  if (sim.problems.length) return fail(sim.problems[0])
  for (const r of sim.runs) if (r.status === 'running') return fail(`${r.kind} run ${r.id} never ended`)
  // Every marker that reached a computer is still there.
  for (const [key, set] of sim.seen) {
    const [pc, path] = key.split('\n')
    const now = new Set(markers(sim.computers[pc].get(path)?.text ?? ''))
    for (const mk of set) if (!now.has(mk)) return fail(`${mk} is gone from ${pc} ${path}`)
  }
  // The last undo put back, in every scene it says it undid, exactly the text from before its replace write.
  const last = final
  if (last && last.kind === 'undo' && last.status === 'finished' && last.outcomes) {
    for (const o of last.outcomes) {
      if (o.status !== 'undone' || o.reason) continue
      const text = sim.computers[last.computerId].get(o.ref.path)?.text
      if (!sim.replaceWrites.some((w) => w.pc === last.computerId && w.path === o.ref.path && w.before === text)) return fail(`after the last undo ${o.ref.path} holds ${JSON.stringify(text)}, no text from before a replace`)
    }
  }
  return null
}

// ---- the test -----------------------------------------------------------------------------------------------------

const COUNT = Number(process.env.FUZZ_COUNT ?? 40)
const FROM = Number(process.env.FUZZ_FROM ?? 1)
const ONE = process.env.FUZZ_SEED ? Number(process.env.FUZZ_SEED) : null
const STEPS = Number(process.env.FUZZ_STEPS ?? 200)

describe('replace and undo under a random sequence of events', () => {
  beforeEach(() => vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'Date'] }))
  afterEach(() => vi.useRealTimers())

  it('writes only what a correct history allows, and reports what it did', { timeout: 600_000 }, async () => {
    const seeds = ONE !== null ? [ONE] : Array.from({ length: COUNT }, (_, i) => FROM + i)
    const failures: string[] = []
    let replaced = 0
    let undone = 0
    let emptied = 0
    let deletedEmpty = 0
    for (const seed of seeds) {
      const why = await runOnce(seed, STEPS)
      if (why) failures.push(why)
      const sim = h.w as unknown as Sim
      replaced += sim.replaceWrites.length
      emptied += sim.replaceWrites.filter((w) => w.after === '').length
      deletedEmpty += sim.deletedEmpty
      undone += sim.runs.filter((r) => r.kind === 'undo').reduce((s, r) => s + r.written.size, 0)
    }
    // FUZZ_STATS=<file>: what the runs reported, and how many writes they reached.
    if (process.env.FUZZ_STATS) {
      const lines = [...reasons].sort((x, y) => y[1] - x[1]).map(([k, v]) => `${v} ${k}`)
      lines.push(`replace writes ${replaced}, undo writes ${undone}, scenes emptied ${emptied}, emptied scenes deleted ${deletedEmpty}, undos over an earlier replace ${stackedUndos}, runs left behind by a switch ${hidden}, sequences ${seeds.length}`)
      ;(await import('node:fs')).writeFileSync(process.env.FUZZ_STATS, lines.join('\n'))
    }
    if (failures.length) {
      const list = failures.map((f) => `  ${f.split('\n')[0].slice(0, 200)}`).join('\n')
      expect.fail(`${failures.length} of ${seeds.length} runs failed:\n${list}\n\n${failures[0]}`)
    }
    // The sequences must reach the writes they are meant to check.
    if (ONE === null) {
      expect(replaced).toBeGreaterThan(seeds.length / 4)
      expect(undone).toBeGreaterThan(seeds.length / 8)
    }
  })
})
