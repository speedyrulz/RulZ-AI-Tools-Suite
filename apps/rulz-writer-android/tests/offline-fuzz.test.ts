import { afterAll, describe, expect, it, vi } from 'vitest'
import type { NovelProjectState, NovelSaveRequest } from '../src/shared/novel'
import { wordCount } from '../src/shared/novelText'
import { draftKey } from '../src/lib/autosave'

// Reading, writing and sending without the computer, under a seeded random sequence of events: the real editor,
// project, offline and draft sending stores against two pretend computers. Every request waits until the sequence lets
// the computer run it and, later, lets the answer arrive; every Preferences write waits too. The sequence types, undoes,
// opens, leaves, accepts, deletes and answers every question; somebody writes, deletes and restores on the computer;
// files there turn into ones that can't be saved (read-only) and back; the connection drops at any moment (a request
// under way may still run, even after the next connection), or belongs for a while to another computer than the chosen
// one (one is being paired); the phone's storage fails for a while, also right at the start; the app is killed and starts
// again from what was written by then.
//
// Checked all the time:
// - Every text the owner had last in a file is on the computer, or was there until somebody else replaced it (or the
//   computer kept it), or it is in a draft or on screen. Text not yet in Preferences may be lost by a kill only.
// - Half a second after typing (with working storage) the text is in Preferences, and typing without a pause (in either
//   editor) is there after two seconds, so a kill never costs more than that.
// - A draft is put aside beside a newer text only when the owner wrote one while the drafts could not be read.
// - A save goes to the file and the computer the text was written for, and never replaces somebody else's text that the
//   owner was not shown.
// - A text the owner threw away is not sent, and an entry that is gone is made again only when they said so.
// - Whenever the phone is connected and nothing is under way: the project on screen is open on the computer (a), and no
//   other project is (b). Every second seed has an older computer, where a close can overtake an open that is still
//   running and leave the project open: (b) is not asked of that one, (a) is.
// - A close goes only to a project that was opened over the same connection.
// At the end, with a connection and nobody else writing, everything is settled: no flag stuck, and whatever still waits
// has a reason or a question on screen, also without a new connection.
//
// FUZZ_COUNT (runs, default 300), FUZZ_FROM (first seed, default 1), FUZZ_SEED (one seed), FUZZ_STEPS (default 60),
// FUZZ_COMPUTER (ordered or older, for all seeds).

interface Req {
  pc: string
  conn: number
  channel: string
  args: unknown[]
  outcome?: { value: unknown } | { refused: string }
  /** Run after its connection was lost: whether its project was open when the computer got it (it looks at that first). */
  open?: boolean
  /**
   * Sent by an editor for a project that is not on screen: the owner left while it was opening or saving a file. (Not
   * one of the sending of waiting texts, which has the file now while an editor waits for it.)
   */
  left: boolean
  resolve: (v: unknown) => void
  refuse: (message: string) => void
  lose: (message: string) => void
}

const h = vi.hoisted(() => ({
  connected: false,
  /** (A new object for every connection, as RemoteLink has it.) */
  state: { kind: 'idle' },
  linked: 'pc1',
  stateListeners: new Set<(s: { kind: string }) => void>(),
  eventListeners: new Set<(p: unknown) => void>(),
  send: (() => undefined) as (channel: string, args: unknown[], resolve: (v: unknown) => void, reject: (e: Error) => void) => void,
  load: (() => ({ raw: undefined })) as (key: string) => { failed: true } | { raw: string | undefined },
  save: (async () => true) as (key: string, value: unknown) => Promise<boolean>
}))

vi.mock('sonner', () => ({ toast: { error: () => undefined, success: () => undefined } }))
vi.mock('../src/lib/native', () => ({
  isNative: false,
  loadPref: async (key: string, fallback: unknown, onTrouble?: (why: string) => void) => {
    const r = h.load(key)
    if ('failed' in r) {
      onTrouble?.('failed')
      return fallback
    }
    return r.raw === undefined ? fallback : JSON.parse(r.raw)
  },
  savePref: (key: string, value: unknown) => h.save(key, value)
}))
vi.mock('../src/stores/app', async () => {
  const { create } = await import('zustand')
  return { useApp: create(() => ({ offline: false, hasCopy: false, connectedOnce: false })) }
})
vi.mock('../src/stores/link', async () => {
  const { create } = await import('zustand')
  interface L {
    computers: { id: string; name: string }[]
    currentId: string | null
  }
  const useLink = create<L>(() => ({ computers: [], currentId: null }))
  return {
    useLink,
    currentComputer: () => useLink.getState().computers.find((c) => c.id === useLink.getState().currentId),
    linkedComputerId: () => h.linked
  }
})
vi.mock('../src/lib/remote', async (original) => {
  const real = await original<typeof import('../src/lib/remote')>()
  return {
    ...real,
    link: {
      get connected() {
        return h.connected
      },
      get state() {
        return h.state
      },
      get computerId() {
        return h.linked
      },
      invoke: (channel: string, ...args: unknown[]) =>
        h.connected ? new Promise((resolve, reject) => h.send(channel, args, resolve, reject)) : Promise.reject(new real.NotSentError('Not connected to pc.')),
      on: (_channel: string, fn: (p: unknown) => void) => {
        h.eventListeners.add(fn)
        return () => h.eventListeners.delete(fn)
      },
      onState: (fn: (s: { kind: string }) => void) => {
        h.stateListeners.add(fn)
        return () => h.stateListeners.delete(fn)
      }
    }
  }
})

const STEPS = Number(process.env.FUZZ_STEPS ?? 60)
const FROM = Number(process.env.FUZZ_FROM ?? 1)
const SEEDS = process.env.FUZZ_SEED ? [Number(process.env.FUZZ_SEED)] : Array.from({ length: Number(process.env.FUZZ_COUNT ?? 300) }, (_, i) => FROM + i)

const PCS = ['pc1', 'pc2']
const FOLDERS = ['C:\\Novels\\Ferry', 'C:\\Novels\\Gull']
const A = 'manuscript/a.md'
const B = 'manuscript/b.md'
/** Planned, but without a file until somebody writes it. */
const C = 'manuscript/c.md'
const M = 'bible/mara.md'
const PATHS = [A, B, C, M]

const random = (seed: number): (() => number) => {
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

type Author = 'phone' | 'desktop'
/** What a file held from one moment to the next. `kept`: the computer kept this text when it was replaced. */
interface Held {
  text: string | null
  by: Author
  /** Read with replacement characters: it was never really this text. */
  readOnly?: boolean
  until?: { seq: number; by: Author; kept: boolean }
}
interface PcFile {
  text: string | null
  /** In the outline (a scene) or the story bible (an entry). */
  listed: boolean
  journal: boolean
  /** Not plain text: it is read with replacement characters, and no save is taken. */
  readOnly: boolean
  history: Held[]
  /** The text it had when it was last deleted, for "restore from the trash". */
  trash: string | null
}
/**
 * A text the owner must not lose. `chain`: what it was before, back to the last one that was surely in Preferences
 * (`sure`), or to the text that was on screen before the first typing, which nobody owes them.
 */
interface Owed {
  text: string
  seq: number
  at: number
  chain: { text: string; seq: number; at: number }[]
  sure: boolean
}

/** Over all seeds: a batch in which too little happened proves nothing. */
const tally = { sent: 0, written: 0, bySync: 0, kills: 0, offlineTyped: 0, conflicts: 0, gone: 0, readOnly: 0, refusedReadOnly: 0, blind: 0, aside: 0, bursts: 0, pairing: 0, deleted: 0, deletedUnsent: 0, otherProject: 0 }
/** The same for what is open on the computer: how often it was looked at, and the situations in which it can go wrong. */
const held = { looked: 0, notOnScreen: 0, openDuringOpen: { AB: 0, ABA: 0, AA: 0 }, leftGoingLive: 0, lostInUse: 0, sameFolder: 0, overtaken: 0, lateAnswer: 0, outOfOrder: 0, closes: 0 }

class Sim {
  readonly rnd: () => number
  readonly log: string[] = []
  readonly problems: string[] = []
  readonly files = new Map<string, PcFile>()
  readonly prefs = new Map<string, string>()
  /** Preferences writes the phone was asked for and has not done yet. */
  writes: { key: string; raw: string; done: (ok: boolean) => void }[] = []
  readFails = false
  writeFails = false
  /** Until then the phone may not have noticed that its storage works again (it tries every 5 seconds). */
  storageFrom = 0
  conn = 0
  openOn = new Set<string>()
  /** Projects the phone asked this connection to open, and has not asked to close since. */
  asked = new Set<string>()
  /** The computer before the last change to another one, and what was open there. */
  before: { pc: string; open: Set<string> } | null = null
  /** An older computer runs a close before an open that came first and is still reading the project. */
  readonly older: boolean
  pending: Req[] = []
  /**
   * Sent before the connection was lost: the computer may still run them, until it has run a newer save of the same
   * file, or told the phone that it holds the owner's text. (One that arrives even later, from a connection closed long before, could not be told from a new one by the
   * computer, and the phone could do nothing about it.)
   */
  orphans: Req[] = []
  seq = 0
  texts = 0
  owed = new Map<string, Owed[]>()
  /** The owner's present text per file: the last of `owed`, when it is still theirs. */
  shown = new Map<string, Set<string>>()
  discarded = new Set<string>()
  mayMake = new Set<string>()
  db!: import('../src/lib/offlineDb').OfflineDb
  app!: Awaited<ReturnType<Sim['start']>>
  /** Files the owner wrote in while the stored drafts could not be read (since the app was started). */
  wroteBlind = new Set<string>()
  /** Drafts put aside beside such a text. */
  aside = new Set<string>()
  /** A computer is being paired: it is chosen, and the connection is still that of the one before it. */
  pairing: string | null = null
  /** Replacements being saved: their text and the owner's text before them. */
  accepting = new Map<string, string>()
  quiet = false

  constructor(readonly seed: number) {
    this.rnd = random(seed)
    this.older = process.env.FUZZ_COMPUTER ? process.env.FUZZ_COMPUTER === 'older' : seed % 2 === 1
    for (const pc of PCS)
      for (const folder of FOLDERS)
        for (const path of PATHS) {
          const text = path === C ? null : `${this.tag(pc, folder, path)} start`
          this.files.set(this.id(pc, folder, path), { text, listed: true, journal: false, readOnly: false, history: [{ text, by: 'desktop' }], trash: null })
        }
  }

  id(pc: string, folder: string, path: string): string {
    return `${pc}\n${folder}\n${path}`
  }
  tag(pc: string, folder: string, path: string): string {
    return `${pc}/${folder.slice(-4)}/${path}`
  }
  chance(p: number): boolean {
    return this.rnd() < p
  }
  pick<T>(list: readonly T[]): T {
    return list[Math.floor(this.rnd() * list.length)]
  }
  problem(text: string): void {
    this.problems.push(`step ${this.log.length}: ${text}`)
  }
  note(text: string): void {
    this.log.push(text)
  }

  // ---- the computer ----

  state(pc: string, folder: string): NovelProjectState {
    const file = (path: string): PcFile => this.files.get(this.id(pc, folder, path))!
    const scenes = [A, B, C].filter((p) => file(p).listed)
    return {
      folder,
      project: { id: folder, title: folder.slice(-5) },
      outline: { version: 1, chapters: [{ id: 'c1', title: 'One', scenes: scenes.map((p) => ({ id: p.slice(11, -3), title: p, file: p.slice(11) })) }] },
      bible: file(M).listed ? [{ id: 'mara', name: 'Mara', kind: 'character', aliases: [], triggers: [], priority: 50, always: false, body: file(M).text ?? '', problems: [] }] : [],
      words: Object.fromEntries(scenes.map((p) => [p, wordCount(file(p).text ?? '')]))
    } as unknown as NovelProjectState
  }

  /** `written`: who wrote the text, when somebody else puts it back. */
  put(pc: string, folder: string, path: string, text: string | null, by: Author, kept = false, written = by): void {
    const f = this.files.get(this.id(pc, folder, path))!
    const last = f.history[f.history.length - 1]
    last.until = { seq: ++this.seq, by, kept }
    f.history.push({ text, by: written, ...(f.readOnly ? { readOnly: true } : {}) })
    f.text = text
    if (pc !== h.linked || !h.connected || !this.openOn.has(folder)) return
    const changes = [text === null ? { kind: 'deleted', folder, path } : { kind: 'text', folder, path, hash: this.hash(f) }, { kind: 'state', folder, state: this.state(pc, folder) }]
    // (Events come in between other answers.)
    for (const c of changes) for (const fn of [...h.eventListeners]) fn(structuredClone(c))
  }

  /** (Of the bytes: a read-only file never has the hash of the text it is read as.) */
  hash(f: PcFile): string {
    return f.text === null ? '' : `${f.readOnly ? 'bytes ' : ''}${hashOf(f.text)}`
  }

  /** The computer runs a request. */
  run(r: Req): void {
    const answer = (value: unknown): void => void (r.outcome = { value: structuredClone(value) })
    const refuse = (message: string): void => void (r.outcome = { refused: message })
    if (r.channel === 'novel:listProjects') return answer(FOLDERS.map((folder) => ({ id: folder, title: folder.slice(-5), folder, updatedAt: '', words: 0 })))
    const save = r.channel === 'novel:saveFile' ? (r.args[0] as NovelSaveRequest) : null
    const folder = save ? save.folder : String(r.args[0])
    const open = r.open ?? this.openOn.has(folder)
    if (r.channel === 'novel:openProject') {
      if (r.conn === this.conn) {
        this.openOn.add(folder)
        if (this.before && this.before.pc !== r.pc && this.before.open.delete(folder)) held.sameFolder++
      }
      return answer(this.state(r.pc, folder))
    }
    if (r.channel === 'novel:closeProject') {
      if (r.conn === this.conn) this.openOn.delete(folder)
      return answer(undefined)
    }
    if (!open) {
      // (The phone would open it and try again, so nothing else shows that it was closed under its work. Not asked of a
      // request whose connection is being lost: the open before it may not have reached the computer.)
      if (r.conn === this.conn && r.open === undefined && !r.left) this.problem(`${r.channel} for ${folder}, which was not open on the computer`)
      return refuse('That project is not open on this phone.')
    }
    if (r.channel === 'novel:readFile') {
      const path = String(r.args[1])
      const f = this.files.get(this.id(r.pc, folder, path))!
      // It tells the phone that the computer holds the owner's text: there is nothing left to send, so nothing that
      // could be done about an old save that arrives after this.
      const id = this.id(r.pc, folder, path)
      if (r.conn === this.conn && !f.readOnly && this.owed.get(id)?.some((o) => o.text === (f.text ?? ''))) this.orphans = this.orphans.filter((x) => this.savedFile(x) !== id)
      return answer({ path, text: f.text ?? '', hash: this.hash(f), meta: { bom: false, eol: 'lf' }, readOnly: f.readOnly, journal: null })
    }
    if (r.channel === 'novel:deleteScene' || r.channel === 'novel:deleteEntry') {
      const path = r.channel === 'novel:deleteScene' ? `manuscript/${String(r.args[1])}.md` : `bible/${String(r.args[1])}.md`
      this.remove(r.pc, folder, path)
      return answer(this.state(r.pc, folder))
    }
    if (!save) return refuse(`No ${r.channel} here`)
    const { path, text } = save
    const id = this.id(r.pc, folder, path)
    const f = this.files.get(id)!
    const hash = this.hash(f)
    if (r.conn === this.conn) this.orphans = this.orphans.filter((x) => this.savedFile(x) !== id)
    if (!text.startsWith(this.tag(r.pc, folder, path)) && text !== '') this.problem(`"${text}" was sent to ${this.tag(r.pc, folder, path)}`)
    // (Before anything else, as the computer does.)
    if (f.readOnly) {
      tally.refusedReadOnly++
      return answer({ ok: false, reason: 'readOnly' })
    }
    if (save.refuseIfJournal && f.journal) return answer({ ok: false, reason: 'journal' })
    if (f.text === text) return answer({ ok: true, hash })
    if (hash !== save.baseHash) {
      tally.conflicts++
      return answer({ ok: false, reason: 'conflict', diskHash: hash, diskText: f.text ?? '' })
    }
    if (f.text === null && path !== M && !f.listed) return answer({ ok: false, reason: 'error', error: 'This scene is no longer in the outline, so it was not saved.' })
    if (f.text === null && path === M && !this.mayMake.has(id)) this.problem(`the entry was made again by itself: "${text}"`)
    const was = f.history[f.history.length - 1]
    // (A replacement whose answer was lost is not a text of the owner's either: they must have seen it there first.)
    if (f.text !== null && (was.by === 'desktop' || / R\d+$/.test(f.text)) && !this.shown.get(id)?.has(f.text)) this.problem(`"${text}" replaced "${f.text}", which the owner was never shown`)
    tally.written++
    if (f.text === null) f.listed = true
    this.put(r.pc, folder, path, text, 'phone', save.snapshot === true)
    answer({ ok: true, hash: hashOf(text) })
  }

  remove(pc: string, folder: string, path: string): void {
    const f = this.files.get(this.id(pc, folder, path))!
    if (!f.listed) return
    f.listed = false
    if (f.text !== null) f.trash = f.text
    f.readOnly = false
    this.put(pc, folder, path, null, 'desktop')
  }

  /** The request the computer runs next: in the order they came, but for a close on an older computer. */
  next(): Req | undefined {
    const first = this.pending.find((x) => !x.outcome)
    if (!this.older || first?.channel !== 'novel:openProject' || this.chance(0.2)) return first
    const close = this.pending.find((x) => !x.outcome && x.channel === 'novel:closeProject' && x.args[0] === first.args[0])
    if (close) held.overtaken++
    return close ?? first
  }
  /** Takes out a request whose answer arrives now: the oldest, or a project opened before one that came first. */
  take(): Req | undefined {
    let r: Req | undefined = this.pending[0]
    if (this.chance(0.3)) {
      const folders = (x: Req): boolean => x.channel === 'novel:openProject' || x.channel === 'novel:closeProject'
      const quick = this.pending.find((x, i) => i > 0 && x.channel === 'novel:openProject' && !this.pending.slice(0, i).some((y) => folders(y) && y.args[0] === x.args[0]))
      if (quick) {
        held.outOfOrder++
        if (!quick.outcome) this.run(quick)
        r = quick
      }
    }
    if (!r) return undefined
    while (!r.outcome) this.run(this.next()!)
    this.pending.splice(this.pending.indexOf(r), 1)
    return r
  }
  /**
   * The answer to the owner's opening a project takes too long: the phone goes on without it, and the computer may still
   * open it. (One that the phone asks for by itself is asked for again at the next connection, as for any lost answer.)
   */
  tooLate(): boolean {
    const { state } = this.app.useProject.getState()
    if (state || this.app.sync.useDraftSync.getState().sending !== null) return false
    const r = this.pending.find((x) => x.channel === 'novel:openProject')
    if (!r) return false
    held.lateAnswer++
    r.lose('Your computer took too long to answer.')
    return true
  }
  /** The connection is lost: which of its requests the computer got, and which of those it runs only later. */
  lose(): Req[] {
    const open = new Set(this.openOn)
    const lost = this.pending.splice(0)
    if (lost.some((r) => r.channel === 'novel:openProject') || this.app.sync.useDraftSync.getState().sending !== null) held.lostInUse++
    for (const r of lost) {
      // Some reached the computer, some did not, and some are run later.
      const fate = this.rnd()
      if (r.outcome || fate >= 0.55) continue
      const folder = r.channel === 'novel:saveFile' ? (r.args[0] as NovelSaveRequest).folder : String(r.args[0])
      r.open = open.has(folder)
      if (r.channel === 'novel:openProject') open.add(folder)
      if (r.channel === 'novel:closeProject') open.delete(folder)
      if (fate < 0.4) this.run(r)
      else this.orphans.push(r)
    }
    return lost
  }

  deliver(r: Req): void {
    const o = r.outcome!
    if ('value' in o) r.resolve(o.value)
    else r.refuse(o.refused)
  }

  // ---- the phone ----

  async start() {
    // (Clearing the timers sets the clock back to its start: time goes on.)
    const at = Date.now()
    vi.clearAllTimers()
    vi.setSystemTime(at)
    vi.resetModules()
    h.stateListeners.clear()
    h.eventListeners.clear()
    const real = await import('../src/lib/remote')
    const { useProject, listenForProjectChanges } = await import('../src/stores/project')
    h.send = (channel, args, resolve, reject) => {
      if (channel === 'novel:openProject') this.asked.add(String(args[0]))
      if (channel === 'novel:closeProject') {
        held.closes++
        if (!this.asked.delete(String(args[0]))) this.problem(`${String(args[0])} was closed on ${h.linked}, which was not asked to open it on this connection`)
      }
      if (channel === 'novel:saveFile') {
        const r = args[0] as NovelSaveRequest
        tally.sent++
        if (r.refuseIfJournal) tally.bySync++
        if (this.discarded.has(r.text)) this.problem(`"${r.text}", which the owner threw away, was sent`)
        const open = useProject.getState()
        if (!r.refuseIfJournal && open.fromCopy && open.state?.folder === r.folder) this.problem(`"${r.text}" was sent by an editor although the project is not open on the computer`)
      }
      const file = channel === 'novel:saveFile' ? (args[0] as NovelSaveRequest) : { folder: String(args[0]), path: String(args[1]) }
      const sending = sync.useDraftSync.getState().sending === draftKey(file.folder, file.path, useLink.getState().currentId ?? '')
      const left = useProject.getState().state?.folder !== file.folder && editor.editorHolds(file.folder, file.path) && !sending
      this.pending.push({ left, pc: h.linked, conn: this.conn, channel, args: structuredClone(args), resolve, refuse: (m) => reject(new real.RemoteError(m)), lose: (m) => reject(new Error(m)) })
    }
    const offlineDb = await import('../src/lib/offlineDb')
    this.db ??= offlineDb.memoryDb()
    offlineDb.setOfflineDb(this.db)
    const editor = await import('../src/stores/editor')
    const { useOffline } = await import('../src/stores/offline')
    const sync = await import('../src/stores/draftSync')
    const { useLink } = await import('../src/stores/link')
    useLink.setState({ computers: PCS.map((id) => ({ id, name: id })) as never, currentId: h.linked })
    listenForProjectChanges()
    editor.listenForFileChanges()
    void useOffline.getState().init()
    sync.initDraftSync()
    real.link.onState((s) => {
      if (s.kind === 'connected') void sync.afterConnect()
    })
    return { editor, sync, useProject, useLink, scene: editor.useScene, entry: editor.useEntry }
  }

  async settle(): Promise<void> {
    for (let i = 0; i < 40; i++) await Promise.resolve()
  }

  storage(): void {
    h.load = (key) => (this.readFails && key === 'drafts' ? { failed: true } : { raw: this.prefs.get(key) })
    h.save = (key, value) => {
      const raw = JSON.stringify(value)
      return new Promise((done) => this.writes.push({ key, raw, done }))
    }
  }
  flushWrites(): void {
    for (const w of this.writes.splice(0)) {
      const ok = !(this.writeFails && w.key === 'drafts')
      if (ok) this.prefs.set(w.key, w.raw)
      w.done(ok)
    }
  }

  setConnected(on: boolean): void {
    h.connected = on
    h.state = { kind: on ? 'connected' : 'connecting' }
    if (on) {
      this.conn++
      this.openOn = new Set()
      this.asked = new Set()
    } else for (const r of this.lose()) r.lose('Lost the connection to pc.')
    for (const fn of [...h.stateListeners]) fn(h.state)
  }

  async kill(): Promise<void> {
    tally.kills++
    this.checkAside()
    /** Asked of the phone's storage in time; whether it is done is not the app's doing. */
    const asked = this.writes.filter((w) => w.key === 'drafts').map((w) => w.raw ?? '')
    const tooOld = (text: string, lost: { text: string; at: number } | undefined): void => {
      if (!lost || this.storageTrouble() || Date.now() - lost.at <= 2000 || asked.some((raw) => raw.includes(JSON.stringify(lost.text)))) return
      this.problem(`the kill took the owner back to "${text}", although "${lost.text}" was written ${Date.now() - lost.at} ms before`)
    }
    // What was asked of the phone's storage may still be done, in order.
    const done = Math.floor(this.rnd() * (this.writes.length + 1))
    for (const w of this.writes.splice(0).slice(0, done)) if (!(this.writeFails && w.key === 'drafts')) this.prefs.set(w.key, w.raw)
    h.connected = false
    h.state = { kind: 'connecting' }
    this.lose()
    // Typed, or undone, too late to be written (or with storage that refuses): when only the computer has that text, a
    // save still on its way would replace it, and nothing could prevent that.
    for (const [id, list] of this.owed) if (list.some((o) => !this.isStored(id, o.text))) this.orphans = this.orphans.filter((r) => this.savedFile(r) !== id)
    // The newest text of a file that surely survived is the owner's text now.
    for (const [id, list] of this.owed) {
      for (const o of [...list]) {
        // Undone too late to be written, or with storage that refuses: the phone still has the draft from before, and
        // that is all it can know of. (With storage that works, a draft left over from before an undo is a fault.)
        const older = this.stored().find((d) => d.id === id)
        const late = this.writeFails || this.readFails || Date.now() < this.storageFrom || Date.now() - o.at < 600
        const last = this.files.get(id)!.history.at(-1)!
        if (older && late && !this.isStored(id, o.text) && !(last.by === 'phone' && last.text === o.text)) {
          // (The last time it was theirs: they may have gone back to it with undo.)
          const from = o.chain.map((x) => x.text).lastIndexOf(older.text)
          if (from >= 0) tooOld(older.text, o.chain[from + 1])
          // (It may be owed already, beside what was typed while it could not be read.)
          if (list.some((x) => x !== o && x.text === older.text)) list.splice(list.indexOf(o), 1)
          else Object.assign(o, { text: older.text, seq: this.seq, chain: [{ text: older.text, seq: this.seq, at: o.at }], sure: true })
          continue
        }
        // Back at a text of the computer's that somebody else had replaced, and no draft of it: none of it is theirs.
        if (!this.isStored(id, o.text) && this.neverTheirs(id, o.text)) {
          list.splice(list.indexOf(o), 1)
          continue
        }
        if (this.safe(id, o, true)) {
          Object.assign(o, { chain: [{ text: o.text, seq: o.seq, at: o.at }], sure: true })
          continue
        }
        const survived = [...o.chain].reverse().find((x) => this.safe(id, x, true))
        // Typed less than half a second before the kill (or with storage that refuses), over a text that was not theirs.
        if (!o.sure && (survived === undefined || survived === o.chain[0])) list.splice(list.indexOf(o), 1)
        else if (survived === undefined) this.problem(`the kill lost "${o.text}" of ${id.split('\n').join(' ')}; nothing of ${o.chain.map((t) => `"${t.text}"`).join(', ')} is left`)
        else {
          tooOld(survived.text, o.chain[o.chain.indexOf(survived) + 1])
          Object.assign(o, { ...survived, chain: [survived], sure: true })
        }
      }
    }
    this.wroteBlind.clear()
    this.pairing = null
    // A text thrown away a moment before the kill may still be there.
    for (const text of this.stored()) this.discarded.delete(text.text)
    this.accepting.clear()
    if (this.chance(this.stored().length ? 0.3 : 0.1)) this.readFails = true
    this.app = await this.start()
  }

  // ---- what the owner must not lose ----

  stored(): { id: string; text: string }[] {
    const map = JSON.parse(this.prefs.get('drafts') ?? '{}') as Record<string, { text: string }>
    return Object.entries(map).map(([key, d]) => ({ id: key.split('\n').slice(0, 3).join('\n'), text: d.text }))
  }

  /**
   * The text of an old copy, gone back to with undo, and nothing of theirs ever reached the computer: somebody else had
   * replaced it there by then, and the phone has no text of theirs.
   */
  neverTheirs(id: string, text: string): boolean {
    const { history } = this.files.get(id)!
    return history[history.length - 1].by === 'desktop' && history.some((x) => (x.text ?? '') === text && x.by === 'desktop' && x.until?.by === 'desktop')
  }
  /** The phone's storage does not work, or may not have been tried again since it does. */
  storageTrouble(): boolean {
    return this.readFails || this.writeFails || Date.now() < this.storageFrom
  }
  isStored(id: string, text: string): boolean {
    return this.stored().some((d) => d.id === id && d.text === text)
  }
  /** The file a save request is for. */
  savedFile(r: Req): string | null {
    if (r.channel !== 'novel:saveFile') return null
    const s = r.args[0] as NovelSaveRequest
    return this.id(r.pc, s.folder, s.path)
  }

  /** Whether `o` is on the computer (or was, until somebody else replaced it or the computer kept it), in a draft, or on screen. */
  safe(id: string, o: Pick<Owed, 'text' | 'seq'>, onlyStored = false): boolean {
    const f = this.files.get(id)!
    // (A scene that was never written reads as empty.)
    if (!f.readOnly && (f.text ?? '') === o.text) return true
    if (f.history.some((x) => !x.readOnly && (x.text ?? '') === o.text && x.until !== undefined && x.until.seq > o.seq && (x.until.by === 'desktop' || x.until.kept))) return true
    if (this.neverTheirs(id, o.text)) return true
    if (this.isStored(id, o.text)) return true
    if (onlyStored) return false
    if (this.app.editor.allDrafts().some(([key, d]) => key.split('\n').slice(0, 3).join('\n') === id && d.text === o.text)) return true
    return [this.app.scene, this.app.entry].some((store) => {
      const { buffer: b, computerId } = store.getState()
      return !!b && this.id(computerId, b.folder, b.path) === id && b.text === o.text
    })
  }

  /** The owner's text of a file is `text` now; it was `before` on screen. */
  has(id: string, text: string, before: string, since = this.seq): void {
    const list = this.owed.get(id) ?? []
    const now = { text, seq: since, at: Date.now() }
    if (!this.app.editor.useDrafts.getState().loaded) this.wroteBlind.add(id)
    // Gone on from a text they had: that one is replaced, also when it is not the newest (an old draft that was brought
    // back). Anything else they had stays owed beside it.
    const from = list.map((o) => o.text).lastIndexOf(before)
    const [old] = from < 0 ? [] : list.splice(from, 1)
    if (old) list.push({ ...now, chain: [...old.chain, now], sure: old.sure })
    else list.push({ ...now, chain: [{ text: before, seq: since, at: now.at }, now], sure: false })
    this.owed.set(id, list)
    this.discarded.delete(text)
  }
  letGo(id: string, text: string): void {
    const list = (this.owed.get(id) ?? []).filter((o) => o.text !== text)
    this.owed.set(id, list)
    this.discarded.add(text)
  }

  check(): void {
    for (const store of [this.app.scene, this.app.entry]) {
      const { buffer: b, computerId } = store.getState()
      if (!b) continue
      const id = this.id(computerId, b.folder, b.path)
      const seen = this.shown.get(id) ?? new Set()
      seen.add(b.savedText)
      if (b.conflict) seen.add(b.conflict.diskText)
      this.shown.set(id, seen)
      if (!this.app.editor.useDrafts.getState().loaded) tally.blind++
      if (b.conflict?.diskHash === '') tally.gone++
    }
    for (const [id, list] of this.owed)
      for (const o of list) {
        if (!this.safe(id, o)) {
          // Taken over by a replacement being saved: it is either kept (then it is the owner's text) or taken back out.
          if (this.accepting.get(id) === o.text) continue
          this.problem(`"${o.text}" of ${id.split('\n').join(' ')} is nowhere`)
        }
      }
  }
  /** A draft is put aside only beside a text the owner wrote while it could not be read. */
  checkAside(): void {
    for (const [key, d] of this.app.editor.allDrafts()) {
      const parts = key.split('\n')
      if (parts.length !== 4 || this.aside.has(key)) continue
      if (!this.wroteBlind.has(parts.slice(0, 3).join('\n'))) this.problem(`"${d.text}" was put aside, although nothing newer was written`)
      this.aside.add(key)
      tally.aside++
    }
  }
  /** Typing is in Preferences half a second later; two seconds at most when it goes on (also in the other editor). */
  checkStored(): void {
    if (this.storageTrouble()) return
    const typing = Math.max(0, ...[...this.owed.values()].flat().map((o) => o.at))
    const allowed = Date.now() - typing < 600 ? 2100 : 600
    for (const [id, list] of this.owed)
      for (const o of list) {
        if (Date.now() - o.at < allowed || this.accepting.get(id) === o.text) continue
        // On the computer only, while a save that would replace it there is under way, is not enough.
        const disk = this.files.get(id)!.text
        const replaces = (r: Req): boolean => {
          const s = r.args[0] as NovelSaveRequest
          // (A replacement's save keeps the text it replaces.)
          return this.savedFile(r) === id && s.text !== o.text && !s.snapshot && s.baseHash === (disk === null ? '' : hashOf(disk))
        }
        const risky = (disk ?? '') === o.text && [...this.pending.filter((r) => !r.outcome), ...this.orphans].some(replaces)
        if (this.isStored(id, o.text) || (!risky && this.safe(id, o, true))) Object.assign(o, { chain: [{ text: o.text, seq: o.seq, at: o.at }], sure: true })
        else this.problem(`"${o.text}" of ${id.split('\n').join(' ')} is not in Preferences`)
      }
  }

  /** Connected, and nothing under way: the project on screen is open on the computer, and nothing else. */
  checkOpen(): void {
    if (!h.connected || this.pairing || this.pending.length || this.writes.length) return
    const { state, fromCopy, copyRefused } = this.app.useProject.getState()
    held.looked++
    if (state && !fromCopy && !this.openOn.has(state.folder)) this.problem(`(a) ${state.folder} is on screen, and not open on the computer`)
    const wanted = state && !copyRefused ? state.folder : null
    if (!wanted) held.notOnScreen++
    if (this.older) return
    for (const folder of this.openOn) if (folder !== wanted) this.problem(`(b) ${folder} is open on the computer, and ${wanted ?? 'nothing'} is on screen`)
  }

  // ---- the steps ----

  async step(): Promise<void> {
    const { app } = this
    const folder = app.useProject.getState().state?.folder ?? null
    const pc = h.linked
    const roll = this.rnd() * 100
    const store = this.chance(0.72) ? app.scene : app.entry
    if (this.readFails && this.chance(0.08)) this.canRead()
    if (this.pairing && this.chance(0.2)) this.paired()
    const b = store.getState().buffer
    const id = b && this.id(store.getState().computerId, b.folder, b.path)

    if (roll < 14) {
      const r = this.next()
      this.note(r ? `computer runs ${r.channel}` : 'computer (nothing to run)')
      if (r) this.run(r)
    } else if (roll < 28) {
      const r = this.take()
      this.note(r ? `answer ${r.channel}` : 'answer (nothing)')
      if (r) this.deliver(r)
    } else if (roll < 32 && this.tooLate()) {
      this.note('the phone waits no longer for a project to open')
      await this.settle()
      if (this.chance(0.4)) this.leaveProject()
    } else if (roll < 36) {
      this.note('everything flows')
      await this.flow()
    } else if (roll < 44) {
      const ms = this.pick([100, 600, 1200, 2500, 6000])
      this.note(`wait ${ms} ms`)
      await vi.advanceTimersByTimeAsync(ms)
      await this.settle()
      this.flushWrites()
      await this.settle()
      this.checkStored()
    } else if (roll < 50) {
      if (h.connected && this.chance(0.6)) this.note('(the connection holds)')
      else if (h.connected) {
        this.note('the connection is lost')
        this.setConnected(false)
      } else {
        this.note('connected')
        this.setConnected(true)
        if (app.useProject.getState().fromCopy && this.chance(0.15)) this.leaveProject()
      }
    } else if (roll < 51.5) {
      this.note('killed, and started again')
      await this.kill()
    } else if (roll < 52) {
      const to = this.pick(PCS)
      if (h.connected && !this.pairing && to !== h.linked && this.chance(0.6)) {
        this.note(`${to} is being paired`)
        tally.pairing++
        this.pairing = to
        this.letGoOfAll(to)
      } else {
        this.note(`choose ${to}`)
        this.choose(to)
      }
    } else if (roll < 53) {
      this.writeFails = !this.writeFails
      this.storageFrom = Date.now() + 5600
      this.note(`storage ${this.writeFails ? 'refuses writes' : 'takes writes'}`)
    } else if (roll < 53.5 && folder && h.connected && !this.pairing && this.openOn.has(folder) && !app.useProject.getState().fromCopy) {
      // (Its own files are not played: what counts is that nothing goes there.)
      this.note('the computer tells of another project in the folder')
      tally.otherProject++
      const state = { ...this.state(pc!, folder), project: { id: 'other', title: 'Other' } }
      for (const fn of [...h.eventListeners]) fn({ kind: 'state', folder, state: structuredClone(state) })
    } else if (roll < 54) {
      this.canRead()
    } else if (roll < 61) {
      const target = this.pick(PATHS)
      const where = this.pick(FOLDERS)
      const f = this.files.get(this.id(pc, where, target))!
      const what = this.rnd()
      if (what < 0.55 && f.listed) {
        const text = `${this.tag(pc, where, target)} X${++this.texts}`
        this.note(`somebody writes "${text}"`)
        this.put(pc, where, target, text, 'desktop')
      } else if (what < 0.75 && f.listed) {
        this.note(`somebody deletes ${this.tag(pc, where, target)}`)
        this.remove(pc, where, target)
      } else if (what < 0.9 && !f.listed) {
        this.note(`somebody restores ${this.tag(pc, where, target)} ("${f.trash}")`)
        f.listed = true
        this.put(pc, where, target, f.trash, 'desktop', false, [...f.history].reverse().find((x) => x.text === f.trash)!.by)
      } else if (f.listed && f.text !== null && this.chance(0.6)) {
        tally.readOnly++
        f.readOnly = !f.readOnly
        // Read as the very text that waits on the phone, as what it was, or as something else; then plain text again.
        const waiting = this.owed.get(this.id(pc, where, target))?.at(-1)?.text
        const text = f.readOnly && waiting !== undefined && this.chance(0.5) ? waiting : this.chance(0.5) ? f.text : `${this.tag(pc, where, target)} X${++this.texts}`
        this.note(`${this.tag(pc, where, target)} is ${f.readOnly ? 'not ' : ''}plain text ("${text}")`)
        // (The same words as before are still by whoever wrote them: the owner's own text stays theirs.)
        this.put(pc, where, target, text, 'desktop', false, text === f.text ? f.history[f.history.length - 1].by : 'desktop')
      } else {
        f.journal = !f.journal
        this.note(`${this.tag(pc, where, target)} has ${f.journal ? '' : 'no '}unsaved changes there`)
      }
    } else if (roll < 62 && this.orphans.length) {
      const r = this.orphans.shift()!
      this.note(`the computer runs ${r.channel} of an old connection`)
      this.run(r)
    } else if (roll < 66 || (!folder && this.chance(0.8))) {
      if (!folder) {
        const unseen = this.unseen()
        const to = unseen?.folder ?? this.pick(FOLDERS)
        // Sometimes another one, or the same, is tapped before the first has answered.
        const other = FOLDERS.find((f) => f !== to)!
        const way = !unseen && this.chance(0.4) ? this.pick(['AB', 'ABA', 'AA'] as const) : null
        const order = way === 'AB' ? [to, other] : way === 'ABA' ? [to, other, to] : way === 'AA' ? [to, to] : [to]
        if (way && h.connected && !this.pairing) held.openDuringOpen[way]++
        this.note(`open project ${order.join(', then ')}`)
        for (const f of order) void app.useProject.getState().open(f)
      } else if (this.chance(0.4)) this.leaveProject()
    } else if (roll < 71 || (!b && folder && this.chance(0.8))) {
      if (folder) {
        const unseen = this.unseen()
        const path = unseen?.folder === folder ? unseen.path : store === app.entry ? M : this.pick([A, B, C])
        this.note(`open ${path}`)
        void (path === M ? app.entry : app.scene).getState().open(folder, path)
      }
    } else if (roll < 73) {
      this.note('leave the file')
      void store.getState().leave()
    } else if (b && id) {
      await this.owner(store, b, id)
    } else this.note('nothing open')
    await this.settle()
    if (this.chance(0.5)) {
      this.flushWrites()
      await this.settle()
    }
    this.check()
    this.checkAside()
    this.checkOpen()
    if ((app.useProject.getState().state?.project.id as string | undefined) === 'other') this.problem('another project took the place of the open one')
  }

  /**
   * The owner deletes a file, open or not. What they had in it stays owed: it is in the trash there, or still here.
   */
  removeHere(path: string): void {
    const { app } = this
    const pc = h.linked!
    const folder = app.useProject.getState().state?.folder
    if (!folder) return
    const id = this.id(pc, folder, path)
    const unsent = !!this.owed.get(id)?.some((o) => o.text !== this.files.get(id)!.text)
    this.note(`delete ${path}`)
    const p = app.useProject.getState()
    void (path === M ? p.deleteEntry('mara') : p.deleteScene(path.slice(11, -3))).then((ok) => {
      if (!ok) return
      tally.deleted++
      if (unsent) tally.deletedUnsent++
    })
  }

  /** A file with a draft that can't be read now: the one the owner goes back to most of the time. */
  unseen(): { folder: string; path: string } | null {
    if (!this.readFails || this.chance(0.3)) return null
    const d = this.stored().find((x) => x.id.startsWith(`${h.linked}\n`))
    if (!d) return null
    const [, folder, path] = d.id.split('\n')
    return { folder, path }
  }

  canRead(): void {
    this.note('the drafts can be read')
    if (this.readFails) this.storageFrom = Date.now() + 5600
    this.readFails = false
  }

  /** Typing without a pause, for up to five seconds; sometimes the app is killed right after it. */
  async burst(store: Sim['app']['scene'], id: string, prefix: string): Promise<void> {
    tally.bursts++
    const typed: { text: string; at: number }[] = []
    const n = 3 + Math.floor(this.rnd() * 12)
    for (let i = 0; i < n; i++) {
      const before = store.getState().buffer?.text
      const text = `${prefix} T${++this.texts}`
      store.getState().edit(text)
      // (A question came up, or the file was closed.)
      if (before === undefined || store.getState().buffer?.text !== text) break
      this.has(id, text, before)
      typed.push({ text, at: Date.now() })
      await vi.advanceTimersByTimeAsync(this.pick([50, 150, 300, 450]))
      await this.settle()
      this.flushWrites()
      await this.settle()
      if (this.storageTrouble()) continue
      const kept = this.stored().filter((d) => d.id === id).map((d) => typed.findIndex((t) => t.text === d.text))
      const lost = typed[Math.max(-1, ...kept) + 1]
      if (lost && Date.now() - lost.at > 2000 + 450) this.problem(`"${lost.text}" is not in Preferences ${Date.now() - lost.at} ms after it was typed`)
    }
    this.note(`typing without a pause: ${typed.map((t) => t.text.slice(prefix.length + 1)).join(', ')}`)
    if (this.chance(0.3)) {
      this.note('killed right after that, and started again')
      await this.kill()
    }
  }

  leaveProject(): void {
    const { app } = this
    this.note('leave the project')
    void (async () => {
      if (!(await app.scene.getState().leave()) || !(await app.entry.getState().leave())) return
      const { state, fromCopy } = app.useProject.getState()
      if (app === this.app && fromCopy && this.pending.some((r) => r.channel === 'novel:openProject' && r.args[0] === state?.folder)) held.leftGoingLive++
      await app.useProject.getState().close()
    })()
  }

  /** The owner does something with the file on screen. */
  async owner(store: Sim['app']['scene'], b: NonNullable<ReturnType<Sim['app']['scene']['getState']>['buffer']>, id: string): Promise<void> {
    const s = store.getState()
    const what = this.rnd()
    const prefix = this.tag(s.computerId, b.folder, b.path)
    if (s.offer) {
      const { draft } = s.offer
      if (b.readOnly) this.problem('a draft is offered for a file that can’t be saved')
      if (what < 0.6) {
        this.note(`continue with the draft "${draft.text}"`)
        s.restoreDraft()
      } else if (what < 0.8) {
        this.note(`throw the draft "${draft.text}" away`)
        this.letGo(id, draft.text)
        s.discardDraft()
      } else if (what < 0.9) this.removeHere(b.path)
      else this.note('(the offer waits)')
      return
    }
    if (b.conflict) {
      if (what < 0.35) {
        this.note('keep mine')
        if (b.conflict.diskHash === '' && b.path === M) this.mayMake.add(id)
        void s.keepMine()
      } else if (what < 0.55) {
        this.note('use the computer’s')
        if (b.conflict.diskHash !== '') this.letGo(id, b.text)
        s.useDisk()
      } else if (what < 0.75 && b.conflict.diskHash === '') {
        this.note('keep it on this phone')
        void s.keepOnPhone()
      } else if (what < 0.85 && b.conflict.diskHash === '') {
        this.note('throw it away')
        this.letGo(id, b.text)
        s.throwAway()
      } else if (what < 0.92) this.removeHere(b.path)
      else this.note('(the conflict waits)')
      return
    }
    // An entry that was gone when it was opened is on screen as an empty text: writing in it makes it again.
    if (b.path === M && b.baseHash === '') this.mayMake.add(id)
    if (what < 0.08) return this.burst(store, id, prefix)
    if (what < 0.62) {
      const text = `${prefix} T${++this.texts}`
      s.edit(text)
      const took = store.getState().buffer?.text === text
      this.note(took ? `type "${text}"${h.connected ? '' : ' (offline)'}` : 'typing is refused')
      if (took) {
        this.has(id, text, b.text)
        if (!h.connected) tally.offlineTyped++
      }
    } else if (what < 0.72) {
      s.undo()
      const now = store.getState().buffer!.text
      this.note(now === b.text ? 'undo (nothing)' : `undo to "${now}"`)
      const after = store.getState().buffer!
      // Back at the computer's text, with nothing of theirs under way or of unknown fate: there is no text of theirs.
      if (now === b.text) return
      if (now === after.savedText && after.saving === null && !after.unconfirmed) this.owed.set(id, (this.owed.get(id) ?? []).filter((o) => o.text !== b.text))
      // (Back at the very text that is being saved: it counts from when it was sent, so it may have got there, and have
      // been replaced there by somebody else, before this undo.)
      else this.has(id, now, b.text, after.saving === now ? 0 : this.seq)
    } else if (what < 0.82) {
      const text = `${prefix} R${++this.texts}`
      const before = b.text
      this.note(`accept "${text}"`)
      const done = s.applyText(text)
      if (store.getState().buffer?.text !== text) return void done
      this.accepting.set(id, before)
      const since = this.seq
      const app = this.app
      if (!app.editor.useDrafts.getState().loaded) this.wroteBlind.add(id)
      void done.then((ok) => {
        if (app !== this.app) return
        this.accepting.delete(id)
        if (ok) this.has(id, text, before, since)
      })
    } else if (what < 0.87 && h.connected) {
      this.note('take the computer’s text')
      // What they had is theirs to lose now, once the computer's text is there. (With nothing unsaved on screen they had
      // nothing in hand: a draft they were not shown stays theirs.)
      const clean = b.text === b.savedText && !b.unconfirmed && b.saving === null
      if (!clean) this.owed.set(id, (this.owed.get(id) ?? []).filter((o) => o.text !== b.text && o.text !== this.accepting.get(id)))
      void s.loadFromDisk()
    } else if (what < 0.92) {
      this.removeHere(this.chance(0.7) ? b.path : this.pick(PATHS))
    } else if (what < 0.96) {
      const item = this.pick(this.app.sync.waitingDrafts())
      if (!item) return this.note('nothing waits')
      if (this.chance(0.5)) {
        this.note(`try "${item.text}" again`)
        void this.app.sync.retryDraft(item.key)
      } else if (this.app.sync.throwAwayDraft(item.key)) {
        this.note(`throw "${item.text}" away from the list`)
        this.letGo(item.key.split('\n').slice(0, 3).join('\n'), item.text)
      }
    } else {
      this.note('the app goes to the background')
      void this.app.editor.keepDraftsNow()
    }
  }

  choose(to: string): void {
    this.pairing = null
    if (h.connected) this.leaveComputer(to)
    h.linked = to
    this.letGoOfAll(to)
  }
  /** The list of computers was written: the connection goes over to the new one. */
  paired(): void {
    this.note(`${this.pairing} is paired`)
    if (h.connected) this.leaveComputer(this.pairing!)
    h.linked = this.pairing!
    this.pairing = null
  }
  leaveComputer(to: string): void {
    if (to !== h.linked) this.before = { pc: h.linked, open: new Set(this.openOn) }
    this.setConnected(false)
  }
  /** As App.tsx does it when another computer is chosen. */
  letGoOfAll(to: string): void {
    this.app.useLink.setState({ currentId: to })
    this.app.scene.getState().drop()
    this.app.entry.getState().drop()
    this.app.useProject.getState().reset()
  }

  /** Every request is run and answered, and every write done, until nothing is left. */
  async flow(): Promise<void> {
    for (let i = 0; i < 200; i++) {
      this.flushWrites()
      await this.settle()
      const r = this.take()
      if (!r) {
        if (!this.writes.length) return this.checkOpen()
        continue
      }
      this.deliver(r)
      await this.settle()
    }
    this.problem('the requests never end')
  }

  async end(): Promise<void> {
    this.quiet = true
    this.readFails = false
    this.writeFails = false
    if (this.pairing) this.paired()
    for (const [id, f] of this.files) {
      f.journal = false
      if (!f.readOnly || this.chance(0.3)) continue
      f.readOnly = false
      const [pc, folder, path] = id.split('\n')
      this.put(pc, folder, path, `${this.tag(pc, folder, path)} X${++this.texts}`, 'desktop')
    }
    // Nothing waits for a new connection while there is one.
    if (h.connected) {
      for (let i = 0; i < 2; i++) {
        await this.flow()
        await vi.advanceTimersByTimeAsync(6000)
      }
      await this.flow()
      this.check()
      for (const d of this.app.sync.waitingDrafts()) {
        if (d.state === 'waiting' && !this.app.editor.editorHolds(d.folder, d.path)) this.problem(`"${d.text}" waits although the computer is connected`)
      }
    }
    const now = h.linked
    for (const pc of [PCS.find((p) => p !== now)!, now]) {
      // The computer in use keeps what is on screen; the other one is chosen first, so that comes back for the last look.
      if (pc !== h.linked) this.choose(pc)
      await this.settle()
      for (let i = 0; i < 2; i++) {
        if (h.connected) this.setConnected(false)
        for (const r of this.orphans.splice(0)) this.run(r)
        await this.settle()
        this.setConnected(true)
        await this.flow()
        await vi.advanceTimersByTimeAsync(6000)
        await this.flow()
      }
      this.check()
      this.checkAside()
      this.checkStored()
      this.settled(pc)
    }
  }

  /** Connected, nobody else writing, everything answered: nothing is stuck. */
  settled(pc: string): void {
    const { app } = this
    if (app.sync.useDraftSync.getState().sending !== null) this.problem('a draft is "sending" for ever')
    if (app.useProject.getState().fromCopy) this.problem('the project never opened on the computer')
    for (const store of [app.scene, app.entry]) {
      const s = store.getState()
      if (s.leaving || s.applying || s.loading) this.problem(`a flag is stuck: ${JSON.stringify({ leaving: s.leaving, applying: s.applying, loading: s.loading })}`)
      const b = s.buffer
      if (!b || s.offer || b.conflict) continue
      const f = this.files.get(this.id(pc, b.folder, b.path))!
      if (b.readOnly !== f.readOnly && b.changedOnDisk !== 'deleted') this.problem(`the screen says read-only ${b.readOnly}, the computer ${f.readOnly}`)
      if (f.readOnly) continue
      if (b.saving !== null || b.waiting || b.unconfirmed || b.text !== b.savedText) this.problem(`unsent text stays on screen: ${JSON.stringify(b)}`)
      if (b.changedOnDisk === 'deleted') continue
      if (f.text !== null && b.text !== f.text) this.problem(`the screen shows "${b.text}", the computer has "${f.text}"`)
    }
    for (const d of app.sync.waitingDrafts()) {
      const key = this.id(pc, d.folder, d.path)
      const f = this.files.get(key)!
      const held = app.editor.editorHolds(d.folder, d.path)
      if (held && d.canOpen) {
        const s = (d.path === M ? app.entry : app.scene).getState()
        if (!s.offer && !s.buffer?.conflict && !f.readOnly) this.problem(`"${d.text}" is a draft of an open file with nothing to ask`)
        continue
      }
      if (d.state !== 'needs') this.problem(`"${d.text}" still waits without a reason (${d.state})`)
      const draft = app.editor.draftAt(d.key)!
      if (d.canOpen && f.text !== null && draft.baseHash === this.hash(f) && !f.readOnly) this.problem(`"${d.text}" was not sent, although nothing changed under it`)
    }
  }

  async play(): Promise<string | null> {
    vi.useFakeTimers()
    vi.setSystemTime(1_800_000_000_000)
    h.connected = false
    h.linked = 'pc1'
    this.storage()
    try {
      this.app = await this.start()
      // Most runs start with a project that was used with the computer before.
      if (this.chance(0.9)) {
        this.setConnected(true)
        await this.flow()
        for (const folder of this.chance(0.5) ? FOLDERS : [FOLDERS[0]]) {
          void this.app.useProject.getState().open(folder)
          await this.flow()
          await vi.advanceTimersByTimeAsync(1500)
          await this.flow()
        }
        if (this.chance(0.6)) this.setConnected(false)
        await this.settle()
      }
      for (let i = 0; i < STEPS && !this.problems.length; i++) await this.step()
      if (!this.problems.length) await this.end()
    } catch (e) {
      this.problem(`threw ${e instanceof Error ? e.stack : String(e)}`)
    } finally {
      vi.clearAllTimers()
      vi.useRealTimers()
    }
    if (!this.problems.length) return null
    return `seed ${this.seed}:\n  ${this.problems.slice(0, 3).join('\n  ')}\n${this.log.map((l, i) => `    ${i + 1}. ${l}`).join('\n')}`
  }
}

describe('random sequences without and with the computer', () => {
  it(
    `loses no text, and writes over nothing the owner was not shown (${SEEDS.length} seeds x ${STEPS} steps)`,
    async () => {
      const failed: string[] = []
      for (const seed of SEEDS) {
        const report = await new Sim(seed).play()
        if (report) failed.push(report)
        if (failed.length >= 25) break
      }
      if (failed.length) console.log(`failing seeds: ${failed.map((f) => f.slice(5, f.indexOf(':'))).join(', ')}`)
      expect(failed.sort((a, b) => a.length - b.length).slice(0, 2).join('\n'), `${failed.length} of ${SEEDS.length} seeds failed`).toBe('')
      // The sequences must reach what they are meant to check (far below what they do reach).
      if (SEEDS.length >= 300) {
        expect(tally.sent / SEEDS.length).toBeGreaterThan(1)
        expect(tally.written / SEEDS.length).toBeGreaterThan(0.5)
        expect(tally.bySync / SEEDS.length).toBeGreaterThan(0.1)
        expect(tally.offlineTyped / SEEDS.length).toBeGreaterThan(0.5)
        expect(tally.kills / SEEDS.length).toBeGreaterThan(0.5)
        expect(tally.gone).toBeGreaterThan(0)
        expect(tally.bursts / SEEDS.length).toBeGreaterThan(0.1)
        expect(tally.readOnly / SEEDS.length).toBeGreaterThan(0.1)
        expect(tally.refusedReadOnly).toBeGreaterThan(0)
        expect(tally.blind).toBeGreaterThan(0)
        expect(tally.aside).toBeGreaterThan(0)
        expect(tally.pairing).toBeGreaterThan(0)
        expect(tally.deletedUnsent).toBeGreaterThan(0)
        expect(tally.otherProject).toBeGreaterThan(0)
        expect(held.looked / SEEDS.length).toBeGreaterThan(1)
        expect(held.notOnScreen / SEEDS.length).toBeGreaterThan(0.2)
        for (const n of Object.values(held.openDuringOpen)) expect(n).toBeGreaterThan(0)
        expect(held.leftGoingLive).toBeGreaterThan(0)
        expect(held.lostInUse / SEEDS.length).toBeGreaterThan(0.1)
        expect(held.sameFolder).toBeGreaterThan(0)
        expect(held.lateAnswer).toBeGreaterThan(0)
        if (!process.env.FUZZ_COMPUTER) expect(held.overtaken).toBeGreaterThan(0)
      }
    },
    60_000 + SEEDS.length * 400
  )
  afterAll(() => console.log(`${SEEDS.length} seeds: ${JSON.stringify(tally)}, ${JSON.stringify(held)}`))
})
