import { afterAll, afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// Quick notes and the real project store against a pretend computer, driven by a seeded random sequence. Every request,
// every answer and every Preferences write waits until the sequence lets it happen, so any order can occur: lost answers
// (before or after the computer wrote), refusals, conflicts with another writer, deleted entries, the app opening and
// closing projects with the same phone connection (one owner per phone, as on the desktop), entry lists loaded at the
// same time, computer switches, and kills (the app restarts from Preferences as they were at that moment).
//
// When everything has settled (each computer connected, no faults, every refused note tried again), each note must be
// in its own entry on its own computer exactly once, or still waiting on the phone with an error because its entry is
// gone. A note the phone said it could not keep must be nowhere.
//
// All the time: (a) the app's own open project is open on the computer whenever no request is under way, and (b) no
// other project is when no Preferences write is either. Every second seed has an older computer, where a close can
// overtake an open that is still running and leave the project open: (b) is not asked of that one, (a) is. A close goes
// only to a project that was opened over the same connection.
//
// FUZZ_COUNT (runs per profile, default 40), FUZZ_SEED (one seed), FUZZ_PROFILE (all, merge, close), FUZZ_LOG (lines
// of the sequence shown with a failure, default 60), FUZZ_COMPUTER (ordered or older, for all seeds).

type Fn = (...args: never[]) => unknown
const h = vi.hoisted(() => ({ w: null as unknown as Record<string, Fn> & { connected: boolean; state: unknown } }))

vi.mock('../src/lib/native', () => ({
  isNative: false,
  loadPref: async (key: string, fallback: unknown) => (h.w.loadPref as (k: string, f: unknown) => unknown)(key, fallback),
  savePref: (key: string, value: unknown) => (h.w.savePref as (k: string, v: unknown) => Promise<boolean>)(key, value)
}))
vi.mock('../src/lib/speech', () => ({ stopReading: () => undefined }))
vi.mock('sonner', () => ({ toast: { error: () => undefined, success: () => undefined } }))
vi.mock('../src/stores/link', () => ({
  currentComputer: () => (h.w.current as () => unknown)(),
  // The socket belongs to the current computer here (a switch disconnects first).
  linkedComputerId: () => ((h.w.current as () => { id: string })()).id
}))
vi.mock('../src/lib/remote', () => {
  class RemoteError extends Error {
    readonly refused = true
  }
  ;(globalThis as { __FuzzRemoteError?: typeof RemoteError }).__FuzzRemoteError = RemoteError
  return {
    RemoteError,
    link: {
      get connected() {
        return h.w.connected
      },
      get state() {
        return h.w.state
      },
      onState: (fn: (s: { kind: string }) => void) => (h.w.onState as (f: typeof fn) => () => void)(fn),
      on: () => () => undefined,
      invoke: (channel: string, ...args: unknown[]) => (h.w.invoke as (c: string, a: unknown[]) => Promise<unknown>)(channel, args)
    }
  }
})

// ---- the random sequence ------------------------------------------------------------------------------------------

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

// ---- the oracle's own idea of a note block (independent of src/lib/capture.ts) ------------------------------------

const two = (n: number): string => String(n).padStart(2, '0')
const stamp = (ms: number): string => {
  const d = new Date(ms)
  return `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())} ${two(d.getHours())}:${two(d.getMinutes())}`
}
const wellFormed = (t: string): string => t.replace(/[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/g, '\uFFFD')
const noteText = (t: string): string => wellFormed(t.replace(/\r\n?/g, '\n').replace(/^(?:[ \t]*\n)+/, '').replace(/\s+$/, ''))
/** The desktop's text on save: LF line ends; UTF-8 holds no lone surrogates. */
const computerText = (t: string): string => wellFormed(t.replace(/\r\n/g, '\n'))
const NOTE_START = /^\*\*\d{4}-\d{2}-\d{2} \d{2}:\d{2}\*\*\n/
/** The note blocks of a file: whole paragraphs that start with a time in bold (fuzz notes hold no blank line). */
const noteParagraphs = (text: string): string[] =>
  text
    .split(/\n{2,}/)
    .map((p) => p.replace(/\n+$/, ''))
    .filter((p) => NOTE_START.test(p))

const hashOf = (text: string): string => {
  let x = 2166136261
  for (let i = 0; i < text.length; i++) x = Math.imul(x ^ text.charCodeAt(i), 16777619) >>> 0
  return `h${x.toString(16)}:${text.length}`
}

// ---- the pretend computers, link, app and Preferences --------------------------------------------------------------

/** How many lines of the sequence a failure shows (FUZZ_LOG). */
const LOG_LINES = Number(process.env.FUZZ_LOG ?? 60)
const FOLDERS = ['C:\\Novels\\Ferry', 'C:\\Novels\\Gull']
const PCS = ['pc1', 'pc2']
const TEXTS = [
  'Hello',
  'Hello world',
  'Hello\nworld',
  'Same',
  'Same',
  'Ask Mara',
  'Ask Mara about the ferry',
  'Line one  \r\nLine two',
  'Smile \uD83D',
  '  Indented start',
  'Tea\r\nat\r\nfour'
]

interface Entry {
  id: string
  name: string
  kind: string
}
interface Project {
  bible: Entry[]
  files: Map<string, { text: string; hash: string }>
  owners: Set<string>
  deleted: Set<string>
}
interface Req {
  conn: number
  pc: string
  channel: string
  args: unknown[]
  processed: boolean
  orphan: boolean
  outcome?: { ok: true; value: unknown } | { ok: false; error: Error }
  resolve: (v: unknown) => void
  reject: (e: Error) => void
}
interface Made {
  pc: string
  folder: string
  entryId: string | null
  block: string
  status: 'pending' | 'created' | 'failed' | 'killed'
  proc: number
}
type Profile = 'all' | 'merge' | 'close'

/** Over all runs: the situations in which a project can be left open, or closed under somebody, must occur. */
const held = { looked: 0, openDuringOpen: { AB: 0, ABA: 0, AA: 0 }, leftOpening: 0, lostInUse: 0, sameFolder: 0, overtaken: 0, closes: 0 }

function file(text: string) {
  return { text, hash: hashOf(text) }
}

function newProject(): Project {
  return {
    bible: [
      { id: 'inbox', name: 'Inbox', kind: 'other' },
      { id: 'mara', name: 'Mara', kind: 'character' }
    ],
    files: new Map([
      ['bible/inbox.md', file('---\nname: Inbox\nkind: other\n---\nOld note.\n')],
      ['bible/mara.md', file('---\nname: Mara\n---\nShe sails.\n')]
    ]),
    owners: new Set(),
    deleted: new Set()
  }
}

class Sim {
  rnd: () => number
  log: string[] = []
  computers: Record<string, Map<string, Project>> = {}
  connected = false
  /** (A new object for every connection, as RemoteLink has it.) */
  state: { kind: string } = { kind: 'idle' }
  conn = 0
  /** Runs a close before an open that came first and is still reading the project. */
  readonly older: boolean
  /** Projects the phone asked this connection to open, and has not asked to close since. */
  asked = new Set<string>()
  /** The computer before the last switch, and what was open there. */
  before: { pc: string; open: Set<string> } | null = null
  problem: string | null = null
  currentId = 'pc1'
  listeners: ((s: { kind: string }) => void)[] = []
  requests: Req[] = []
  prefs: Record<string, string> = {}
  prefOps: { key: string; raw: string; resolve: (ok: boolean) => void }[] = []
  refuseNextSave = false
  proc = 0
  /** The app's project store, and the projects it is opening for the owner, in the order they were tapped. */
  app!: typeof import('../src/stores/project').useProject
  opening: string[] = []
  made: Made[] = []
  others = 0

  constructor(seed: number) {
    this.rnd = mulberry32(seed)
    this.older = process.env.FUZZ_COMPUTER ? process.env.FUZZ_COMPUTER === 'older' : seed % 2 === 1
    for (const pc of PCS) this.computers[pc] = new Map(FOLDERS.map((f) => [f, newProject()]))
  }

  /** A refusal, as the RemoteError class of the remote module the current app process imported. */
  remoteError(message: string): Error {
    const RemoteError = (globalThis as { __FuzzRemoteError?: new (m: string) => Error }).__FuzzRemoteError ?? Error
    return new RemoteError(message)
  }
  pick<T>(list: T[]): T {
    return list[Math.floor(this.rnd() * list.length)]
  }
  chance(p: number): boolean {
    return this.rnd() < p
  }
  note(line: string): void {
    this.log.push(line)
    if (this.log.length > LOG_LINES) this.log.shift()
  }

  // The mocks call these.
  current = () => ({ id: this.currentId, name: this.currentId })
  onState = (fn: (s: { kind: string }) => void) => {
    this.listeners.push(fn)
    return () => undefined
  }
  loadPref = (key: string, fallback: unknown) => (key in this.prefs ? JSON.parse(this.prefs[key]) : fallback)
  savePref = (key: string, value: unknown): Promise<boolean> => {
    const raw = JSON.stringify(value)
    return new Promise((resolve) => this.prefOps.push({ key, raw, resolve }))
  }
  invoke = (channel: string, args: unknown[]): Promise<unknown> => {
    if (!this.connected) return Promise.reject(new Error(`Not connected to ${this.currentId}.`))
    const folder = String(args[0])
    if (channel === 'novel:openProject') this.asked.add(folder)
    if (channel === 'novel:closeProject') {
      held.closes++
      if (!this.asked.delete(folder)) this.problem ??= `${folder} was closed on ${this.currentId}, which was not asked to open it on this connection`
    }
    return new Promise((resolve, reject) => {
      this.requests.push({ conn: this.conn, pc: this.currentId, channel, args: structuredClone(args), processed: false, orphan: false, resolve, reject })
    })
  }

  /** The computer runs a request (as NovelStore + the phone registry would). */
  run(r: Req): void {
    const projects = this.computers[r.pc]
    const folder = r.channel === 'novel:saveFile' ? (r.args[0] as { folder: string }).folder : String(r.args[0])
    const p = projects.get(folder)
    try {
      if (!p) throw this.remoteError('That folder does not exist.')
      const guarded = ['novel:readFile', 'novel:saveFile', 'novel:createEntry']
      if (guarded.includes(r.channel) && !p.owners.has('phone')) {
        // (The phone would open it and try again, so nothing else shows that it was closed under its work.)
        if (r.conn === this.conn && !r.orphan) this.problem ??= `${r.channel} for ${folder}, which was not open on the computer`
        throw this.remoteError('That project is not open on this phone.')
      }
      let value: unknown
      switch (r.channel) {
        case 'novel:openProject':
          p.owners.add('phone')
          if (this.before && this.before.pc !== r.pc && this.before.open.delete(folder)) held.sameFolder++
          value = { folder, project: { id: folder, title: folder }, outline: { chapters: [] }, words: {}, bible: p.bible.map((e) => ({ ...e })) }
          break
        case 'novel:closeProject':
          p.owners.delete('phone')
          value = undefined
          break
        case 'novel:createEntry': {
          const name = String(r.args[1])
          let id = name.toLowerCase()
          for (let n = 2; p.bible.some((e) => e.id === id); n++) id = `${name.toLowerCase()}-${n}`
          const entry = { id, name, kind: String(r.args[2]) }
          p.bible.push(entry)
          p.files.set(`bible/${id}.md`, file(`---\nname: ${name}\n---\n`))
          p.deleted.delete(`bible/${id}.md`)
          value = entry
          break
        }
        case 'novel:readFile': {
          const f = p.files.get(String(r.args[1])) ?? { text: '', hash: '' }
          value = { path: r.args[1], text: f.text, hash: f.hash, meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null }
          break
        }
        case 'novel:saveFile': {
          const req = r.args[0] as { path: string; text: string; baseHash: string }
          const f = p.files.get(req.path) ?? { text: '', hash: '' }
          if (req.baseHash !== f.hash) value = { ok: false, reason: 'conflict', diskHash: f.hash, diskText: f.text }
          else if (this.refuseNextSave) {
            this.refuseNextSave = false
            value = { ok: false, reason: 'error', error: 'The disk is full.' }
          } else {
            const next = file(computerText(req.text))
            p.files.set(req.path, next)
            value = { ok: true, hash: next.hash }
          }
          break
        }
        default:
          throw this.remoteError(`unexpected ${r.channel}`)
      }
      r.outcome = { ok: true, value }
    } catch (e) {
      r.outcome = { ok: false, error: e as Error }
    }
    r.processed = true
    this.note(`  ${r.pc} ran ${r.channel}${r.outcome.ok ? '' : ` (${r.outcome.error.message})`}`)
  }

  // ---- the steps -------------------------------------------------------------------------------------------------

  processOne(): boolean {
    let r = this.requests.find((x) => !x.processed)
    if (!r) return false
    if (this.older && r.channel === 'novel:openProject' && this.chance(0.6)) {
      const { args } = r
      const close = this.requests.find((x) => !x.processed && x.channel === 'novel:closeProject' && x.args[0] === args[0])
      if (close) {
        held.overtaken++
        r = close
      }
    }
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
    if (ok) this.prefs[op.key] = op.raw
    else this.note(`  pref ${op.key} failed`)
    op.resolve(ok)
    return true
  }
  /** The connection ends: requests the computer had received may still run, then it lets go of the phone's projects. */
  disconnect(dead = false): void {
    if (!this.connected && this.requests.length === 0) return
    const pc = this.requests[0]?.pc ?? this.currentId
    if (this.connected && this.requests.some((r) => ['novel:openProject', 'novel:readFile', 'novel:saveFile'].includes(r.channel))) held.lostInUse++
    for (const r of [...this.requests]) {
      if (!r.processed && this.chance(0.5)) this.run(r)
      if (!dead && !r.orphan) r.reject(new Error(`Lost the connection to ${r.pc}.`))
    }
    this.requests = []
    for (const p of this.computers[pc].values()) p.owners.delete('phone')
    for (const p of this.computers[this.currentId].values()) p.owners.delete('phone')
    const was = this.connected
    this.connected = false
    this.state = { kind: 'connecting' }
    if (was && !dead) for (const l of [...this.listeners]) l(this.state)
  }
  connect(): void {
    if (this.connected) return
    this.connected = true
    this.conn++
    this.state = { kind: 'connected' }
    this.asked = new Set()
    for (const l of [...this.listeners]) l(this.state)
    // The app opens its project again after every connection (App.tsx).
    void this.app.getState().reopen(true)
  }
  appOpen(folder: string): void {
    if (!this.connected) return
    this.note(`app opens ${folder}`)
    const { opening } = this
    if (opening.length) held.openDuringOpen[opening.at(-1) === folder ? 'AA' : opening.includes(folder) ? 'ABA' : 'AB']++
    opening.push(folder)
    void this.app
      .getState()
      .open(folder)
      .then(() => opening.splice(opening.indexOf(folder), 1))
  }
  appClose(): void {
    const folder = this.app.getState().state?.folder
    if (!folder && !this.opening.length) return
    if (this.opening.length) held.leftOpening++
    this.note(`app closes ${folder ?? 'what it is opening'}`)
    void this.app.getState().close()
  }
  /** Another computer is chosen (App.tsx). */
  switchTo(pc: string): void {
    this.before = { pc: this.currentId, open: new Set([...this.computers[this.currentId]].filter(([, p]) => p.owners.size > 0).map(([folder]) => folder)) }
    this.disconnect()
    this.currentId = pc
    this.app.getState().reset()
  }
  otherWriter(): void {
    const p = this.computers[this.pick(PCS)].get(this.pick(FOLDERS))!
    const path = this.pick([...p.files.keys()])
    const f = p.files.get(path)!
    p.files.set(path, file(`${f.text.replace(/\n+$/, '')}\n\nOther writer ${++this.others}.\n`))
    this.note(`other writer changes ${path}`)
  }
  deleteMara(): void {
    const pc = this.pick(PCS)
    const folder = this.pick(FOLDERS)
    const p = this.computers[pc].get(folder)!
    if (!p.bible.some((e) => e.id === 'mara')) return
    p.bible = p.bible.filter((e) => e.id !== 'mara')
    p.files.delete('bible/mara.md')
    p.deleted.add('bible/mara.md')
    this.note(`${pc} deletes Mara in ${folder}`)
  }
  quiet(): boolean {
    return this.requests.length === 0 && this.prefOps.length === 0
  }
  /** The app's open project must be open on the computer once its open was answered, and nothing else. */
  checkApp(): string | null {
    if (this.problem) return this.problem
    if (!this.connected || this.requests.length > 0) return null
    const { state, fromCopy } = this.app.getState()
    const projects = this.computers[this.currentId]
    if (state && !fromCopy && !projects.get(state.folder)!.owners.has('phone')) return `(a) the app has ${state.folder} open, but the computer closed it for the phone`
    if (this.older || !this.quiet()) return null
    held.looked++
    const left = [...projects].find(([folder, p]) => folder !== state?.folder && p.owners.has('phone'))
    return left ? `(b) ${left[0]} is open on the computer, and the app has ${state?.folder ?? 'nothing'} open` : null
  }
}

// ---- one run ------------------------------------------------------------------------------------------------------

const tick = (): Promise<void> => new Promise((r) => setImmediate(r))
type Store = typeof import('../src/stores/capture').useCapture

async function start(sim: Sim): Promise<Store> {
  sim.proc++
  sim.listeners = []
  vi.resetModules()
  const { useCapture } = await import('../src/stores/capture')
  sim.app = (await import('../src/stores/project')).useProject
  sim.opening = []
  void useCapture.getState().init()
  for (let i = 0; i < 3; i++) await tick()
  return useCapture
}

async function runOnce(seed: number, profile: Profile, steps: number): Promise<string | null> {
  const sim = new Sim(seed)
  h.w = sim as never
  let now = new Date(2026, 11, 14, 15, 30).getTime()
  vi.setSystemTime(now)
  let store = await start(sim)
  if (sim.chance(0.7)) sim.connect()

  const w = (all: number, merge: number, close: number): number => (profile === 'all' ? all : profile === 'merge' ? merge : close)
  const ops: [number, string][] = [
    [w(14, 20, 14), 'create'],
    [w(22, 25, 22), 'process'],
    [w(22, 25, 22), 'answer'],
    [w(20, 20, 20), 'pref'],
    [w(0.5, 0, 0), 'pref-fail'],
    [w(2, 3, 0), 'lose-answer'],
    [w(1, 0, 0), 'timeout'],
    [w(3, 3, 0.5), 'disconnect'],
    [w(5, 5, 3), 'connect'],
    [w(1.5, 0, 0), 'refuse'],
    [w(3, 0, 0), 'other-writer'],
    [w(0.4, 0, 0), 'delete-mara'],
    [w(1, 0, 0), 'switch'],
    [w(1, 0, 0), 'kill'],
    [w(2, 0, 6), 'app-open'],
    [w(1, 0, 4), 'app-close'],
    [w(3, 0, 6), 'load-entries'],
    [w(2, 1, 1), 'retry'],
    [w(2, 1, 1), 'flush']
  ]
  const total = ops.reduce((s, [x]) => s + x, 0)
  const choose = (): string => {
    let x = sim.rnd() * total
    for (const [weight, name] of ops) {
      x -= weight
      if (x < 0) return name
    }
    return ops[ops.length - 1][1]
  }
  const fail = (why: string): string => `profile ${profile}, seed ${seed}: ${why}\n${sim.log.join('\n')}`

  for (let i = 0; i < steps; i++) {
    now += Math.floor(sim.rnd() * (profile === 'merge' ? 8 : 20)) * 1000
    vi.setSystemTime(now)
    const op = choose()
    switch (op) {
      case 'create': {
        const text = sim.pick(TEXTS)
        const folder = sim.pick(FOLDERS)
        const choice = sim.pick(['default', 'default', 'inbox', 'mara'] as const)
        const entryId = choice === 'default' ? null : choice
        const made: Made = { pc: sim.currentId, folder, entryId, block: `**${stamp(Date.now())}**\n${noteText(text)}`, status: 'pending', proc: sim.proc }
        sim.made.push(made)
        sim.note(`create ${JSON.stringify(text)} for ${made.pc} ${folder} ${entryId ?? '(Inbox)'}`)
        void store
          .getState()
          .submit({
            computerId: sim.currentId,
            folder,
            projectTitle: folder,
            entryId,
            entryName: choice === 'mara' ? 'Mara' : 'Inbox',
            inbox: choice !== 'mara',
            text
          } as never)
          .then((r) => {
            if (made.proc !== sim.proc) return
            const couldNotKeep = r.status === 'failed' && /could not keep/.test(r.error)
            made.status = couldNotKeep ? 'failed' : 'created'
            sim.note(`  submit ${JSON.stringify(text)}: ${r.status}${r.status === 'failed' ? ` (${r.error})` : ''}`)
          })
        break
      }
      case 'process':
        sim.processOne()
        break
      case 'answer':
        sim.answerOne()
        break
      case 'pref':
        sim.prefOne()
        break
      case 'pref-fail':
        sim.prefOne(false)
        break
      case 'lose-answer':
        sim.answerOne(true)
        break
      case 'timeout':
        sim.timeoutOne()
        break
      case 'disconnect':
        sim.note('disconnect')
        sim.disconnect()
        break
      case 'connect':
        if (!sim.connected) sim.note('connect')
        sim.connect()
        break
      case 'refuse':
        sim.refuseNextSave = true
        break
      case 'other-writer':
        sim.otherWriter()
        break
      case 'delete-mara':
        sim.deleteMara()
        break
      case 'switch': {
        sim.switchTo(sim.currentId === 'pc1' ? 'pc2' : 'pc1')
        sim.note(`switch to ${sim.currentId}`)
        break
      }
      case 'kill': {
        // Preferences writes already handed to Android may finish; the rest never happen. The computer may still run
        // what it received. Nothing of the old process runs again.
        const keep = Math.floor(sim.rnd() * (sim.prefOps.length + 1))
        // Written, but the dead process never hears back.
        for (const op of sim.prefOps.slice(0, keep)) sim.prefs[op.key] = op.raw
        sim.prefOps = []
        sim.disconnect(true)
        for (const m of sim.made) if (m.status === 'pending') m.status = 'killed'
        sim.note('kill')
        store = await start(sim)
        break
      }
      case 'app-open':
        sim.appOpen(sim.pick(FOLDERS))
        break
      case 'app-close':
        sim.appClose()
        break
      case 'load-entries':
        void store.getState().loadEntries(sim.pick(FOLDERS))
        break
      case 'retry':
        void store.getState().retry()
        break
      case 'flush':
        void store.getState().flush()
        break
    }
    await tick()
    const bad = sim.checkApp()
    if (bad) return fail(bad)
  }

  // ---- settle each computer: connected, no faults, refused notes tried again, everything answered ----------------
  sim.refuseNextSave = false
  const drain = async (): Promise<string | null> => {
    for (let idle = 0, n = 0; idle < 4 && n < 5000; n++) {
      if (sim.prefOne() || sim.processOne() || sim.answerOne()) idle = 0
      else idle++
      await tick()
      const bad = sim.checkApp()
      if (bad) return bad
    }
    return null
  }
  for (const pc of PCS) {
    if (sim.currentId !== pc) sim.switchTo(pc)
    sim.note(`settle ${pc}`)
    sim.connect()
    for (let round = 0; round < 3; round++) {
      void store.getState().retry()
      const bad = await drain()
      if (bad) return fail(bad)
    }
  }

  // ---- the invariant -------------------------------------------------------------------------------------------
  const key = (pc: string, folder: string, path: string, block: string): string => JSON.stringify([pc, folder, path, block])
  const want = new Map<string, { created: number; killed: number }>()
  const slot = (k: string) => {
    let s = want.get(k)
    if (!s) want.set(k, (s = { created: 0, killed: 0 }))
    return s
  }
  const gone = (pc: string, folder: string, path: string): boolean => sim.computers[pc].get(folder)!.deleted.has(path)
  for (const m of sim.made) {
    const path = `bible/${m.entryId ?? 'inbox'}.md`
    if (m.status === 'pending') return fail(`a submit never finished: ${JSON.stringify(m)}`)
    if (gone(m.pc, m.folder, path)) continue
    if (m.status === 'created') slot(key(m.pc, m.folder, path, m.block)).created++
    if (m.status === 'killed') slot(key(m.pc, m.folder, path, m.block)).killed++
  }
  for (const pc of PCS) {
    const refused = new Set<string>()
    for (const n of (store.getState().queue[pc] ?? []) as { folder: string; entryId: string | null; error?: string }[]) {
      const path = `bible/${n.entryId ?? 'inbox'}.md`
      if (!gone(pc, n.folder, path)) return fail(`a note is still waiting after everything settled: ${JSON.stringify(n)}`)
      // The first note for a gone entry carries the error; the ones behind it wait for it.
      if (!n.error && !refused.has(`${n.folder}\n${path}`)) return fail(`a note for a deleted entry waits without an error: ${JSON.stringify(n)}`)
      refused.add(`${n.folder}\n${path}`)
    }
  }
  const seen = new Map<string, number>()
  for (const pc of PCS) {
    for (const [folder, p] of sim.computers[pc]) {
      for (const [path, f] of p.files) {
        if (!p.bible.some((e) => `bible/${e.id}.md` === path)) return fail(`${pc} ${folder} has a file for no entry: ${path}\n${f.text}`)
        for (const para of noteParagraphs(f.text)) {
          const k = key(pc, folder, path, para)
          seen.set(k, (seen.get(k) ?? 0) + 1)
        }
      }
    }
  }
  for (const k of new Set([...want.keys(), ...seen.keys()])) {
    const s = want.get(k) ?? { created: 0, killed: 0 }
    const found = seen.get(k) ?? 0
    if (found < s.created || found > s.created + s.killed) {
      return fail(`${k}: found ${seen.get(k) ?? 0} in the entry, expected ${s.created}${s.killed ? ` to ${s.created + s.killed}` : ''}`)
    }
  }
  return null
}

// ---- the test -----------------------------------------------------------------------------------------------------

const COUNT = Number(process.env.FUZZ_COUNT ?? 40)
const ONE = process.env.FUZZ_SEED ? Number(process.env.FUZZ_SEED) : null
const PROFILES = (process.env.FUZZ_PROFILE ? [process.env.FUZZ_PROFILE] : ['all', 'merge', 'close']) as Profile[]

describe('quick notes under a random sequence of events', () => {
  beforeEach(() => vi.useFakeTimers({ toFake: ['Date'] }))
  afterEach(() => vi.useRealTimers())

  for (const profile of PROFILES) {
    it(`every note ends in its own entry exactly once, or waits with an error (${profile})`, { timeout: 120_000 }, async () => {
      const seeds = ONE !== null ? [ONE] : Array.from({ length: COUNT }, (_, i) => i + 1)
      const failures: string[] = []
      for (const seed of seeds) {
        const why = await runOnce(seed, profile, 160)
        if (why) failures.push(why)
      }
      if (failures.length) {
        const seedsFailed = failures.map((f) => `  ${f.split('\n')[0].replace(/^profile \w+, /, '').slice(0, 160)}`).join('\n')
        expect.fail(`${failures.length} of ${seeds.length} runs failed (${profile}):\n${seedsFailed}\n\n${failures[0]}`)
      }
    })
  }

  it('the runs reached what they are meant to check', () => {
    if (ONE !== null || COUNT < 40 || PROFILES.length < 3) return
    if (process.env.FUZZ_COMPUTER !== 'older') expect(held.looked / COUNT).toBeGreaterThan(5)
    for (const n of Object.values(held.openDuringOpen)) expect(n).toBeGreaterThan(0)
    for (const n of [held.leftOpening, held.lostInUse, held.sameFolder, held.closes]) expect(n).toBeGreaterThan(0)
    if (COUNT >= 200 && !process.env.FUZZ_COMPUTER) expect(held.overtaken).toBeGreaterThan(0)
  })
  afterAll(() => console.log(`${COUNT} runs per profile: ${JSON.stringify(held)}`))
})
