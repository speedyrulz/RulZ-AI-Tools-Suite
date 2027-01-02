// A PC of its own for the engine's tests: a clock that jumps to the next thing that happens, a list of programs, and the
// pretend job command running inside it. Nothing waits for real time, and an engine can be ended at any point.
import { createHash } from 'node:crypto'
import { appendFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { approveRent } from '@shared/flow/approval'
import type { JobEvent } from '@shared/flow/contract'
import { knownEvent, readLine } from '@shared/flow/contract'
import { newState, readState, readWorkflow, requestName, type FlowRequest, type RunState, type Workflow } from '@shared/flow/run'
import type { JobApp } from '../../src/runner/apps'
import type { KeepAwake } from '../../src/runner/awake'
import type { CommandEnd, CommandSpec, Running } from '../../src/runner/command'
import { Engine, type EngineDeps, type EngineOptions } from '../../src/runner/engine'
import { stateFrom } from '../../src/runner/ledger'
import type { Disk } from '../../src/runner/files'
import type { Card } from '../../src/runner/gpu'
import type { Proc } from '../../src/runner/processes'
import { pretend, type PretendPlan } from './pretend.mjs'
import { isVast, PretendVast, vastCommand, type VastPlan } from './vast'

export const CARD = 'GPU-5f0c1a2b-0000-0000-0000-000000000000'
const PC = { place: 'this-pc', gpu: CARD }
const NO_CARD = { place: 'this-pc', gpu: null }

/** The eight steps of the pilot, as the window will write them. */
export const EIGHT = {
  version: 1,
  name: 'mira',
  steps: [
    { id: '1-collect', type: 'job', app: 'crawler', kind: 'crawl', input: null, where: PC, settings: { source: { website: 'https://example.com/' }, keep: '', most: 10, signIn: false } },
    { id: '2-review', type: 'review', of: '1-collect' },
    { id: '3-prepare', type: 'job', app: 'preparer', kind: 'prepare', input: '1-collect', where: PC, settings: { cropAround: '', notFound: 'leave-out', cleanUp: 'none' } },
    { id: '4-caption', type: 'job', app: 'captioner', kind: 'caption', input: '3-prepare', where: PC, settings: { prompt: { name: 'a', value: 'b' }, trigger: 'mira' } },
    { id: '5-review', type: 'review', of: '4-caption' },
    { id: '6-check', type: 'job', app: 'trainer', kind: 'dataset-check', input: '4-caption', where: NO_CARD, settings: { fewest: 1, flaggedPercent: 5, trigger: 'mira' } },
    { id: '7-train', type: 'job', app: 'trainer', kind: 'train', input: '6-check', where: PC, settings: { config: { name: 'a', value: 1 }, name: 'mira', trigger: 'mira' } },
    { id: '8-test', type: 'job', app: 'trainer', kind: 'lora-test', input: '7-train', where: PC, settings: { prompts: { name: 'a', value: 1 }, strengths: [1], references: [], trigger: 'mira' } }
  ]
}

/** A workflow of only these steps of the eight, each reading the one before it. */
export function only(...ids: string[]): object {
  const steps = EIGHT.steps.filter((s) => ids.includes(s.id)).map((s) => ({ ...s }))
  return { ...EIGHT, steps }
}

export const RENTAL = { gpus: ['RTX 4090'], pricePerHour: 0.8, hours: 4, diskGb: 50, mostTraffic: 0.5, lookHours: 0, mostCost: 0, then: 'hold' }

/** Pictures, the training on a rented machine, and its test: on the same machine when the training holds it, else on this PC. */
export function rented(then: 'hold' | 'delete' | 'stop' = 'hold', end: 'delete' | 'stop' = 'delete', more: object = {}): object {
  const [collect, , , , , , train, test] = EIGHT.steps
  const on = (rental: object): object => ({ place: 'vast', rental })
  return {
    ...EIGHT,
    steps: [
      collect,
      { ...train, input: collect.id, where: on({ ...RENTAL, then, ...more }) },
      ...(then === 'hold' ? [{ ...test, where: on({ use: 'step:7-train', then: end }) }] : [])
    ]
  }
}

export const CAPTION_RENTAL = { ...RENTAL, hours: 1, then: 'delete', model: { name: 'A 9B model', value: '9b-q8' } }

/**
 * Pictures, captions on a machine of their own, a look at them, the training on another machine, and its test there. `caption`
 * and `train`: other numbers for either machine. The apps have their real names here: a label names its app by them.
 */
export function rentsTwice(caption: object = {}, train: object = {}): { steps: (typeof EIGHT.steps)[number][] } & object {
  const real: Record<string, string> = { captioner: 'training-captioner', trainer: 'rulz-trainer' }
  const [collect, , prepare, step, review, check] = EIGHT.steps
  const [, ...rest] = (rented('hold', 'delete', train) as typeof EIGHT).steps
  const captions = { ...step, where: { place: 'vast', rental: { ...CAPTION_RENTAL, ...caption } } }
  const steps = [collect, prepare, captions, review, check, { ...rest[0], input: check.id }, ...rest.slice(1)]
  return { ...EIGHT, steps: steps.map((s) => ('app' in s && s.app ? { ...s, app: real[s.app] ?? s.app } : s)) as (typeof EIGHT.steps)[number][] }
}

interface Row extends Omit<Proc, 'marked'> {
  cmd: string
  alive: boolean
  /** Ends what else belongs to it. */
  onEnd?: () => void
}

interface Timer {
  at: number
  n: number
  owner: object
  go: () => void
}

/** The engine was ended: whatever it still calls does nothing. */
class Dead extends Error {}

const never = <T>(): Promise<T> => new Promise<T>(() => undefined)

export interface Ended {
  how: 'rest' | 'killed'
  state: RunState | null
}

export class World {
  now = 1_797_780_000_000
  readonly folder: string
  readonly workflow: Workflow
  readonly rows: Row[] = []
  /** What each run of a kind does, such as `run caption`: the last entry goes for all that follow. */
  plans: Record<string, (PretendPlan | VastPlan)[]> = {}
  runs: Record<string, number> = {}
  /** Every finished item, as `<result folder> <id>`. */
  made: string[] = []
  longStarted: string[] = []
  starts: string[][] = []
  /** The app of each of them. */
  startedOf: string[] = []
  /** These apps are of a version that rents nothing for a workflow. */
  older: string[] = []
  cards: Card[] | null = [{ uuid: CARD, name: 'RTX 5090', total: 32_000, free: 30_000 }]
  diskFree: number | null = 1_000_000
  listing = true
  /** A program that has this in its path or command line cannot be ended. */
  stubborn: string | null = null
  /** state.json cannot be written. */
  full = false
  missing: Record<string, string> = {}
  /** What the last engine did, one entry for each point where it could be ended: `state`, `start` or something else. */
  points: string[] = []
  /** Ends the engine before the first point that this says yes to. */
  dieAt: ((what: string) => boolean) | null = null
  /** Called by the clock's owner whenever time is about to pass. */
  onTime: (() => void) | null = null
  ended: string[] = []
  /** The command ends with its runner, as Node does it on Windows. Without it, the command lives on and learns of it from its input. */
  together = false
  /** The engine's keep-awake helper (src/runner/awake.ts); none when null. */
  awake: KeepAwake | null = null
  /** No command can be started: Windows says this. */
  noStart: string | null = null
  /** The pretend vast.ai of a workflow that rents. */
  readonly vast = new PretendVast(() => this.now)
  /** The runner may use vast.ai. */
  mayRent = false
  /** The launcher's own copy of the approval. */
  copy: unknown = undefined
  /** What vast.ai said last, as state.json has it now. */
  look: RunState['look'] | null = null
  /** The next engine takes the workflow for a new one, whatever its folder holds. */
  asNew = false
  /** How the next engines are started. */
  options: EngineOptions = {}

  // state.json and events.jsonl are written hundreds of times and read by nobody but the tests, so they stay in memory:
  // on the disk they would slow down every other test file.
  private saved: string | null = null
  private told: string[] = []
  private readonly longs = new Map<string, { endsAt: number; row: Row; started: number }>()
  private timers: Timer[] = []
  private locks = new Map<string, Row>()
  private seq = 0
  private pid = 1000
  private commands: { input: boolean; engine: object; root: Row | null }[] = []

  /** `limit`: what the user approved for a workflow that rents, in dollars. */
  constructor(workflow: object = EIGHT, limit?: number) {
    this.folder = join(mkdtempSync(join(tmpdir(), 'rulz-flow-')), 'run')
    for (const d of ['requests', 'jobs', 'logs', 'steps']) mkdirSync(join(this.folder, d), { recursive: true })
    const w = readWorkflow(JSON.parse(JSON.stringify(workflow)))
    if (!w) throw new Error('not a workflow')
    this.workflow = w
    const rent = limit === undefined ? null : approveRent(w, limit)
    if (typeof rent === 'string') throw new Error(rent)
    if (!rent) return
    this.mayRent = true
    this.copy = { version: 1, folder: this.folder, at: 5, rent }
    writeFileSync(this.path('approval.json'), JSON.stringify({ version: 1, at: 5, apps: {}, rent }))
  }

  remove(): void {
    rmSync(join(this.folder, '..'), { recursive: true, force: true })
  }

  // ---------- The run folder ----------

  path(...names: string[]): string {
    return join(this.folder, ...names)
  }

  json<T = Record<string, unknown>>(...names: string[]): T {
    return JSON.parse(readFileSync(this.path(...names), 'utf8')) as T
  }

  state(): RunState | null {
    if (this.saved === null) return null
    const s = readState(JSON.parse(this.saved), this.workflow)
    if (typeof s === 'string') throw new Error(`state.json is ${s}`)
    return s
  }

  /** Writes another state, as a run folder from elsewhere may hold. */
  change(act: (s: RunState) => void): void {
    const s = this.state() ?? newState(this.workflow)
    act(s)
    this.saved = JSON.stringify(s)
    this.look = s.look ?? null
  }

  /** state.json is not there any more. */
  loseState(): void {
    this.saved = null
    this.look = null
  }

  events(): string[] {
    return this.told.map((l) => (JSON.parse(l) as { text: string }).text)
  }

  ask(r: FlowRequest | Record<string, unknown>): string {
    const name = requestName(this.now, (++this.seq).toString(16).padStart(8, '0'))
    writeFileSync(this.path('requests', name), JSON.stringify(r))
    return name
  }

  /** The kinds of labels, each once, of the machines that a rental-end was asked to end. */
  endsOf(argv: string[]): string[] {
    const { settings } = JSON.parse(readFileSync(argv[argv.indexOf('--request') + 1], 'utf8')) as { settings: { rentals: { key: string }[] } }
    return [...new Set(settings.rentals.map((r) => this.vast.sends.get(r.key)!.label.replace(/-[0-9a-f]{8}$/, '')))]
  }

  // ---------- Programs ----------

  spawn(ppid: number, path: string, cmd = '', onEnd?: () => void): Row {
    const row: Row = { pid: (this.pid += 4), ppid, path, created: `${new Date(this.now).toISOString().slice(0, -1)}0000Z`, cmd, alive: true, onEnd }
    this.rows.push(row)
    return row
  }

  end(row: Row): void {
    if (!row.alive) return
    row.alive = false
    this.timers = this.timers.filter((t) => t.owner !== row)
    for (const [out, by] of this.locks) if (by === row) this.locks.delete(out)
    row.onEnd?.()
  }

  running(part: string): Row[] {
    return this.rows.filter((r) => r.alive && (r.cmd.includes(part) || r.path.includes(part)))
  }

  // ---------- Time ----------

  private sleep(owner: object, ms: number): Promise<void> {
    return new Promise((go) => this.timers.push({ at: this.now + Math.max(0, ms), n: ++this.seq, owner, go }))
  }

  /** The user (or Windows) puts the clock back. What sleeps still wakes after as long as it meant to. */
  putClockBack(ms: number): void {
    this.now -= ms
    for (const t of this.timers) t.at -= ms
  }

  /** Lets everything run until `over` says so. Time passes only when nobody has anything left to do. */
  async pump(over: () => boolean): Promise<void> {
    for (let n = 0; ; n++) {
      await new Promise((r) => setImmediate(r))
      if (over()) return
      if (n > 200_000) throw new Error('this does not end')
      this.onTime?.()
      let next: Timer | null = null
      for (const t of this.timers) if (!next || t.at < next.at || (t.at === next.at && t.n < next.n)) next = t
      if (!next) throw new Error('nothing happens any more')
      this.timers.splice(this.timers.indexOf(next), 1)
      this.now = Math.max(this.now, next.at)
      next.go()
    }
  }

  async pass(ms: number): Promise<void> {
    let over = false
    void this.sleep(this, ms).then(() => (over = true))
    await this.pump(() => over)
  }

  // ---------- The engine ----------

  /**
   * Runs an engine on the folder until it comes to rest, or ends it right before the given point: a write, the start of a
   * command, or a look at the programs. (Ending it after a point is ending it before the next one.) Or as soon as `when` says so.
   */
  async engine(killAt = Infinity, when: () => boolean = () => false): Promise<Ended> {
    const self = {}
    let dead = false
    const points: string[] = (this.points = [])
    const point = <T>(what: string, act: () => T): T => {
      if (dead) throw new Dead()
      points.push(what)
      if (killAt !== points.length && !this.dieAt?.(what)) return act()
      this.dieAt = null
      die()
      throw new Dead()
    }
    const die = (): void => {
      dead = true
      for (const c of this.commands) {
        if (c.engine !== self) continue
        c.input = false
        if (this.together && c.root) this.end(c.root)
      }
      this.timers = this.timers.filter((t) => t.owner !== self)
    }
    const later = <T>(what: string, act: () => T): Promise<T> => {
      try {
        return Promise.resolve(point(what, act))
      } catch (e) {
        return e instanceof Dead ? never<T>() : Promise.reject(e)
      }
    }
    const disk: Disk = {
      writeJson: (file, data) =>
        point(file.endsWith('state.json') ? 'state' : 'write', () => {
          if (!file.endsWith('state.json')) return writeFileSync(file, JSON.stringify(data))
          if (this.full) throw new Error('ENOSPC')
          this.saved = JSON.stringify(data)
          this.look = (data as RunState).look ?? null
        }),
      append: (file, text) => point('append', () => (file.endsWith('events.jsonl') ? void this.told.push(text) : appendFileSync(file, text))),
      touch: (file) => point('write', () => writeFileSync(file, '')),
      remove: (file) => point('remove', () => rmSync(file, { force: true })),
      mkdir: (dir) => point('mkdir', () => void mkdirSync(dir, { recursive: true }))
    }
    const deps: EngineDeps = {
      now: () => this.now,
      sleep: (ms) => (dead ? never() : this.sleep(self, ms)),
      disk,
      app: (id) => this.missing[id] ?? this.app(id),
      start: (spec) => {
        try {
          const why = this.noStart
          if (why !== null) {
            return point('start', () => ({ pid: null, startedAt: this.now, startedBy: this.now, ended: Promise.resolve({ code: null, last: null, endedAt: this.now, notStarted: why }), letGo: () => undefined, kill: () => undefined }))
          }
          return point('start', () => this.start(spec, self))
        } catch (e) {
          // (ended: the engine gets a command that nothing is ever heard of)
          if (!(e instanceof Dead)) throw e
          return { pid: 1, startedAt: 0, startedBy: 0, ended: never(), letGo: () => undefined, kill: () => undefined }
        }
      },
      list: (marks) => later('list', () => this.list(marks)),
      act: (items) =>
        later('act', () =>
          items.map((i) => {
            const row = this.rows.find((r) => r.alive && r.pid === i.pid)
            if (!row) return { pid: i.pid, status: 'gone' as const }
            if (row.path !== i.path || row.created !== i.created) return { pid: i.pid, status: 'mismatch' as const }
            if (this.stubborn !== null && `${row.path} ${row.cmd}`.includes(this.stubborn)) return { pid: i.pid, status: 'error' as const }
            this.ended.push(row.cmd || row.path)
            this.end(row)
            return { pid: i.pid, status: 'done' as const }
          })
        ),
      cards: () => (dead ? never() : Promise.resolve(this.cards?.map((c) => ({ ...c })) ?? null)),
      freeDisk: () => (dead ? never() : Promise.resolve(this.diskFree)),
      hash: (file) => later('hash', () => createHash('sha256').update(readFileSync(file)).digest('hex')),
      log: () => undefined,
      ...(this.awake ? { awake: this.awake } : {}),
      ...(this.mayRent
        ? {
            rent: {
              approval: () => this.copy,
              list: () => later('net', () => this.vast.list()),
              gone: (id: number) => later('net', () => this.vast.gone(id)),
              seen: (id: number) => this.vast.seen(id)
            }
          }
        : {})
    }
    let how: Ended['how'] | null = null
    let error: unknown = null
    // (as service.ts finds the state)
    const { state, lost } = this.options.lost ? { state: newState(this.workflow), lost: 'damaged' } : this.asNew ? { state: null, lost: undefined } : stateFrom(this.folder, this.workflow, this.saved === null ? undefined : JSON.parse(this.saved))
    new Engine(this.folder, this.workflow, state, deps, new Set(), { ...this.options, lost: lost !== undefined }).run().then(
      () => (how = 'rest'),
      (e: unknown) => {
        if (!dead) error = e
        how = 'rest'
      }
    )
    await this.pump(() => {
      if (how === null && !dead && when()) die()
      return how !== null || dead
    })
    for (const c of this.commands) if (c.engine === self) c.input = false
    if (error) throw error
    return { how: dead ? 'killed' : 'rest', state: dead ? null : this.state() }
  }

  private app(id: string): JobApp {
    const kinds = this.workflow.steps.flatMap((s) => (s.type === 'job' && s.app === id ? [s.kind] : []))
    if (this.mayRent && !this.older.includes(id)) kinds.push('rental-end')
    return { name: `App ${id}`, dir: `D:\\apps\\${id}`, program: `D:\\apps\\${id}\\.venv\\Scripts\\python.exe`, args: ['-m', 'jobs'], kinds, version: '1.0.0' }
  }

  private list(marks: string[]): Proc[] | null {
    if (!this.listing) return null
    return this.rows
      .filter((r) => r.alive)
      .map(({ pid, ppid, path, created, cmd }) => ({ pid, ppid, path, created, marked: marks.length > 0 && marks.every((m) => cmd.includes(m)) }))
  }

  /** The command as Windows shows it: the starter of the Python environment, and the real Python behind it. */
  private start(spec: CommandSpec, engine: object): Running {
    const argv = spec.args.slice(2)
    this.starts.push(argv)
    this.startedOf.push(spec.program.split('\\')[2])
    const c: World['commands'][number] = { input: true, engine, root: null }
    this.commands.push(c)
    const cmd = spec.args.join(' ')
    let last: JobEvent | null = null
    let settle: (e: CommandEnd) => void = () => undefined
    const ended = new Promise<CommandEnd>((r) => (settle = r))
    const finish = (code: number): void => settle({ code, last, endedAt: this.now })
    const root = this.spawn(1, spec.program, cmd, () => {
      this.end(python)
      finish(1)
    })
    c.root = root
    const python = this.spawn(root.pid, 'C:\\Python312\\python.exe', cmd, () => this.end(root))
    const guard = <T extends unknown[], R>(f: (...a: T) => R) => (...a: T): R => {
      if (!python.alive) throw new Dead()
      return f(...a)
    }
    const host = {
      print: guard((line: string) => {
        if (c.input) spec.onLine(line)
        const e = readLine(line)
        if (!e || !knownEvent(e.event) || !c.input) return
        last = e
        spec.onEvent(e)
      }),
      sleep: (ms: number) => (python.alive ? this.sleep(python, ms) : never<void>()),
      inputClosed: () => !c.input,
      plan: (verb: string, kind: string) => {
        const key = `${verb} ${kind}`
        const n = (this.runs[key] = (this.runs[key] ?? 0) + 1)
        const list = this.plans[key] ?? [{}]
        return list[Math.min(n, list.length) - 1] as PretendPlan
      },
      made: (out: string, id: string) => void this.made.push(`${out.slice(out.lastIndexOf('\\') + 1)} ${id}`),
      child: () => void this.spawn(python.pid, 'D:\\tools\\helper.exe'),
      lock: (out: string) => {
        if (this.locks.has(out)) return false
        this.locks.set(out, python)
        return true
      },
      unlock: (out: string) => void (python.alive && this.locks.delete(out)),
      long: {
        start: (key: string, ms: number) => {
          this.longStarted.push(key)
          // (also behind a starter, and only the real one is written down)
          const starter = this.spawn(python.pid, 'D:\\trainer\\.venv\\Scripts\\python.exe', 'long starter')
          const row = this.spawn(starter.pid, 'C:\\Python312\\python.exe', 'long job')
          this.spawn(row.pid, 'C:\\Python312\\python.exe', 'long worker')
          starter.onEnd = () => this.end(row)
          this.longs.set(key, { endsAt: this.now + ms, row, started: this.now })
        },
        program: (key: string) => ({ pid: this.longs.get(key)!.row.pid, startedAt: this.longs.get(key)!.started + 400, exe: 'python.exe' }),
        state: (key: string) => {
          const l = this.longs.get(key)
          return !l ? null : l.endsAt <= this.now ? 'done' : l.row.alive ? 'running' : null
        },
        stop: (key: string) => {
          for (const r of this.running('long ')) this.end(r)
          this.longs.get(key)!.row.alive = false
        }
      }
    } as const
    void Promise.resolve()
      .then(() => (!python.alive ? never<number>() : this.mayRent && isVast(argv) ? vastCommand(argv, host, this.vast, () => this.now, spec.program.split('\\')[2]) : pretend(argv, host)))
      .then(
        (code) => {
          // (its end is seen by the engine as its own code, before the starter counts as ended)
          if (!python.alive) return
          finish(code)
          this.end(python)
        },
        (e: unknown) => {
          if (!(e instanceof Dead)) throw e
        }
      )
    return {
      pid: root.pid, startedAt: this.now, startedBy: this.now, ended,
      letGo: () => {
        c.input = false
      },
      kill: () => this.end(root)
    }
  }
}
