// A pretend vast.ai, and the pretend job commands that rent there, use a held machine and end one, as docs/job-contract.md
// ("Rentals") has them. It runs inside the tests' own world (world.ts): nothing here can reach a network.
import { createHash, randomBytes } from 'node:crypto'
import { appendFileSync, existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import type { JobFile, Rental } from '@shared/flow/contract'
import type { VastMachine } from '../../src/runner/vastList'
import type { PretendHost } from './pretend.mjs'

const HOUR = 3_600_000
const sha = (x: string | Buffer): string => createHash('sha256').update(x).digest('hex')
const KEY = (): string => `rulz-flow-${randomBytes(8).toString('hex')}`

export interface Machine {
  id: number
  label: string
  /** The start key that the app wrote into its files. */
  key: string
  status: 'running' | 'exited'
  price: number
  /** Its own timer. */
  endsAt: number
  /** The training on it is through at this time; null when none was started. */
  workEnds: number | null
}

export class PretendVast {
  machines: Machine[] = []
  /** Every machine that was ever rented here. */
  rented: number[] = []
  /** vast.ai does not answer. */
  down = false
  /** vast.ai says this of every machine, which does not tell whether it costs money. */
  odd: string | null = null
  /** No machine is seen as this key's: another key is used. */
  otherKey = false
  lists = 0
  /** The app's own record of each send, by its start key: it is there whatever becomes of a job.json. */
  readonly sends = new Map<string, Rental>()
  private readonly known = new Set<number>()
  private id = 500

  constructor(private readonly now: () => number) {}

  /** Machines whose timer is over stop by themselves. */
  private tick(): void {
    for (const m of this.machines) if (m.status === 'running' && m.endsAt <= this.now()) m.status = 'exited'
  }

  rent(label: string, key: string, price: number, ms: number): Machine {
    this.tick()
    const m: Machine = { id: ++this.id, label, key, status: 'running', price, endsAt: this.now() + ms, workEnds: null }
    this.machines.push(m)
    this.rented.push(m.id)
    return m
  }

  find(label: string): Machine | undefined {
    this.tick()
    return this.machines.find((m) => m.label === label)
  }

  destroy(m: Machine): void {
    this.machines = this.machines.filter((x) => x !== m)
  }

  billing(): Machine[] {
    this.tick()
    return this.machines.filter((m) => m.status === 'running')
  }

  // ---------- as the runner sees it ----------

  list(): { ok: VastMachine[] } | { error: string } {
    this.lists++
    if (this.down) return { error: 'vast.ai could not be reached.' }
    this.tick()
    if (this.otherKey) return { ok: [] }
    for (const m of this.machines) this.known.add(m.id)
    return {
      ok: this.machines.map((m) => ({ id: m.id, label: m.label, status: this.odd ?? m.status, billing: this.odd === null ? m.status === 'running' : null, gpu: 'RTX 4090', pricePerHour: m.price, diskPerDay: 0.5 }))
    }
  }

  gone(id: number): boolean | null {
    return this.down ? null : !this.machines.some((m) => m.id === id)
  }

  seen(id: number): boolean {
    return !this.otherKey && this.known.has(id)
  }
}

/** What one run of a kind on vast.ai does other than working well. */
export interface VastPlan {
  hang?: boolean
  crash?: 'start' | 'asked' | 'sent' | 'running' | 'mid' | 'late'
  error?: string
  retry?: boolean
  /** The training, or the test, takes this long, and stopping it. */
  longMs?: number
  slowStop?: number
  /** The offer costs this much per hour. */
  price?: number
  /** The rent is sent, and no answer comes; \`lost\`: vast.ai never got it. */
  answer?: 'none' | 'lost'
  /** These files are not on this PC. */
  missing?: string[]
  /** With STOP: it says it cannot stop the machine. `stops`: a training that holds its machine cannot hand it over, so it stops it. */
  stop?: 'error' | 'stops'
  /** job.json is written over with half a file. */
  badJob?: boolean
  /** rental-end cannot end it. */
  stuck?: boolean
  /** rental-end says that it ended the machine, which still runs. */
  lie?: boolean
}

interface Ask {
  kind: string
  input: { folder: string; leaveOut: string[] } | null
  where: { rental?: { use?: string; then: string; pricePerHour: number; hours: number; mostTraffic: number; mostCost: number } }
  settings: { rentals: { key: string; steps: string[] }[]; then: string }
}

const read = <T>(file: string): T => JSON.parse(readFileSync(file, 'utf8')) as T
function write(dir: string, name: string, text: string): string {
  const file = join(dir, name)
  writeFileSync(`${file}.part`, text)
  renameSync(`${file}.part`, file)
  return sha(text)
}

/** Is it one of the commands of this file? */
export const isVast = (argv: string[]): boolean => {
  const of = (flag: string): string => argv[argv.indexOf(flag) + 1]
  return argv[0] === 'run' && (of('--kind') === 'rental-end' || (read<{ where: { place: string } }>(of('--request')).where.place === 'vast'))
}

/** Runs one of them, for the app with this id. Answers its exit code. */
export async function vastCommand(argv: string[], host: PretendHost, vast: PretendVast, now: () => number, app: string): Promise<number> {
  const mark = app.endsWith('captioner') ? 'rulz-cap-' : 'rulz-trainer-'
  const of = (flag: string): string => argv[argv.indexOf(flag) + 1]
  const kind = of('--kind')
  const out = of('--out')
  const plan = host.plan('run', kind) as unknown as VastPlan
  const ask = read<Ask>(of('--request'))
  const say = (event: string, more: object = {}): void => host.print(`@rulz-job ${JSON.stringify({ event, ...more })}`)
  const error = (code: string, message: string, retry = false): number => {
    say('error', { code, message, retry })
    return 2
  }
  mkdirSync(out, { recursive: true })
  const stopped = (): boolean => existsSync(join(out, 'STOP'))
  const file = join(out, 'job.json')
  let job: JobFile | null = existsSync(file) ? read<JobFile>(file) : null
  const save = (j: JobFile): void => {
    job = j
    write(out, 'job.json', JSON.stringify({ contract: 1, ...j }))
  }
  /** job.json first, then the line. */
  const put = (r: Rental, state: JobFile['state'] = job!.state): void => {
    save({ ...job!, state, rentals: [...job!.rentals.filter((x) => x.key !== r.key), r] })
    vast.sends.set(r.key, r)
    say('rental', { ...r })
  }
  const search = async (label: string): Promise<Machine | undefined> => {
    for (let n = 0; n < 20; n++) {
      const m = vast.find(label)
      if (m) return m
      await host.sleep(30_000)
    }
    return undefined
  }
  const runs = (r: Rental, m: Machine): Rental => ({ ...r, state: 'running', instance: m.id, timerEndsAt: m.endsAt })
  const dead = (r: Rental, state: 'stopped' | 'deleted' | 'none', m?: Machine): Rental => {
    const { held: _, ...rest } = r
    return { ...rest, state, instance: m?.id ?? r.instance }
  }
  /** Ends a machine as asked, and says what is missing. */
  const finish = (r: Rental, m: Machine | undefined, then: string, missing: string[]): Rental => {
    if (!m) return dead(r, r.instance === null ? 'none' : 'deleted')
    // (one that is stopped cannot prove that its files are on this PC)
    if (then === 'delete-anyway' || (then === 'delete' && !missing.length && m.status === 'running')) {
      vast.destroy(m)
      return dead(r, 'deleted', m)
    }
    m.status = 'exited'
    return { ...dead(r, 'stopped', m), timerEndsAt: m.endsAt }
  }

  if (plan.hang) for (;;) await host.sleep(1000)
  for (let n = 0; !(await host.lock(out)); n++) {
    if (n >= 60) return error('busy', 'Another command still works in this folder.', true)
    await host.sleep(1000)
  }
  try {
    if (plan.error) return error(plan.error, 'The app said no.', !!plan.retry)
    if (plan.crash === 'start') return 1

    // ---------- rental-end ----------

    if (kind === 'rental-end') {
      const { rentals, then } = ask.settings
      // (an app knows only what it rented itself, and touches nothing else)
      if (rentals.some(({ key }) => vast.sends.get(key)?.label.startsWith(mark) === false)) return error('rental-unclear', 'This app did not rent that machine.')
      const known = rentals.map(({ key }) => {
        const r = vast.sends.get(key)
        if (!r) throw new Error('rental-end was asked for a machine that is in none of its steps')
        const { held: _, ...rest } = r
        return rest as Rental
      })
      save({ key: KEY(), state: 'started', programs: [], rentals: known })
      const ends: { key: string; state: string; missing: string[] }[] = []
      for (const r of known) {
        await host.sleep(1000)
        if (stopped()) return 3
        let m = vast.find(r.label)
        if (!m && r.instance === null && then !== 'dismiss') {
          m = await search(r.label)
          if (!m) {
            put({ ...r, state: 'unclear' })
            return error('rental-unclear', 'No machine with this label was found.')
          }
        }
        if (then === 'dismiss' && m) return error('failed', 'There is such a machine.')
        if (plan.stuck) {
          if (m) put(runs(r, m))
          return error('rental-left', 'vast.ai did not stop the machine.')
        }
        const missing = then === 'delete' && m ? (plan.missing ?? []) : []
        const over = plan.lie && m ? dead(r, 'deleted', m) : finish(r, m, then, missing)
        if (plan.crash === 'mid') return 1
        put(over)
        ends.push({ key: r.key, state: over.state, missing })
      }
      save({ ...job!, state: 'ended' })
      if (plan.crash === 'late') return 1
      write(out, 'result.json', JSON.stringify({ contract: 1, kind, version: '1.0.0', items: [], summary: { rentals: ends } }))
      say('done')
      return 0
    }

    // ---------- the captions, the training, and its test ----------

    const { rental } = ask.where
    if (!rental) throw new Error('no rental')
    // What the app's own record of the send says goes before an old job.json: it was ended, or dismissed.
    const sent = job?.rentals.find((r) => r.key === job!.key)
    const now2 = sent && vast.sends.get(sent.key)
    if (job && job.state !== 'ended' && now2 && ['none', 'deleted', 'stopped'].includes(now2.state)) put(now2, 'ended')
    // The same of a machine that it handed over, once the runner has ended it.
    const over = job?.state === 'ended' && job.rentals.find((r) => r.held)
    const now3 = over && vast.sends.get(over.key)
    if (now3 && ['deleted', 'stopped'].includes(now3.state)) put(now3)
    const open = (): boolean => job !== null && job.state !== 'ended'
    const mine = (): Rental => job!.rentals.find((r) => r.key === (rental.use ?? job!.key))!
    const machine = (): Machine | undefined => vast.find(mine().label)
    /**
     * After a Stop. Only the files of a machine that runs can be compared: a training that holds it hands it over running, one
     * that was to delete it, or its test, deletes it itself when every file is here. Else it is stopped.
     */
    const letGo = (m: Machine | undefined): number => {
      const hands = rental.then === 'hold' && plan.stop !== 'stops' && !host.inputClosed() && m?.status === 'running'
      put(hands ? { ...runs(mine(), m), held: true } : finish(mine(), m, rental.then === 'delete' ? 'delete' : 'stop', plan.missing ?? []), 'ended')
      return 3
    }

    if (stopped()) {
      if (!open()) return 3
      if (plan.stop === 'error') return error('rental-left', 'vast.ai did not stop the machine.')
      const m = mine().instance === null ? await search(mine().label) : machine()
      if (!m && mine().instance === null) {
        put({ ...mine(), state: 'unclear' })
        return error('rental-unclear', 'It is not known whether the machine was rented.')
      }
      return letGo(m)
    }

    const lines = join(out, 'items.jsonl')
    if (!existsSync(lines)) writeFileSync(lines, '')
    const items = readFileSync(lines, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l) as { id: string })
    // (each caption belongs to a picture of the step before)
    const given = kind === 'caption' ? read<{ items: { id: string; state: string }[] }>(join(ask.input!.folder, 'result.json')).items.filter((i) => i.state === 'done').map((i) => i.id) : null
    const left = (given ?? []).filter((id) => ask.input!.leaveOut.includes(id))
    const ids = given ? given.filter((id) => !left.includes(id)) : ['0001', '0002']
    const all = (): boolean => items.length === ids.length

    if (!open() && !all()) {
      if (job?.rentals.some((r) => r.held)) return error('failed', 'Its machine is still held.')
      if (rental.use !== undefined) {
        // The machine the training left: taken over before anything is done to it.
        const from = read<JobFile>(join(ask.input!.folder, 'job.json')).rentals.find((r) => r.key === rental.use)
        const m = from && vast.find(from.label)
        if (!from || m?.status !== 'running') return error('job-lost', 'The machine of the training does not run any more.')
        const { held: _, ...r } = from
        save({ key: KEY(), state: 'started', programs: [], rentals: [r as Rental] })
        say('rental', { ...r })
      } else {
        const price = plan.price ?? 0.7
        const most = price * (rental.hours + 0.5) + rental.mostTraffic
        if (price > rental.pricePerHour) return error('no-offer', 'No machine for this price.')
        if (most > rental.mostCost + 1e-6) return error('over-limit', 'It does not fit the limit.')
        const key = KEY()
        const r: Rental = {
          key, label: `${mark}${key.slice(-8)}`, state: 'asked', instance: null, gpu: 'RTX 4090', pricePerHour: price, diskPerDay: 0.5,
          mostTraffic: rental.mostTraffic, startedAt: now(), timerEndsAt: null
        }
        const old = job?.rentals ?? []
        save({ key, state: 'asked', programs: [], rentals: old })
        put(r)
        if (plan.crash === 'asked') return 1
        await host.sleep(100)
        if (plan.answer !== 'lost') vast.rent(r.label, key, price, (rental.hours + 0.5) * HOUR)
        if (plan.crash === 'sent') return 1
        await host.sleep(100)
      }
    }
    if (open()) {
      let m = mine().instance === null ? await search(mine().label) : machine()
      if (!m && mine().instance === null) {
        put({ ...mine(), state: 'unclear' })
        return error('rental-unclear', 'It is not known whether the machine was rented.')
      }
      if (!m) {
        put(dead(mine(), 'deleted'), 'ended')
        return error('job-lost', 'The machine is gone.')
      }
      if (mine().state !== 'running') {
        put({ ...mine(), state: 'starting', instance: m.id }, 'started')
        await host.sleep(1000)
        put(runs(mine(), m))
      }
      if (plan.badJob) {
        writeFileSync(file, '{')
        return 1
      }
      if (plan.crash === 'running') return 1
      if (kind !== 'lora-test') m.workEnds ??= now() + (plan.longMs ?? 60_000)
      const through = kind !== 'lora-test' ? m.workEnds! : now() + (plan.longMs ?? 0)
      for (;;) {
        m = machine()
        if (!m) {
          put(dead(mine(), 'deleted'), 'ended')
          return error('job-lost', 'The machine is gone.')
        }
        if (stopped()) {
          if (plan.stop === 'error') return error('rental-left', 'vast.ai did not stop the machine.')
          await host.sleep(plan.slowStop ?? 0)
          return letGo(machine())
        }
        if (host.inputClosed()) return 3
        if (m.status !== 'running') {
          put(finish(mine(), m, 'stop', []), 'ended')
          return error('failed', 'The time of the machine is over.')
        }
        if (through <= now()) break
        say('progress', { text: kind === 'train' ? 'Training' : kind === 'caption' ? 'Captioning' : 'Testing' })
        await host.sleep(2000)
      }
      for (const id of ids.slice(items.length)) {
        await host.sleep(1000)
        const text = `${kind} ${id}`
        const caption = given && { file: `${id}.txt`, sha256: write(out, `${id}.txt`, `a caption for ${id}`), problems: [] }
        const item = { id, state: 'done', file: `${id}.png`, sha256: write(out, `${id}.png`, text), from: caption ? id : null, ...(caption ? { caption } : kind === 'train' ? {} : { save: '0001', strength: 1, prompt: 'a portrait' }) }
        appendFileSync(lines, `${JSON.stringify(item)}\n`)
        host.made(out, id)
        items.push(item)
      }
      if (plan.crash === 'mid') return 1
      if (rental.then === 'hold') put({ ...runs(mine(), m), held: true }, 'ended')
      else {
        const missing = rental.then === 'delete' ? (plan.missing ?? []) : []
        put(finish(mine(), m, rental.then, missing), 'ended')
        if (missing.length) return error('files-missing', `Not on this PC: ${missing.join(', ')}.`)
      }
      if (plan.crash === 'late') return 1
    }
    const every = [...items, ...left.map((id) => ({ id, state: 'left-out', from: id, reason: 'left out by you' }))]
    write(out, 'result.json', JSON.stringify({ contract: 1, kind, version: '1.0.0', items: every, summary: kind === 'train' ? { best: '0001' } : given ? {} : { best: null } }))
    say('done')
    return 0
  } finally {
    host.unlock(out)
  }
}
