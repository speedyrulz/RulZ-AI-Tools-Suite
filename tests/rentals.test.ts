// The Rentals page's main-process side (src/main/rentals.ts). Nothing real: the vast.ai client, the key, the machine
// lists, the clock (Vitest's) and the window are all stand-ins; no file and no host is reachable from here.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { IDLE_MS, moneyWarningOn, type DestroyAsk, type DestroyResult, type RentalsState, type RentalView } from '@shared/rentals'
import { CONFIRM_MS, idleNote, POLL_MS, PROOF_MS, Rentals, type IdleNote, type MachineMarks, type RentalsDeps } from '../src/main/rentals'
import { labelHash, parseInstance, VastApi, VastApiError, type DestroyReply, type VastInstance } from '../src/main/vastApi'
import { MachineListError } from '../src/main/vastMachines'

const KEY = 'FaKe-vast-key-Zq9x8w7v6u5t4s3r'
const KEY2 = 'OtherFaKe-key-Yp1o2i3u4y5t6r7e'
const ENV_TOKEN = 'hf_FaKeEnvTokenNeverShown123'
const MIN = 60_000
const START = Date.parse('2026-12-14T12:00:00Z')

const inst = (over: Partial<VastInstance> = {}): VastInstance => ({
  id: 101,
  machineId: 555,
  label: 'rulz-trainer-0123abcd',
  status: 'running',
  billing: true,
  gpuName: 'RTX 4090',
  numGpus: 1,
  dollarsPerHour: 0.5,
  storagePerHour: 0.01,
  startedAt: START - 2 * 60 * MIN,
  gpuUtil: 90,
  ...over,
  labelHash: over.labelHash ?? labelHash(over.label ?? 'rulz-trainer-0123abcd')
})

/** A promise to settle by hand. */
function later<T>() {
  let resolve!: (v: T) => void
  let reject!: (e: unknown) => void
  const promise = new Promise<T>((a, b) => {
    resolve = a
    reject = b
  })
  return { promise, resolve, reject }
}

const timers = { set: (fn: () => void, ms: number) => setTimeout(fn, ms), clear: (h: unknown) => clearTimeout(h as NodeJS.Timeout) }

/** The world around a Rentals: what each call answers (a test replaces the functions), and what was asked and told. */
class World {
  key: string | null = KEY
  instances: VastInstance[] = [inst()]
  marks: MachineMarks = { ignored: [], favorites: [], error: null }
  tray = true
  warn = true
  money = false
  note: string | null = null
  noteFails = false
  /** Kept apart from `calls`, which the list tests compare whole. */
  creditCalls: string[] = []
  credit: (key: string) => Promise<number | null> = async () => null
  calls: string[] = []
  states: RentalsState[] = []
  notes: IdleNote[] = []
  list: (key: string) => Promise<VastInstance[]> = async () => this.instances
  show: (key: string, id: number) => Promise<VastInstance | null> = async (_key, id) => this.instances.find((i) => i.id === id) ?? null
  destroy: (key: string, id: number) => Promise<DestroyReply> = async (_key, id) => {
    this.instances = this.instances.filter((i) => i.id !== id)
    return { kind: 'accepted' }
  }
  count(name: string): number {
    return this.calls.filter((c) => c.startsWith(name)).length
  }
}

let made: Rentals[]

function setup(over: Partial<RentalsDeps> = {}): { w: World; rentals: Rentals } {
  const w = new World()
  const rentals = new Rentals({
    api: {
      list: (key) => (w.calls.push(`list ${key}`), w.list(key)),
      credit: (key) => (w.creditCalls.push(key), w.credit(key)),
      show: (key, id) => (w.calls.push(`show ${id} ${key}`), w.show(key, id)),
      destroy: (key, id) => (w.calls.push(`destroy ${id} ${key}`), w.destroy(key, id))
    },
    readKey: async () => w.key,
    readMachines: async () => w.marks,
    setIgnored: async () => undefined,
    ignoreOff: false,
    now: () => Date.now(),
    timers,
    emit: (s) => void w.states.push(s),
    notify: (n) => void w.notes.push(n),
    background: false,
    trayOn: () => w.tray,
    warnIdle: () => w.warn,
    warnMoney: () => w.money,
    readNote: async () => w.note,
    writeNote: async (text) => {
      if (w.noteFails) throw new Error('EACCES')
      w.note = text
    },
    ...over
  })
  made.push(rentals)
  return { w, rentals }
}

const fails = (kind: VastApiError['kind']) => async (): Promise<never> => {
  throw new VastApiError(kind)
}

/** Opens the page in a visible window. */
async function open(rentals: Rentals): Promise<void> {
  rentals.setVisible(true)
  rentals.watch(true)
  await vi.advanceTimersByTimeAsync(0)
}

function only(rentals: Rentals): RentalView {
  const list = rentals.state().rentals
  expect(list).toHaveLength(1)
  return list![0]
}

async function ask(rentals: Rentals, id = 101): Promise<DestroyAsk> {
  const r = await rentals.prepareDestroy(id)
  if (!r.ok) throw new Error(`not asked: ${r.message}`)
  return r.value
}

/** Runs a destroy to its end (two minutes pass). */
async function finish(p: Promise<DestroyResult>): Promise<DestroyResult> {
  await vi.advanceTimersByTimeAsync(2 * MIN)
  return p
}

beforeEach(() => {
  made = []
  vi.useFakeTimers({ now: START })
})
afterEach(() => {
  for (const r of made) r.dispose()
  vi.useRealTimers()
})

describe('the list', () => {
  it('shows the instances with app, cost up to now and marks', async () => {
    const { w, rentals } = setup()
    w.marks = { ignored: [555], favorites: [555, 556], error: 'list trouble' }
    w.instances = [inst(), inst({ id: 102, machineId: 556, label: 'mine' }), inst({ id: 103, machineId: 0, startedAt: null })]
    const s = await rentals.refresh()
    expect(s).toMatchObject({ at: START, loading: false, problem: null, message: null, listError: 'list trouble' })
    expect(s.rentals!.map((r) => [r.id, r.app, r.mark, r.costUpTo])).toEqual([
      [101, 'rulz-trainer', 'ignored', 1],
      [102, null, 'favorite', 1],
      [103, 'rulz-trainer', null, null]
    ])
  })

  it('the cost is never below 0, and unknown without a price', async () => {
    const { w, rentals } = setup()
    w.instances = [inst({ startedAt: START + MIN })]
    expect((await rentals.refresh()).rentals![0].costUpTo).toBe(0)
    w.instances = [inst({ dollarsPerHour: null })]
    expect((await rentals.refresh()).rentals![0]).toMatchObject({ dollarsPerHour: null, costUpTo: null })
  })

  it('seq rises with every state', async () => {
    const { w, rentals } = setup()
    await rentals.refresh()
    await rentals.refresh()
    const seqs = w.states.map((s) => s.seq)
    expect(seqs.length).toBeGreaterThan(3)
    for (let i = 1; i < seqs.length; i++) expect(seqs[i]).toBeGreaterThan(seqs[i - 1])
    expect(rentals.state().seq).toBe(seqs.at(-1))
  })

  it('one read at a time: a refresh and opening the page join it', async () => {
    const { w, rentals } = setup()
    const l = later<VastInstance[]>()
    w.list = () => l.promise
    const a = rentals.refresh()
    const b = rentals.refresh()
    await open(rentals)
    expect(rentals.state().loading).toBe(true)
    l.resolve([inst()])
    expect((await a).rentals).toHaveLength(1)
    expect((await b).rentals).toHaveLength(1)
    expect(w.count('list')).toBe(1)
  })

  it('without a key asks vast.ai nothing', async () => {
    const { w, rentals } = setup({ background: true })
    w.key = null
    await open(rentals)
    await rentals.refresh()
    expect((await rentals.prepareDestroy(101)).ok).toBe(false)
    await vi.advanceTimersByTimeAsync(30 * MIN)
    expect(rentals.state()).toMatchObject({ problem: 'no-key', rentals: null, at: null, loading: false })
    expect(w.calls).toEqual([])
  })

  it('unreachable keeps the last list and its time; auth and no key clear it', async () => {
    const { w, rentals } = setup()
    await rentals.refresh()
    await vi.advanceTimersByTimeAsync(MIN)
    const good = w.list
    for (const kind of ['network', 'timeout', 'server', 'unreadable', 'rate', 'no'] as const) {
      w.list = fails(kind)
      const s = await rentals.refresh()
      expect(s).toMatchObject({ problem: 'unreachable', at: START, loading: false })
      expect(s.rentals).toHaveLength(1)
    }
    w.list = fails('auth')
    expect(await rentals.refresh()).toMatchObject({ problem: 'auth', rentals: null, at: null })
    w.list = good
    expect(await rentals.refresh()).toMatchObject({ problem: null, message: null })
    w.key = null
    expect(await rentals.refresh()).toMatchObject({ problem: 'no-key', rentals: null, at: null })
  })

  it('a key that could not be read keeps the list and asks nothing', async () => {
    let broken = false
    const { w, rentals } = setup({
      readKey: async () => {
        if (broken) throw new Error(`EACCES ${KEY}`)
        return KEY
      }
    })
    await rentals.refresh()
    broken = true
    const s = await rentals.refresh()
    expect(s.problem).toBe('unreachable')
    expect(s.rentals).toHaveLength(1)
    expect(w.count('list')).toBe(1)
    expect(JSON.stringify(w.states)).not.toContain(KEY)
  })

  it("another key drops the old account's list at once, also when the new read fails", async () => {
    const { w, rentals } = setup()
    await rentals.refresh()
    w.key = KEY2
    const l = later<VastInstance[]>()
    w.list = () => l.promise
    const p = rentals.refresh()
    await vi.advanceTimersByTimeAsync(0)
    expect(rentals.state()).toMatchObject({ rentals: null, at: null, loading: true })
    l.reject(new VastApiError('network'))
    expect(await p).toMatchObject({ rentals: null, problem: 'unreachable' })
  })

  it('keeps no key in memory between reads', async () => {
    const { rentals } = setup()
    await rentals.refresh()
    await ask(rentals)
    const seen = new Set<unknown>()
    const holds = (v: unknown): boolean => {
      if (typeof v === 'string') return v.includes(KEY)
      if (!v || typeof v !== 'object' || seen.has(v)) return false
      seen.add(v)
      if (v instanceof Map || v instanceof Set) return [...v.values()].some(holds)
      // (deps is this test's own world, which of course holds it)
      return Object.entries(v).some(([name, x]) => name !== 'deps' && holds(x))
    }
    expect(holds(rentals)).toBe(false)
    expect(holds({ a: new Map([[1, { k: KEY }]]) })).toBe(true)
  })
})

describe('when it reads by itself', () => {
  it('reads when the page opens, then 5 minutes after each read ended', async () => {
    const { w, rentals } = setup()
    await open(rentals)
    expect(w.count('list')).toBe(1)
    w.list = async () => {
      await new Promise((r) => setTimeout(r, 30_000))
      return w.instances
    }
    await vi.advanceTimersByTimeAsync(POLL_MS)
    expect(w.count('list')).toBe(2)
    // (that read took 30 s: the next comes 5 minutes after its end)
    await vi.advanceTimersByTimeAsync(POLL_MS + 29_000)
    expect(w.count('list')).toBe(2)
    await vi.advanceTimersByTimeAsync(1_000)
    expect(w.count('list')).toBe(3)
  })

  it('stops when the page is left', async () => {
    const { w, rentals } = setup()
    await open(rentals)
    rentals.watch(false)
    await vi.advanceTimersByTimeAsync(60 * MIN)
    expect(w.count('list')).toBe(1)
  })

  it('stops while the window is hidden and goes on when it shows again', async () => {
    const { w, rentals } = setup()
    await open(rentals)
    await vi.advanceTimersByTimeAsync(MIN)
    rentals.setVisible(false)
    rentals.setVisible(true)
    await vi.advanceTimersByTimeAsync(0)
    expect(w.count('list')).toBe(1)
    await vi.advanceTimersByTimeAsync(4 * MIN)
    expect(w.count('list')).toBe(2)
    rentals.setVisible(false)
    await vi.advanceTimersByTimeAsync(60 * MIN)
    expect(w.count('list')).toBe(2)
    rentals.setVisible(true)
    await vi.advanceTimersByTimeAsync(0)
    expect(w.count('list')).toBe(3)
  })

  it('does not read for a page in a hidden window', async () => {
    const { w, rentals } = setup()
    rentals.watch(true)
    await vi.advanceTimersByTimeAsync(60 * MIN)
    expect(w.calls).toEqual([])
  })

  it('in the background every 5 minutes, when all conditions hold', async () => {
    const { w, rentals } = setup({ background: true })
    rentals.settingsChanged()
    await vi.advanceTimersByTimeAsync(0)
    expect(w.calls).toEqual([])
    await vi.advanceTimersByTimeAsync(3 * POLL_MS)
    expect(w.count('list')).toBe(3)
  })

  it('never in the background when one condition is off', async () => {
    for (const off of ['background', 'tray', 'warn', 'key'] as const) {
      const { w, rentals } = setup({ background: off !== 'background' })
      if (off === 'tray') w.tray = false
      if (off === 'warn') w.warn = false
      if (off === 'key') w.key = null
      rentals.settingsChanged()
      await vi.advanceTimersByTimeAsync(60 * MIN)
      expect(w.calls, off).toEqual([])
    }
  })

  it('a setting turned off stops it, also without being told; turned on starts it', async () => {
    const { w, rentals } = setup({ background: true })
    rentals.settingsChanged()
    await vi.advanceTimersByTimeAsync(POLL_MS)
    expect(w.count('list')).toBe(1)
    w.warn = false
    await vi.advanceTimersByTimeAsync(60 * MIN)
    expect(w.count('list')).toBe(1)
    w.warn = true
    rentals.settingsChanged()
    await vi.advanceTimersByTimeAsync(0)
    expect(w.count('list')).toBe(2)
  })

  it('a refused key is not tried again in the background until it is another one; the page still tries', async () => {
    const { w, rentals } = setup({ background: true })
    const good = w.list
    w.list = fails('auth')
    rentals.settingsChanged()
    await vi.advanceTimersByTimeAsync(60 * MIN)
    expect(w.count('list')).toBe(1)
    await rentals.refresh()
    expect(w.count('list')).toBe(2)
    await vi.advanceTimersByTimeAsync(60 * MIN)
    expect(w.count('list')).toBe(2)
    w.key = KEY2
    w.list = good
    await vi.advanceTimersByTimeAsync(POLL_MS)
    expect(w.count(`list ${KEY2}`)).toBe(1)
    expect(rentals.state().problem).toBeNull()
  })

  it('a key saved or cleared in Settings clears everything at once, watched or not', async () => {
    for (const watched of [true, false]) {
      const { w, rentals } = setup()
      if (watched) await open(rentals)
      else await rentals.refresh()
      w.destroy = async () => ({ kind: 'accepted' })
      await finish(rentals.destroy((await ask(rentals)).confirmId))
      expect(rentals.state()).toMatchObject({ rentals: [{ id: 101 }], lastDestroy: { id: 101 } })
      w.key = null
      rentals.keyChanged()
      // (in the same moment, before anything is read)
      expect(rentals.state(), String(watched)).toMatchObject({ rentals: null, at: null, problem: null, lastDestroy: null })
      await vi.advanceTimersByTimeAsync(0)
      expect(rentals.state()).toMatchObject({ rentals: null, problem: watched ? 'no-key' : null, loading: false })
      rentals.dispose()
    }
  })

  it('a late answer of the old key is never shown and never notifies, also when the same key comes back', async () => {
    for (const watched of [true, false]) {
      for (const answer of ['list', 'auth', 'network'] as const) {
        const { w, rentals } = setup({ background: true })
        w.instances = [inst({ gpuUtil: 1 })]
        // One reading short of a notification.
        for (let i = 0; i < 3; i++) {
          await rentals.refresh()
          vi.setSystemTime(Date.now() + 10 * MIN)
        }
        const slow = later<VastInstance[]>()
        w.list = () => slow.promise
        if (watched) {
          rentals.setVisible(true)
          rentals.watch(true)
        }
        const p = rentals.refresh()
        await vi.advanceTimersByTimeAsync(0)
        expect(w.count('list')).toBe(4)
        w.list = async () => [inst({ id: 202, gpuUtil: 90 })]
        rentals.keyChanged()
        w.states.length = 0
        await vi.advanceTimersByTimeAsync(0)
        // The next read (the page's, or the background's, which is due) does not wait for the old answer.
        expect(rentals.state()).toMatchObject({ rentals: [{ id: 202 }], problem: null })
        if (answer === 'list') slow.resolve([inst({ gpuUtil: 1 })])
        else slow.reject(new VastApiError(answer))
        await p
        await vi.advanceTimersByTimeAsync(0)
        expect(w.notes).toEqual([])
        expect(w.states.filter((s) => s.rentals?.some((r) => r.id === 101) || s.problem)).toEqual([])
        expect(rentals.state()).toMatchObject({ rentals: [{ id: 202 }], problem: null, loading: false })
        // (a refusal of the old key does not stop the background for the new one)
        const before = w.count('list')
        rentals.watch(false)
        await vi.advanceTimersByTimeAsync(2 * POLL_MS)
        expect(w.count('list')).toBe(before + 2)
        rentals.dispose()
      }
    }
  })

  it('a late answer of the old key is dropped also when nothing is read after it', async () => {
    const { w, rentals } = setup()
    const slow = later<VastInstance[]>()
    w.list = () => slow.promise
    const p = rentals.refresh()
    await vi.advanceTimersByTimeAsync(0)
    rentals.keyChanged()
    slow.resolve([inst()])
    await p
    expect(w.count('list')).toBe(1)
    expect(rentals.state()).toMatchObject({ rentals: null, at: null, loading: false, problem: null })
  })

  it('a key changed by another program while the list is read: the old answer is not shown', async () => {
    const { w, rentals } = setup()
    const slow = later<VastInstance[]>()
    w.list = () => slow.promise
    await open(rentals)
    w.key = KEY2
    w.list = async () => [inst({ id: 202 })]
    slow.resolve([inst()])
    await vi.advanceTimersByTimeAsync(0)
    expect(w.states.filter((s) => s.rentals?.some((r) => r.id === 101))).toEqual([])
    expect(rentals.state()).toMatchObject({ rentals: [{ id: 202 }], loading: false })
    expect(w.calls).toEqual([`list ${KEY}`, `list ${KEY2}`])
  })

  it('a question whose instance was read with the old key is not asked', async () => {
    const { w, rentals } = setup()
    const slow = later<VastInstance | null>()
    w.show = () => slow.promise
    const p = rentals.prepareDestroy(101)
    await vi.advanceTimersByTimeAsync(0)
    w.key = KEY2
    rentals.keyChanged()
    slow.resolve(inst())
    expect((await p).ok).toBe(false)
  })

  it('a changed key is read for the open page only', async () => {
    const { w, rentals } = setup()
    rentals.keyChanged()
    await vi.advanceTimersByTimeAsync(0)
    expect(w.calls).toEqual([])
    await open(rentals)
    w.key = KEY2
    rentals.keyChanged()
    await vi.advanceTimersByTimeAsync(0)
    expect(w.calls).toEqual([`list ${KEY}`, `list ${KEY2}`])
  })

  it('nothing after dispose', async () => {
    const { w, rentals } = setup({ background: true })
    await open(rentals)
    const told = w.states.length
    rentals.dispose()
    expect(vi.getTimerCount()).toBe(0)
    await rentals.refresh()
    await vi.advanceTimersByTimeAsync(60 * MIN)
    expect(w.count('list')).toBe(1)
    expect(w.states).toHaveLength(told)
  })
})

describe('idle', () => {
  const idle = (over: Partial<VastInstance> = {}): VastInstance => inst({ gpuUtil: 1, ...over })

  it('idleSince is the start of the spell, after 30 minutes of readings', async () => {
    const { w, rentals } = setup({ background: true })
    w.instances = [idle()]
    await open(rentals)
    await vi.advanceTimersByTimeAsync(25 * MIN)
    expect(only(rentals).idleSince).toBeNull()
    expect(w.notes).toEqual([])
    await vi.advanceTimersByTimeAsync(5 * MIN)
    expect(only(rentals).idleSince).toBe(START)
    expect(w.notes).toHaveLength(1)
  })

  it('one notification per spell; a new spell gets its own', async () => {
    const { w, rentals } = setup({ background: true })
    w.instances = [idle()]
    await open(rentals)
    await vi.advanceTimersByTimeAsync(3 * 60 * MIN)
    expect(w.notes).toHaveLength(1)
    w.instances = [inst({ gpuUtil: 5 })]
    await vi.advanceTimersByTimeAsync(POLL_MS)
    expect(only(rentals).idleSince).toBeNull()
    w.instances = [idle()]
    await vi.advanceTimersByTimeAsync(POLL_MS)
    const again = Date.now()
    await vi.advanceTimersByTimeAsync(IDLE_MS)
    expect(only(rentals).idleSince).toBe(again)
    expect(w.notes).toHaveLength(2)
  })

  it('a busy, unknown or not running reading starts it over', async () => {
    for (const between of [{ gpuUtil: 5 }, { gpuUtil: null }, { status: 'loading' }, { status: 'exited' }] as Partial<VastInstance>[]) {
      const { w, rentals } = setup()
      w.instances = [idle()]
      await open(rentals)
      await vi.advanceTimersByTimeAsync(20 * MIN)
      w.instances = [idle(between)]
      await vi.advanceTimersByTimeAsync(POLL_MS)
      w.instances = [idle()]
      await vi.advanceTimersByTimeAsync(30 * MIN)
      expect(only(rentals).idleSince, JSON.stringify(between)).toBeNull()
      await vi.advanceTimersByTimeAsync(POLL_MS)
      expect(only(rentals).idleSince, JSON.stringify(between)).not.toBeNull()
      rentals.dispose()
    }
  })

  it('a gap of more than 12 minutes starts it over; 12 minutes do not', async () => {
    for (const [gap, kept] of [
      [12 * MIN, true],
      [12 * MIN + 1, false]
    ] as const) {
      const { w, rentals } = setup()
      w.instances = [idle()]
      const first = Date.now()
      await rentals.refresh()
      vi.setSystemTime(Date.now() + gap)
      const second = Date.now()
      await rentals.refresh()
      for (let i = 0; i < 4; i++) {
        vi.setSystemTime(Date.now() + 10 * MIN)
        await rentals.refresh()
      }
      expect(only(rentals).idleSince).toBe(kept ? first : second)
    }
  })

  it('hours asleep are not idle hours', async () => {
    const { w, rentals } = setup({ background: true })
    w.instances = [idle()]
    await rentals.refresh()
    vi.setSystemTime(Date.now() + 8 * 60 * MIN)
    await rentals.refresh()
    expect(only(rentals).idleSince).toBeNull()
    expect(w.notes).toEqual([])
  })

  it('failed reads are no readings', async () => {
    const { w, rentals } = setup()
    w.instances = [idle()]
    await open(rentals)
    await vi.advanceTimersByTimeAsync(10 * MIN)
    const good = w.list
    w.list = fails('network')
    await vi.advanceTimersByTimeAsync(10 * MIN)
    w.list = good
    await vi.advanceTimersByTimeAsync(15 * MIN)
    // (readings at 0, 5, 10, then 25 minutes: the spell begins again at 25)
    expect(only(rentals).idleSince).toBeNull()
    await vi.advanceTimersByTimeAsync(20 * MIN)
    expect(only(rentals).idleSince).toBe(START + 25 * MIN)
  })

  it("another key's account starts with no history", async () => {
    const { w, rentals } = setup()
    w.instances = [idle()]
    await open(rentals)
    await vi.advanceTimersByTimeAsync(25 * MIN)
    w.key = KEY2
    await vi.advanceTimersByTimeAsync(10 * MIN)
    expect(only(rentals).idleSince).toBeNull()
  })

  it('tells only with the tray and the warnings on, and then late rather than never', async () => {
    const { w, rentals } = setup({ background: true })
    w.instances = [idle()]
    w.tray = false
    await open(rentals)
    await vi.advanceTimersByTimeAsync(40 * MIN)
    expect(only(rentals).idleSince).toBe(START)
    w.tray = true
    w.warn = false
    await vi.advanceTimersByTimeAsync(POLL_MS)
    expect(w.notes).toEqual([])
    w.warn = true
    await vi.advanceTimersByTimeAsync(2 * POLL_MS)
    expect(w.notes).toHaveLength(1)
  })

  it('several at once are one notification', async () => {
    const { w, rentals } = setup({ background: true })
    w.instances = [idle(), idle({ id: 102, label: '', numGpus: 2 }), inst({ id: 103, label: 'busy-one' })]
    await open(rentals)
    await vi.advanceTimersByTimeAsync(30 * MIN)
    expect(w.notes).toEqual([
      {
        title: '2 vast.ai rentals may be idle',
        body:
          'RTX 4090, rulz-trainer-0123abcd, $0.50 per hour\n2x RTX 4090, instance 102, $0.50 per hour\n' +
          'GPU under 5% for 30 minutes: they may be idle, or downloading or uploading.'
      }
    ])
  })

  it('a long list is cut, and a notification that fails harms nothing', async () => {
    const many = Array.from({ length: 6 }, (_, i) => inst({ id: i + 1, label: `n${i + 1}` }))
    expect(idleNote(many).body).toContain('and 2 more')
    expect(idleNote(many).body).not.toContain('n5')
    let tried = 0
    const { w, rentals } = setup({
      background: true,
      notify: () => {
        tried++
        throw new Error('no toast')
      }
    })
    w.instances = [idle()]
    await open(rentals)
    await vi.advanceTimersByTimeAsync(35 * MIN)
    expect(tried).toBe(1)
    expect(rentals.state()).toMatchObject({ problem: null, loading: false })
  })

  it('a run that is not the installed launcher never notifies, with the tray and the warnings on', async () => {
    const { w, rentals } = setup({ background: false })
    w.instances = [idle()]
    await open(rentals)
    await vi.advanceTimersByTimeAsync(60 * MIN)
    expect(only(rentals).idleSince).toBe(START)
    expect(w.notes).toEqual([])
  })

  it('the lists read to prove a Destroy are readings too, while they still have the instance', async () => {
    const { w, rentals } = setup({ background: true })
    w.instances = [idle()]
    w.destroy = async () => ({ kind: 'accepted' })
    await rentals.refresh()
    const step = async (min: number): Promise<void> => {
      vi.setSystemTime(Date.now() + min * MIN)
      await rentals.refresh()
    }
    await step(10)
    await step(10)
    // Then only the looks of a Destroy read the list, from 11.5 minutes on. Without them the read after it would come
    // 12.5 minutes after the last one, which is too long a gap.
    vi.setSystemTime(Date.now() + 11.5 * MIN)
    w.show = async () => idle()
    const p = rentals.destroy((await ask(rentals)).confirmId)
    await vi.advanceTimersByTimeAsync(PROOF_MS - 1)
    expect(rentals.state().at).toBe(START + 31.5 * MIN + 58_000)
    await vi.advanceTimersByTimeAsync(1)
    expect((await p).outcome).toBe('unclear')
    expect(only(rentals).idleSince).toBe(START)
    expect(w.notes).toHaveLength(1)
  })

  it('an instance that is being destroyed is not told about as idle', async () => {
    const { w, rentals } = setup({ background: true })
    w.instances = [idle()]
    await open(rentals)
    await vi.advanceTimersByTimeAsync(29 * MIN + 30_000)
    w.destroy = async () => ({ kind: 'accepted' })
    const p = rentals.destroy((await ask(rentals)).confirmId)
    await vi.advanceTimersByTimeAsync(PROOF_MS - 1)
    expect(only(rentals).idleSince).toBe(START)
    expect(w.notes).toEqual([])
    await vi.advanceTimersByTimeAsync(1)
    expect((await p).outcome).toBe('unclear')
    expect(w.notes).toHaveLength(1)
  })
})

describe('the Destroy question', () => {
  it('shows the instance as it is now, with an id good for 2 minutes', async () => {
    const { w, rentals } = setup()
    await rentals.refresh()
    w.instances = [inst({ status: 'exited', billing: false })]
    const a = await ask(rentals)
    expect(a.rental).toMatchObject({ id: 101, status: 'exited', billing: false })
    expect(a.expiresAt).toBe(START + CONFIRM_MS)
    expect(a.confirmId).toMatch(/^[0-9a-f]{32}$/)
    expect(w.count('destroy')).toBe(0)
  })

  it('refuses what is no instance, is gone or cannot be read', async () => {
    const { w, rentals } = setup()
    for (const bad of [0, -1, 1.5, NaN, '101', null, undefined, {}]) expect((await rentals.prepareDestroy(bad)).ok).toBe(false)
    expect(w.calls).toEqual([])
    expect(await rentals.prepareDestroy(999)).toEqual({ ok: false, message: 'vast.ai no longer has this instance.' })
    w.show = fails('unreadable')
    expect((await rentals.prepareDestroy(101)).ok).toBe(false)
  })

  it('a 404 is "gone" only when a complete list says so too; no answer gives a confirm', async () => {
    const { w, rentals } = setup()
    await rentals.refresh()
    const show = w.show
    w.show = async () => null
    // The list still has it.
    expect(await rentals.prepareDestroy(101)).toEqual({
      ok: false,
      message: "vast.ai's answers about this instance do not agree. Check vast.ai."
    })
    const unsure = {
      ok: false,
      message: 'vast.ai answered that it has no such instance, but its list could not confirm that. Check vast.ai.'
    }
    const list = w.list
    for (const bad of [fails('network'), fails('unreadable')]) {
      w.list = bad
      expect(await rentals.prepareDestroy(101)).toEqual(unsure)
    }
    // A list that never comes is waited for a minute.
    w.list = () => new Promise<never>(() => undefined)
    const done: unknown[] = []
    void rentals.prepareDestroy(101).then((r) => done.push(r))
    await vi.advanceTimersByTimeAsync(PROOF_MS - 1)
    expect(done).toEqual([])
    await vi.advanceTimersByTimeAsync(1)
    expect(done).toEqual([unsure])
    w.list = list
    w.instances = []
    expect(await rentals.prepareDestroy(101)).toEqual({ ok: false, message: 'vast.ai no longer has this instance.' })
    expect(w.count('destroy')).toBe(0)
    w.instances = [inst()]
    w.show = show
  })

  it('no confirm when the key is another one, or cannot be read, after the answer', async () => {
    for (const answer of ['instance', '404', 'error'] as const) {
      for (const after of [KEY2, null, 'broken'] as const) {
        let broken = false
        const { w, rentals } = setup({
          readKey: async () => {
            if (broken) throw new Error('EACCES')
            return w.key
          }
        })
        await rentals.refresh()
        w.states.length = 0
        const shown = rentals.state()
        w.show = async () => {
          if (after === 'broken') broken = true
          else w.key = after
          if (answer === 'error') throw new VastApiError('network')
          return answer === '404' ? null : inst()
        }
        const name = `${answer}, ${after}`
        const r = await rentals.prepareDestroy(101)
        expect(r.ok, name).toBe(false)
        expect(JSON.stringify(r), name).not.toContain('rulz-trainer')
        if (answer === 'instance' && after !== 'broken') {
          expect(r).toEqual({ ok: false, message: 'The vast.ai API key was changed meanwhile. Ask again.' })
          // The old account's list goes as well.
          expect(rentals.state()).toMatchObject({ rentals: null, at: null })
        }
        // (a key that cannot be read is not another key: nothing is dropped for it)
        if (after === 'broken') expect(rentals.state().rentals, name).toEqual(shown.rentals)
      }
    }
  })

  it('a question on a row of another account is not asked: the list is read again first', async () => {
    const { w, rentals } = setup()
    await open(rentals)
    w.key = KEY2
    w.instances = [inst({ id: 202 })]
    expect((await rentals.prepareDestroy(101)).ok).toBe(false)
    expect(w.count('show')).toBe(0)
    await vi.advanceTimersByTimeAsync(0)
    expect(rentals.state()).toMatchObject({ rentals: [{ id: 202 }], loading: false })
    expect((await rentals.prepareDestroy(202)).ok).toBe(true)
  })

  it('a new question replaces the old one, also when the old answer comes late', async () => {
    const { w, rentals } = setup()
    const first = await ask(rentals)
    const second = await ask(rentals)
    expect(second.confirmId).not.toBe(first.confirmId)
    expect((await rentals.destroy(first.confirmId)).outcome).toBe('refused')
    const slow = later<VastInstance | null>()
    const good = w.show
    w.show = () => slow.promise
    const late = rentals.prepareDestroy(101)
    await vi.advanceTimersByTimeAsync(0)
    w.show = good
    const newest = await ask(rentals)
    slow.resolve(inst())
    expect((await late).ok).toBe(false)
    expect((await rentals.destroy(second.confirmId)).outcome).toBe('refused')
    expect(w.count('destroy')).toBe(0)
    expect((await finish(rentals.destroy(newest.confirmId))).outcome).toBe('destroyed')
  })
})

describe('destroy', () => {
  it('one DELETE, then destroyed once a complete list no longer has it', async () => {
    const { w, rentals } = setup()
    w.instances = [inst(), inst({ id: 102 })]
    await rentals.refresh()
    const p = rentals.destroy((await ask(rentals)).confirmId)
    await vi.advanceTimersByTimeAsync(2_999)
    expect(w.count('list')).toBe(1)
    await vi.advanceTimersByTimeAsync(1)
    expect((await p).outcome).toBe('destroyed')
    expect(w.calls.filter((c) => c.startsWith('destroy'))).toEqual([`destroy 101 ${KEY}`])
    expect(rentals.state().rentals!.map((r) => r.id)).toEqual([102])
  })

  it('a confirm id works once, also for two calls at the same time', async () => {
    const { w, rentals } = setup()
    const { confirmId } = await ask(rentals)
    const both = Promise.all([rentals.destroy(confirmId), rentals.destroy(confirmId)])
    await vi.advanceTimersByTimeAsync(2 * MIN)
    expect((await both).map((r) => r.outcome)).toEqual(['destroyed', 'refused'])
    expect((await rentals.destroy(confirmId)).outcome).toBe('refused')
    expect(w.count('destroy')).toBe(1)
  })

  it('a confirm id is used up by any outcome, also while its 2 minutes still run', async () => {
    const { w, rentals } = setup()
    w.destroy = async () => ({ kind: 'accepted' })
    const a = await ask(rentals)
    const p = rentals.destroy(a.confirmId)
    await vi.advanceTimersByTimeAsync(PROOF_MS)
    expect((await p).outcome).toBe('unclear')
    expect(Date.now()).toBeLessThan(a.expiresAt)
    expect((await rentals.destroy(a.confirmId)).outcome).toBe('refused')
    const b = await ask(rentals)
    w.show = fails('network')
    expect((await rentals.destroy(b.confirmId)).outcome).toBe('refused')
    w.show = async () => inst()
    expect((await rentals.destroy(b.confirmId)).outcome).toBe('refused')
    expect(w.count('destroy')).toBe(1)
  })

  it('an unknown or made-up confirm id does nothing', async () => {
    const { w, rentals } = setup()
    await ask(rentals)
    for (const bad of ['', 'x', null, undefined, 101, {}, ['a']]) expect((await rentals.destroy(bad)).outcome).toBe('refused')
    expect(w.count('destroy')).toBe(0)
  })

  it('an expired question is refused, also when it expires during the second look at the instance', async () => {
    const { w, rentals } = setup()
    const a = await ask(rentals)
    await vi.advanceTimersByTimeAsync(CONFIRM_MS)
    expect((await rentals.destroy(a.confirmId)).outcome).toBe('refused')
    expect(w.count('show')).toBe(1)

    const b = await ask(rentals)
    await vi.advanceTimersByTimeAsync(CONFIRM_MS - 1_000)
    w.show = async () => {
      await new Promise((r) => setTimeout(r, 2_000))
      return inst()
    }
    expect((await finish(rentals.destroy(b.confirmId))).outcome).toBe('refused')

    w.show = async () => inst()
    const c = await ask(rentals)
    vi.setSystemTime(Date.now() - 60 * MIN)
    expect((await rentals.destroy(c.confirmId)).outcome).toBe('refused')
    expect(w.count('destroy')).toBe(0)
  })

  it('is refused with another key or none, before anything is asked', async () => {
    for (const key of [KEY2, null]) {
      const { w, rentals } = setup()
      const { confirmId } = await ask(rentals)
      const shows = w.count('show')
      w.key = key
      expect((await rentals.destroy(confirmId)).outcome).toBe('refused')
      expect(w.count('show')).toBe(shows)
      expect(w.count('destroy')).toBe(0)
      // The other account's instance is not shown as the last outcome.
      expect(w.states.filter((s) => s.lastDestroy)).toEqual([])
    }
  })

  it('a confirm ends with its key: saved, cleared or changed by another program, also when the old key comes back', async () => {
    const changes: Array<[string, (w: World, r: Rentals) => Promise<unknown>]> = [
      ['saved again', async (_w, r) => r.keyChanged()],
      ['seen by a read of the list', async (w, r) => ((w.key = KEY2), r.refresh())],
      ['seen by another question', async (w, r) => ((w.key = KEY2), r.prepareDestroy(102))]
    ]
    for (const [name, change] of changes) {
      const { w, rentals } = setup()
      w.instances = [inst(), inst({ id: 102 })]
      await rentals.refresh()
      const { confirmId } = await ask(rentals)
      await change(w, rentals)
      w.key = KEY
      const shows = w.count('show')
      const r = await rentals.destroy(confirmId)
      expect(r.outcome, name).toBe('refused')
      expect(r.message).toContain('Nothing was sent')
      expect(w.count('show'), name).toBe(shows)
      expect(w.count('destroy')).toBe(0)
      expect(w.states.filter((s) => s.lastDestroy), name).toEqual([])
    }
  })

  it('a key another program changed at any moment of a Destroy keeps the old instance out of the last outcome', async () => {
    for (const when of ['show', 'show fails', 'DELETE', 'DELETE refused', 'proof'] as const) {
      const { w, rentals } = setup()
      await rentals.refresh()
      const { confirmId } = await ask(rentals)
      if (when.startsWith('show'))
        w.show = async () => {
          w.key = KEY2
          if (when === 'show fails') throw new VastApiError('network')
          return inst()
        }
      w.destroy = async () => {
        if (when.startsWith('DELETE')) w.key = KEY2
        return when === 'DELETE refused' ? { kind: 'refused', reason: 'no' } : { kind: 'accepted' }
      }
      if (when === 'proof')
        w.list = async () => {
          w.key = KEY2
          return []
        }
      const r = await finish(rentals.destroy(confirmId))
      expect(r.outcome, when).toBe(when.startsWith('show') || when === 'DELETE refused' ? 'refused' : 'unclear')
      expect(w.states.filter((s) => s.lastDestroy), when).toEqual([])
      expect(rentals.state().destroying).toEqual([])
    }
  })

  it('refuses a new Destroy and a new question once the launcher is closing; one under way goes on', async () => {
    const { w, rentals } = setup()
    w.instances = [inst(), inst({ id: 102 }), inst({ id: 103 })]
    const running = rentals.destroy((await ask(rentals, 101)).confirmId)
    const waiting = await ask(rentals, 102)
    const slow = later<VastInstance | null>()
    const show = w.show
    w.show = (key, id) => (id === 103 ? slow.promise : show(key, id))
    const pending = rentals.prepareDestroy(103)
    await vi.advanceTimersByTimeAsync(0)
    rentals.close()
    const before = w.calls.length
    const run = rentals.destroyRunning()
    const r = rentals.destroy(waiting.confirmId)
    // (never counted as running, so the quit is not asked about it)
    expect(rentals.destroyRunning()).toBe(run)
    expect(await r).toEqual({ outcome: 'refused', message: 'The launcher is closing. Nothing was sent: the instance was not destroyed.' })
    expect(await rentals.prepareDestroy(102)).toEqual({ ok: false, message: 'The launcher is closing.' })
    expect(w.calls).toHaveLength(before)
    slow.resolve(inst({ id: 103 }))
    expect(await pending).toEqual({ ok: false, message: 'The launcher is closing.' })
    expect((await finish(running)).outcome).toBe('destroyed')
    expect(w.calls.filter((c) => c.startsWith('destroy'))).toEqual([`destroy 101 ${KEY}`])
  })

  it('is refused when the key changes while the instance is read again, right before the DELETE', async () => {
    for (const key of [KEY2, null]) {
      const { w, rentals } = setup()
      const { confirmId } = await ask(rentals)
      w.show = async () => {
        w.key = key
        return inst()
      }
      const r = await rentals.destroy(confirmId)
      expect(r.outcome).toBe('refused')
      expect(r.message).toContain('Nothing was sent')
      expect(w.count('destroy')).toBe(0)
    }
  })

  it('the key is read as the last thing before the DELETE, and nothing else is awaited in between', async () => {
    const order: string[] = []
    const { w, rentals } = setup({
      readKey: async () => {
        order.push('key')
        // Everything that waits for a moment gets its turn right after this answer.
        void Promise.resolve().then(() => Promise.resolve()).then(() => setTimeout(() => order.push('later'), 0))
        return KEY
      }
    })
    const { confirmId } = await ask(rentals)
    await vi.advanceTimersByTimeAsync(0)
    order.length = 0
    w.show = async () => (order.push('show'), inst())
    w.destroy = async () => (order.push('DELETE'), { kind: 'refused', reason: 'no' })
    await rentals.destroy(confirmId)
    expect(order.slice(0, 4)).toEqual(['key', 'show', 'key', 'DELETE'])
  })

  it('compares the label exactly as vast.ai sent it, and shows or tells only the cleaned one', async () => {
    const long = 'x'.repeat(120)
    const raw: Array<[unknown, unknown]> = [
      ['mine', ' mine'],
      ['mine', 'mine\n'],
      ['a b', 'a\tb'],
      [`${long}1`, `${long}2`],
      ['', null]
    ]
    for (const [was, is] of raw) {
      const rows = [was, is].map((label) => parseInstance({ id: 101, machine_id: 555, label, actual_status: 'running', start_date: 1_765_000_000 })!)
      expect(rows[0].label).toBe(rows[1].label)
      const { w, rentals } = setup()
      w.instances = [rows[0]]
      const a = await ask(rentals)
      expect(a.rental).not.toHaveProperty('labelHash')
      w.instances = [rows[1]]
      expect((await rentals.destroy(a.confirmId)).outcome, JSON.stringify([was, is])).toBe('refused')
      expect(w.count('destroy')).toBe(0)
      await rentals.refresh()
      const all = JSON.stringify([a, w.states])
      expect(all).not.toContain(rows[0].labelHash)
      expect(all).not.toContain(rows[1].labelHash)
      // The same label still goes through.
      w.instances = [rows[0]]
      expect((await finish(rentals.destroy((await ask(rentals)).confirmId))).outcome).toBe('destroyed')
    }
  })

  it('is refused when the instance is not the one shown any more', async () => {
    const { w, rentals } = setup()
    for (const change of [{ machineId: 556 }, { label: 'renamed' }, { startedAt: START }, { startedAt: null }] as Partial<VastInstance>[]) {
      w.instances = [inst()]
      const { confirmId } = await ask(rentals)
      w.instances = [inst(change)]
      expect((await rentals.destroy(confirmId)).outcome, JSON.stringify(change)).toBe('refused')
    }
    expect(w.count('destroy')).toBe(0)
  })

  it('an instance that cannot be read again is refused, nothing sent', async () => {
    const { w, rentals } = setup()
    const good = w.show
    for (const kind of ['unreadable', 'network', 'timeout', 'server', 'auth', 'rate'] as const) {
      w.show = good
      const { confirmId } = await ask(rentals)
      w.show = fails(kind)
      const r = await rentals.destroy(confirmId)
      expect(r.outcome).toBe('refused')
      expect(r.message).toContain('Nothing was sent')
    }
    expect(w.count('destroy')).toBe(0)
  })

  it('a 404 just before counts as already gone, unless the list still has it', async () => {
    const { w, rentals } = setup()
    const a = await ask(rentals)
    w.instances = []
    const gone = await rentals.destroy(a.confirmId)
    expect(gone.outcome).toBe('destroyed')
    expect(gone.message).toContain('already gone')
    w.instances = [inst()]
    const b = await ask(rentals)
    w.show = async () => null
    expect((await rentals.destroy(b.confirmId)).outcome).toBe('refused')
    expect(w.count('destroy')).toBe(0)
  })

  it('a 404 just before that the list cannot confirm is unclear: nothing was sent, check vast.ai', async () => {
    for (const list of [fails('network'), fails('unreadable'), () => new Promise<never>(() => undefined)]) {
      const { w, rentals } = setup()
      const { confirmId } = await ask(rentals)
      w.show = async () => null
      w.list = list
      const done: DestroyResult[] = []
      void rentals.destroy(confirmId).then((r) => done.push(r))
      await vi.advanceTimersByTimeAsync(PROOF_MS)
      expect(done.map((r) => r.outcome)).toEqual(['unclear'])
      expect(done[0].message).toContain('Nothing was sent')
      expect(done[0].message).toContain('Check vast.ai')
      expect(w.count('destroy')).toBe(0)
      rentals.dispose()
    }
    // Another key's list confirms nothing either.
    const { w, rentals } = setup()
    const { confirmId } = await ask(rentals)
    w.show = async () => {
      w.key = KEY2
      return null
    }
    w.list = async () => []
    expect((await rentals.destroy(confirmId)).outcome).toBe('unclear')
    expect(w.count('list')).toBe(0)
  })

  it('the state says what is being destroyed and how the last one ended', async () => {
    const { w, rentals } = setup()
    w.instances = [inst(), inst({ id: 102, label: '' })]
    await rentals.refresh()
    expect(rentals.state()).toMatchObject({ destroying: [], lastDestroy: null })
    expect(rentals.destroyRunning()).toBe(0)
    w.destroy = async () => ({ kind: 'accepted' })
    const a = rentals.destroy((await ask(rentals, 101)).confirmId)
    expect(rentals.state().destroying).toEqual([101])
    expect(rentals.destroyRunning()).toBe(1)
    const b = rentals.destroy((await ask(rentals, 102)).confirmId)
    expect(rentals.state().destroying).toEqual([101, 102])
    // (a higher number: a quit question that was about the first one only is asked again)
    expect(rentals.destroyRunning()).toBe(2)
    await vi.advanceTimersByTimeAsync(10_000)
    w.instances = [inst()]
    await vi.advanceTimersByTimeAsync(5_000)
    expect(rentals.state()).toMatchObject({
      destroying: [101],
      lastDestroy: { id: 102, label: '', result: await b, at: START + 13_000 }
    })
    const r = await finish(a)
    expect(r.outcome).toBe('unclear')
    expect(rentals.state()).toMatchObject({
      destroying: [],
      lastDestroy: { id: 101, label: 'rulz-trainer-0123abcd', result: r, at: START + PROOF_MS }
    })
    expect(rentals.destroyRunning()).toBe(0)
    // (it stays with later reads, and is on its way to the window with the state)
    await rentals.refresh()
    expect(rentals.state().lastDestroy?.id).toBe(101)
    expect(w.states.at(-1)?.lastDestroy?.id).toBe(101)
  })

  it('a refusal is kept as the outcome too, and frees the instance', async () => {
    const { w, rentals } = setup()
    const { confirmId } = await ask(rentals)
    w.show = fails('network')
    const r = await rentals.destroy(confirmId)
    expect(rentals.state()).toMatchObject({ destroying: [], lastDestroy: { id: 101, result: r } })
  })

  it('an outcome that comes after the key was changed goes to the caller only', async () => {
    const { w, rentals } = setup()
    await rentals.refresh()
    w.destroy = async () => ({ kind: 'accepted' })
    const p = rentals.destroy((await ask(rentals)).confirmId)
    await vi.advanceTimersByTimeAsync(5_000)
    w.key = KEY2
    rentals.keyChanged()
    expect(rentals.state().destroying).toEqual([101])
    expect((await finish(p)).outcome).toBe('unclear')
    expect(rentals.state()).toMatchObject({ destroying: [], lastDestroy: null })
  })

  it('a definite refusal is refused at once', async () => {
    const { w, rentals } = setup()
    for (const reason of ['auth', 'rate', 'no'] as const) {
      w.destroy = async () => ({ kind: 'refused', reason })
      const { confirmId } = await ask(rentals)
      const r = await rentals.destroy(confirmId)
      expect(r.outcome).toBe('refused')
      expect(r.message).toContain('still billed')
    }
    expect(w.count('destroy')).toBe(3)
  })

  it('every other answer is settled by the list: gone, or unclear after a minute', async () => {
    const { w, rentals } = setup()
    const replies: Array<() => Promise<DestroyReply>> = [
      async () => ({ kind: 'unknown' }),
      async () => ({ kind: 'gone' }),
      async () => ({ kind: 'accepted' }),
      async () => {
        throw new Error(KEY)
      }
    ]
    for (const reply of replies) {
      w.calls.length = 0
      w.instances = [inst()]
      w.destroy = reply
      const still = await finish(rentals.destroy((await ask(rentals)).confirmId))
      expect(still.outcome).toBe('unclear')
      expect(still.message).toContain('Check vast.ai')
      w.destroy = async () => {
        w.instances = []
        return reply()
      }
      expect((await finish(rentals.destroy((await ask(rentals)).confirmId))).outcome).toBe('destroyed')
      expect(w.count('destroy')).toBe(2)
    }
  })

  it('looks at 3 s, then every 5 s, for a minute, and says unclear then', async () => {
    const { w, rentals } = setup()
    w.destroy = async () => ({ kind: 'accepted' })
    const { confirmId } = await ask(rentals)
    const sent = Date.now()
    const at: number[] = []
    w.list = async () => {
      at.push((Date.now() - sent) / 1000)
      return w.instances
    }
    const done: DestroyResult[] = []
    void rentals.destroy(confirmId).then((r) => done.push(r))
    await vi.advanceTimersByTimeAsync(PROOF_MS - 1)
    expect(at).toEqual([3, 8, 13, 18, 23, 28, 33, 38, 43, 48, 53, 58])
    expect(done).toEqual([])
    await vi.advanceTimersByTimeAsync(1)
    expect(done.map((r) => r.outcome)).toEqual(['unclear'])
    // (one more read, for the page; no second DELETE, ever)
    await vi.advanceTimersByTimeAsync(60 * MIN)
    expect(at).toHaveLength(13)
    expect(w.count('destroy')).toBe(1)
  })

  it('a list that fails, cannot be read or never answers is never proof', async () => {
    const lists = [...(['network', 'unreadable', 'auth', 'rate', 'server'] as const).map(fails), () => new Promise<never>(() => undefined)]
    for (const list of lists) {
      const { w, rentals } = setup()
      const { confirmId } = await ask(rentals)
      w.list = list
      expect((await finish(rentals.destroy(confirmId))).outcome).toBe('unclear')
      expect(w.count('destroy')).toBe(1)
    }
  })

  it('failed looks do not end it: a later complete list proves it', async () => {
    const { w, rentals } = setup()
    const { confirmId } = await ask(rentals)
    let n = 0
    w.list = async () => {
      if (++n < 4) throw new VastApiError('network')
      return w.instances
    }
    expect((await finish(rentals.destroy(confirmId))).outcome).toBe('destroyed')
    expect(w.count('destroy')).toBe(1)
  })

  it("another key's list without the instance is not proof", async () => {
    const { w, rentals } = setup()
    w.destroy = async () => {
      w.key = KEY2
      return { kind: 'accepted' }
    }
    w.list = async (key) => (key === KEY2 ? [] : [inst()])
    expect((await finish(rentals.destroy((await ask(rentals)).confirmId))).outcome).toBe('unclear')
  })

  it('a list that a newer read has replaced is not proof: the next look decides', async () => {
    // The newer read still has the instance, in whichever order the two answers come, or fails.
    for (const order of ['look first', 'read first', 'read fails'] as const) {
      const { w, rentals } = setup()
      await rentals.refresh()
      w.destroy = async () => ({ kind: 'accepted' })
      const look = later<VastInstance[]>()
      const read = later<VastInstance[]>()
      const answers = [look, read]
      let more: VastInstance[] = [inst()]
      w.list = () => answers.shift()?.promise ?? Promise.resolve(more)
      const done: DestroyResult[] = []
      void rentals.destroy((await ask(rentals)).confirmId).then((r) => done.push(r))
      await vi.advanceTimersByTimeAsync(3_000)
      void rentals.refresh()
      await vi.advanceTimersByTimeAsync(0)
      expect(answers, order).toEqual([])
      if (order === 'look first') look.resolve([])
      await vi.advanceTimersByTimeAsync(100)
      expect(done, order).toEqual([])
      if (order === 'read fails') read.reject(new VastApiError('network'))
      else read.resolve([inst()])
      await vi.advanceTimersByTimeAsync(100)
      look.resolve([])
      await vi.advanceTimersByTimeAsync(100)
      expect(done, order).toEqual([])
      // It looks again, and only a list that nothing newer contradicts ends it.
      await vi.advanceTimersByTimeAsync(5_000)
      expect(done, order).toEqual([])
      more = []
      await vi.advanceTimersByTimeAsync(5_000)
      expect(done.map((r) => r.outcome), order).toEqual(['destroyed'])
      for (const s of w.states) if (s.lastDestroy?.result.outcome === 'destroyed') expect(s.rentals).toEqual([])
      expect(w.count('destroy')).toBe(1)
      rentals.dispose()
    }
  })

  it('a newer read that comes in at the last moment takes "destroyed" back', async () => {
    const { w, rentals } = setup()
    await rentals.refresh()
    w.destroy = async () => ({ kind: 'accepted' })
    const { confirmId } = await ask(rentals)
    let looks = 0
    w.list = async () => (++looks === 1 ? [] : [inst()])
    // The proof is done and only the last look at the key is left when another read begins and ends.
    const slow = later<string>()
    const readKey = (rentals as unknown as { deps: RentalsDeps }).deps
    const real = readKey.readKey
    let after = 0
    readKey.readKey = () => (looks === 1 && ++after === 2 ? slow.promise : real())
    const p = rentals.destroy(confirmId)
    await vi.advanceTimersByTimeAsync(3_000)
    expect(after).toBe(2)
    await rentals.refresh()
    expect(rentals.state().rentals).toHaveLength(1)
    slow.resolve(KEY)
    const r = await p
    expect(r.outcome).toBe('unclear')
    expect(r.message).toContain('The destroy request was sent')
    expect(rentals.state().lastDestroy?.result).toEqual(r)
  })

  it('a look whose key was changed while the list was read shows, counts and tells nothing', async () => {
    for (const has of [true, false]) {
      const { w, rentals } = setup({ background: true })
      const idle = inst({ gpuUtil: 1 })
      w.instances = [idle, inst({ id: 102, gpuUtil: 1 })]
      // One reading short of a notification for 102.
      for (let i = 0; i < 3; i++) {
        await rentals.refresh()
        vi.setSystemTime(Date.now() + 10 * MIN)
      }
      w.show = async () => idle
      w.destroy = async () => ({ kind: 'accepted' })
      const p = rentals.destroy((await ask(rentals)).confirmId)
      await vi.advanceTimersByTimeAsync(2_900)
      w.states.length = 0
      w.list = async (key) => {
        w.key = KEY2
        return key === KEY2 ? [] : has ? w.instances : [w.instances[1]]
      }
      expect((await finish(p)).outcome, String(has)).toBe('unclear')
      // (only states from before the change was seen could still have the old list)
      expect(w.states.filter((s) => s.rentals?.length)).toEqual([])
      expect(w.notes).toEqual([])
      rentals.dispose()
    }
  })

  it('a list asked for before the DELETE is not proof, and cannot bring the instance back', async () => {
    const { w, rentals } = setup()
    const old = later<VastInstance[]>()
    const good = w.list
    w.list = () => old.promise
    const early = rentals.refresh()
    await vi.advanceTimersByTimeAsync(0)
    w.list = good
    const p = rentals.destroy((await ask(rentals)).confirmId)
    await vi.advanceTimersByTimeAsync(3_000)
    expect((await p).outcome).toBe('destroyed')
    expect(rentals.state().rentals).toEqual([])
    old.resolve([inst()])
    await early
    await vi.advanceTimersByTimeAsync(0)
    expect(w.states.filter((s) => s.rentals?.some((r) => r.id === 101))).toEqual([])
    expect(rentals.state()).toMatchObject({ rentals: [], loading: false })
  })

  it('no second question or destroy for an instance while one runs', async () => {
    const { w, rentals } = setup()
    w.destroy = async () => ({ kind: 'accepted' })
    const p = rentals.destroy((await ask(rentals)).confirmId)
    await vi.advanceTimersByTimeAsync(10_000)
    expect((await rentals.prepareDestroy(101)).ok).toBe(false)
    await finish(p)
    expect((await rentals.prepareDestroy(101)).ok).toBe(true)
    expect(w.count('destroy')).toBe(1)
  })

  it('a question whose answer comes after the destroy began is refused', async () => {
    const { w, rentals } = setup()
    w.destroy = async () => ({ kind: 'accepted' })
    const p = rentals.destroy((await ask(rentals)).confirmId)
    expect((await rentals.prepareDestroy(101)).ok).toBe(false)
    expect((await finish(p)).outcome).toBe('unclear')
    expect(w.count('destroy')).toBe(1)
  })

  it('an error before the DELETE is refused, after it unclear; neither quotes it', async () => {
    for (const when of ['before', 'after'] as const) {
      let broken = false
      const { w, rentals } = setup({
        now: () => {
          if (broken) throw new Error(`clock ${KEY}`)
          return Date.now()
        },
        timers: {
          ...timers,
          set: (fn, ms) => {
            if (broken) throw new Error(`timer ${KEY}`)
            return timers.set(fn, ms)
          }
        }
      })
      const { confirmId } = await ask(rentals)
      if (when === 'before') {
        w.show = async () => {
          broken = true
          return inst()
        }
      } else {
        w.destroy = async () => {
          broken = true
          return { kind: 'accepted' }
        }
      }
      const r = await rentals.destroy(confirmId)
      broken = false
      expect(r.outcome).toBe(when === 'before' ? 'refused' : 'unclear')
      expect(JSON.stringify(r)).not.toContain(KEY)
      expect(w.count('destroy')).toBe(when === 'before' ? 0 : 1)
    }
  })

  it('sends nothing once the launcher quits', async () => {
    const { w, rentals } = setup()
    const { confirmId } = await ask(rentals)
    rentals.dispose()
    expect((await rentals.destroy(confirmId)).outcome).toBe('refused')
    expect(w.count('destroy')).toBe(0)
  })
})

describe('setIgnored', () => {
  it('marks the machine of the last list, then shows the lists as they are', async () => {
    const changes: unknown[] = []
    const { w, rentals } = setup({
      setIgnored: async (c) => {
        changes.push(c)
        w.marks = { ignored: c.ignored ? [c.machineId] : [], favorites: [], error: null }
      }
    })
    w.instances = [inst({ numGpus: 2 }), inst({ id: 102 }), inst({ id: 103, machineId: 9 })]
    await rentals.refresh()
    const r = await rentals.setIgnored(101, true)
    expect(r).toEqual({ ok: true, value: rentals.state() })
    expect(rentals.state().rentals!.map((x) => x.mark)).toEqual(['ignored', 'ignored', null])
    await rentals.setIgnored(102, false)
    expect(rentals.state().rentals!.map((x) => x.mark)).toEqual([null, null, null])
    expect(changes).toEqual([
      { machineId: 555, gpu: '2x RTX 4090', ignored: true },
      { machineId: 555, gpu: 'RTX 4090', ignored: false }
    ])
    expect(w.count('list')).toBe(1)
  })

  it('refuses an unknown instance or machine, and passes the reason on', async () => {
    let called = 0
    let error: Error = new MachineListError('The list is in use. Try again.')
    const { w, rentals } = setup({
      setIgnored: async () => {
        called++
        throw error
      }
    })
    expect((await rentals.setIgnored(101, true)).ok).toBe(false)
    w.instances = [inst(), inst({ id: 102, machineId: 0 })]
    await rentals.refresh()
    for (const [id, on] of [
      [102, true],
      [999, true],
      ['101', true],
      [101, 'yes']
    ]) {
      expect((await rentals.setIgnored(id, on)).ok).toBe(false)
    }
    expect(called).toBe(0)
    expect(await rentals.setIgnored(101, true)).toEqual({ ok: false, message: 'The list is in use. Try again.' })
    // Any other error can quote a path.
    error = new Error("EPERM: operation not permitted, open 'C:\\Users\\someone\\list.json'")
    expect(await rentals.setIgnored(101, true)).toEqual({ ok: false, message: 'The vast.ai machine list could not be changed.' })
  })

  it('writes nothing in a run where it is off, and says so', async () => {
    let called = 0
    const { rentals } = setup({ ignoreOff: true, setIgnored: async () => void called++ })
    await rentals.refresh()
    for (const on of [true, false]) {
      expect(await rentals.setIgnored(101, on)).toEqual({ ok: false, message: 'Ignoring machines is off in this run of the launcher.' })
    }
    expect(called).toBe(0)
  })

  it('an older reading of the lists does not undo a newer one', async () => {
    let read: () => Promise<MachineMarks> = async () => ({ ignored: [], favorites: [], error: null })
    const { rentals } = setup({ readMachines: () => read() })
    await rentals.refresh()
    const slow = later<MachineMarks>()
    read = () => slow.promise
    const p = rentals.refresh()
    await vi.advanceTimersByTimeAsync(0)
    read = async () => ({ ignored: [555], favorites: [], error: null })
    expect((await rentals.setIgnored(101, true)).ok).toBe(true)
    slow.resolve({ ignored: [], favorites: [], error: null })
    expect((await p).rentals![0].mark).toBe('ignored')
  })
})

describe('with the real client class', () => {
  it('a key and an environment token appear in no state, answer, error or notification', async () => {
    const raw = {
      id: 101,
      machine_id: 555,
      label: 'rulz-trainer-0123abcd',
      actual_status: 'running',
      gpu_name: 'RTX 4090',
      gpu_util: 0,
      dph_total: 0.5,
      start_date: START / 1000 - 7200,
      extra_env: { HF_TOKEN: ENV_TOKEN },
      jupyter_token: ENV_TOKEN,
      onstart: `export K=${KEY}`,
      status_msg: `${KEY} ${ENV_TOKEN}`
    }
    let mode: 'ok' | 'throws' | 'says-no' = 'ok'
    const deletes: string[] = []
    const { w, rentals } = setup({
      background: true,
      api: new VastApi({
        timers,
        // Answers the two known addresses and throws on any other: no request leaves the test.
        fetch: async (url, init) => {
          const list = url === 'https://console.vast.ai/api/v1/instances/?limit=25'
          if (url === 'https://console.vast.ai/api/v0/users/current/') {
            return { status: 200, text: async () => JSON.stringify({ credit: 0.5, balance: 0, email: ENV_TOKEN, api_key: KEY }) }
          }
          if (!list && url !== 'https://console.vast.ai/api/v0/instances/101/') throw new Error(`not expected: ${url}`)
          if (init.method === 'DELETE') deletes.push(mode)
          // (the list still answers while the DELETE fails, so the question can be gone through)
          if (mode === 'throws' && (list || init.method === 'DELETE')) throw new Error(`failed ${JSON.stringify(init.headers)}`)
          const no = mode === 'says-no' && (list || init.method === 'DELETE')
          const body = no
            ? { success: false, msg: `${KEY} ${ENV_TOKEN}` }
            : init.method === 'DELETE'
              ? { success: true, msg: ENV_TOKEN }
              : { instances: list ? [raw] : raw }
          return { status: no ? 400 : 200, text: async () => JSON.stringify(body) }
        }
      })
    })
    const answers: unknown[] = []
    await open(rentals)
    await vi.advanceTimersByTimeAsync(35 * MIN)
    expect(w.notes).toHaveLength(1)
    const outcomes: string[] = []
    for (const m of ['throws', 'says-no', 'ok'] as const) {
      mode = 'ok'
      const a = await ask(rentals)
      answers.push(a)
      mode = m
      answers.push(await rentals.refresh())
      const r = await finish(rentals.destroy(a.confirmId))
      outcomes.push(r.outcome)
      answers.push(r)
    }
    expect(outcomes).toEqual(['unclear', 'refused', 'unclear'])
    expect(deletes).toEqual(['throws', 'says-no', 'ok'])
    const all = JSON.stringify([answers, w.states, w.notes])
    expect(all).toContain('rulz-trainer-0123abcd')
    expect(all).not.toContain(KEY)
    expect(all).not.toContain(ENV_TOKEN)
  })
})

describe('the credit', () => {
  const HOUR = 60 * MIN
  /** Background reads for the money warning alone; one rental at $1 an hour. */
  function money(credit: number | null = 1.5, over: Partial<RentalsDeps> = {}) {
    const made = setup({ background: true, ...over })
    made.w.warn = false
    made.w.money = true
    made.w.instances = [inst({ dollarsPerHour: 1 })]
    made.w.credit = async () => credit
    return made
  }
  const reads = async (rentals: Rentals, n = 1): Promise<void> => {
    for (let i = 0; i < n; i++) {
      await rentals.refresh()
      await vi.advanceTimersByTimeAsync(0)
    }
  }

  it('the list is shown before the credit, which follows as a second state', async () => {
    const { w, rentals } = setup()
    const slow = later<number | null>()
    w.credit = () => slow.promise
    const s = await rentals.refresh()
    expect(s).toMatchObject({ credit: null, creditAt: null, loading: false })
    expect(s.rentals).toHaveLength(1)
    slow.resolve(12.4)
    await vi.advanceTimersByTimeAsync(0)
    expect(rentals.state()).toMatchObject({ credit: 12.4, creditAt: START })
  })

  it('a failed credit read leaves no amount and no problem', async () => {
    const { w, rentals } = setup()
    w.credit = async () => 5
    await reads(rentals)
    expect(rentals.state().credit).toBe(5)
    for (const kind of ['network', 'unreadable', 'auth'] as const) {
      w.credit = fails(kind)
      await reads(rentals)
      expect(rentals.state(), kind).toMatchObject({ credit: null, creditAt: null, problem: null })
      expect(rentals.state().rentals).toHaveLength(1)
    }
  })

  it('a key that may not read the account: the list goes on, the credit is not asked again until the page', async () => {
    const { w, rentals } = money()
    w.credit = fails('auth')
    rentals.settingsChanged()
    await vi.advanceTimersByTimeAsync(3 * POLL_MS)
    expect(w.count('list')).toBe(3)
    expect(w.creditCalls).toHaveLength(1)
    await open(rentals)
    await vi.advanceTimersByTimeAsync(0)
    expect(w.creditCalls).toHaveLength(2)
    rentals.watch(false)
    await reads(rentals)
    expect(w.creditCalls).toHaveLength(3)
  })

  it('an answer for the old key is dropped, also when another program changed it', async () => {
    for (const how of ['settings', 'other'] as const) {
      const { w, rentals } = money()
      const slow = later<number | null>()
      w.credit = () => slow.promise
      await rentals.refresh()
      w.key = KEY2
      w.list = () => new Promise(() => undefined)
      if (how === 'settings') rentals.keyChanged()
      slow.resolve(0.1)
      await vi.advanceTimersByTimeAsync(0)
      expect(rentals.state(), how).toMatchObject({ rentals: null, credit: null, creditAt: null })
      expect(w.notes).toEqual([])
      rentals.dispose()
    }
  })

  it('warns once over many reads and over a restart', async () => {
    const { w, rentals } = money()
    await reads(rentals, 4)
    expect(w.notes).toEqual([
      {
        title: 'vast.ai credit is running low',
        body: 'Your vast.ai credit lasts about 1 h 30 min.\nAdd credit on vast.ai, or destroy instances you no longer need.'
      }
    ])
    expect(JSON.parse(w.note!)).toEqual({ version: 1, lowCredit: true, at: START })
    const again = money(1.5, { readNote: async () => w.note })
    await reads(again.rentals, 2)
    expect(again.w.notes).toEqual([])
  })

  it('low is under 2 hours; it is told again only after 3 hours or more, or nothing billed', async () => {
    const { w, rentals } = money(2)
    const at = async (credit: number | null): Promise<number> => {
      w.credit = async () => credit
      await reads(rentals)
      return w.notes.length
    }
    expect(await at(2)).toBe(0)
    expect(await at(1.99)).toBe(1)
    expect(await at(2.99)).toBe(1)
    expect(await at(1)).toBe(1)
    expect(await at(null)).toBe(1)
    expect(await at(1)).toBe(1)
    expect(await at(3)).toBe(1)
    expect(w.note).toBeNull()
    expect(await at(1)).toBe(2)
    w.instances = []
    expect(await at(1)).toBe(2)
    expect(w.note).toBeNull()
    w.instances = [inst({ dollarsPerHour: 1 })]
    expect(await at(1)).toBe(3)
  })

  it('with a price not reported, the hours alone do not show that there is enough: only credit that was added does', async () => {
    const { w, rentals } = money(1.5)
    const at = async (credit: number): Promise<number> => {
      w.credit = async () => credit
      await reads(rentals)
      return w.notes.length
    }
    expect(await at(1.5)).toBe(1)
    // The $1 rental is gone: the hours known look long, but no credit was added.
    w.instances = [inst({ dollarsPerHour: 0.1 }), inst({ id: 102, dollarsPerHour: null })]
    expect(await at(1.4)).toBe(1)
    expect(w.note).not.toBeNull()
    // Added: the next low credit is told again.
    expect(await at(100)).toBe(1)
    expect(w.note).toBeNull()
    expect(await at(0.1)).toBe(2)
  })

  it('a damaged, old or future note counts as none', async () => {
    const good = { version: 1, lowCredit: true, at: START }
    for (const note of [
      'not json',
      'null',
      JSON.stringify({ ...good, version: 2 }),
      JSON.stringify({ ...good, at: START - 8 * 24 * HOUR }),
      JSON.stringify({ ...good, at: START + MIN })
    ]) {
      const { w, rentals } = money()
      w.note = note
      await reads(rentals)
      expect(w.notes, note).toHaveLength(1)
      rentals.dispose()
    }
  })

  it('a note that cannot be written: still once per run', async () => {
    const { w, rentals } = money()
    w.noteFails = true
    await reads(rentals, 3)
    expect(w.notes).toHaveLength(1)
  })

  it('a key change clears the note', async () => {
    const { w, rentals } = money()
    await reads(rentals)
    expect(w.note).not.toBeNull()
    w.money = false
    rentals.keyChanged()
    await vi.advanceTimersByTimeAsync(0)
    expect(w.note).toBeNull()
  })

  it('not sent with the setting off, the tray off or in another run', async () => {
    for (const off of ['money', 'tray', 'background'] as const) {
      const { w, rentals } = money(1, { background: off !== 'background' })
      if (off === 'money') w.money = false
      if (off === 'tray') w.tray = false
      await reads(rentals, 2)
      expect(w.notes, off).toEqual([])
      expect(w.note).toBeNull()
      rentals.dispose()
    }
  })

  it('idle off and money unset asks nothing in the background; money on sends no idle notification', async () => {
    const { w, rentals } = setup({
      background: true,
      warnIdle: () => false,
      warnMoney: () => moneyWarningOn({ warnIdleRentals: false })
    })
    rentals.settingsChanged()
    await vi.advanceTimersByTimeAsync(HOUR)
    expect([...w.calls, ...w.creditCalls]).toEqual([])

    const on = money(100)
    on.w.instances = [inst({ gpuUtil: 1 })]
    on.rentals.settingsChanged()
    await vi.advanceTimersByTimeAsync(HOUR)
    expect(on.w.count('list')).toBeGreaterThan(5)
    expect(only(on.rentals).idleSince).not.toBeNull()
    expect(on.w.notes).toEqual([])
  })
})

describe('for the check after a job', () => {
  it('a fresh list comes from a read that began after the call', async () => {
    const { w, rentals } = setup({ background: true })
    const slow = later<VastInstance[]>()
    w.list = () => slow.promise
    const first = rentals.refresh()
    await vi.advanceTimersByTimeAsync(0)
    w.list = async () => [inst({ id: 202 })]
    const fresh = rentals.freshList()
    slow.resolve([inst()])
    await first
    expect((await fresh)!.map((r) => r.id)).toEqual([202])
    expect(w.count('list')).toBe(2)
  })

  it('gives null without a key, after a failed read or when the key changes, and asks a refused key once', async () => {
    const { w, rentals } = setup({ background: true })
    w.key = null
    expect(await rentals.freshList()).toBeNull()
    w.key = KEY
    await rentals.refresh()
    w.list = fails('network')
    expect(await rentals.freshList()).toBeNull()
    w.list = async () => {
      w.key = KEY2
      return w.instances
    }
    expect(await rentals.freshList()).toBeNull()
    w.list = fails('auth')
    expect(await rentals.freshList()).toBeNull()
    const asked = w.count('list')
    expect(await rentals.freshList()).toBeNull()
    expect(w.count('list')).toBe(asked)
  })

  it('may read by itself only in the installed launcher, with the tray or an open visible page', () => {
    const { w, rentals } = setup({ background: true })
    expect(rentals.mayReadNow()).toBe(true)
    w.tray = false
    expect(rentals.mayReadNow()).toBe(false)
    rentals.setVisible(true)
    rentals.watch(true)
    expect(rentals.mayReadNow()).toBe(true)
    expect(setup().rentals.mayReadNow()).toBe(false)
  })
})
