// The Rentals page's main-process side (src/main/rentals.ts). Nothing real: the vast.ai client, the key, the machine
// lists, the clock (Vitest's) and the window are all stand-ins; no file and no host is reachable from here.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { IDLE_MS, type DestroyAsk, type DestroyResult, type RentalsState, type RentalView } from '@shared/rentals'
import { CONFIRM_MS, idleNote, POLL_MS, PROOF_MS, Rentals, type IdleNote, type MachineMarks, type RentalsDeps } from '../src/main/rentals'
import { VastApi, VastApiError, type DestroyReply, type VastInstance } from '../src/main/vastApi'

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
  ...over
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
      show: (key, id) => (w.calls.push(`show ${id} ${key}`), w.show(key, id)),
      destroy: (key, id) => (w.calls.push(`destroy ${id} ${key}`), w.destroy(key, id))
    },
    readKey: async () => w.key,
    readMachines: async () => w.marks,
    setIgnored: async () => undefined,
    now: () => Date.now(),
    timers,
    emit: (s) => void w.states.push(s),
    notify: (n) => void w.notes.push(n),
    background: false,
    trayOn: () => w.tray,
    warnIdle: () => w.warn,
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
    expect((await rentals.refresh()).rentals![0]).toMatchObject({ dollarsPerHour: 0, costUpTo: null })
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
    const { w, rentals } = setup()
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
    const { w, rentals } = setup()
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
    const { w, rentals } = setup()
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
    const { w, rentals } = setup()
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
    const { w, rentals } = setup()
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
    const { w, rentals } = setup({
      notify: () => {
        throw new Error('no toast')
      }
    })
    w.instances = [idle()]
    await open(rentals)
    await vi.advanceTimersByTimeAsync(35 * MIN)
    expect(rentals.state()).toMatchObject({ problem: null, loading: false })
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
    const { w, rentals } = setup()
    for (const key of [KEY2, null]) {
      w.key = KEY
      const { confirmId } = await ask(rentals)
      const shows = w.count('show')
      w.key = key
      expect((await rentals.destroy(confirmId)).outcome).toBe('refused')
      expect(w.count('show')).toBe(shows)
    }
    expect(w.count('destroy')).toBe(0)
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
    const { w, rentals } = setup({
      setIgnored: async () => {
        called++
        throw new Error('The list is in use. Try again.')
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
      api: new VastApi({
        timers,
        // Answers the two known addresses and throws on any other: no request leaves the test.
        fetch: async (url, init) => {
          const list = url === 'https://console.vast.ai/api/v1/instances/?limit=25'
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
