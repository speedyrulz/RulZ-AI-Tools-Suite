// The check for a rental that is still billed after a job (src/main/stillBilled.ts) with the real JobNews and Rentals
// around it. vast.ai, the key, the clock and the timers are stand-ins; only a temp folder is written to.
import { randomBytes } from 'node:crypto'
import { mkdtemp, mkdir, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { CHECK_KEEP_MS, type JobNoticeSettings, type Notice } from '../src/shared/jobNews'
import { JobNews } from '../src/main/jobNews'
import { Rentals, type IdleNote } from '../src/main/rentals'
import { billedNews, CHECK_LOOK_MS, StillBilled, type BilledNote } from '../src/main/stillBilled'
import { labelHash, VastApiError, type VastInstance } from '../src/main/vastApi'

const KEY = 'FaKe-vast-key-Zq9x8w7v6u5t4s3r'
const MIN = 60_000

let root: string
let folder: string
let newsFile: string
let clock: number
const disposers: Array<() => void> = []

const inst = (over: Partial<VastInstance> = {}): VastInstance => ({
  id: 101,
  machineId: 555,
  label: 'rulz-trainer-0123abcd',
  status: 'running',
  billing: true,
  gpuName: 'RTX 4090',
  numGpus: 1,
  dollarsPerHour: 0.8,
  storagePerHour: 0.01,
  startedAt: clock - 120 * MIN,
  gpuUtil: 0,
  ...over,
  labelHash: labelHash(over.label ?? 'rulz-trainer-0123abcd')
})

/** The world around: it lasts over a restart of the launcher. */
class World {
  key: string | null = KEY
  instances: VastInstance[] = [inst()]
  list: () => Promise<VastInstance[]> = async () => this.instances
  lists = 0
  tray = true
  background = true
  settings: JobNoticeSettings & { warnVastMoney?: boolean; warnIdleRentals?: boolean } = { warnIdleRentals: false, warnVastMoney: true }
  billed: BilledNote[] = []
  idle: IdleNote[] = []
  jobNotices: Notice[] = []
}

interface Launcher {
  news: JobNews
  rentals: Rentals
  still: StillBilled
}

/** The launcher's three parts, with timers that never fire by themselves: a test looks when it wants to. */
async function launch(w: World): Promise<Launcher> {
  const timers = { set: () => ({}), clear: () => undefined }
  const news = new JobNews({
    folder,
    newsFile,
    now: () => clock,
    timers,
    emit: () => undefined,
    notify: (n) => void w.jobNotices.push(n),
    settings: () => w.settings
  })
  const rentals = new Rentals({
    api: {
      list: () => (w.lists++, w.list()),
      credit: async () => null,
      show: async () => null,
      destroy: async () => ({ kind: 'accepted' })
    },
    readKey: async () => w.key,
    readMachines: async () => ({ ignored: [], favorites: [], error: null }),
    setIgnored: async () => undefined,
    ignoreOff: false,
    now: () => clock,
    timers,
    emit: () => undefined,
    notify: (n) => void w.idle.push(n),
    background: w.background,
    trayOn: () => w.tray,
    warnIdle: () => w.settings.warnIdleRentals !== false,
    warnMoney: () => w.settings.warnVastMoney === true,
    readNote: async () => null,
    writeNote: async () => undefined,
    keyDropped: () => void news.dropBilled()
  })
  const still = new StillBilled({
    now: () => clock,
    timers,
    source: news,
    rentals,
    settings: () => w.settings,
    notify: (n) => void w.billed.push(n)
  })
  await news.start()
  disposers.push(() => {
    still.dispose()
    rentals.dispose()
    news.dispose()
  })
  return { news, rentals, still }
}

/** A job of the app ends on vast.ai now, and the launcher reads its note. */
async function jobEnds(l: Launcher, app = 'rulz-trainer', where = 'vast', at = clock): Promise<void> {
  const name = `${at}-${app}-${randomBytes(4).toString('hex')}.json`
  await writeFile(join(folder, name), JSON.stringify({ version: 1, app, key: randomBytes(16).toString('hex'), result: 'done', title: 'a job', where, at }))
  // (the look that start() began may still be under way)
  for (let i = 0; i < 500; i++) {
    await l.news.look()
    if (await readFile(join(folder, name)).then(() => false, () => true)) return
    await new Promise((r) => setTimeout(r, 2))
  }
  throw new Error('the note was not read')
}

async function at(l: Launcher, ms: number): Promise<void> {
  clock += ms
  await l.still.look()
}

/** Both reads, at the earliest times. */
async function twoReads(l: Launcher): Promise<void> {
  await at(l, 10 * MIN)
  await at(l, 10 * MIN)
}

const billedItems = (l: Launcher): number => l.news.state().items.filter((i) => i.kind === 'billed').length

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), 'rulz-billed-'))
  folder = join(root, 'events')
  newsFile = join(root, 'job-news.json')
  await mkdir(folder)
  clock = Date.parse('2026-12-14T12:00:00Z')
})
afterEach(async () => {
  for (const d of disposers.splice(0)) d()
  await rm(root, { recursive: true, force: true })
})

describe('the two reads', () => {
  it('reads 10 minutes after the job and again 10 minutes later, then tells once', async () => {
    const w = new World()
    const l = await launch(w)
    await jobEnds(l)
    await at(l, 10 * MIN - 1)
    expect(w.lists).toBe(0)
    await at(l, 1)
    expect(w.lists).toBe(1)
    expect(l.news.checks()[0]).toMatchObject({ firstAt: clock, quiet: [101] })
    await at(l, 10 * MIN - 1)
    expect(w.lists).toBe(1)
    await at(l, 1)
    expect(w.billed).toEqual([
      { title: 'Still billed on vast.ai', body: 'A rental of RulZ AI Trainer is still billed, $0.80 per hour. Its job ended 20 minutes ago.' }
    ])
    expect(l.news.checks()).toEqual([])
    expect(l.news.state().items[0]).toMatchObject({ kind: 'billed', dollarsPerHour: 0.8, title: '1 rental, $0.80 per hour', read: false })
    await at(l, 60 * MIN)
    expect(w.billed).toHaveLength(1)
    expect(w.lists).toBe(2)
  })

  it('goes on after a restart between the reads, and says it only once over further restarts', async () => {
    const w = new World()
    const first = await launch(w)
    await jobEnds(first)
    await at(first, 10 * MIN)
    first.news.dispose()
    const second = await launch(w)
    await at(second, 10 * MIN)
    expect(w.billed).toHaveLength(1)
    const third = await launch(w)
    await at(third, 10 * MIN)
    expect(w.billed).toHaveLength(1)
    expect(billedItems(third)).toBe(1)
  })

  it('tries again 5 minutes after a failed read, not before', async () => {
    const w = new World()
    const l = await launch(w)
    await jobEnds(l)
    w.list = async () => {
      throw new VastApiError('network')
    }
    await at(l, 10 * MIN)
    expect(w.lists).toBe(1)
    await at(l, 5 * MIN - 1)
    expect(w.lists).toBe(1)
    w.list = async () => w.instances
    await at(l, 1)
    expect(w.lists).toBe(2)
    await at(l, 10 * MIN)
    expect(w.billed).toHaveLength(1)
  })

  it('does not ask a refused key again', async () => {
    const w = new World()
    const l = await launch(w)
    await jobEnds(l)
    w.list = async () => {
      throw new VastApiError('auth')
    }
    await at(l, 10 * MIN)
    await at(l, 6 * MIN)
    await at(l, 6 * MIN)
    expect(w.lists).toBe(1)
  })

  it('drops a check 3 hours after the job', async () => {
    const w = new World()
    const l = await launch(w)
    await jobEnds(l)
    w.tray = false
    await at(l, CHECK_KEEP_MS)
    expect(l.news.checks()).toHaveLength(1)
    await at(l, 1)
    expect(l.news.checks()).toEqual([])
    w.tray = true
    await at(l, CHECK_LOOK_MS)
    expect(w.lists).toBe(0)
  })

  it.each([
    ['busy at the first', 0, { gpuUtil: 5 }],
    ['busy at the second', 1, { gpuUtil: 90 }],
    ['not reported at the first', 0, { gpuUtil: null }],
    ['not reported at the second', 1, { gpuUtil: null }],
    ['stopped', 1, { billing: false, status: 'exited' }],
    ['loading', 0, { status: 'loading' }],
    ['started after the job', 0, { startedAt: Date.parse('2026-12-14T12:00:01Z') }],
    ['no start time', 0, { startedAt: null }],
    ['another app', 0, { label: 'rulz-music-0123abcd' }],
    ['no label of an app', 0, { label: 'mine' }]
  ] as Array<[string, number, Partial<VastInstance>]>)('says nothing: %s', async (_name, read, over) => {
    const w = new World()
    const l = await launch(w)
    await jobEnds(l)
    const good = w.instances
    w.instances = read === 0 ? [inst(over)] : good
    await at(l, 10 * MIN)
    w.instances = read === 1 ? [inst(over)] : good
    await at(l, 10 * MIN)
    expect(w.billed).toEqual([])
    expect(l.news.checks()).toEqual([])
    expect(billedItems(l)).toBe(0)
  })

  it('keeps only the instances that were quiet both times', async () => {
    const w = new World()
    const l = await launch(w)
    await jobEnds(l)
    await at(l, 10 * MIN)
    w.instances = [inst(), inst({ id: 102 })]
    await at(l, 10 * MIN)
    expect(w.billed[0].body).toContain('A rental of')
  })

  it('leaves out an instance that is being destroyed', async () => {
    const w = new World()
    const l = await launch(w)
    vi.spyOn(l.rentals, 'isDestroying').mockReturnValue(true)
    await jobEnds(l)
    await twoReads(l)
    expect(w.billed).toEqual([])
    expect(l.news.checks()).toEqual([])
  })

  it('counts several, and never shows a price that was not reported as $0', () => {
    const view = (id: number, dollarsPerHour: number | null) => ({ id, dollarsPerHour }) as never
    const check = { app: 'rulz-trainer', endedAt: 0 }
    const say = (list: never[]) => billedNews(check, list, 20 * MIN).note.body
    expect(say([view(1, 0.8), view(2, 0.8)])).toContain('2 rentals of RulZ AI Trainer are still billed, $1.60 per hour together.')
    expect(say([view(1, null)])).toContain('still billed, price not reported.')
    expect(say([view(1, 0.8), view(2, null)])).toContain('at least $0.80 per hour together.')
    expect(billedNews(check, [view(1, 0.8), view(2, null)], 0).item.dollarsPerHour).toBeNull()
    expect(billedNews(check, [view(1, 1)], 65 * MIN).note.body).toContain('ended 1 h 5 min ago.')
  })
})

describe('when vast.ai is not asked', () => {
  it('not with the money warning off, or with the tray off and the page closed', async () => {
    const w = new World()
    const l = await launch(w)
    await jobEnds(l)
    w.settings = { warnVastMoney: false, warnIdleRentals: false }
    await at(l, 30 * MIN)
    w.settings = { warnVastMoney: true, warnIdleRentals: false }
    w.tray = false
    await at(l, 30 * MIN)
    expect(w.lists).toBe(0)
    expect(l.news.checks()).toHaveLength(1)
  })

  it('reads with the tray off while the Rentals page is open and visible', async () => {
    const w = new World()
    w.tray = false
    const l = await launch(w)
    await jobEnds(l)
    l.rentals.setVisible(true)
    l.rentals.watch(true)
    await at(l, 10 * MIN)
    expect(l.news.checks()[0].firstAt).not.toBeNull()
  })

  it('not in a run that is not the installed launcher', async () => {
    const w = new World()
    w.background = false
    const l = await launch(w)
    await jobEnds(l)
    await at(l, 30 * MIN)
    expect(w.lists).toBe(0)
  })

  it('makes no check for a job on the PC, an old note or an app without a label', async () => {
    const w = new World()
    const l = await launch(w)
    await jobEnds(l, 'rulz-trainer', 'pc')
    await jobEnds(l, 'music-trainer', 'vast', clock - 60 * MIN - 1)
    await jobEnds(l, 'llm-trainer')
    await jobEnds(l, 'rulz-studio')
    expect(l.news.checks()).toEqual([])
    await jobEnds(l, 'model-merger', 'vast', clock - 60 * MIN)
    expect(l.news.checks()).toHaveLength(1)
  })
})

describe('changes meanwhile', () => {
  it('a newer job replaces the check, also while a read runs', async () => {
    const w = new World()
    const l = await launch(w)
    await jobEnds(l)
    await at(l, 10 * MIN)
    let answer!: (list: VastInstance[]) => void
    let asked!: () => void
    const reading = new Promise<void>((r) => (asked = r))
    w.list = () => (asked(), new Promise((r) => (answer = r)))
    clock += 10 * MIN
    const look = l.still.look()
    await reading
    await jobEnds(l)
    answer(w.instances)
    await look
    expect(w.billed).toEqual([])
    expect(l.news.checks()).toEqual([{ app: 'rulz-trainer', endedAt: clock, firstAt: null, quiet: [] }])
  })

  it('tells nothing when the key changes during the read, and drops the entries of the old account', async () => {
    const w = new World()
    const l = await launch(w)
    await jobEnds(l)
    await at(l, 10 * MIN)
    w.list = async () => {
      w.key = 'OtherFaKe-key'
      return w.instances
    }
    await at(l, 10 * MIN)
    expect(w.billed).toEqual([])
    w.key = KEY
    w.list = async () => w.instances
    await at(l, 5 * MIN)
    await at(l, 10 * MIN)
    expect(billedItems(l)).toBe(1)
    l.rentals.keyChanged()
    await l.news.markAllRead()
    expect(billedItems(l)).toBe(0)
  })

  it('tells nothing when the news file cannot be saved, and tells once it can', async () => {
    const w = new World()
    const l = await launch(w)
    await jobEnds(l)
    await at(l, 10 * MIN)
    await mkdir(`${newsFile}.tmp`)
    await at(l, 10 * MIN)
    expect(w.billed).toEqual([])
    expect(l.news.checks()).toHaveLength(1)
    await rm(`${newsFile}.tmp`, { recursive: true, force: true })
    await at(l, 5 * MIN)
    expect(w.billed).toHaveLength(1)
  })
})

describe('with the idle warning', () => {
  async function refreshes(l: Launcher, n: number): Promise<void> {
    for (let i = 0; i < n; i++) {
      clock += 10 * MIN
      await l.rentals.refresh()
    }
  }

  it('leaves out what the idle warning already named', async () => {
    const w = new World()
    w.settings = { warnVastMoney: true }
    const l = await launch(w)
    await l.rentals.refresh()
    await refreshes(l, 3)
    expect(w.idle).toHaveLength(1)
    await jobEnds(l)
    await twoReads(l)
    expect(w.billed).toEqual([])
    expect(l.news.checks()).toEqual([])
  })

  it('is not named as idle again after being told here', async () => {
    const w = new World()
    w.settings = { warnVastMoney: true }
    const l = await launch(w)
    await jobEnds(l)
    await twoReads(l)
    expect(w.billed).toHaveLength(1)
    await refreshes(l, 6)
    expect(w.idle).toEqual([])
  })
})

describe('muted and damaged', () => {
  it.each([{ jobNotificationsOff: ['rulz-trainer'] }, { jobNotifications: false }])('still notifies, without a bell entry: %j', async (mute) => {
    const w = new World()
    w.settings = { warnVastMoney: true, warnIdleRentals: false, ...mute }
    const l = await launch(w)
    await jobEnds(l)
    await twoReads(l)
    expect(w.billed).toHaveLength(1)
    expect(l.news.state().items).toEqual([])
    expect(w.jobNotices).toEqual([])
  })

  it('reads saved checks field by field', async () => {
    const good = { app: 'music-trainer', endedAt: clock, firstAt: 'soon', quiet: [1, 'x', -2] }
    const checks = [null, 7, { ...good, app: 'rulz-studio' }, { ...good, endedAt: 'now' }, { ...good, endedAt: clock - CHECK_KEEP_MS - 1 }, { ...good, endedAt: clock * 2 }, good, good]
    const item = { id: 'billed:x', app: 'rulz-trainer', at: clock, where: 'vast', kind: 'billed', dollarsPerHour: -1 }
    await writeFile(newsFile, JSON.stringify({ version: 1, items: [item, { ...item, id: 'z', kind: 'other' }], seen: [], checks }))
    const l = await launch(new World())
    expect(l.news.checks()).toEqual([{ app: 'music-trainer', endedAt: clock, firstAt: null, quiet: [] }])
    expect(l.news.state().items).toHaveLength(1)
    expect(l.news.state().items[0]).toMatchObject({ kind: 'billed', dollarsPerHour: null })
  })

  it('Clear keeps the checks', async () => {
    const l = await launch(new World())
    await jobEnds(l)
    await l.news.clear()
    expect(l.news.checks()).toHaveLength(1)
    expect((await launch(new World())).news.checks()).toHaveLength(1)
  })
})
