import type { ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { AppView, InstalledInfo } from '@shared/types'
import { Store } from '../src/main/store'

vi.mock('electron', () => ({ shell: {}, app: { getPath: () => tmpdir() } }))
// Nothing is really started: each start hands back a stand-in for the program, which the test lets start or fail.
vi.mock('../src/main/process', async (original) => ({
  ...(await original<typeof import('../src/main/process')>()),
  launchDetached: vi.fn(),
  // A starter that ends at once is followed by a look at what runs from the folder: none here.
  programsRunningFrom: vi.fn(async () => [])
}))

const { AppManager, LAUNCH_REPEAT_MS } = await import('../src/main/apps')
const { launchDetached } = await import('../src/main/process')
const starts = vi.mocked(launchDetached)

let dir: string
/** The time `performance.now()` gives, moved by the tests. */
let clock: number
/** Extra options for the AppManager that `installed` builds. */
let extra: Partial<ConstructorParameters<typeof AppManager>[0]>
beforeEach(async () => {
  extra = {}
  dir = await mkdtemp(join(tmpdir(), 'rulz-launch-'))
  clock = 50_000
  vi.spyOn(performance, 'now').mockImplementation(() => clock)
  starts.mockReset()
  starts.mockImplementation(() => program('spawn'))
})
afterEach(async () => {
  vi.restoreAllMocks()
  await rm(dir, { recursive: true, force: true })
})

/** A stand-in for a started program: it reports `first` once the caller listens, then whatever `then` lists. */
function program(first: 'spawn' | 'error', ...then: 'exit'[]): ChildProcess {
  const child = new EventEmitter()
  queueMicrotask(() => {
    if (first === 'error') child.emit('error', new Error('spawn ENOENT'))
    else child.emit('spawn')
    for (const event of then) child.emit(event, 0, null)
  })
  return child as unknown as ChildProcess
}

async function installed(...ids: string[]): Promise<InstanceType<typeof AppManager>> {
  const store = new Store(join(dir, 'data'))
  await store.init()
  for (const id of ids) {
    const appDir = join(dir, id)
    await mkdir(appDir)
    const launchPath = join(appDir, 'app.exe')
    await writeFile(launchPath, '')
    const info: InstalledInfo = {
      dir: appDir,
      launchPath,
      launchArgs: [],
      version: 'v1.0.0',
      method: 'zip',
      managed: true,
      installedAt: '2026-12-06T00:00:00.000Z',
      shortcuts: { desktop: null, startMenu: null },
      components: [],
      needsSetup: false
    }
    await store.setInstalled(id, info)
  }
  return new AppManager({
    store,
    catalogDir: join(dir, 'catalog'),
    downloadsDir: join(dir, 'downloads'),
    iconsDir: join(dir, 'icons'),
    emitApps: () => undefined,
    emitJob: () => undefined,
    emitLog: () => undefined,
    ...extra
  })
}

describe("the launcher's own start of an app (ownStart)", () => {
  it('tells how long ago it was, whether it still runs, and how long a repeat is dropped', async () => {
    const m = await installed('image-preparer')
    expect(m.ownStart('image-preparer')).toEqual({ ago: null, alive: false, repeatLeft: 0 })
    await m.launch('image-preparer')
    clock += 1000
    expect(m.ownStart('image-preparer')).toEqual({ ago: 1000, alive: true, repeatLeft: LAUNCH_REPEAT_MS - 1000 })
    clock += LAUNCH_REPEAT_MS
    expect(m.ownStart('image-preparer')).toEqual({ ago: LAUNCH_REPEAT_MS + 1000, alive: true, repeatLeft: 0 })
    // No time is left exactly when a start goes through again.
    await m.launch('image-preparer')
    expect(starts).toHaveBeenCalledTimes(2)
  })
})

describe('whether an app can be sent something (receiveProblem)', () => {
  const ID = 'image-preparer'
  const receive = (text: string): Promise<void> => writeFile(join(dir, ID, 'rulz-receive.json'), text)

  it('asks for an update until the file is there and lists the kind', async () => {
    const m = await installed(ID)
    const update = 'Update RulZ Image Preparer first, then send again.'
    expect(await m.receiveProblem(ID, 'folder')).toBe(update)
    for (const bad of ['{', '[]', '{"version":2,"kinds":["folder"]}', '{"version":1,"kinds":["pictures"]}']) {
      await receive(bad)
      expect(await m.receiveProblem(ID, 'folder'), bad).toBe(update)
    }
    await receive('{"version":1,"kinds":["folder","pictures"]}')
    expect(await m.receiveProblem(ID, 'folder')).toBeNull()
    expect(await m.receiveProblem(ID, 'lora')).toBe(update)
  })

  it('says what is wrong with the install', async () => {
    const m = await installed(ID, 'image-grid')
    expect(await m.receiveProblem('rulz-trainer', 'folder')).toContain("isn't installed")
    // An app that receives nothing.
    expect(await m.receiveProblem('image-grid', 'folder')).toContain('Update')
    await receive('{"version":1,"kinds":["folder"]}')
    await rm(join(dir, ID, 'app.exe'))
    expect(await m.receiveProblem(ID, 'folder')).toContain('is missing')
  })
})

describe('a start right after a start of the same app', () => {
  it('is dropped without an error: two starts sent together open the app once', async () => {
    const m = await installed('image-organizer')
    await expect(Promise.all([m.launch('image-organizer'), m.launch('image-organizer')])).resolves.toEqual([undefined, undefined])
    expect(starts).toHaveBeenCalledTimes(1)
  })

  it('is dropped until the limit, and goes through from the limit on', async () => {
    const m = await installed('image-organizer')
    await m.launch('image-organizer')
    clock += LAUNCH_REPEAT_MS - 1
    await m.launch('image-organizer')
    expect(starts).toHaveBeenCalledTimes(1)
    // Counted from the start that happened, not from the dropped one.
    clock += 1
    await m.launch('image-organizer')
    expect(starts).toHaveBeenCalledTimes(2)
    // That start begins a new wait of its own.
    clock += LAUNCH_REPEAT_MS - 1
    await m.launch('image-organizer')
    expect(starts).toHaveBeenCalledTimes(2)
  })

  it('still counts when the program closed at once (a starter that hands over and exits)', async () => {
    const m = await installed('image-organizer')
    starts.mockImplementation(() => program('spawn', 'exit'))
    await m.launch('image-organizer')
    await m.launch('image-organizer')
    expect(starts).toHaveBeenCalledTimes(1)
  })

  it("is dropped after an install's own start of the app as well", async () => {
    const m = await installed('image-organizer')
    await m.launch('image-organizer', true)
    await m.launch('image-organizer')
    expect(starts).toHaveBeenCalledTimes(1)
  })

  it("doesn't hold another app back", async () => {
    const m = await installed('image-organizer', 'image-grid')
    await m.launch('image-organizer')
    await m.launch('image-grid')
    expect(starts).toHaveBeenCalledTimes(2)
    expect(starts.mock.calls.map((c) => c[2])).toEqual([join(dir, 'image-organizer'), join(dir, 'image-grid')])
  })

  it('goes through when the first start failed, and the failure is reported each time', async () => {
    const m = await installed('image-organizer')
    starts.mockImplementation(() => program('error'))
    await expect(m.launch('image-organizer')).rejects.toThrow(/Couldn't start RulZ Image Organizer: spawn ENOENT/)
    await expect(m.launch('image-organizer')).rejects.toThrow(/Couldn't start RulZ Image Organizer/)
    expect(starts).toHaveBeenCalledTimes(2)
    // And a start that works after that is not held back by the failed ones.
    starts.mockImplementation(() => program('spawn'))
    await m.launch('image-organizer')
    expect(starts).toHaveBeenCalledTimes(3)
  })
})

describe('the record of when an app was started', () => {
  /** A stand-in for the usage record that remembers what it was asked. */
  function usageStub() {
    const times = new Map<string, number>()
    const stub = {
      recorded: [] as string[],
      lastUsed: (id: string): number | null => times.get(id) ?? null,
      record: vi.fn(async (id: string): Promise<boolean | void> => {
        stub.recorded.push(id)
        times.set(id, 1234)
      }),
      clear: vi.fn(async () => {
        times.clear()
      })
    }
    return stub
  }
  const lastUsedOf = (sent: AppView[][], id: string): (number | null | undefined)[] =>
    sent.map((views) => views.find((v) => v.app.id === id)?.lastUsed)

  it('records a good start once, before the views are sent, so they carry the time', async () => {
    const usage = usageStub()
    const sent: AppView[][] = []
    extra = { usage, emitApps: (list) => sent.push(list) }
    const m = await installed('image-organizer')
    await m.launch('image-organizer')
    expect(usage.recorded).toEqual(['image-organizer'])
    expect(sent.length).toBeGreaterThan(0)
    expect(lastUsedOf(sent, 'image-organizer').at(-1)).toBe(1234)
    expect(lastUsedOf(sent, 'image-organizer')).not.toContain(null)
  })

  it('records an install that starts its own app like any other start', async () => {
    const usage = usageStub()
    extra = { usage }
    const m = await installed('image-organizer')
    await m.launch('image-organizer', true)
    expect(usage.recorded).toEqual(['image-organizer'])
  })

  it('does not record a start dropped by the repeat rule', async () => {
    const usage = usageStub()
    extra = { usage }
    const m = await installed('image-organizer')
    await Promise.all([m.launch('image-organizer'), m.launch('image-organizer')])
    clock += LAUNCH_REPEAT_MS - 1
    await m.launch('image-organizer')
    expect(usage.recorded).toEqual(['image-organizer'])
    clock += 1
    await m.launch('image-organizer')
    expect(usage.recorded).toEqual(['image-organizer', 'image-organizer'])
  })

  it('does not record a start that failed', async () => {
    const usage = usageStub()
    extra = { usage }
    const m = await installed('image-organizer')
    starts.mockImplementation(() => program('error'))
    await expect(m.launch('image-organizer')).rejects.toThrow(/Couldn't start/)
    expect(usage.record).not.toHaveBeenCalled()
  })

  it('is not held up or failed by a record that cannot be written', async () => {
    const usage = usageStub()
    usage.record.mockImplementation(() => new Promise<void>(() => undefined))
    extra = { usage }
    const m = await installed('image-organizer')
    await expect(m.launch('image-organizer')).resolves.toBeUndefined()
  })

  it('sends the views once more when the write brought back older starts', async () => {
    const usage = usageStub()
    const times: Record<string, number> = {}
    usage.lastUsed = (id) => times[id] ?? null
    // What a record does whose file could not be read at start and can be now: the older starts are in memory only
    // after the write, and the promise says so.
    usage.record.mockImplementation(async (id: string) => {
      times[id] = 1234
      await Promise.resolve()
      times['image-tournament'] = 99
      return true
    })
    const sent: AppView[][] = []
    extra = { usage, emitApps: (list) => sent.push(list) }
    const m = await installed('image-organizer')
    await m.launch('image-organizer')
    await new Promise((r) => setTimeout(r, 0))
    expect(lastUsedOf(sent, 'image-tournament').at(-1)).toBe(99)
    expect(lastUsedOf(sent, 'image-organizer').at(-1)).toBe(1234)
  })

  it('sends nothing more when the write brought nothing back', async () => {
    const usage = usageStub()
    usage.record.mockImplementation(async () => false)
    const sent: AppView[][] = []
    extra = { usage, emitApps: (list) => sent.push(list) }
    const m = await installed('image-organizer')
    await m.launch('image-organizer')
    const count = sent.length
    await new Promise((r) => setTimeout(r, 0))
    expect(sent.length).toBe(count)
  })

  it('has lastUsed null for every app when there is no record', async () => {
    const sent: AppView[][] = []
    extra = { emitApps: (list) => sent.push(list) }
    const m = await installed('image-organizer')
    await m.launch('image-organizer')
    expect(sent.at(-1)!.every((v) => v.lastUsed === null)).toBe(true)
  })

  it('clearUsage sends the views again with no times', async () => {
    const usage = usageStub()
    const sent: AppView[][] = []
    extra = { usage, emitApps: (list) => sent.push(list) }
    const m = await installed('image-organizer')
    await m.launch('image-organizer')
    const before = sent.length
    await m.clearUsage()
    expect(usage.clear).toHaveBeenCalledTimes(1)
    expect(sent.length).toBe(before + 1)
    expect(sent.at(-1)!.every((v) => v.lastUsed === null)).toBe(true)
  })

  it('clearUsage sends the views again and passes the error on when the file could not be written', async () => {
    const usage = usageStub()
    usage.clear.mockImplementation(async () => {
      throw new Error('EPERM')
    })
    const sent: AppView[][] = []
    extra = { usage, emitApps: (list) => sent.push(list) }
    const m = await installed('image-organizer')
    await expect(m.clearUsage()).rejects.toThrow('EPERM')
    expect(sent).toHaveLength(1)
  })
})
