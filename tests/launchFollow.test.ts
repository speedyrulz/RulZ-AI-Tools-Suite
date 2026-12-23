import type { ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { AppView, InstalledInfo } from '@shared/types'
import { Store } from '../src/main/store'

vi.mock('electron', () => ({ shell: {}, app: { getPath: () => tmpdir() } }))
vi.mock('../src/main/process', async (original) => ({
  ...(await original<typeof import('../src/main/process')>()),
  launchDetached: vi.fn(),
  programsRunningFrom: vi.fn()
}))

const { AppManager, FOLLOW_EVERY_MS, HANDOFF_WITHIN_MS, LAUNCH_REPEAT_MS } = await import('../src/main/apps')
const { launchDetached, programsRunningFrom } = await import('../src/main/process')
const starts = vi.mocked(launchDetached)
const looks = vi.mocked(programsRunningFrom)

const ID = 'model-library'
let dir: string
let clock: number
let sent: AppView[][]
/** The last child started, to let a test end it. */
let child: EventEmitter

beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), 'rulz-follow-'))
  clock = 50_000
  sent = []
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
  vi.spyOn(performance, 'now').mockImplementation(() => clock)
  starts.mockReset()
  looks.mockReset()
  starts.mockImplementation(() => {
    child = new EventEmitter()
    queueMicrotask(() => child.emit('spawn'))
    return child as unknown as ChildProcess
  })
})
afterEach(async () => {
  vi.useRealTimers()
  vi.restoreAllMocks()
  await rm(dir, { recursive: true, force: true })
})

async function manager(): Promise<InstanceType<typeof AppManager>> {
  const store = new Store(join(dir, 'data'))
  await store.init()
  const appDir = join(dir, ID)
  await mkdir(appDir)
  const launchPath = join(appDir, 'start-windows.bat')
  await writeFile(launchPath, '')
  const info: InstalledInfo = {
    dir: appDir,
    launchPath,
    launchArgs: [],
    version: 'v1.0.0',
    method: 'zip',
    managed: true,
    installedAt: '2026-12-13T00:00:00.000Z',
    shortcuts: { desktop: null, startMenu: null },
    components: [],
    needsSetup: false
  }
  await store.setInstalled(ID, info)
  return new AppManager({
    store,
    catalogDir: join(dir, 'catalog'),
    downloadsDir: join(dir, 'downloads'),
    iconsDir: join(dir, 'icons'),
    emitApps: (list) => sent.push(list),
    emitJob: () => undefined,
    emitLog: () => undefined
  })
}

const badge = (): boolean | undefined => sent.at(-1)?.find((v) => v.app.id === ID)?.running
/** Lets the pending promises (the look at the programs) finish. */
const settle = async (): Promise<void> => {
  for (let i = 0; i < 5; i++) await Promise.resolve()
}

describe('an app whose starter hands over and exits', () => {
  it('stays Running while a program runs from its folder, and is looked for every 5 s', async () => {
    const m = await manager()
    looks.mockResolvedValue(['pythonw.exe'])
    await m.launch(ID)
    expect(badge()).toBe(true)
    clock += 2000
    child.emit('exit', 0, null)
    await settle()
    expect(badge()).toBe(true)
    expect(looks).toHaveBeenCalledTimes(1)
    expect(looks.mock.calls[0][0]).toBe(join(dir, ID))
    await vi.advanceTimersByTimeAsync(FOLLOW_EVERY_MS)
    expect(looks).toHaveBeenCalledTimes(2)
    await vi.advanceTimersByTimeAsync(FOLLOW_EVERY_MS * 3)
    expect(looks).toHaveBeenCalledTimes(5)
    expect(badge()).toBe(true)
  })

  it('stops being Running, and stops looking, when nothing runs from the folder any more', async () => {
    const m = await manager()
    looks.mockResolvedValueOnce(['pythonw.exe']).mockResolvedValue([])
    await m.launch(ID)
    child.emit('exit', 0, null)
    await settle()
    // The look at the program file (it goes to the real disk) is over before the fake clock moves: a look cut off by the
    // clock's jump would count the file as not answering, and send the views once more.
    await m.lookAtInstalls()
    expect(badge()).toBe(true)
    const before = sent.length
    await vi.advanceTimersByTimeAsync(FOLLOW_EVERY_MS)
    expect(badge()).toBe(false)
    expect(sent.length).toBe(before + 1)
    await vi.advanceTimersByTimeAsync(FOLLOW_EVERY_MS * 5)
    expect(looks).toHaveBeenCalledTimes(2)
  })

  it('is not Running when nothing runs from the folder at once', async () => {
    const m = await manager()
    looks.mockResolvedValue([])
    await m.launch(ID)
    child.emit('exit', 0, null)
    await settle()
    expect(badge()).toBe(false)
    await vi.advanceTimersByTimeAsync(FOLLOW_EVERY_MS * 3)
    expect(looks).toHaveBeenCalledTimes(1)
  })

  it('follows a hand-off that comes after a long first-run install, up to 15 minutes', async () => {
    expect(HANDOFF_WITHIN_MS).toBe(15 * 60_000)
    const m = await manager()
    looks.mockResolvedValue(['pythonw.exe'])
    await m.launch(ID)
    clock += 10 * 60_000
    child.emit('exit', 0, null)
    await settle()
    expect(looks).toHaveBeenCalledTimes(1)
    expect(badge()).toBe(true)
  })

  it('clears the badge at the first look when a late exit 0 was no hand-off', async () => {
    const m = await manager()
    looks.mockResolvedValue([])
    await m.launch(ID)
    clock += 10 * 60_000
    child.emit('exit', 0, null)
    await settle()
    expect(looks).toHaveBeenCalledTimes(1)
    expect(badge()).toBe(false)
  })

  it('is not followed after a failed exit, or one later than the hand-off time', async () => {
    const m = await manager()
    looks.mockResolvedValue(['pythonw.exe'])
    await m.launch(ID)
    child.emit('exit', 1, null)
    await settle()
    expect(looks).not.toHaveBeenCalled()
    expect(badge()).toBe(false)
    clock += LAUNCH_REPEAT_MS
    await m.launch(ID)
    clock += HANDOFF_WITHIN_MS
    child.emit('exit', 0, null)
    await settle()
    expect(looks).not.toHaveBeenCalled()
    expect(badge()).toBe(false)
  })

  it('lets a second Launch through while followed, with one look-up loop only', async () => {
    const m = await manager()
    looks.mockResolvedValue(['pythonw.exe'])
    await m.launch(ID)
    child.emit('exit', 0, null)
    await settle()
    clock += LAUNCH_REPEAT_MS
    await m.launch(ID)
    expect(starts).toHaveBeenCalledTimes(2)
    child.emit('exit', 0, null)
    await settle()
    await vi.advanceTimersByTimeAsync(FOLLOW_EVERY_MS)
    // The first look, then one per 5 s: not two loops.
    expect(looks).toHaveBeenCalledTimes(2)
  })

  it('keeps following when a look that began before a second hand-off finds nothing', async () => {
    const m = await manager()
    let finish: (v: string[]) => void = () => undefined
    looks.mockImplementationOnce(() => new Promise<string[]>((r) => (finish = r))).mockResolvedValue(['pythonw.exe'])
    await m.launch(ID)
    child.emit('exit', 0, null)
    await settle()
    expect(looks).toHaveBeenCalledTimes(1) // the look is still in flight
    clock += LAUNCH_REPEAT_MS
    await m.launch(ID)
    child.emit('exit', 0, null)
    await settle()
    finish([]) // the answer is from before the second launch
    await settle()
    expect(badge()).toBe(true)
    await vi.advanceTimersByTimeAsync(FOLLOW_EVERY_MS)
    expect(looks).toHaveBeenCalledTimes(2) // it looked again instead of ending
    expect(badge()).toBe(true)
    await vi.advanceTimersByTimeAsync(FOLLOW_EVERY_MS)
    expect(looks).toHaveBeenCalledTimes(3)
  })

  it('does not start a look while the last one is still going', async () => {
    const m = await manager()
    let finish: (v: string[]) => void = () => undefined
    looks.mockImplementation(() => new Promise<string[]>((r) => (finish = r)))
    await m.launch(ID)
    child.emit('exit', 0, null)
    await vi.advanceTimersByTimeAsync(FOLLOW_EVERY_MS * 4)
    expect(looks).toHaveBeenCalledTimes(1)
    expect(badge()).toBe(true)
    finish(['pythonw.exe'])
    await settle()
    await vi.advanceTimersByTimeAsync(FOLLOW_EVERY_MS)
    expect(looks).toHaveBeenCalledTimes(2)
  })

  it('refuses a repair or update like a running app, and the loop ends when the launcher quits', async () => {
    const m = await manager()
    looks.mockResolvedValue(['pythonw.exe'])
    await m.launch(ID)
    child.emit('exit', 0, null)
    await settle()
    await expect(m.uninstall(ID)).rejects.toThrow(/Close RulZ Model Library first/)
    await m.cancelAll()
    await vi.advanceTimersByTimeAsync(FOLLOW_EVERY_MS * 3)
    expect(looks).toHaveBeenCalledTimes(1)
  })
})
