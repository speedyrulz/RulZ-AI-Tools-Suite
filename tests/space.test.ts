import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { GB } from '@shared/maintenance'
import { spaceWarnings, type SpaceNeed, type SpaceWarning } from '@shared/space'
import type { LogLine } from '@shared/ipc'
import type { InstalledInfo, JobState } from '@shared/types'
import { Reach, type ReachFs } from '../src/main/reach'
import { Store } from '../src/main/store'

vi.mock('electron', () => ({ shell: {}, app: { getPath: () => tmpdir() } }))
vi.mock('../src/main/process', async (original) => ({
  ...(await original<typeof import('../src/main/process')>()),
  programsRunningFrom: vi.fn(async () => [])
}))

// A Windows folder path is not a full path on Linux, where these tests may run too.
vi.mock('../src/main/archive', async (original) => ({
  ...(await original<typeof import('../src/main/archive')>()),
  installFolder: async (dir: string) => dir
}))

const { AppManager } = await import('../src/main/apps')

const need = (over: Partial<SpaceNeed> = {}): SpaceNeed => ({
  appId: 'a',
  name: 'App A',
  kind: 'source',
  update: false,
  dir: 'D:\\Apps\\a',
  downloadSize: null,
  ...over
})

/** "drive level" of each warning. */
const levels = (w: SpaceWarning[]): string[] => w.map((x) => `${x.drive} ${x.level}`)

describe('spaceWarnings', () => {
  const C = 'C:\\Temp'
  const room = 100 * GB

  it.each([
    ['source install, plenty', {}, 20 * GB, []],
    ['source install, under 20', {}, 20 * GB - 1, ['D: warn']],
    ['source install, 5', {}, 5 * GB, ['D: warn']],
    ['source install, under 5', {}, 5 * GB - 1, ['D: danger']],
    ['source update, 15', { update: true }, 15 * GB, []],
    ['source update, 5', { update: true }, 5 * GB, []],
    ['source update, under 5', { update: true }, 5 * GB - 1, ['D: danger']],
    // 3 x 2 GB + 0.5 GB on the app's drive.
    ['zip, enough', { kind: 'zip' as const, downloadSize: 2 * GB }, 6.5 * GB, []],
    ['zip, short', { kind: 'zip' as const, downloadSize: 2 * GB }, 6.5 * GB - 1, ['D: warn']],
    ['installer, the download fits', { kind: 'installer' as const, downloadSize: 2 * GB }, 2 * GB, ['D: warn']],
    ['installer, less than the download', { kind: 'installer' as const, downloadSize: 2 * GB }, 2 * GB - 1, ['D: danger']],
    ['small zip, under 0.5', { kind: 'zip' as const, downloadSize: 0.1 * GB }, 0.5 * GB - 1, ['D: danger']],
    ['unknown size, enough', { kind: 'zip' as const }, 1.5 * GB, []],
    ['unknown size, short', { kind: 'zip' as const }, 1.3 * GB, ['D: warn']]
  ])('%s', (_name, over, free, expected) => {
    expect(levels(spaceWarnings([need(over)], C, new Map([['D:', free], ['C:', room]])))).toEqual(expected)
  })

  it('adds the download up when it is one drive, with one margin', () => {
    const zip = need({ kind: 'zip', downloadSize: 2 * GB })
    expect(spaceWarnings([zip], 'D:\\Temp', new Map([['D:', 8.5 * GB]]))).toEqual([])
    expect(levels(spaceWarnings([zip], 'D:\\Temp', new Map([['D:', 8.5 * GB - 1]])))).toEqual(['D: warn'])
  })

  it('needs one download size on a separate downloads drive', () => {
    const zip = need({ kind: 'zip', downloadSize: 2 * GB })
    expect(spaceWarnings([zip], C, new Map([['D:', room], ['C:', 2.5 * GB]]))).toEqual([])
    expect(levels(spaceWarnings([zip], C, new Map([['D:', room], ['C:', 2.5 * GB - 1]])))).toEqual(['C: warn'])
  })

  it('warns about a source app downloads drive under 5 GB, with its own text', () => {
    const update = need({ update: true, name: 'RulZ Image Grid' })
    expect(spaceWarnings([update], C, new Map([['D:', room], ['C:', 5 * GB]]))).toEqual([])
    expect(spaceWarnings([update], C, new Map([['D:', room], ['C:', 3.1 * GB]]))).toEqual([
      { drive: 'C:', level: 'warn', appIds: ['a'], text: 'C: has 3.1 GB free. Downloads go there first, so updating RulZ Image Grid may run out of space.' }
    ])
  })

  it('writes the real numbers, rounded down', () => {
    const [w] = spaceWarnings([need({ name: 'RulZ AI Trainer' })], C, new Map([['D:', 12.49 * GB], ['C:', room]]))
    expect(w.text).toBe('D: has 12.4 GB free. Installing RulZ AI Trainer may run out of space.')
    const [d] = spaceWarnings([need()], C, new Map([['D:', 5 * GB - 1], ['C:', room]]))
    expect(d.text).toBe('D: has 4.9 GB free. Installing App A will probably run out of space.')
  })

  it('takes the largest need per drive, not the sum, and names them all once', () => {
    const zips = ['a', 'b', 'c'].map((appId) => need({ appId, kind: 'zip', update: true, downloadSize: 2 * GB }))
    expect(spaceWarnings(zips, C, new Map([['D:', 6.5 * GB], ['C:', room]]))).toEqual([])
    expect(spaceWarnings(zips, C, new Map([['D:', 6 * GB], ['C:', room]]))).toEqual([
      { drive: 'D:', level: 'warn', appIds: ['a', 'b', 'c'], text: 'D: has 6.0 GB free. Updating 3 apps may run out of space.' }
    ])
  })

  it('says an unknown drive for installs only', () => {
    const free = new Map<string, number | null>([['D:', null], ['C:', room]])
    expect(spaceWarnings([need()], C, free).map((w) => w.text)).toEqual(['Free space on D: is not known.'])
    expect(spaceWarnings([need({ update: true })], C, free)).toEqual([])
    expect(spaceWarnings([need({ dir: '\\\\server\\share\\a' })], C, free)).toEqual([
      { drive: '', level: 'unknown', appIds: ['a'], text: 'Free space not known.' }
    ])
    expect(spaceWarnings([need({ dir: '\\\\server\\share\\a', update: true })], C, free)).toEqual([])
  })

  it('names only the apps that the worst level is true of', () => {
    const needs = [need({ kind: 'zip', update: true, downloadSize: 2 * GB }), need({ appId: 'b', name: 'B', kind: 'zip', update: true, downloadSize: 0.1 * GB })]
    const [w] = spaceWarnings(needs, 'C:\\Temp', new Map([['C:', 500 * GB], ['D:', 0.6 * GB]]))
    expect(w.level).toBe('danger')
    expect(w.text).toContain('Updating App A will')
  })

  it('puts danger first', () => {
    const needs = [need({ dir: 'C:\\a' }), need({ appId: 'b', dir: 'D:\\b' }), need({ appId: 'c', dir: 'E:\\c' })]
    const free = new Map<string, number | null>([['C:', 10 * GB], ['D:', GB], ['E:', null]])
    expect(levels(spaceWarnings(needs, 'C:\\Temp', free))).toEqual(['D: danger', 'C: warn', 'E: unknown'])
  })
})

describe('AppManager and free space', () => {
  const ZIP = 'image-organizer'
  let dir: string
  beforeEach(async () => {
    dir = await mkdtemp(join(tmpdir(), 'rulz-space-'))
  })
  afterEach(async () => {
    vi.restoreAllMocks()
    await rm(dir, { recursive: true, force: true })
  })

  /** What the zip app's work does after the check has started: held until the test ends it. */
  async function setup(statfs: ReachFs['statfs']) {
    const store = new Store(join(dir, 'data'))
    await store.init()
    const info: InstalledInfo = {
      dir: 'D:\\Apps\\organizer',
      launchPath: 'D:\\Apps\\organizer\\app.exe',
      launchArgs: [],
      version: 'v1.0.0',
      method: 'zip',
      managed: true,
      installedAt: '2026-12-01T00:00:00.000Z',
      shortcuts: { desktop: null, startMenu: null },
      components: [],
      needsSetup: false
    }
    await store.setInstalled(ZIP, info)
    const jobs: JobState[] = []
    const lines: string[] = []
    const events: SpaceWarning[][] = []
    const m = new AppManager({
      store,
      catalogDir: join(dir, 'catalog'),
      downloadsDir: 'C:\\Temp',
      iconsDir: join(dir, 'icons'),
      emitApps: () => undefined,
      emitJob: (j) => jobs.push(j),
      emitLog: (l: LogLine[]) => lines.push(...l.map((x) => x.line)),
      emitSpace: (w) => events.push(w),
      reach: new Reach({ stat: async () => ({}), statfs, limitMs: 100, userLimitMs: 100 })
    })
    let fail!: () => void
    const held = new Promise<never>((_resolve, reject) => (fail = () => reject(new Error('offline'))))
    held.catch(() => undefined)
    const parts = m as unknown as { ensurePrerequisites(): Promise<void>; requireRelease(): Promise<never> }
    vi.spyOn(parts, 'ensurePrerequisites').mockResolvedValue()
    vi.spyOn(parts, 'requireRelease').mockReturnValue(held)
    const finish = async (): Promise<void> => {
      fail()
      await vi.waitFor(() => expect(jobs.at(-1)?.phase).toBe('error'))
    }
    return { m, jobs, lines, events, finish }
  }

  const bytes = (n: number) => async () => ({ bavail: n, bsize: 1 })

  it('drops what is malformed and reads each drive once', async () => {
    const statfs = vi.fn(bytes(1024))
    const { m } = await setup(statfs)
    const got = await m.space([{ appId: ZIP }, { appId: ZIP, dir: 'D:\\x' }, { appId: 'rulz-trainer', dir: 'D:\\y' }])
    expect(levels(got)).toEqual(['C: danger', 'D: danger'])
    expect(statfs).toHaveBeenCalledTimes(2)
    const bad = [null, 5, { appId: 3 }, { appId: 'nope' }, { appId: ZIP, dir: 7 }, { appId: ZIP, dir: 'D:\\'.padEnd(1001, 'x') }, { appId: 'rulz-trainer' }]
    expect(await m.space(bad as unknown as { appId: string }[])).toEqual([])
    expect(await m.space('x' as unknown as [])).toEqual([])
    expect(await m.space(Array.from({ length: 101 }, () => ({ appId: ZIP })))).toEqual([])
  })

  it('reads a folder pasted with quotes or spaces as an install does', async () => {
    const { m } = await setup(bytes(1024))
    for (const pasted of ['"D:\\x"', '  D:\\x ']) expect(levels(await m.space([{ appId: ZIP, dir: pasted }]))).toContain('D: danger')
  })

  it('logs one line and sends one event for an update', async () => {
    const { m, lines, events, finish } = await setup(bytes(1024))
    await m.update(ZIP)
    await vi.waitFor(() => expect(events).toHaveLength(1))
    await finish()
    expect(lines.filter((l) => l.startsWith('Warning: '))).toHaveLength(1)
    expect(events).toHaveLength(1)
  })

  it('says nothing for a repair', async () => {
    const { m, lines, events, finish } = await setup(bytes(1024))
    const space = vi.spyOn(m, 'space')
    await m.repair(ZIP)
    // The job is held meanwhile, so an answer would still be told.
    await new Promise((r) => setTimeout(r, 50))
    expect(space).not.toHaveBeenCalled()
    await finish()
    expect(lines.filter((l) => l.startsWith('Warning: '))).toEqual([])
    expect(events).toEqual([])
  })

  it('only logs for an install, which the dialog has announced', async () => {
    const { m, lines, events, finish } = await setup(bytes(1024))
    await m.install('image-grid', {
      dir: 'D:\\Apps\\grid',
      desktopShortcut: false,
      startMenuShortcut: false,
      components: [],
      launchAfter: false,
      installPrerequisites: false
    })
    await vi.waitFor(() => expect(lines.filter((l) => l.startsWith('Warning: '))).toHaveLength(1))
    await finish()
    expect(events).toEqual([])
  })

  it.each([
    ['throws', () => Promise.reject(Object.assign(new Error('EIO'), { code: 'EIO' }))],
    ['never answers', () => new Promise<never>(() => undefined)]
  ])('leaves an update as it is when the check %s', async (_name, statfs) => {
    const { m, jobs, lines, events, finish } = await setup(statfs)
    await m.update(ZIP)
    await finish()
    const count = lines.length
    await new Promise((r) => setTimeout(r, 250))
    expect(jobs.at(-1)?.error).toBe('offline')
    expect(lines).toHaveLength(count)
    expect(lines.filter((l) => l.startsWith('Warning: '))).toEqual([])
    expect(events).toEqual([])
  })

  it('logs nothing when the answer comes after the job ended', async () => {
    let answer!: (s: { bavail: number; bsize: number }) => void
    const slow = new Promise<{ bavail: number; bsize: number }>((r) => (answer = r))
    const { m, lines, events, finish } = await setup(() => slow)
    await m.update(ZIP)
    await finish()
    const count = lines.length
    answer({ bavail: 1, bsize: 1 })
    await new Promise((r) => setTimeout(r, 250))
    expect(lines).toHaveLength(count)
    expect(events).toEqual([])
  })
})
