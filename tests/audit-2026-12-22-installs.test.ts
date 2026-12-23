// Tests for the install and update fixes from the launcher audit of 2026-12-22.
import { existsSync } from 'node:fs'
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { findApp } from '@shared/catalog'
import type { InstalledInfo, JobState } from '@shared/types'
import { clearEtags, dropSharedLists, getFetch, setFetch } from '../src/main/github'
import { Store } from '../src/main/store'

const where = vi.hoisted(() => ({ home: '', runs: [] as string[][] }))
vi.mock('electron', () => ({
  shell: {},
  app: { getPath: (name: string) => (name === 'desktop' ? `${where.home}/desktop` : where.home) }
}))
// No git, setup program or PowerShell is started: what would run is recorded and "succeeds".
vi.mock('../src/main/process', async (original) => ({
  ...(await original<typeof import('../src/main/process')>()),
  runCommand: async (run: string[]) => {
    where.runs.push(run)
    return 0
  },
  capture: async (_file: string, args: string[]) => (args[0] === '--version' ? 'git version 2.50.0' : ''),
  programsRunningFrom: async () => []
}))
// (what this PC has is not the subject)
vi.mock('../src/main/requirements', async (original) => ({
  ...(await original<typeof import('../src/main/requirements')>()),
  ensureRequirements: async () => []
}))

const { AppManager } = await import('../src/main/apps')
const { capture } = await vi.importActual<typeof import('../src/main/process')>('../src/main/process')

const original = getFetch()
const appData = process.env.APPDATA
let dir: string
beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), 'rulz-audit-'))
  where.home = dir
  where.runs = []
  process.env.APPDATA = join(dir, 'appdata')
  clearEtags()
  dropSharedLists()
})
afterEach(async () => {
  setFetch(original)
  if (appData === undefined) delete process.env.APPDATA
  else process.env.APPDATA = appData
  await rm(dir, { recursive: true, force: true })
})

function record(appDir: string, extra: Partial<InstalledInfo>): InstalledInfo {
  return {
    dir: appDir,
    launchPath: join(appDir, 'app.exe'),
    launchArgs: [],
    version: 'v1.0.0',
    method: 'zip',
    managed: true,
    installedAt: '',
    shortcuts: { desktop: null, startMenu: null },
    components: [],
    needsSetup: false,
    ...extra
  }
}

async function manager(): Promise<{ m: InstanceType<typeof AppManager>; store: Store; end: () => Promise<JobState> }> {
  const store = new Store(join(dir, 'data'))
  await store.init()
  const jobs: JobState[] = []
  const m = new AppManager({
    store,
    catalogDir: join(dir, 'catalog'),
    downloadsDir: join(dir, 'downloads'),
    iconsDir: join(dir, 'icons'),
    emitApps: () => undefined,
    emitJob: (j) => jobs.push(j),
    emitLog: () => undefined
  })
  const end = (): Promise<JobState> =>
    vi.waitFor(
      () => {
        const last = jobs.at(-1)
        if (!last || !['done', 'error', 'cancelled'].includes(last.phase)) throw new Error('still running')
        return last
      },
      { timeout: 10_000, interval: 20 }
    )
  return { m, store, end }
}

describe('a damaged installed.json', () => {
  const file = (): string => join(dir, 'data', 'installed.json')
  const start = async (): Promise<Store> => {
    const s = new Store(join(dir, 'data'))
    await s.init()
    s.dispose()
    return s
  }

  it('is still replaced by the backup at the second start after the damage', async () => {
    await mkdir(join(dir, 'data'), { recursive: true })
    await writeFile(file(), JSON.stringify({ x: record('C:\\x', {}) }))
    await start() // keeps the backup copy
    await writeFile(file(), '{"x": {')
    expect((await start()).getInstalled('x')?.dir).toBe('C:\\x')
    // Nothing was installed or changed in that run.
    expect((await start()).getInstalled('x')?.dir).toBe('C:\\x')
    expect(JSON.parse(await readFile(file(), 'utf8'))).toHaveProperty('x')
  })

  it('that an older launcher only set aside comes back from the backup', async () => {
    await mkdir(join(dir, 'data'), { recursive: true })
    await writeFile(`${file()}.bak`, JSON.stringify({ x: record('C:\\x', {}) }))
    expect((await start()).getInstalled('x')?.dir).toBe('C:\\x')
  })

  it('starts empty when the backup is no list either', async () => {
    await mkdir(join(dir, 'data'), { recursive: true })
    await writeFile(file(), '')
    await writeFile(`${file()}.bak`, 'null')
    expect((await start()).getInstalled('x')).toBeNull()
  })
})

describe('a source app', () => {
  const trainer = findApp('rulz-trainer')!

  it('that was updated from the archive over its clone keeps updating from the archive', async () => {
    const asked: string[] = []
    setFetch(async (url) => {
      asked.push(url)
      if (url.includes('/commits?')) {
        return new Response(JSON.stringify([{ sha: 'b'.repeat(40), commit: { message: 'x', committer: null } }]), { status: 200 })
      }
      return new Response('', { status: 500 })
    })
    const appDir = join(dir, 'Trainer')
    await mkdir(join(appDir, '.git'), { recursive: true })
    const { m, store, end } = await manager()
    await store.setInstalled(trainer.id, record(appDir, { method: 'archive', version: 'a'.repeat(40) }))
    await m.update(trainer.id)
    await end()
    expect(asked.some((u) => u.includes(`/zipball/${'b'.repeat(40)}`))).toBe(true)
    expect(where.runs.filter((r) => r[0] === 'git')).toEqual([])
  })

  it('that is a clone still updates with git', async () => {
    setFetch(async () => new Response('', { status: 500 }))
    const appDir = join(dir, 'Trainer')
    await mkdir(join(appDir, '.git'), { recursive: true })
    const { m, store, end } = await manager()
    await store.setInstalled(trainer.id, record(appDir, { method: 'git', version: 'a'.repeat(40) }))
    await m.update(trainer.id)
    // The stand-in git names no branch, which the git update refuses: it was the git update that ran.
    expect((await end()).error).toMatch(/not on a branch/)
  })

  it('whose folder is gone says so on Repair', async () => {
    const { m, store } = await manager()
    await store.setInstalled(trainer.id, record(join(dir, 'Gone'), { method: 'git' }))
    await expect(m.repair(trainer.id)).rejects.toThrow(/folder .*Gone is missing/)
  })
})

describe('a setup program that has installed the app', () => {
  it("isn't undone by a shortcut that can't be removed", async () => {
    const app = findApp('coding-agent')!
    if (app.install.kind !== 'installer') throw new Error('not an installer app')
    const name = app.install.asset.replace(/^\^|\$$/g, '').replace('[\\d.]+', '2.0.0').replace(/\\/g, '')
    setFetch(async (url) => {
      if (url.includes('/releases?')) {
        const tag = `${app.tagPrefix}2.0.0`
        const assets = [{ name, size: 3, browser_download_url: 'https://example.test/setup.exe' }]
        return new Response(JSON.stringify([{ tag_name: tag, name: tag, published_at: null, prerelease: false, draft: false, html_url: '', body: '', assets }]))
      }
      return new Response('abc')
    })
    // A folder in the shortcut's place can't be deleted as a file, as a shortcut another program holds can't.
    const lnk = join(dir, 'desktop', `${app.install.shortcutName}.lnk`)
    await mkdir(lnk, { recursive: true })
    const appDir = join(dir, 'Agent')
    await mkdir(appDir)
    await writeFile(join(appDir, app.launch.target), '')
    const { m, store, end } = await manager()
    await store.setInstalled(app.id, record(appDir, { method: 'installer', launchPath: join(appDir, app.launch.target) }))
    await m.update(app.id)
    const job = await end()
    expect(job.error).toBeUndefined()
    expect(job.phase).toBe('done')
    expect(store.getInstalled(app.id)?.version).toBe('v2.0.0')
    expect(existsSync(lnk)).toBe(true)
  })
})

describe('capture', () => {
  const warn = ['-e', "console.error('warning: x')"]
  it('gives stderr for a program that wrote nothing else, unless only stdout counts', async () => {
    expect(await capture(process.execPath, warn, 20_000)).toBe('warning: x')
    // An empty `git status` with a warning is a clean folder, not one with local changes.
    expect(await capture(process.execPath, warn, 20_000, undefined, true)).toBe('')
  }, 45_000)
})
