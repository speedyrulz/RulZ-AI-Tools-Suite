// M3 of the 2026-12-22 launcher audit: the start looks into Windows' installed-apps list with ONE PowerShell run for all
// installer apps that are not installed, not one per app.
import { mkdir, mkdtemp, readdir, rm, utimes, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { CATALOG, findApp } from '@shared/catalog'
import type { InstalledInfo } from '@shared/types'
import { Store } from '../src/main/store'

const where = vi.hoisted(() => ({ scripts: [] as string[], out: '', during: async (): Promise<void> => undefined }))
vi.mock('electron', () => ({ shell: {}, app: { getPath: () => tmpdir() } }))
vi.mock('../src/main/process', async (original) => ({
  ...(await original<typeof import('../src/main/process')>()),
  powershell: async (script: string) => {
    where.scripts.push(script)
    await where.during()
    return where.out
  }
}))

const { AppManager } = await import('../src/main/apps')

const LLM = 'llm-suite'
const AGENT = 'coding-agent'
let root: string
const localAppData = process.env.LOCALAPPDATA

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), 'rulz-uninstall-'))
  where.scripts = []
  where.out = ''
  where.during = async () => undefined
  // No detect path of the real PC may count.
  process.env.LOCALAPPDATA = join(root, 'local')
})
afterEach(async () => {
  if (localAppData === undefined) delete process.env.LOCALAPPDATA
  else process.env.LOCALAPPDATA = localAppData
  await rm(root, { recursive: true, force: true })
})

async function manager(): Promise<{ m: InstanceType<typeof AppManager>; store: Store }> {
  const store = new Store(join(root, 'data'))
  await store.init()
  const m = new AppManager({
    store,
    catalogDir: join(root, 'catalog'),
    downloadsDir: join(root, 'downloads'),
    iconsDir: join(root, 'icons'),
    emitApps: () => undefined,
    emitJob: () => undefined,
    emitLog: () => undefined
  })
  return { m, store }
}

const line = (name: string, location: string): string => JSON.stringify({ n: name, l: location, u: '', v: '1.2.3' })

describe('the start-up search of the installed-apps list', () => {
  it('is one run for every installer app that is missing, and each app gets its own entry', async () => {
    const llmDir = join(root, 'llm')
    const agentDir = join(root, 'agent')
    for (const [dir, id] of [[llmDir, LLM], [agentDir, AGENT]] as const) {
      await mkdir(dir, { recursive: true })
      await writeFile(join(dir, findApp(id)!.launch.target), '')
    }
    where.out = [line('RulZ Coding Agent', agentDir), line('Something else', root), line('RulZ LLM Suite', llmDir)].join('\r\n')
    const { m, store } = await manager()
    await m.detectInstalls()
    expect(where.scripts.length).toBe(1)
    // Every missing installer app's name is in that one search.
    const wanted = CATALOG.filter((a) => a.install.kind === 'installer').map((a) => (a.install as { uninstallName: string }).uninstallName)
    for (const n of wanted) expect(where.scripts[0]).toContain(`'${n}'`)
    expect(store.getInstalled(LLM)?.dir).toBe(llmDir)
    expect(store.getInstalled(AGENT)?.dir).toBe(agentDir)
    expect(store.getInstalled(LLM)?.version).toBe('v1.2.3')
  })

  it('does not replace an install that was made while the search ran', async () => {
    const oldDir = join(root, 'found')
    const newDir = join(root, 'new')
    await mkdir(oldDir, { recursive: true })
    await writeFile(join(oldDir, findApp(LLM)!.launch.target), '')
    where.out = line('RulZ LLM Suite', oldDir)
    const { m, store } = await manager()
    where.during = async () => {
      await store.setInstalled(LLM, { dir: newDir, launchPath: join(newDir, 'a.exe'), version: 'v9.0.0', managed: true } as InstalledInfo)
    }
    await m.detectInstalls()
    expect(where.scripts.length).toBe(1)
    expect(store.getInstalled(LLM)?.dir).toBe(newDir)
  })

  it('does not run at all when no app needs it', async () => {
    const { m, store } = await manager()
    // Every installer app is installed already.
    for (const a of CATALOG.filter((x) => x.install.kind === 'installer')) {
      const dir = join(root, a.id)
      await mkdir(dir, { recursive: true })
      await writeFile(join(dir, a.launch.target), '')
      await store.setInstalled(a.id, {
        dir,
        launchPath: join(dir, a.launch.target),
        launchArgs: [],
        version: 'v1',
        method: 'installer',
        managed: true,
        installedAt: '',
        shortcuts: { desktop: null, startMenu: null },
        components: [],
        needsSetup: false
      } as never)
    }
    await m.detectInstalls()
    expect(where.scripts.length).toBe(0)
  })
})

describe('leftover downloads', () => {
  it('go also while the launcher runs, but never during a job, and not when they are recent', async () => {
    const { m } = await manager()
    const dir = join(root, 'downloads')
    await mkdir(dir, { recursive: true })
    const old = join(dir, 'old.zip')
    const part = join(dir, 'half.zip.part')
    const twoHours = new Date(Date.now() - 2 * 3600_000)
    for (const f of [old, part]) {
      await writeFile(f, 'x')
      await utimes(f, twoHours, twoHours)
    }
    await writeFile(join(dir, 'new.zip'), 'x')
    const x = m as unknown as { cleanDownloads(): Promise<void>; hasActiveJobs(): boolean }
    const busy = vi.spyOn(x, 'hasActiveJobs').mockReturnValue(true)
    await x.cleanDownloads()
    expect((await readdir(dir)).sort()).toEqual(['half.zip.part', 'new.zip', 'old.zip'])
    busy.mockReturnValue(false)
    await x.cleanDownloads()
    expect((await readdir(dir)).sort()).toEqual(['half.zip.part', 'new.zip'])
  })
})
