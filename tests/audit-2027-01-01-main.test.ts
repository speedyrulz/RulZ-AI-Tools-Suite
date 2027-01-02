// Tests for the main process fixes from the launcher audit of 2027-01-01.
import { mkdir, mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { crc32, deflateRawSync } from 'node:zlib'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { findApp } from '@shared/catalog'
import type { InstalledInfo, JobState } from '@shared/types'

const held = vi.hoisted(() => ({ read: '', rename: '', home: '' }))
const busy = (): Promise<never> => Promise.reject(Object.assign(new Error('EBUSY: resource busy or locked'), { code: 'EBUSY' }))
// Another program (an antivirus, a sync tool) holds one file.
vi.mock('node:fs/promises', async (original) => {
  const real = await original<typeof import('node:fs/promises')>()
  const readFile = (path: unknown, ...more: unknown[]): unknown => (held.read && path === held.read ? busy() : (real.readFile as (...a: unknown[]) => unknown)(path, ...more))
  const rename = (from: unknown, to: unknown): unknown => (held.rename && from === held.rename ? busy() : (real.rename as (...a: unknown[]) => unknown)(from, to))
  return { ...real, default: { ...real, readFile, rename }, readFile, rename }
})
vi.mock('electron', () => ({ shell: {}, app: { isPackaged: true, getVersion: () => '1.0.0', getPath: () => held.home } }))
vi.mock('../src/main/process', async (original) => ({
  ...(await original<typeof import('../src/main/process')>()),
  runCommand: async () => 0,
  capture: async () => null,
  programsRunningFrom: async () => []
}))
vi.mock('../src/main/requirements', async (original) => ({
  ...(await original<typeof import('../src/main/requirements')>()),
  ensureRequirements: async () => []
}))

const { AppManager } = await import('../src/main/apps')
const { isFresh } = await import('../src/main/fresh')
const { clearEtags, dropSharedLists, getFetch, setFetch } = await import('../src/main/github')
const { JobNews } = await import('../src/main/jobNews')
const { checkSelfUpdate } = await import('../src/main/selfUpdate')
const { readInstalled, Store } = await import('../src/main/store')
const { LockAnswer, lockQuestion } = await import('../src/main/tray')

const fetchBefore = getFetch()
let dir: string
beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), 'rulz-audit-'))
  Object.assign(held, { read: '', rename: '', home: dir })
  clearEtags()
  dropSharedLists()
})
afterEach(async () => {
  held.read = held.rename = ''
  setFetch(fetchBefore)
  await rm(dir, { recursive: true, force: true, maxRetries: 3 })
})

describe('the list of installed apps', () => {
  it('is not replaced by an empty one when it is damaged and its backup is held by another program', async () => {
    const file = join(dir, 'installed.json')
    await writeFile(file, '{"llm-suite": {"dir":')
    await writeFile(`${file}.bak`, '{"llm-suite":{"dir":"D:/x"}}')
    held.read = `${file}.bak`
    await expect(readInstalled(file)).rejects.toThrow("installed.json.bak can't be read")
    held.read = ''
    expect(await readInstalled(file)).toEqual({ 'llm-suite': { dir: 'D:/x' } })
  })

  it('can be read after an editor saved it with a byte order mark', async () => {
    const file = join(dir, 'installed.json')
    await writeFile(file, '\uFEFF{"llm-suite":{"dir":"D:/x"}}')
    expect(await readInstalled(file)).toEqual({ 'llm-suite': { dir: 'D:/x' } })
    expect(await readdir(dir)).not.toContain('installed.json.damaged')
  })
})

describe('the settings', () => {
  const open = async (): Promise<InstanceType<typeof Store>> => {
    const store = new Store(dir)
    await store.init()
    return store
  }

  it('can be read after an editor saved them with a byte order mark', async () => {
    await writeFile(join(dir, 'settings.json'), '\uFEFF' + JSON.stringify({ installRoot: 'D:\\AI' }))
    const store = await open()
    expect(store.getSettings().installRoot).toBe('D:\\AI')
  })

  it('are not saved over a damaged file that could not be set aside', async () => {
    const file = join(dir, 'settings.json')
    await writeFile(file, '{"installRoot": "D:\\\\AI", "theme')
    held.rename = file
    const store = await open()
    try {
      await store.updateSettings({ closeOnLaunch: true })
      expect(await readFile(file, 'utf8')).toContain('D:\\\\AI')
      held.rename = ''
      await store.updateSettings({ checkUpdatesOnStart: false })
      expect(await readdir(dir)).toContain('settings.json.damaged')
      expect(JSON.parse(await readFile(file, 'utf8'))).toMatchObject({ closeOnLaunch: true, checkUpdatesOnStart: false })
    } finally {
      store.dispose()
    }
  })

  it.each(['null', '{}', '"x"'])('a list of hidden apps that holds %s counts as empty', async (text) => {
    await writeFile(join(dir, 'detect-hidden.json'), text)
    expect((await open()).isDetectHidden('llm-suite')).toBe(false)
  })
})

describe('the job news', () => {
  const now = Date.now()
  const news = (told: string[] = []): InstanceType<typeof JobNews> =>
    new JobNews({
      folder: join(dir, 'notes'),
      newsFile: join(dir, 'job-news.json'),
      now: () => now,
      timers: { set: () => 0, clear: () => undefined },
      emit: () => undefined,
      notify: (n) => told.push(n.body),
      settings: () => ({})
    })

  it('keeps the saved list and the rental checks when its file is held by another program at the start', async () => {
    const file = join(dir, 'job-news.json')
    const check = { app: 'rulz-trainer', endedAt: now - 1000, firstAt: null, quiet: [] }
    const saved = JSON.stringify({ version: 1, items: [], seen: [{ id: 'old', at: now - 1000 }], checks: [check] })
    await writeFile(file, saved)
    held.read = file
    const list = news()
    await list.start()
    const name = `${now - 500}-rulz-trainer-${'a'.repeat(8)}.json`
    await writeFile(join(dir, 'notes', name), JSON.stringify({ version: 1, app: 'rulz-trainer', key: 'a'.repeat(32), result: 'done', title: 'A run', where: 'pc', at: now - 500 }))
    await list.look()
    expect(list.checks()).toEqual([])
    held.read = ''
    expect(await readFile(file, 'utf8')).toBe(saved)
    // (the first look may still be waiting for the file: a look beside it returns at once)
    await vi.waitFor(async () => {
      await list.look()
      expect(list.state().items).toMatchObject([{ title: 'A run' }])
    }, { timeout: 4000 })
    expect(list.checks()).toEqual([check])
    expect(JSON.parse(await readFile(file, 'utf8')).checks).toEqual([check])
    list.dispose()
  })
})

describe('a clock that was put back', () => {
  it('an answer from the future is not fresh', () => {
    expect(isFresh(1000, 500, 1400)).toBe(true)
    expect(isFresh(1000, 500, 1500)).toBe(false)
    expect(isFresh(1000, 500, 900)).toBe(false)
  })

  it('does not stop the launcher from looking for its own update', async () => {
    let asked = 0
    setFetch(async () => {
      asked++
      return new Response('[]', { status: 200 })
    })
    const store = { loadCache: async () => ({ at: Date.now() + 365 * 86_400_000, version: '1.0.0', update: null }), saveCache: async () => undefined }
    await checkSelfUpdate(store as never)
    expect(asked).toBeGreaterThan(0)
  })
})

/** A zip with every file compressed, as GitHub's source archives are. */
function zip(files: Record<string, string>): Buffer<ArrayBuffer> {
  const parts: Buffer[] = []
  const list: Buffer[] = []
  let at = 0
  for (const [path, text] of Object.entries(files)) {
    const name = Buffer.from(path)
    const data = deflateRawSync(text)
    const common = Buffer.alloc(26)
    common.writeUInt16LE(20, 0)
    common.writeUInt16LE(8, 4)
    common.writeUInt32LE(crc32(text), 10)
    common.writeUInt32LE(data.length, 14)
    common.writeUInt32LE(Buffer.byteLength(text), 18)
    common.writeUInt16LE(name.length, 22)
    parts.push(Buffer.from('PK\x03\x04'), common, name, data)
    const rest = Buffer.alloc(14)
    rest.writeUInt32LE(at, 10)
    list.push(Buffer.from('PK\x01\x02'), Buffer.from([20, 0]), common, rest, name)
    at += 30 + name.length + data.length
  }
  const directory = Buffer.concat(list)
  const end = Buffer.alloc(18)
  end.writeUInt16LE(list.length / 5, 4)
  end.writeUInt16LE(list.length / 5, 6)
  end.writeUInt32LE(directory.length, 8)
  end.writeUInt32LE(at, 12)
  return Buffer.concat([...parts, directory, Buffer.from('PK\x05\x06'), end])
}

it('an update that stops half-way says so, and can be done again although the app was installed with git', async () => {
  const appDir = join(dir, 'App')
  const app = findApp('rulz-trainer')!
  // A folder where the new version has a file: copying the files over the old ones fails.
  await mkdir(join(appDir, 'main.py'), { recursive: true })
  setFetch(async (url) => {
    if (url.includes('/commits?')) return new Response(JSON.stringify([{ sha: 'b'.repeat(40), commit: { message: 'x', committer: null } }]), { status: 200 })
    if (url.includes('/zipball/')) return new Response(zip({ 'repo-b/a.py': 'new', 'repo-b/main.py': 'new' }), { status: 200 })
    return new Response('', { status: 404 })
  })
  const info: InstalledInfo = {
    dir: appDir, launchPath: join(appDir, app.launch.target), launchArgs: [], version: 'a'.repeat(40), method: 'git', managed: true, installedAt: '2026-01-01',
    shortcuts: { desktop: null, startMenu: null }, components: [], needsSetup: false
  }
  const store = new Store(dir)
  await store.init()
  await store.setInstalled(app.id, info)
  const jobs: JobState[] = []
  const manager = new AppManager({ store, catalogDir: dir, downloadsDir: join(dir, 'downloads'), iconsDir: join(dir, 'icons'), emitApps: () => undefined, emitJob: (j: JobState) => jobs.push(j), emitLog: () => undefined } as never)
  await manager.update(app.id)
  await vi.waitFor(() => expect(jobs.at(-1)?.phase).toBe('error'), { timeout: 10_000, interval: 20 })
  expect(jobs.at(-1)!.error).toContain(`Only some of ${app.name}'s files were replaced`)
  expect(store.getInstalled(app.id)).toEqual({ ...info, method: 'archive' })
})

it('a quit while settings are restored is asked about', () => {
  expect(lockQuestion('The launcher is restoring settings: try again in a moment.')).toMatchObject({
    message: 'The launcher is restoring settings.',
    buttons: ['Keep waiting', 'Quit anyway']
  })
})

it('"Quit anyway" holds for that one quit, and is asked again after the quit was called off', () => {
  const answer = new LockAnswer()
  let asked = 0
  const quit = (says: boolean, doing: string | null = 'The launcher is restoring settings: wait.'): boolean => answer.mayQuit(doing, () => (asked++, says))
  expect([quit(false), asked]).toEqual([false, 1])
  expect([quit(true), quit(false), asked]).toEqual([true, true, 2])
  // "Keep waiting" on the question about a vast.ai instance that is being destroyed
  answer.calledOff()
  expect([quit(false), asked]).toEqual([false, 3])
  // another restore later on
  expect([quit(true), quit(false, null), quit(false), asked]).toEqual([true, true, false, 5])
})

it('the graphics cards are read again after the clock was put back', async () => {
  const { GpuFacts } = await import('../src/main/flowFacts')
  let now = 10_000_000
  let reads = 0
  const facts = new GpuFacts(async () => (reads++, []), () => now)
  await facts.get()
  await facts.get()
  expect(reads).toBe(1)
  now -= 3_600_000
  await facts.get()
  expect(reads).toBe(2)
})
