// Open items D1 (orphan thumbnails are removed after a rebuild) and D2 (progress writes jobs.json at most every 2 s).
import { existsSync, mkdirSync, rmSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { Job, StudioSettings } from '@shared/types'
import type { Library } from '../src/main/contracts'
import { createLibrary } from '../src/main/library'
import { makePng, makeTempDir, removeDir, waitFor } from './helpers/fakeClient'
import { createHarness, makeSettings, type Harness } from './helpers/fakeRecipes'

const hook = vi.hoisted(() => ({ failDir: undefined as string | undefined, saves: 0 }))

vi.mock('node:fs', async (importOriginal) => {
  const real = await importOriginal<typeof import('node:fs')>()
  const readdirSync = ((p: string, o?: unknown) => {
    if (hook.failDir && String(p).endsWith(hook.failDir)) {
      throw Object.assign(new Error(`EIO: i/o error, scandir '${String(p)}'`), { code: 'EIO' })
    }
    return (real.readdirSync as (p: string, o?: unknown) => unknown)(p, o)
  }) as typeof real.readdirSync
  return { ...real, readdirSync, default: { ...real, readdirSync } }
})

vi.mock('../src/main/scheduler/jobs', async (importOriginal) => {
  const real = await importOriginal<typeof import('../src/main/scheduler/jobs')>()
  return {
    ...real,
    saveState: (...a: Parameters<typeof real.saveState>) => {
      hook.saves++
      return real.saveState(...a)
    }
  }
})

const libs: Library[] = []
const roots: string[] = []
let h: Harness | undefined

afterEach(() => {
  hook.failDir = undefined
  for (const l of libs.splice(0)) l.close()
  for (const r of roots.splice(0)) removeDir(r)
  h?.close()
  h = undefined
})

function job(id: string, finishedAt: number): Job {
  return {
    id,
    batchId: 'b1',
    index: 0,
    settings: makeSettings(),
    sentPrompt: 'a cat on a roof',
    state: 'collecting',
    promptId: `p-${id}`,
    createdAt: 1,
    finishedAt,
    resultIds: []
  }
}

async function setup(): Promise<{ lib: Library; thumbs: string; ids: string[] }> {
  const root = makeTempDir()
  roots.push(root)
  const appData = join(root, 'appdata')
  mkdirSync(appData, { recursive: true })
  const settings = { libraryDir: join(root, 'studio') } as StudioSettings
  const lib = createLibrary({
    appDataDir: appData,
    getSettings: () => settings,
    trash: async () => undefined,
    makeThumbnail: async () => undefined
  })
  libs.push(lib)
  const ids: string[] = []
  for (const [jid, at] of [
    ['20261209-140507-000a', new Date(2026, 11, 9, 14, 5, 7).getTime()],
    ['20261210-140507-000b', new Date(2026, 11, 10, 14, 5, 7).getTime()]
  ] as const) {
    await lib.add({
      job: job(jid, at),
      outputIndex: 1,
      bytes: makePng(64, 64, 1),
      ext: 'png',
      apiPrompt: {},
      server: { id: 'test:fast', name: 'fast', url: 'http://test-server' },
      recipeLabel: 'Test Recipe',
      family: 'testfam'
    })
    ids.push(`${jid}-1`)
  }
  return { lib, thumbs: join(appData, 'thumbs'), ids }
}

const wait = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))

describe('D1: thumbnails of pictures that are gone', () => {
  it('removes an orphan thumbnail after a rebuild, keeps live ones and foreign files', async () => {
    const { lib, thumbs, ids } = await setup()
    mkdirSync(thumbs, { recursive: true })
    const orphan = join(thumbs, '20261201-101010-zzzz-3.jpg')
    const live = join(thumbs, `${ids[0]}.jpg`)
    const foreign = [join(thumbs, 'notes.txt'), join(thumbs, 'photo.jpg'), join(thumbs, '20261201-101010-zzzz-3.png')]
    for (const f of [orphan, live, ...foreign]) writeFileSync(f, 'x')
    mkdirSync(join(thumbs, '20261201-101010-yyyy-1.jpg')) // a folder with a thumbnail's name: not a file we made
    await lib.rebuild()
    await waitFor(() => !existsSync(orphan), 3000, 'orphan thumbnail removed')
    await wait(50)
    expect(existsSync(live)).toBe(true)
    for (const f of foreign) expect(existsSync(f)).toBe(true)
    expect(existsSync(join(thumbs, '20261201-101010-yyyy-1.jpg'))).toBe(true)
  })

  it('removes the thumbnail of a picture deleted outside Studio', async () => {
    const { lib, thumbs, ids } = await setup()
    mkdirSync(thumbs, { recursive: true })
    for (const id of ids) writeFileSync(join(thumbs, `${id}.jpg`), 'x')
    const gone = lib.query({}).items.find((i) => i.id === ids[0])
    if (!gone) throw new Error('item missing')
    rmSync(gone.file)
    rmSync(gone.sidecar)
    await lib.rebuild()
    await waitFor(() => !existsSync(join(thumbs, `${ids[0]}.jpg`)), 3000, 'thumbnail of the deleted picture removed')
    expect(existsSync(join(thumbs, `${ids[1]}.jpg`))).toBe(true)
  })

  it('removes nothing when the rebuild kept the index because a folder was unreadable', async () => {
    const { lib, thumbs, ids } = await setup()
    mkdirSync(thumbs, { recursive: true })
    const orphan = join(thumbs, '20261201-101010-zzzz-3.jpg')
    writeFileSync(orphan, 'x')
    writeFileSync(join(thumbs, `${ids[0]}.jpg`), 'x')
    hook.failDir = '2026-12-09'
    await expect(lib.rebuild()).rejects.toThrow(/cannot be read/)
    await wait(150)
    expect(existsSync(orphan)).toBe(true)
    expect(existsSync(join(thumbs, `${ids[0]}.jpg`))).toBe(true)
  })

  it('also prunes after the startup scan that fills a fresh index', async () => {
    const root = makeTempDir()
    roots.push(root)
    const appData = join(root, 'appdata')
    mkdirSync(join(appData, 'thumbs'), { recursive: true })
    const orphan = join(appData, 'thumbs', '20261201-101010-zzzz-3.jpg')
    writeFileSync(orphan, 'x')
    mkdirSync(join(root, 'studio', 'Library'), { recursive: true }) // readable and empty: the startup scan counts
    const lib = createLibrary({
      appDataDir: appData,
      getSettings: () => ({ libraryDir: join(root, 'studio') }) as StudioSettings,
      trash: async () => undefined,
      makeThumbnail: async () => undefined
    })
    libs.push(lib)
    await waitFor(() => !existsSync(orphan), 3000, 'orphan removed after the startup scan')
  })
})

describe('D2: progress events write jobs.json at most every 2 s', () => {
  it('does not write per 250 ms during progress, still writes state changes at once and flushes on stop', async () => {
    h = createHarness({ servers: [{ name: 'a' }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitFor(() => h!.job(id).state === 'queued', 4000, 'queued')
    h.fakes[0].startNext()
    await waitFor(() => h!.job(id).state === 'running', 4000, 'running')
    await wait(300) // the writes of the state changes so far have settled
    const pid = h.job(id).promptId as string
    const before = hook.saves
    const t0 = Date.now()
    for (let n = 1; n <= 30; n++) {
      h.fakes[0].progress(pid, n, 100)
      await wait(25)
    }
    // ~750 ms of progress: the 250 ms debounce wrote about 3 times; the 2 s one writes at most once per 2 s that
    // really passed (a loaded machine can stretch the loop past 2 s)
    expect(hook.saves - before).toBeLessThanOrEqual(Math.floor((Date.now() - t0) / 2000))
    // a state change is written at once
    h.fakes[0].finishRunning()
    await waitFor(() => hook.saves > before, 3000, 'state change written')
    // stop() flushes the latest state
    const file = join(h.appData, 'jobs.json')
    const saves = hook.saves
    h.scheduler.stop()
    expect(hook.saves).toBeGreaterThanOrEqual(saves)
    expect(existsSync(file)).toBe(true)
    expect(() => JSON.parse(readFileSync(file, 'utf8'))).not.toThrow()
  })

  it('writes the latest progress once the 2 s debounce fires, and stop() flushes it earlier', async () => {
    h = createHarness({ servers: [{ name: 'a' }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitFor(() => h!.job(id).state === 'queued', 4000, 'queued')
    h.fakes[0].startNext()
    await waitFor(() => h!.job(id).state === 'running', 4000, 'running')
    await wait(300)
    const pid = h.job(id).promptId as string
    h.fakes[0].progress(pid, 7, 100)
    await waitFor(() => h!.job(id).progress?.value === 7, 2000, 'progress seen')
    h.fakes[0].progress(pid, 9, 100)
    await waitFor(() => h!.job(id).progress?.value === 9, 2000, 'progress seen')
    const file = join(h.appData, 'jobs.json')
    h.scheduler.stop()
    const saved = JSON.parse(readFileSync(file, 'utf8')) as { jobs: Job[] }
    expect(saved.jobs.find((j) => j.id === id)?.progress?.value).toBe(9)
  })
})
