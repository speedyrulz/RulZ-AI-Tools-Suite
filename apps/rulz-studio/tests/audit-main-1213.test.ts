// Audit 2026-12-13, main process: jobs.json that cannot be read or is damaged, a locked settings file in a rebuild,
// finishedAt saved before filing, pictures announced when a job fails midway, and a fetch refused with HTTP 4xx.
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { Job, JobState, StudioSettings } from '@shared/types'
import type { Library } from '../src/main/contracts'
import { createLibrary } from '../src/main/library'
import { emptyState, loadState, saveState } from '../src/main/scheduler/jobs'
import { ComfyHttpError, makePng, removeDir, waitFor } from './helpers/fakeClient'
import { createHarness, makeSettings, type Harness, type HarnessOptions } from './helpers/fakeRecipes'

// readFileSync of one path can be made to fail with EBUSY (a virus scanner holding the file)
const hook = vi.hoisted(() => ({ busy: '', times: Infinity, noAside: false }))
vi.mock('node:fs', async (importOriginal) => {
  const real = await importOriginal<typeof import('node:fs')>()
  const readFileSync = ((p: unknown, ...rest: unknown[]) => {
    if (hook.busy && hook.times > 0 && String(p).endsWith(hook.busy)) {
      hook.times--
      throw Object.assign(new Error(`EBUSY: resource busy or locked, open '${String(p)}'`), { code: 'EBUSY' })
    }
    return (real.readFileSync as (...a: unknown[]) => unknown)(p, ...rest)
  }) as typeof real.readFileSync
  const refuse = (): never => {
    throw Object.assign(new Error('EBUSY: resource busy or locked'), { code: 'EBUSY' })
  }
  const renameSync = ((...a: unknown[]) => (hook.noAside ? refuse() : (real.renameSync as (...x: unknown[]) => unknown)(...a))) as typeof real.renameSync
  const copyFileSync = ((...a: unknown[]) => (hook.noAside ? refuse() : (real.copyFileSync as (...x: unknown[]) => unknown)(...a))) as typeof real.copyFileSync
  const over = { readFileSync, renameSync, copyFileSync }
  return { ...real, ...over, default: { ...real, ...over } }
})

const open: Harness[] = []
const roots = new Set<string>()
const libs: Library[] = []

afterEach(() => {
  hook.busy = ''
  hook.times = Infinity
  hook.noAside = false
  for (const l of libs.splice(0)) l.close()
  for (const x of open.splice(0)) x.close(true)
  for (const r of roots) removeDir(r)
  roots.clear()
})

function tmp(): string {
  const d = mkdtempSync(join(tmpdir(), 'studio-audit1213-'))
  roots.add(d)
  return d
}

function harness(o: HarnessOptions): Harness {
  const h = createHarness(o)
  open.push(h)
  roots.add(h.root)
  return h
}

const waitState = (h: Harness, id: string, s: JobState): Promise<void> =>
  waitFor(() => h.job(id).state === s, 4000, `job ${id} to be ${s}`)

describe('B1: jobs.json that cannot be read or is damaged', () => {
  it('a file that cannot be read throws and is left as it is (no empty state to overwrite it)', () => {
    const dir = tmp()
    const file = join(dir, 'jobs.json')
    writeFileSync(file, JSON.stringify({ ...emptyState(), speeds: { keep: { s: 1, n: 1 } } }))
    hook.busy = 'jobs.json'
    expect(() => loadState(file)).toThrow(/could not be read/)
    hook.busy = ''
    expect(JSON.parse(readFileSync(file, 'utf8')).speeds.keep).toEqual({ s: 1, n: 1 })
    expect(readdirSync(dir).filter((f) => f.includes('.bad'))).toEqual([])
  })

  it('a read that fails once and then works is retried', () => {
    const dir = tmp()
    const file = join(dir, 'jobs.json')
    saveState(file, { ...emptyState(), speeds: { keep: { s: 2, n: 3 } } })
    hook.busy = 'jobs.json'
    hook.times = 1
    expect(loadState(file).speeds.keep).toEqual({ s: 2, n: 3 })
    expect(hook.times).toBe(0)
  })

  it('a damaged file is moved to its own name; an earlier .bad is not replaced', () => {
    const dir = tmp()
    const file = join(dir, 'jobs.json')
    writeFileSync(`${file}.bad`, 'older')
    writeFileSync(file, '{ not json')
    expect(loadState(file).jobs).toEqual([])
    expect(readFileSync(`${file}.bad`, 'utf8')).toBe('older')
    const aside = readdirSync(dir).filter((f) => f.startsWith('jobs.json.bad-'))
    expect(aside).toHaveLength(1)
    expect(readFileSync(join(dir, aside[0]), 'utf8')).toBe('{ not json')
  })

  it('a damaged file that can neither be moved nor copied throws instead of starting empty', () => {
    const dir = tmp()
    const file = join(dir, 'jobs.json')
    writeFileSync(file, '{ not json')
    // the move and the copy both fail (a file held open by another program)
    hook.noAside = true
    expect(() => loadState(file)).toThrow(/could not be moved aside/)
    hook.noAside = false
    expect(readFileSync(file, 'utf8')).toBe('{ not json')
  })

  it('review: a missing file still starts empty (only ENOENT counts as missing)', () => {
    expect(loadState(join(tmp(), 'jobs.json'))).toEqual(emptyState())
  })

  it('review: a damaged file never replaces an earlier .bad-<time> either', () => {
    const dir = tmp()
    const file = join(dir, 'jobs.json')
    writeFileSync(`${file}.bad`, 'first')
    writeFileSync(`${file}.bad-222`, 'second')
    writeFileSync(file, '{ third')
    const stamp = vi.spyOn(Date, 'now').mockReturnValue(222)
    try {
      expect(loadState(file).jobs).toEqual([])
    } finally {
      stamp.mockRestore()
    }
    expect(readFileSync(`${file}.bad`, 'utf8')).toBe('first')
    expect(readFileSync(`${file}.bad-222`, 'utf8')).toBe('second')
    expect(readFileSync(`${file}.bad-222-1`, 'utf8')).toBe('{ third')
  })
})

describe('review: a start refused over jobs.json leaves the file alone through the quit', () => {
  it('start throws, the stop() of the quit writes nothing, the bytes are unchanged', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    const file = join(h.appData, 'jobs.json')
    const bytes = JSON.stringify({ ...emptyState(), speeds: { keep: { s: 1, n: 1 } } })
    writeFileSync(file, bytes)
    hook.busy = 'jobs.json'
    await expect(h.scheduler.start()).rejects.toThrow(/could not be read/)
    h.submit({ count: 1 }) // a call that would normally save
    await h.scheduler.stop()
    hook.busy = ''
    expect(readFileSync(file, 'utf8')).toBe(bytes)
  })
})

describe('review: nothing is filed while finishedAt cannot be saved', () => {
  it('a jobs.json that cannot be written keeps the job collecting without filing; it files once saving works', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitState(h, id, 'queued')
    let adds = 0
    const add = h.library.add.bind(h.library)
    h.library.add = (r) => {
      adds++
      return add(r)
    }
    // a folder where the temp file goes: every save fails
    const blocker = join(h.appData, 'jobs.json.tmp')
    mkdirSync(blocker)
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    await waitFor(() => /could not be saved/.test(h.job(id).waitReason ?? ''), 4000, 'the save failure to show')
    expect(adds).toBe(0)
    expect(h.job(id).finishedAt).toBeUndefined()
    removeDir(blocker)
    for (let i = 0; i < 6 && h.job(id).state === 'collecting'; i++) await h.scheduler.refresh()
    await waitState(h, id, 'done')
    expect(adds).toBe(1)
  })
})

describe('review: a quit during the collect files nothing under an unsaved time', () => {
  it('stop() while the outputs are looked up by name: no finishedAt is set and nothing is filed', async () => {
    const h = harness({ servers: [{ name: 'only', outputs: 0 }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitState(h, id, 'queued')
    let adds = 0
    const add = h.library.add.bind(h.library)
    h.library.add = (r) => {
      adds++
      return add(r)
    }
    // no outputs in the history: the scheduler looks the files up by name, and the quit lands during that fetch
    let calls = 0
    let stopping: Promise<void> | undefined
    h.fakes[0].fetchFile = async () => {
      calls++
      if (calls === 1) {
        stopping = h.scheduler.stop()
        return makePng(8, 8, 1)
      }
      return null
    }
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    await waitFor(() => stopping !== undefined, 4000, 'the quit to start')
    await stopping
    expect(adds).toBe(0)
    expect(h.job(id).finishedAt).toBeUndefined()
    const saved = JSON.parse(readFileSync(join(h.appData, 'jobs.json'), 'utf8')) as { jobs: { id: string; finishedAt?: number }[] }
    expect(saved.jobs.find((j) => j.id === id)?.finishedAt).toBeUndefined()
  })
})

describe('B2: a settings file that cannot be read keeps its picture in a rebuild', () => {
  function job(id: string, finishedAt: number): Job {
    return { id, batchId: 'b1', index: 0, settings: makeSettings(), sentPrompt: 'a cat', state: 'collecting', promptId: `p-${id}`, createdAt: 1, finishedAt, resultIds: [] }
  }

  it('keeps the indexed item, reports why, and still drops a file that is invalid JSON', async () => {
    const root = tmp()
    const appData = join(root, 'appdata')
    mkdirSync(appData, { recursive: true })
    const settings = { libraryDir: join(root, 'studio') } as StudioSettings
    const lib = createLibrary({ appDataDir: appData, getSettings: () => settings, trash: async () => undefined, makeThumbnail: async () => undefined })
    libs.push(lib)
    const item = (await lib.add({
      job: job('20261209-140507-000a', new Date(2026, 11, 9, 14, 5, 7).getTime()),
      outputIndex: 1,
      bytes: makePng(64, 64, 1),
      ext: 'png',
      apiPrompt: {},
      server: { id: 'test:fast', name: 'fast', url: 'http://test-server' },
      recipeLabel: 'Test Recipe',
      family: 'testfam'
    })) as { id: string; sidecar: string }
    expect(lib.query({}).total).toBe(1)
    hook.busy = item.sidecar.split(/[\\/]/).pop()!
    const r = await lib.rebuild()
    expect(r.items).toBe(1)
    expect(r.skipped).toHaveLength(1)
    expect(r.skipped[0].reason).toMatch(/could not be read/i)
    expect(lib.get(item.id)).not.toBeNull()
    // damaged JSON is still a skip that drops the picture
    hook.busy = ''
    writeFileSync(item.sidecar, '{ not json')
    const r2 = await lib.rebuild()
    expect(r2.items).toBe(0)
    expect(r2.skipped[0].reason).toMatch(/Not readable JSON/)
  })
})

describe('B3: finishedAt is saved before the first picture is filed', () => {
  it('jobs.json already holds finishedAt when library.add is first called', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitState(h, id, 'queued')
    let atAdd: number | undefined | 'unseen' = 'unseen'
    const add = h.library.add.bind(h.library)
    h.library.add = (r) => {
      if (atAdd === 'unseen') {
        const saved = JSON.parse(readFileSync(join(h.appData, 'jobs.json'), 'utf8')) as { jobs: { id: string; finishedAt?: number }[] }
        atAdd = saved.jobs.find((j) => j.id === id)?.finishedAt
      }
      return add(r)
    }
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    await waitState(h, id, 'done')
    expect(typeof atAdd).toBe('number')
  })
})

describe('B4: pictures filed before a failure are announced', () => {
  it('a later output the server no longer has: the first picture is announced', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitState(h, id, 'queued')
    h.fakes[0].outputs = 2
    const real = h.fakes[0].fetchFile.bind(h.fakes[0])
    h.fakes[0].fetchFile = async (f) => (f.filename.includes('00002') ? null : real(f))
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    await waitState(h, id, 'failed')
    expect(h.added.flat().map((i) => i.id)).toEqual([`${id}-1`])
  })

  it('a library error on a later output: the first picture is announced', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitState(h, id, 'queued')
    h.fakes[0].outputs = 2
    const add = h.library.add.bind(h.library)
    h.library.add = (r) => (r.outputIndex === 2 ? Promise.reject(new Error('disk full')) : add(r))
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    await waitState(h, id, 'failed')
    expect(h.added.flat().map((i) => i.id)).toEqual([`${id}-1`])
  })

  it('an index-write retry announces the first picture once, and the retry does not announce it again', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitState(h, id, 'queued')
    h.fakes[0].outputs = 2
    const add = h.library.add.bind(h.library)
    let failed = false
    h.library.add = (r) => {
      if (r.outputIndex === 2 && !failed) {
        failed = true
        return Promise.reject(Object.assign(new Error('index busy'), { code: 'STUDIO_INDEX_WRITE' }))
      }
      return add(r)
    }
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    await waitFor(() => failed, 4000, 'the index failure')
    expect(h.job(id).state).toBe('collecting')
    expect(h.added.flat().map((i) => i.id)).toEqual([`${id}-1`])
    for (let i = 0; i < 6 && h.job(id).state === 'collecting'; i++) await h.scheduler.refresh()
    await waitState(h, id, 'done')
    expect(h.added.flat().map((i) => i.id).sort()).toEqual([`${id}-1`, `${id}-2`])
  })
})

describe('B5: a fetch refused with a definite HTTP 4xx fails at once', () => {
  async function run(status: number): Promise<{ h: Harness; id: string }> {
    const h = harness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitState(h, id, 'queued')
    h.fakes[0].fetchFile = async () => {
      throw new ComfyHttpError(`GET /view answered HTTP ${status}`, status, null)
    }
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    return { h, id }
  }

  it('403 fails the job with its message, without retries', async () => {
    const { h, id } = await run(403)
    await waitState(h, id, 'failed')
    expect(h.job(id).error).toMatch(/HTTP 403/)
  })

  it('429 and 503 are still tried again', async () => {
    for (const status of [429, 503]) {
      const { h, id } = await run(status)
      await waitFor(() => !!h.job(id).waitReason, 4000, 'a retry reason')
      expect(h.job(id).state).toBe('collecting')
    }
  })
})
