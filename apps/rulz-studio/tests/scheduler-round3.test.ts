// Fix round 3: reservations of servers switched off, measured reservations across a restart, release only after a
// good stats read, unknown RAM, the index refusing a written picture, and stop() called twice.
import { readFileSync, readdirSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { JobState } from '@shared/types'
import { LibraryIndex } from '../src/main/library/db'
import { waitFor, removeDir } from './helpers/fakeClient'
import { GIB, createHarness, makeSettings, type Harness, type HarnessOptions } from './helpers/fakeRecipes'

const open: Harness[] = []
const roots = new Set<string>()

afterEach(() => {
  vi.restoreAllMocks()
  for (const x of open.splice(0)) x.close(true)
  for (const r of roots) removeDir(r)
  roots.clear()
})

function harness(o: HarnessOptions): Harness {
  const h = createHarness(o)
  open.push(h)
  roots.add(h.root)
  return h
}

function restart(h: Harness, o: HarnessOptions = {}): Harness {
  h.close(true)
  open.splice(open.indexOf(h), 1)
  return harness({ servers: h.configs.map((c) => ({ name: c.name })), ...o, fakes: h.fakes, dirs: { root: h.root, appData: h.appData } })
}

const waitState = (h: Harness, id: string, s: JobState): Promise<void> =>
  waitFor(() => h.job(id).state === s, 4000, `job ${id} to be ${s}`)

const OTHER = makeSettings({ models: { diffusion: 'other_diffusion.safetensors', textEncoder: 'example_te.safetensors' } })
const pngsIn = (h: Harness): number =>
  readdirSync(join(h.root, 'studio', 'Library'), { recursive: true }).filter((f) => String(f).endsWith('.png')).length

describe('2: a server switched off keeps its reservations counted', () => {
  it('still sets aside the RAM of a load on a server that left the list', async () => {
    const servers = [
      { name: 'fast', ramFreeGiB: 40 },
      { name: 'slow', ramFreeGiB: 40 }
    ]
    const h = harness({ servers })
    await h.scheduler.start()
    const a = h.submit({ count: 1, gpu: 'test:fast' }).jobIds[0]
    await waitState(h, a, 'queued')
    h.handles.splice(0, 1) // fast is switched off while it loads
    const b = h.submit({ count: 1, settings: OTHER }).jobIds[0]
    await h.scheduler.refresh()
    expect(h.job(b).state).toBe('waiting')
    expect(h.job(b).waitReason).toMatch(/slow needs 28\.0 GiB free WSL RAM, has 24\.0/)
    expect(h.job(b).waitReason).toMatch(/16\.0 GiB is still set aside for fast, which is switched off or removed/)
  })
})

describe('3: the measured reservation survives a restart', () => {
  it('restores the larger of the measured and the variant figure', async () => {
    const servers = [
      { name: 'fast', ramFreeGiB: 50 },
      { name: 'slow', ramFreeGiB: 50 }
    ]
    const h1 = harness({ servers })
    h1.sizes.set('example_diffusion.safetensors', 22 * GIB) // 22 + 8 = 30 GiB measured, the variant says 17
    await h1.scheduler.start()
    const a = h1.submit({ count: 1, gpu: 'test:fast' }).jobIds[0]
    await waitState(h1, a, 'queued')
    const h2 = restart(h1, { servers })
    await h2.scheduler.start()
    const b = h2.submit({ count: 1, settings: OTHER }).jobIds[0]
    await h2.scheduler.refresh()
    expect(h2.job(b).state).toBe('waiting')
    expect(h2.job(b).waitReason).toMatch(/slow needs 28\.0 GiB free WSL RAM, has 20\.0/)
  })
})

describe('4: a reservation is released only by a good stats read after the first progress', () => {
  it('keeps the RAM set aside when the polls after the progress could not read the stats', async () => {
    const h = harness({ servers: [{ name: 'only', ramFreeGiB: 50 }] })
    await h.scheduler.start()
    const a = h.submit({ count: 1 }).jobIds[0]
    await waitState(h, a, 'queued')
    const pid = h.fakes[0].startNext() as string
    await waitState(h, a, 'running')
    h.fakes[0].statsFails = true
    h.fakes[0].progress(pid, 1, 8)
    await h.scheduler.refresh()
    await h.scheduler.refresh()
    h.fakes[0].failStops = true
    await h.scheduler.cancel(a) // the stop keeps whatever is still set aside
    const saved = JSON.parse(readFileSync(join(h.appData, 'jobs.json'), 'utf8'))
    expect(saved.stops).toMatchObject([{ jobId: a, gib: 16 }])
  })

  it('releases it after a good read', async () => {
    const h = harness({ servers: [{ name: 'only', ramFreeGiB: 50 }] })
    await h.scheduler.start()
    const a = h.submit({ count: 1 }).jobIds[0]
    await waitState(h, a, 'queued')
    const pid = h.fakes[0].startNext() as string
    await waitState(h, a, 'running')
    h.fakes[0].progress(pid, 1, 8)
    await h.scheduler.refresh()
    h.fakes[0].failStops = true
    await h.scheduler.cancel(a)
    const saved = JSON.parse(readFileSync(join(h.appData, 'jobs.json'), 'utf8'))
    expect(saved.stops).toMatchObject([{ jobId: a, gib: 0 }])
  })
})

describe('5: unknown free RAM is "cannot check", never a pass or a failure', () => {
  it('waits with a reason when the server does not report its RAM', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    h.fakes[0].stats.ramFreeGiB = Number.NaN
    h.fakes[0].stats.ramTotalGiB = Number.NaN
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await h.scheduler.refresh()
    expect(h.job(id).state).toBe('waiting')
    expect(h.job(id).waitReason).toMatch(/only RAM free is unknown/)
    expect(h.fakes[0].log.queued).toEqual([])
  })
})

describe('7: the index refuses a picture that was written', () => {
  it('leaves the job collecting and files the written copy on the next poll, without a second copy', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitState(h, id, 'queued')
    const real = LibraryIndex.prototype.upsert
    let fails = 2
    vi.spyOn(LibraryIndex.prototype, 'upsert').mockImplementation(function (this: LibraryIndex, item) {
      if (fails > 0) {
        fails--
        throw new Error('database is locked')
      }
      return real.call(this, item)
    })
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    await waitFor(() => fails === 0 && !!h.job(id).waitReason, 4000, 'index refused')
    expect(h.job(id).state).toBe('collecting')
    expect(h.job(id).waitReason).toMatch(/library index would not take it/)
    expect(pngsIn(h)).toBe(1)
    await h.scheduler.refresh()
    await waitState(h, id, 'done')
    expect(h.job(id).resultIds).toEqual([`${id}-1`])
    expect(h.library.get(`${id}-1`)).not.toBeNull()
    expect(pngsIn(h)).toBe(1)
  })
})

describe('8: stop() twice, and no filing after its wait', () => {
  it('returns the same promise to a second caller', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    const p1 = h.scheduler.stop()
    expect(h.scheduler.stop()).toBe(p1)
    await p1
  })

  it('does not file a picture that arrives after the bounded wait', async () => {
    const h = harness({ servers: [{ name: 'only' }], stopWaitMs: 30 })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitState(h, id, 'queued')
    const fetch = h.fakes[0].fetchFile.bind(h.fakes[0])
    let fetching = false
    h.fakes[0].fetchFile = async (f) => {
      fetching = true
      await new Promise((r) => setTimeout(r, 150))
      return fetch(f)
    }
    let adds = 0
    const add = h.library.add.bind(h.library)
    h.library.add = (r) => {
      adds++
      return add(r)
    }
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    await waitFor(() => fetching, 4000, 'fetch started')
    await h.scheduler.stop()
    await new Promise((r) => setTimeout(r, 250))
    expect(adds).toBe(0)
    expect(h.job(id).state).toBe('collecting')
  })

  it('library.add() refuses once the library is closed, writing nothing', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitState(h, id, 'queued')
    await h.scheduler.stop()
    h.library.close()
    const job = h.job(id)
    await expect(
      h.library.add({
        job,
        outputIndex: 1,
        bytes: new Uint8Array([137, 80, 78, 71]),
        ext: 'png',
        apiPrompt: {},
        server: { id: 's', name: 's', url: 'http://test-server' },
        recipeLabel: 'x',
        family: 'x'
      })
    ).rejects.toThrow(/closed/)
    expect(() => readdirSync(join(h.root, 'studio', 'Library'))).toThrow() // not even the folder
  })
})
