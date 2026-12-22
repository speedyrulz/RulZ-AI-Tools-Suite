// Sweeps on two cards in the job queue: the real queue, its file and the grid adapter over the rig of tests/fixtures/twoGpu.ts.
import { EventEmitter } from 'node:events'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { GridRequest } from '@shared/grid'
import type { QueueState } from '@shared/queue'
import { buildAdapters, type AdapterServices } from '../src/main/queue/adapters'
import { QueueService } from '../src/main/queue/service'
import { QueueStore } from '../src/main/queue/store'
import { validateGridRequest } from '../src/main/queue/validate'
import { CARD1, CARD2, GIB, makeRig, PORT1, until, type Rig } from './fixtures/twoGpu'

// Waits here end on an event, so a slow PC only needs more time.
vi.setConfig({ testTimeout: 30_000, hookTimeout: 30_000 })

let r: Rig
let q: QueueService
let frees: number

function queue(): QueueService {
  const none = (): EventEmitter => Object.assign(new EventEmitter(), { jobs: () => [] })
  const services = { merge: none(), lora: none(), extract: none(), combine: none(), quant: none(), grids: r.grids, settings: () => r.live.own, ownRecord: () => null }
  return new QueueService({
    store: new QueueStore(join(r.root, 'queue.json')),
    adapters: buildAdapters(services as unknown as AdapterServices),
    host: {
      busyWhat: () => (r.grids.isBusy() ? 'a sweep' : null),
      target: async () => (r.first.state().status === 'running' ? { ok: true, target: { mode: 'own' } } : { ok: false, reason: 'The own server is not running.' }),
      place: () => ({ mode: 'own' }),
      wsl: () => ({ comfyDir: r.live.own.comfyDir, modelsDir: '' }),
      freeOwnServer: async () => {
        frees++
      }
    },
    onState: () => undefined,
    pollMs: 5,
    memoryWaitMs: 30
  })
}

const statuses = (): string[] => q.get().entries.map((e) => e.status)
const stopped = async (): Promise<QueueState> => {
  await until(() => !q.get().running, 'the queue to stop')
  return q.get()
}

beforeEach(async () => {
  r = await makeRig()
  frees = 0
  q = queue()
  await q.load()
})
afterEach(async () => {
  await q.dispose()
  await r.cleanUp()
})

describe('the request in the queue', () => {
  it('keeps the choice of the cards through the check and through queue.json', async () => {
    await r.startFirst()
    const req = r.req({}, { confirmed: ['gpu-in-use-by-server'], references: true })
    expect(validateGridRequest({ ...req, extra: 1 }).twoGpus).toEqual(req.twoGpus)
    expect('twoGpus' in validateGridRequest(r.oneCard())).toBe(false)
    await q.add({ kind: 'grid', recipe: req } as never)
    await q.dispose()
    expect(JSON.parse(await readFile(join(r.root, 'queue.json'), 'utf8')).entries[0].recipe.twoGpus).toEqual(req.twoGpus)
    q = queue()
    await q.load()
    expect(q.get().entries[0].status).toBe('waiting')
    expect((q.get().entries[0].recipe as GridRequest).twoGpus).toEqual(req.twoGpus)
  })

  it('never becomes a sweep on one card when that choice is broken', () => {
    for (const twoGpus of [{}, true, { first: CARD1 }, { first: CARD1, second: { index: 'x', name: 'y' }, confirmed: [], references: true }, { first: CARD1, second: CARD2, confirmed: 'all', references: true }, { first: CARD1, second: CARD2, confirmed: [] }]) {
      expect(() => validateGridRequest({ ...r.oneCard(), twoGpus })).toThrow()
    }
  })
})

describe('sweeps on two cards in the queue', () => {
  it('two in a row: the second one waits until the second server of the first is gone', async () => {
    await r.startFirst()
    await q.add({ kind: 'grid', recipe: r.req() } as never)
    await q.add({ kind: 'grid', recipe: r.req() } as never)
    const alive: number[] = []
    r.second.on('state', (s: { status: string }) => {
      if (s.status === 'starting') alive.push(r.procs.filter((p) => !p.exited).length)
    })
    q.start()
    await stopped()
    expect(statuses()).toEqual(['done', 'done'])
    // One first server, two second ones, and never two second ones at a time.
    expect(r.procs).toHaveLength(3)
    expect(Math.max(...alive)).toBeLessThanOrEqual(2)
    expect(frees).toBeGreaterThanOrEqual(2)
  })

  it('a changed card of the first server holds the job and pauses', async () => {
    await r.startFirst()
    await q.add({ kind: 'grid', recipe: r.req() } as never)
    await r.first.stop()
    r.live.own = { ...r.live.own, device: { kind: 'gpu', ...CARD2 } }
    await r.first.start(PORT1)
    q.start()
    const s = await stopped()
    expect(statuses()).toEqual(['waiting'])
    expect(s.pauseReason).toMatch(/set up with the own server on NVIDIA GeForce RTX 4060 Ti/)
    expect(r.comfy1.seen).toEqual([])
  })

  it('a new warning that was not agreed to holds the job', async () => {
    await r.startFirst()
    await q.add({ kind: 'grid', recipe: r.req() } as never)
    r.others.set(8188, { url: 'http://127.0.0.1:8188', port: 8188, version: '0.49.0', devices: [], cudaDevice: null, gpuIndexes: [CARD2.index], own: false })
    q.start()
    const s = await stopped()
    expect(statuses()).toEqual(['waiting'])
    expect(s.pauseReason).toMatch(/Confirm first: .*port 8188/)
  })

  it('tight memory is waited for, then the sweep runs with a note', async () => {
    r.memory = { free: 10 * GIB, sizes: { 'a.safetensors': 12 * GIB } }
    await r.startFirst()
    await q.add({ kind: 'grid', recipe: r.req() } as never)
    q.start()
    await stopped()
    expect(statuses()).toEqual(['done'])
    expect(q.get().entries[0].note).toMatch(/12\.0 GiB of memory/)
  })

  it('Cancel while the second server starts cancels the job at once, and the queue goes on', async () => {
    r.answers.two = false
    await r.startFirst()
    await q.add({ kind: 'grid', recipe: r.req() } as never)
    await q.add({ kind: 'grid', recipe: r.oneCard() } as never)
    q.start()
    await until(() => r.secondOwn.state().status === 'starting' && !!r.proc2(), 'the second server to start')
    await q.cancelCurrent()
    await stopped()
    expect(statuses()).toEqual(['cancelled', 'done'])
    expect(r.proc2()?.exited).toBe(true)
    expect(r.comfy2.seen).toEqual([])
  })

  it('Cancel on the sweep page cancels the queued job too', async () => {
    r.answers.two = false
    await r.startFirst()
    await q.add({ kind: 'grid', recipe: r.req() } as never)
    q.start()
    await until(() => r.secondOwn.state().status === 'starting' && !!r.proc2(), 'the second server to start')
    expect(r.grids.cancelStart()).toBe(true)
    await stopped()
    expect(statuses()).toEqual(['cancelled'])
  })
})
