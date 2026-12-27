/// <reference lib="dom" />
// Dataset runs: the work per item does not grow with the run (single items to the window, saves put together), and
// nothing finished is lost when the app closes or the run is stopped or deleted.
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { summarize, type DatasetConfig, type DatasetRun } from '../src/shared/dataset'
import type { StreamEvent } from '../src/shared/types'

const h = vi.hoisted(() => ({ writes: [] as string[], hold: null as Promise<void> | null, invoke: vi.fn(), listeners: new Map<string, (p: unknown) => void>() }))
vi.mock('../src/main/util/jsonFile', async (original) => {
  const real = (await original()) as typeof import('../src/main/util/jsonFile')
  return { ...real, writeJsonAtomic: (p: string, d: unknown) => (h.writes.push(p), h.hold ? h.hold.then(() => real.writeJsonAtomic(p, d)) : real.writeJsonAtomic(p, d)) }
})
vi.mock('sonner', () => ({ toast: { error: vi.fn() } }))
vi.mock('../src/renderer/src/lib/api', () => ({
  invoke: (...a: unknown[]) => h.invoke(...a),
  on: (channel: string, fn: (p: unknown) => void) => (h.listeners.set(channel, fn), () => undefined),
  errorMessage: (e: unknown) => String(e)
}))

import { DatasetService, type DatasetDeps, type DatasetEnded } from '../src/main/dataset/service'

const N = 40
const config: DatasetConfig = { template: 'Say {{input}}', systemPrompt: '', models: [{ modelId: 'm1', temperature: 0.7, topP: null, maxTokens: 100 }], samples: 1, thinkingOff: true }
const inputs = (n: number): { input: string }[] => Array.from({ length: n }, (_, i) => ({ input: `t${i}` }))

let dir: string
let changes: DatasetRun[]
let itemEvents: Parameters<NonNullable<DatasetDeps['onItem']>>[0][]
/** The run as a window sees it: whole runs replace it, single items are put into it. */
let mirror: DatasetRun | null
/** Items from this one on wait until let go. */
let holdFrom: number
let held: (() => void)[]

const service = (over: Partial<DatasetDeps> = {}): DatasetService => {
  const handlers = new Map<string, (e: StreamEvent) => void>()
  let started = 0
  return new DatasetService({
    userData: dir,
    chat: {
      start: async (req: { requestId: string; messages: { content: string }[] }) => {
        const go = (): void => {
          handlers.get(req.requestId)?.({ type: 'delta', requestId: req.requestId, content: `ok ${req.messages[0].content}` } as StreamEvent)
          handlers.get(req.requestId)?.({ type: 'done', requestId: req.requestId, stats: { stopReason: 'eos' } } as StreamEvent)
        }
        if (started++ >= holdFrom) held.push(go)
        else setImmediate(go)
      },
      abort: (id: string) => handlers.get(id)?.({ type: 'done', requestId: id, stats: { stopReason: 'stopped' } } as StreamEvent),
      subscribe: (id: string, fn: (e: StreamEvent) => void) => (handlers.set(id, fn), () => handlers.delete(id))
    } as never,
    models: { list: () => [{ id: 'm1', name: 'One' }], ensure: async () => ({ instanceId: 'i' }) } as never,
    gate: { take: () => () => undefined } as never,
    onChange: (r) => {
      changes.push(r)
      mirror = r
    },
    onItem: (e) => {
      itemEvents.push(e)
      if (mirror) mirror = { ...mirror, updatedAt: e.summary.updatedAt, items: mirror.items.map((i) => (i.id === e.item.id ? e.item : i)) }
    },
    onDelta: () => undefined,
    ...over
  })
}
const onDisk = (id: string): DatasetRun => JSON.parse(readFileSync(join(dir, 'datasets', `${id}.json`), 'utf8'))
const until = (ok: () => boolean | Promise<boolean>, timeout = 10_000): Promise<void> => vi.waitFor(async () => expect(await ok()).toBe(true), { timeout, interval: 5 })

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-opt-dataset-'))
  changes = []
  itemEvents = []
  mirror = null
  holdFrom = Infinity
  held = []
  h.writes.length = 0
  h.hold = null
  h.invoke.mockReset()
})
afterEach(() => rmSync(dir, { recursive: true, force: true }))

describe('a dataset run', () => {
  it('neither sends nor writes the whole run for each item, and the window and the file still end up complete', async () => {
    const s = service()
    const { id } = await s.create({ title: 'T', config, inputs: inputs(N) })
    await s.start(id)
    await until(async () => (await s.read(id)).status === 'done')
    await s.stopAll()
    expect(changes.length).toBeLessThanOrEqual(3)
    expect(h.writes.length).toBeLessThan(N / 2)
    expect(mirror).toEqual(await s.read(id))
    expect(itemEvents.at(-1)?.summary.done).toBe(N)
    expect(onDisk(id).items.every((i) => i.state === 'done')).toBe(true)
    const again = service()
    expect((await again.read(id)).items.map((i) => i.output)).toEqual(inputs(N).map((x) => `ok Say ${x.input}`))
  })

  it('writes the finished items when the app closes, and from then on each one at once', async () => {
    holdFrom = 3
    const s = service()
    const { id } = await s.create({ title: 'T', config, inputs: inputs(5) })
    await s.start(id)
    await until(() => held.length === 1)
    expect(s.unsaved).toBe(true)
    await s.flush()
    expect(s.unsaved).toBe(false)
    expect(onDisk(id).items.filter((i) => i.state === 'done')).toHaveLength(3)
    held.shift()!()
    await until(() => held.length === 1)
    expect(s.unsaved).toBe(false)
    await until(() => onDisk(id).items.filter((i) => i.state === 'done').length === 4)
    await s.stopAll()
  })

  it('still counts as unsaved while the file is being written, so closing the app then waits for it', async () => {
    holdFrom = 2
    const s = service()
    const { id } = await s.create({ title: 'T', config, inputs: inputs(4) })
    await s.start(id)
    await until(() => held.length === 1)
    let letGo = (): void => undefined
    h.hold = new Promise((r) => (letGo = r))
    const before = h.writes.length
    // On a slow PC the first two items may have been saved by now, so a third one finishes: a save comes in any case.
    held[0]()
    await until(() => held.length === 2)
    // The wait is over and the write has begun, but it has not ended. (After a slow save the app waits up to 30 s.)
    await until(() => h.writes.length > before, 35_000)
    expect(s.unsaved).toBe(true)
    const flushed = s.flush()
    letGo()
    await flushed
    expect(onDisk(id).items.filter((i) => i.state === 'done')).toHaveLength(3)
    expect(s.unsaved).toBe(false)
    await s.stopAll()
  }, 60_000)

  it('writes finished items after a while during a run', async () => {
    holdFrom = 2
    const s = service()
    const { id } = await s.create({ title: 'T', config, inputs: inputs(3) })
    await s.start(id)
    await until(() => held.length === 1)
    // The wait grows with how long the last save took, to at most 30 s (SAVE_MAX_MS): one slow save on a busy PC is enough.
    await until(() => onDisk(id).items.filter((i) => i.state === 'done').length === 2, 40_000)
    await s.stopAll()
  }, 60_000)

  it('shows and saves a verdict at once, also in the middle of a run', async () => {
    holdFrom = 1
    const s = service()
    const { id } = await s.create({ title: 'T', config, inputs: inputs(2) })
    await s.start(id)
    await until(() => held.length === 1)
    const item = (await s.read(id)).items[0]
    await s.mark(id, item.id, { verdict: 'keep' })
    expect(mirror?.items[0].verdict).toBe('keep')
    await until(() => onDisk(id).items[0].verdict === 'keep')
    await until(() => !s.unsaved)
    await s.stopAll()
  })

  it('saves quick verdicts on a big run together, and an edit at once', async () => {
    holdFrom = Infinity
    const s = service()
    const { id } = await s.create({ title: 'T', config, inputs: inputs(3) })
    const run = (s as unknown as { runs: Map<string, DatasetRun> }).runs.get(id)!
    for (const i of run.items) Object.assign(i, { state: 'done', output: 'word '.repeat(100_000) })
    const before = h.writes.length
    for (const i of run.items) await s.mark(id, i.id, { verdict: 'keep' })
    await s.mark(id, run.items[0].id, { verdict: 'reject' })
    expect(s.unsaved).toBe(true)
    await until(() => !s.unsaved)
    expect(h.writes.length - before).toBe(1)
    expect(onDisk(id).items.map((i) => i.verdict)).toEqual(['reject', 'keep', 'keep'])
    // One that waits is written when the app closes, and with a text the user typed.
    await s.mark(id, run.items[1].id, { verdict: 'reject' })
    await s.mark(id, run.items[1].id, { edited: 'mine' })
    expect((s as unknown as { saveTimers: Map<string, unknown> }).saveTimers.size).toBe(0)
    await s.mark(id, run.items[2].id, { verdict: 'reject' })
    await s.flush()
    expect(onDisk(id).items.map((i) => [i.verdict, i.edited])).toEqual([['reject', null], ['reject', 'mine'], ['reject', null]])
  })

  it('leaves no file and sends nothing more after a run is deleted while it writes', async () => {
    holdFrom = 2
    const s = service()
    const { id } = await s.create({ title: 'T', config, inputs: inputs(4) })
    await s.start(id)
    await until(() => held.length === 1)
    await s.remove(id)
    expect(s.unsaved).toBe(false)
    const sent = [changes.length, itemEvents.length]
    await new Promise((r) => setTimeout(r, 50))
    expect([changes.length, itemEvents.length]).toEqual(sent)
    expect(existsSync(join(dir, 'datasets', `${id}.json`))).toBe(false)
  })

  it('says once that it ended: by itself, after Stop, or by an error; and a throw there changes nothing', async () => {
    const ended: DatasetEnded[] = []
    const onEnded = (e: DatasetEnded): void => {
      ended.push(e)
      throw new Error('no notifications')
    }
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const s = service({ onEnded })
    const { id } = await s.create({ title: 'T', config, inputs: inputs(3) })
    await s.start(id)
    await until(() => ended.length > 0)
    expect(ended).toEqual([{ kind: 'write', id, title: 'T', stopped: false, complete: true, done: 3, failed: 0, total: 3 }])
    expect((await s.read(id)).status).toBe('done')
    // The gate and the service are free again.
    holdFrom = 4
    const second = await s.create({ title: 'U', config, inputs: inputs(3) })
    await s.start(second.id)
    await until(() => held.length === 1)
    s.stop(second.id, true)
    await until(() => ended.length > 1)
    expect(ended[1]).toMatchObject({ id: second.id, stopped: true, complete: false, done: 1, total: 3 })

    const noModel = service({ onEnded, models: { list: () => [{ id: 'm1', name: 'One' }], ensure: () => Promise.reject(new Error('out of memory')) } as never })
    const third = await noModel.create({ title: 'V', config, inputs: inputs(2) })
    await noModel.start(third.id)
    await until(() => ended.length > 2)
    expect(ended[2]).toMatchObject({ id: third.id, stopped: false, done: 0 })
    await until(async () => (await noModel.read(third.id)).status !== 'running')
    expect(ended).toHaveLength(3)
    expect(warn).toHaveBeenCalledTimes(3)
    warn.mockRestore()
    await s.stopAll()
    await noModel.stopAll()
  })
})

describe('the window', () => {
  it('puts a single item into the open run and leaves the others as they are', async () => {
    const s = service()
    const run = await s.create({ title: 'T', config, inputs: inputs(3) })
    const { useDataset } = await import('../src/renderer/src/stores/dataset')
    h.invoke.mockImplementation(async (channel: string) => (channel === 'dataset:list' ? [summarize(run)] : run))
    await useDataset.getState().init()
    await useDataset.getState().open(run.id)
    const item = { ...run.items[1], state: 'done' as const, output: 'text' }
    const summary = { ...summarize(run), done: 1, status: 'running' as const, updatedAt: 5 }
    h.listeners.get('dataset:item')!({ item, summary })
    const st = useDataset.getState()
    expect(st.run?.items[1]).toEqual(item)
    expect(st.run?.items[0]).toBe(run.items[0])
    expect(st.run).toMatchObject({ status: 'running', updatedAt: 5 })
    expect(st.list).toEqual([summary])
    // An item of a run that is not open only changes the list.
    h.listeners.get('dataset:item')!({ item: { ...item, output: 'other' }, summary: { ...summary, id: 'x' } })
    expect(useDataset.getState().run).toBe(st.run)
  })
})
