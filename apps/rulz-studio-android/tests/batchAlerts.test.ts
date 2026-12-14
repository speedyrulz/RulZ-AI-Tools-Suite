import { describe, expect, it } from 'vitest'
import type { PhoneJob } from '../src/shared/phone'
import { alertForBatch, alertId, isSeenState, mergeSnapshots, processJobs, summarizeBatches, type SeenState } from '../src/lib/batchAlerts'

const T0 = 1_000_000
let n = 0
function job(batchId: string, state: PhoneJob['state'], extra: Partial<PhoneJob> = {}): PhoneJob {
  n++
  return { id: `j${n}`, batchId, index: n, state, recipeId: 'krea2-turbo-t2i', prompt: 'a red fox', createdAt: T0, resultIds: [], ...extra }
}
const notVideo = (): boolean => false
const isVideo = (id: string): boolean => id === 'vid'

describe('summarizeBatches', () => {
  it('counts states and keeps the first error', () => {
    const [b] = summarizeBatches([job('a', 'done'), job('a', 'failed', { error: 'No VRAM' }), job('a', 'failed', { error: 'Other' }), job('a', 'cancelled'), job('a', 'running')], notVideo)
    expect(b).toMatchObject({ total: 5, done: 1, failed: 2, cancelled: 1, active: 1, error: 'No VRAM' })
  })
  it('leaves LoRA-test jobs out', () => {
    expect(summarizeBatches([job('t', 'done', { test: true })], notVideo)).toEqual([])
  })
})

describe('alertForBatch', () => {
  const base = { batchId: 'a', total: 3, done: 3, failed: 0, cancelled: 0, active: 0, video: false, prompt: 'a red fox', lastStamp: 1 }
  it('says how many pictures were made', () => {
    expect(alertForBatch(base)?.title).toBe('Batch finished: 3 pictures')
    expect(alertForBatch({ ...base, total: 1, done: 1 })?.title).toBe('Batch finished: 1 picture')
    expect(alertForBatch({ ...base, video: true, total: 1, done: 1 })?.title).toBe('Batch finished: 1 clip')
  })
  it('says how many failed, with the reason', () => {
    const a = alertForBatch({ ...base, done: 1, failed: 2, error: 'Out of memory' })
    expect(a?.title).toBe('Batch finished: 2 of 3 failed')
    expect(a?.body).toBe('1 picture made. Out of memory')
  })
  it('stays quiet when everything was cancelled', () => {
    expect(alertForBatch({ ...base, done: 0, cancelled: 3 })).toBeNull()
  })
})

describe('processJobs', () => {
  it('only sets a baseline the first time a computer is seen', () => {
    const r = processJobs(null, [job('old', 'done'), job('run', 'running')], notVideo, false)
    expect(r.alerts).toEqual([])
    expect(r.next.open).toEqual(['run'])
    expect(r.next.notified).toEqual(['old'])
  })

  it('announces a batch once when its last job finishes while the app is away', () => {
    const start = processJobs(null, [job('b', 'running'), job('b', 'queued')], notVideo, false).next
    const mid = processJobs(start, [job('b', 'done', { finishedAt: T0 + 5 }), job('b', 'running')], notVideo, false)
    expect(mid.alerts).toEqual([])
    const end = processJobs(mid.next, [job('b', 'done', { finishedAt: T0 + 5 }), job('b', 'done', { finishedAt: T0 + 9 })], notVideo, false)
    expect(end.alerts).toHaveLength(1)
    expect(end.alerts[0].title).toBe('Batch finished: 2 pictures')
    const again = processJobs(end.next, [job('b', 'done', { finishedAt: T0 + 5 }), job('b', 'done', { finishedAt: T0 + 9 })], notVideo, false)
    expect(again.alerts).toEqual([])
  })

  it('does not alert while the app is on screen, and does not alert later either', () => {
    const start = processJobs(null, [job('b', 'running')], notVideo, true).next
    const seen = processJobs(start, [job('b', 'done', { finishedAt: T0 + 5 })], notVideo, true)
    expect(seen.alerts).toEqual([])
    expect(processJobs(seen.next, [job('b', 'done', { finishedAt: T0 + 5 })], notVideo, false).alerts).toEqual([])
  })

  it('announces a batch that was open before and finished while the phone slept', () => {
    const saved: SeenState = { stamp: T0, open: ['b'], notified: [] }
    const r = processJobs(saved, [job('b', 'done', { finishedAt: T0 + 100 }), job('b', 'failed', { finishedAt: T0 + 120, error: 'x' })], notVideo, false)
    expect(r.alerts).toHaveLength(1)
    expect(r.alerts[0].title).toBe('Batch finished: 1 of 2 failed')
  })

  it('announces a batch that began and ended entirely while the phone was away', () => {
    const saved: SeenState = { stamp: T0, open: [], notified: ['old'] }
    const r = processJobs(saved, [job('old', 'done', { finishedAt: T0 - 50 }), job('new', 'done', { createdAt: T0 + 10, finishedAt: T0 + 60 })], notVideo, false)
    expect(r.alerts.map((a) => a.batchId)).toEqual(['new'])
  })

  it('announces a batch started on the computer, once, and says clips for video', () => {
    let s = processJobs(null, [], isVideo, false).next
    s = processJobs(s, [job('pc', 'running', { recipeId: 'vid' })], isVideo, false).next
    const r = processJobs(s, [job('pc', 'done', { recipeId: 'vid', finishedAt: T0 + 400 })], isVideo, false)
    expect(r.alerts.map((a) => a.title)).toEqual(['Batch finished: 1 clip'])
  })

  it('does not repeat after a restart: the saved state is enough', () => {
    const start = processJobs(null, [job('b', 'running')], notVideo, false).next
    const done = [job('b', 'done', { finishedAt: T0 + 5 })]
    const first = processJobs(start, done, notVideo, false)
    expect(first.alerts).toHaveLength(1)
    const restored = JSON.parse(JSON.stringify(first.next)) as SeenState
    expect(isSeenState(restored)).toBe(true)
    expect(processJobs(restored, done, notVideo, false).alerts).toEqual([])
  })

  it('does not announce LoRA tests or all-cancelled batches', () => {
    const start = processJobs(null, [job('t', 'running', { test: true }), job('c', 'running')], notVideo, false).next
    const r = processJobs(start, [job('t', 'done', { test: true, finishedAt: T0 + 5 }), job('c', 'cancelled', { finishedAt: T0 + 5 })], notVideo, false)
    expect(r.alerts).toEqual([])
  })

  it('keeps the notified list from growing without end', () => {
    let s: SeenState = { stamp: 0, open: [], notified: Array.from({ length: 500 }, (_, i) => `b${i}`) }
    s = processJobs(s, [job('x', 'done')], notVideo, true).next
    expect(s.notified.length).toBeLessThanOrEqual(400)
    expect(s.notified.at(-1)).toBe('x')
  })
})

describe('isSeenState', () => {
  it('rejects junk', () => {
    expect(isSeenState(null)).toBe(false)
    expect(isSeenState({ stamp: 'x', open: [], notified: [] })).toBe(false)
    expect(isSeenState({ stamp: 1, open: [], notified: [] })).toBe(true)
  })
})

describe('backlog after a (re)connection', () => {
  const saved: SeenState = { stamp: T0, open: ['b'], notified: [] }
  const finishedWhileAway = [job('b', 'done', { finishedAt: T0 + 100 })]

  it('announces batches that finished while the phone was away even when the app is on screen', () => {
    expect(processJobs(saved, finishedWhileAway, notVideo, true, { backlog: true }).alerts.map((a) => a.batchId)).toEqual(['b'])
    const started = processJobs(saved, [job('new', 'done', { createdAt: T0 + 10, finishedAt: T0 + 60 })], notVideo, true, { backlog: true })
    expect(started.alerts.map((a) => a.batchId)).toEqual(['new'])
  })

  it('stays silent for a batch that finishes live while the app is on screen', () => {
    expect(processJobs(saved, finishedWhileAway, notVideo, true, { backlog: false }).alerts).toEqual([])
    expect(processJobs(saved, finishedWhileAway, notVideo, true).alerts).toEqual([])
  })

  it('announces a batch once: the backlog list marks it as dealt with', () => {
    const first = processJobs(saved, finishedWhileAway, notVideo, true, { backlog: true })
    expect(processJobs(first.next, finishedWhileAway, notVideo, true, { backlog: true }).alerts).toEqual([])
  })

  it('still sets only a baseline for a computer seen the first time', () => {
    expect(processJobs(null, finishedWhileAway, notVideo, true, { backlog: true }).alerts).toEqual([])
  })
})

describe('mergeSnapshots', () => {
  const snap = (jobs: PhoneJob[], backlog: boolean, computerId = 'pc') => ({ jobs, backlog, computerId })
  it('keeps the backlog flag of the older list when the newer one replaces it', () => {
    const newer = [job('n', 'done')]
    expect(mergeSnapshots(snap([], true), snap(newer, false))).toEqual(snap(newer, true))
    expect(mergeSnapshots(snap([], false), snap(newer, false)).backlog).toBe(false)
  })
  it('does not carry the flag over to another computer', () => {
    expect(mergeSnapshots(snap([], true, 'a'), snap([], false, 'b')).backlog).toBe(false)
  })
})

describe('notification ids', () => {
  const info = { total: 1, done: 1, failed: 0, cancelled: 0, active: 0, video: false, prompt: 'x', lastStamp: 1 }
  it('are stable, in a large range, and differ per batch and per computer', () => {
    expect(alertId('pc', 'batch-1')).toBe(alertId('pc', 'batch-1'))
    expect(alertForBatch({ ...info, batchId: 'batch-1' }, 'pc')?.id).toBe(alertId('pc', 'batch-1'))
    const ids = new Set<number>()
    for (let i = 0; i < 200; i++) ids.add(alertId('pc', `batch-${i}`))
    // 200 batches at once: no two replace each other (a clash would be a 1-in-a-million chance each; this set is fixed).
    expect(ids.size).toBe(200)
    for (const id of ids) {
      expect(id).toBeGreaterThanOrEqual(1000)
      expect(id).toBeLessThan(1_001_000)
    }
    expect(alertId('pc-a', 'same')).not.toBe(alertId('pc-b', 'same'))
  })
  it('keep two batches finished together apart', () => {
    const r = processJobs({ stamp: T0, open: ['x', 'y'], notified: [] }, [job('x', 'done', { finishedAt: T0 + 1 }), job('y', 'done', { finishedAt: T0 + 2 })], notVideo, false, { computerId: 'pc' })
    expect(r.alerts).toHaveLength(2)
    expect(r.alerts[0].id).not.toBe(r.alerts[1].id)
  })
})
