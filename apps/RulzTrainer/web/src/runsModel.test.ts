import { describe, expect, it } from 'vitest'
import {
  applyFilter, bestText, buildItems, chipCounts, groupItems, groupOf, NO_FILTER, overlayLive, percentText, queueStopped, startsText, stateLook, stepsText,
  deletedText, disposalText, mergePlans, planLines, removeBatches, removedText, skippedText, subLine, tickable, type RemovePlan
} from './runsModel'
import type { QueueInfo, QueueRow, RunRow } from './runTypes'
import type { Run } from './types'

const row = (id: string, extra: Partial<RunRow> = {}): RunRow => ({
  id, kind: 'history', job: id, label: '', name: id, state: 'finished', interrupted: false, step: 3000, total: 3000,
  where: { place: 'this PC', detail: '' }, adapter: 'LoRA r32', lr: 1e-4, model: 'Krea 2', best: { score: 51.2, step: 2400 }, last: null,
  started: 1000, updated: 2000, error: null, experiment: null, files: true, ...extra
})
const qrow = (id: string, position: number, extra: Partial<QueueRow> = {}): QueueRow => ({ id: `queue:${id}`, entry: id, job: id, label: '', added: 1, position, steps: 2000, model: 'Krea 2', adapter: 'LoRA r16', ...extra })
const queue = (waiting: QueueRow[], paused = false): QueueInfo => ({ paused, waiting, recent: [], after: null, autostop: null })
const live = (extra: Partial<Run> = {}): Run => ({ id: 'history:a', job: 'a', state: 'running', stage: 'training', step: 1200, total: 3000, frac: 0.4, eta_seconds: 11100, setup: false, setup_frac: null, activity: null, ...extra })

describe('groups', () => {
  it('maps states to the four groups', () => {
    expect(['running', 'finished', 'failed', 'stopped'].map((s) => groupOf(s as 'running'))).toEqual(['running', 'finished', 'problem', 'problem'])
  })
  it('puts the queue between Running and Finished and drops empty groups', () => {
    const items = buildItems([row('f'), row('r', { state: 'running' }), row('x', { state: 'failed' })], queue([qrow('q1', 0), qrow('q2', 1)]), null)
    expect(groupItems(items).map((g) => [g.id, g.items.length])).toEqual([['running', 1], ['queued', 2], ['finished', 1], ['problem', 1]])
    expect(groupItems(applyFilter(items, { ...NO_FILTER, chip: 'queued' })).map((g) => g.id)).toEqual(['queued'])
    expect(chipCounts(items)).toEqual({ all: 5, running: 1, queued: 2, finished: 1, problem: 1 })
  })
})

describe('the live job overlay', () => {
  it('lays the current topic over the row with the same id only', () => {
    const rows = [row('history:a', { state: 'running', step: 100, total: 3000 }), row('history:b')]
    const out = overlayLive(rows, live())
    expect(out[0].row.step).toBe(1200)
    expect(out[0].live).toMatchObject({ frac: 0.4, etaSeconds: 11100, setup: false })
    expect(out[1].row).toBe(rows[1])
    expect(out[1].live).toBeNull()
    expect(overlayLive(rows, null)[0].live).toBeNull()
    expect(overlayLive(rows, live({ id: null, state: 'idle' }))[0].live).toBeNull()
  })
  it('the bar percent follows the live fraction, a setup has none', () => {
    const [it] = buildItems([row('history:a', { state: 'running', step: 0, total: 3000 })], null, live())
    expect(percentText(it)).toBe(40)
    expect(stepsText(it)).toBe('1,200 of 3,000')
    const [s] = buildItems([row('history:a', { state: 'running', step: 0, total: 3000 })], null, live({ step: 0, frac: 0, setup: true }))
    expect(percentText(s)).toBe(0)
  })
  it('says 100% only when the run is done: step 399 of 400 is 99%', () => {
    const [nearly] = buildItems([row('history:a', { state: 'running', step: 0, total: 400 })], null, live({ step: 399, frac: 0.9975 }))
    expect(percentText(nearly)).toBe(99)
    const [done] = buildItems([row('history:a', { state: 'running', step: 0, total: 400 })], null, live({ step: 400, frac: 1 }))
    expect(percentText(done)).toBe(100)
  })
})

describe('filter', () => {
  const items = buildItems([row('elena_v1', { model: 'Krea 2' }), row('vast_run', { where: { place: 'vast.ai', detail: 'RTX 5090 · $1.23' }, adapter: 'OFT' })], null, null)
  it('by place and by text over name, model, adapter and where', () => {
    expect(applyFilter(items, { ...NO_FILTER, place: 'vast' }).map((i) => i.id)).toEqual(['vast_run'])
    expect(applyFilter(items, { ...NO_FILTER, place: 'pc' }).map((i) => i.id)).toEqual(['elena_v1'])
    expect(applyFilter(items, { ...NO_FILTER, q: ' OFT ' }).map((i) => i.id)).toEqual(['vast_run'])
    expect(applyFilter(items, { ...NO_FILTER, q: 'rtx 5090' }).map((i) => i.id)).toEqual(['vast_run'])
    expect(applyFilter(items, { ...NO_FILTER, q: 'krea' })).toHaveLength(2)
    expect(applyFilter(items, { ...NO_FILTER, q: 'nothing' })).toHaveLength(0)
  })
})

describe('words', () => {
  it('every state has a word and an icon; an interrupted record says so', () => {
    const [r, f, s, i] = buildItems([row('r', { state: 'running' }), row('f', { state: 'failed', error: 'OOM' }), row('s', { state: 'stopped', step: 10 }), row('i', { state: 'stopped', interrupted: true, step: 10 })], null, null)
    expect([r, f, s, i].map((x) => stateLook(x).label)).toEqual(['Running', 'Failed', 'Stopped', 'Interrupted'])
    expect(subLine(f)[0]).toMatchObject({ icon: 'error', text: 'OOM', tone: 'err' })
    expect(subLine(i)[0].text).toContain('Interrupted at step 10')
    expect(subLine(s)[0].text).toBe('Stopped at step 10 of 3,000')
  })
  it('best likeness: the score and its step, or a placeholder that says when', () => {
    const [done, running, nomeasure] = buildItems([row('d'), row('r', { state: 'running', best: null }), row('n', { best: null })], null, null)
    expect(bestText(done)).toEqual({ score: '51.2', at: 'at 2,400', note: '' })
    expect(bestText(running).note).toBe('Appears with the first probe')
    expect(bestText(nomeasure).note).toBe('Not measured')
  })
  it('a queued run says what it waits for', () => {
    const q = queue([qrow('a', 0, { label: 'First' }), qrow('b', 1)])
    expect(startsText(q.waiting[0], q, live())).toBe('Starts when a ends, in about 3 h 05 min')
    expect(startsText(q.waiting[0], q, null)).toBe('Starts as soon as the GPU is free')
    expect(startsText(q.waiting[1], q, live())).toBe('Starts after First')
    expect(startsText(q.waiting[0], { ...q, paused: true }, live())).toBe('The queue is paused')
    const [item] = buildItems([], q, live()).filter((i) => i.group === 'queued')
    expect(stateLook(item).label).toBe('Queued')
    expect(stepsText(item)).toBe('2,000 steps')
    expect(bestText(item).note).toBe('Not started')
  })
  it('only records can be ticked', () => {
    const items = buildItems([row('a')], queue([qrow('q', 0)]), null)
    expect(tickable(items).map((i) => i.id)).toEqual(['a'])
  })
})

describe('Remove from the list', () => {
  it('a list longer than the server takes goes in several requests, in order', () => {
    const ids = Array.from({ length: 5 }, (_, i) => `history:${i}`)
    expect(removeBatches(ids, 2)).toEqual([['history:0', 'history:1'], ['history:2', 'history:3'], ['history:4']])
    expect(removeBatches(Array.from({ length: 534 }, (_, i) => `h:${i}`))).toHaveLength(1)
    expect(removeBatches([])).toEqual([])
  })
  it('says how many went, and names what stayed by the name in the list, never the id', () => {
    expect(removedText(1)).toBe('1 run is removed from the list.')
    expect(removedText(368)).toBe('368 runs are removed from the list.')
    const items = [{ id: 'local:0123', name: 'cat Dec 18', running: false }, { id: 'history:b', name: 'B', running: false }]
    const one = skippedText([{ id: 'local:0123', why: 'It is running now.' }], items)
    expect(one).toBe('1 run stays in the list. cat Dec 18: It is running now.')
    expect(one).not.toContain('local:')
    const many = skippedText(['a', 'b', 'c', 'd', 'e'].map((id) => ({ id: `history:${id}`, why: 'It is not in the list any more.' })), items)
    expect(many).toContain('5 runs stay in the list.')
    expect(many).toContain('B: It is not in the list any more.')
    expect(many).toContain('And 2 more.')
    expect(skippedText([], items)).toBe('')
  })
})

describe('Remove with the files', () => {
  const size = (b: number) => `${b} B`
  const one = (id: string, files: 'delete' | 'keep' | 'none' | 'skip', why = '', bytes = 0) => ({ id, files, why, bytes, recycle: false, token: `t-${id}` })
  const plan: RemovePlan = {
    runs: [one('a', 'delete', '', 10), one('b', 'delete', '', 5), one('c', 'keep', 'Reason one.'), one('d', 'keep', 'Reason one.'), one('e', 'keep', 'Reason two.'), one('f', 'none'), one('g', 'skip', 'It is running now.')],
    folders: 2, bytes: 15, disposal: 'permanent'
  }
  it('says what is deleted, then each reason files stay with how many runs it holds for', () => {
    const { deletes, kept } = planLines(plan, size)
    expect(deletes).toBe('2 job folders (15 B) will be deleted with everything in them: the checkpoints (the trained LoRA files), the sample and probe pictures, the saved training state and the logs.')
    expect(kept).toEqual([
      '2 runs keep their files. Reason one.',
      '1 run keeps its files. Reason two.',
      '1 run has no folder of its own any more (it is gone, or holds a later run): only the list entry goes.'
    ])
    expect(planLines({ ...plan, folders: 0 }, size).deletes).toBe('None of these runs has files that can be deleted from here.')
  })
  it('says where deleted folders go, before and after', () => {
    expect(disposalText('recycle')).toContain('Recycle Bin')
    expect(disposalText('permanent')).toContain('deleted for good')
    expect(disposalText('mixed')).toContain('network drive')
    expect(disposalText('none')).toBe('')
    expect(deletedText({ folders: 2, bytes: 15, recycled: 2 }, size)).toBe('2 job folders (15 B) were deleted. Look in the Recycle Bin: they are there unless Windows found one too large for it.')
    expect(deletedText({ folders: 1, bytes: 9, recycled: 0 }, size)).toBe('1 job folder (9 B) was deleted.')
    expect(deletedText({ folders: 3, bytes: 9, recycled: 1 }, size)).toBe('3 job folders (9 B) were deleted. 1 of them went by way of the Recycle Bin.')
    expect(deletedText({ folders: 0, bytes: 0, recycled: 0 }, size)).toBe('')
    expect(deletedText(undefined, size)).toBe('')
  })
  it('adds up the plans of a list longer than one request', () => {
    const both = mergePlans([plan, { runs: [one('z', 'delete', '', 1)], folders: 1, bytes: 1, disposal: 'recycle' }])
    expect([both.runs.length, both.folders, both.bytes, both.disposal]).toEqual([8, 3, 16, 'mixed'])
    expect(mergePlans([{ runs: [], folders: 0, bytes: 0, disposal: 'none' }, plan]).disposal).toBe('permanent')
    expect(mergePlans([]).disposal).toBe('none')
  })
})

describe('a queue that paused because a run could not start', () => {
  const why = 'Not started: this run trains minimax_h3_image, but turbo_lora is a krea2 file'
  it('names the run and the reason, on the group, the row and the run page', () => {
    const q = queue([qrow('a', 0), qrow('b', 1, { label: 'my run', error: why })], true)
    expect(queueStopped(q)).toEqual({ name: 'my run', why: 'This run trains minimax_h3_image, but turbo_lora is a krea2 file.' })
    expect(startsText(q.waiting[1], q, null)).toBe('Could not start. This run trains minimax_h3_image, but turbo_lora is a krea2 file.')
    const items = buildItems([], q, null)
    expect(subLine(items[1])).toEqual([{ icon: 'error', text: 'Could not start', tone: 'err' }])
    expect(subLine(items[0])[0].text).toBe('The queue is paused')
  })
  it('says nothing for a queue paused by hand or running again', () => {
    expect(queueStopped(queue([qrow('a', 0)], true))).toBeNull()
    expect(queueStopped(queue([qrow('a', 0, { error: why })]))).toBeNull()
    expect(queueStopped(null)).toBeNull()
  })
})
