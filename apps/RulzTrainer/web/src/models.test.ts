import { describe, expect, it } from 'vitest'
import { gbOne, initialTicks, relabelOwn, lockedReason, pickKey, resultText, shouldAsk, tickedIds, tickedTotal, toggle } from './models'
import type { Checklist, ModelEntry } from './models'

const GB = 1024 ** 3
const entry = (id: string, gb: number, over: Partial<ModelEntry> = {}): ModelEntry => ({
  id, kind: 'models', label: id, size_bytes: gb * GB, redownloadable: true, note: '', known: true, busy: '', needed_by: '',
  status: '', selectable: true, ticked: false, ...over
})
const list = (entries: ModelEntry[], over: Partial<Checklist> = {}): Checklist => ({
  on_rental: true, busy: [], unresolved: [], entries, ticked_bytes: 0, ask_on_model_change: true, ...over
})

describe('model sizes and ticks', () => {
  it('shows one decimal', () => {
    expect(gbOne(12 * GB)).toBe('12.0 GB')
    expect(gbOne(1.25 * GB)).toBe('1.3 GB')
    expect(gbOne(-1)).toBe('-')
  })
  it('totals only what is ticked and can be ticked', () => {
    const es = [entry('a', 10), entry('b', 5), entry('c', 7, { selectable: false })]
    expect(tickedTotal(es, new Set(['a', 'c']))).toBe(10 * GB)
    expect(tickedIds(es, new Set(['a', 'b', 'c']))).toEqual(['a', 'b'])
    expect(tickedTotal(es, new Set(['zzz']))).toBe(0)
  })
  it('starts from the server ticks, never a greyed one, nothing when locked', () => {
    const es = [entry('a', 10, { ticked: true }), entry('b', 5), entry('c', 7, { ticked: true, selectable: false })]
    expect([...initialTicks(list(es))]).toEqual(['a'])
    expect(initialTicks(list(es, { busy: ['a run is going'] })).size).toBe(0)
    expect(initialTicks(list(es, { unresolved: ['queued run x'] })).size).toBe(0)
  })
  it('toggles without changing the old set', () => {
    const a = new Set(['x'])
    const b = toggle(a, 'y')
    expect([...a]).toEqual(['x'])
    expect([...b].sort()).toEqual(['x', 'y'])
    expect([...toggle(b, 'x')]).toEqual(['y'])
  })
  it('says why nothing can be ticked', () => {
    expect(lockedReason(list([]))).toBe('')
    expect(lockedReason(list([], { busy: ['a training job is running'] }))).toContain('a training job is running')
    expect(lockedReason(list([], { unresolved: ['the new model'] }))).toContain('cannot tell what the new model needs')
  })
})

describe('when a pick asks', () => {
  const other = entry('a', 3)
  const own = entry('b', 3, { needed_by: 'the new model', selectable: false })
  it('asks on a rental with the setting on and another model listed', () => {
    expect(shouldAsk(list([other, own]))).toBe(true)
  })
  it('does not ask on a PC, with the setting off, while busy, or with only the new model listed', () => {
    expect(shouldAsk(list([other], { on_rental: false }))).toBe(false)
    expect(shouldAsk(list([other], { ask_on_model_change: false }))).toBe(false)
    expect(shouldAsk(list([other], { busy: ['a LoRA test is running'] }))).toBe(false)
    expect(shouldAsk(list([own]))).toBe(false)
    expect(shouldAsk(list([]))).toBe(false)
  })
  it('names a pick by preset and custom path', () => {
    expect(pickKey({ model_preset: 'Krea-2-Raw', model_path: 'x/y' })).toBe('Krea-2-Raw|x/y')
    expect(pickKey(undefined)).toBe('|')
  })
})

describe('the result text', () => {
  it('says what was freed and what was refused', () => {
    const r = resultText({ freed_bytes: 5 * GB, deleted: ['a'], refused: [['b', 'needed by the new model']], failed: [['c', 'in use']], error: '', unresolved: [] }, { b: 'Model B' })
    expect(r.head).toBe('Freed 5.0 GB')
    expect(r.problems).toEqual(['Model B: needed by the new model', 'c: in use'])
  })
  it('gives the error when nothing was deleted', () => {
    const r = resultText({ freed_bytes: 0, deleted: [], refused: [], failed: [], error: 'Nothing was deleted: a job is running.', unresolved: [] })
    expect(r.head).toBe('Nothing was deleted: a job is running.')
  })
})

describe('the Settings list wording', () => {
  it('calls the new pick what is set on the Train page', () => {
    const l = relabelOwn(list([entry('b', 3, { needed_by: 'the new model', status: 'needed by the new model', selectable: false }), entry('a', 1, { needed_by: 'queued run x', status: 'needed by queued run x' })]))
    expect(l.entries[0].status).toBe('set on the Train page')
    expect(l.entries[0].needed_by).toBe('set on the Train page')
    expect(l.entries[1].status).toBe('needed by queued run x')
  })
})
