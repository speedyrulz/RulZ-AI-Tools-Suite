import { describe, expect, it } from 'vitest'
import { chipLabel, chipModel, pillLabel, pillModel } from './pill'
import { AppState, EMPTY_STATE, Run } from './types'

const RUN: Run = {
  id: 'local:abc', job: 'elena_v3', state: 'running', stage: 'training', step: 1200, total: 3000, frac: 0.4,
  eta_seconds: 2650, setup: false, setup_frac: null,
  activity: { text: 'training 21 min · 41% CPU', line: 'step 1200 loss 0.081', stale: false }
}
const st = (run: Partial<Run> | null, extra: Partial<AppState> = {}): AppState => ({
  ...EMPTY_STATE, run: run ? { ...RUN, ...run } : null, queue: { waiting: 2, paused: false }, ...extra
})

describe('pillModel', () => {
  it('running', () => {
    const m = pillModel(st({}))
    expect(m).toMatchObject({ stateLabel: 'Running', dot: 'running', name: 'elena_v3', stepText: '1,200 / 3,000', bar: 0.4, etaText: '44 min', queuedText: '2 queued' })
    expect(m.tooltip).toContain('training 21 min')
    expect(m.tooltip).toContain('step 1200 loss 0.081')
  })
  it('setup with its own progress', () => {
    const m = pillModel(st({ setup: true, stage: 'loading model', step: null, total: 3000, frac: null, setup_frac: 0.25 }))
    expect(m).toMatchObject({ stepText: 'loading model', bar: 0.25, setup: true, dot: 'running' })
  })
  it('setup without a fraction moves stripes', () => {
    const m = pillModel(st({ setup: true, stage: 'caching latents', step: null, frac: null, setup_frac: null }))
    expect(m.bar).toBe('busy')
    expect(m.stepText).toBe('caching latents')
  })
  it('finished, failed, stopped', () => {
    expect(pillModel(st({ state: 'finished', frac: 1, eta_seconds: null, step: 3000 }))).toMatchObject({ stateLabel: 'Finished', dot: 'neutral', bar: 1, etaText: '' })
    expect(pillModel(st({ state: 'failed' }))).toMatchObject({ stateLabel: 'Failed', dot: 'failed', etaText: '' })
    expect(pillModel(st({ state: 'stopped' }))).toMatchObject({ stateLabel: 'Stopped', dot: 'neutral' })
  })
  it('idle with no job says No run yet', () => {
    const m = pillModel(st({ state: 'idle', job: '', id: null, step: null, total: null, frac: null, eta_seconds: null, activity: null }, { queue: { waiting: 0, paused: false } }))
    expect(m).toMatchObject({ stateLabel: 'Idle', name: 'No run yet', stepText: '', bar: null, queuedText: '' })
  })
  it('no state at all', () => {
    expect(pillModel(null).name).toBe('No run yet')
  })
  it('unknown total shows the step alone; unknown eta nothing', () => {
    const m = pillModel(st({ total: null, frac: null, eta_seconds: null }))
    expect(m).toMatchObject({ stepText: '1,200', bar: null, etaText: '' })
  })
})

describe('pill guards and labels', () => {
  it('no bar without a total', () => {
    expect(pillModel(st({ total: 0, frac: 0.4 })).bar).toBeNull()
    expect(pillModel(st({ total: null, frac: 0.4 })).bar).toBeNull()
    expect(pillModel(st({ state: 'finished', total: null, frac: null })).bar).toBeNull()
  })
  it('clamps the fraction', () => {
    expect(pillModel(st({ frac: 1.7 })).bar).toBe(1)
    expect(pillModel(st({ frac: -1 })).bar).toBe(0)
  })
  it('spoken label', () => {
    const label = pillLabel(pillModel(st({})), true, false)
    expect(label).toBe('Runs. Running. elena_v3. step 1,200 / 3,000. 40 percent. 44 min left. 2 queued. reconnecting')
    expect(pillLabel(pillModel(st({ state: 'failed', eta_seconds: null })), false, false)).toContain('Failed')
    expect(pillLabel(pillModel(null), false, true)).toBe('Runs. Connecting')
    // 100 percent is said only when the run is done, as the ring shows it
    expect(pillLabel(pillModel(st({ step: 399, total: 400, frac: 0.9975 })), false, false)).toContain('99 percent')
    expect(pillLabel(pillModel(st({ step: 400, total: 400, frac: 1 })), false, false)).toContain('100 percent')
  })
  it('chip label carries level and credit', () => {
    const c = chipModel({ ...EMPTY_STATE, machine: { free_gb: 9, level: 'critical', rows: [] }, credit: { dollars: 1, hours_left: 2 } })!
    expect(chipLabel(c, false)).toBe('9 GB free, critical, disk space is almost gone, credit $1.00 · 2 h')
    expect(chipLabel({ ...c, level: 'warning', credit: '' }, true)).toContain('warning')
  })
})

describe('chipModel', () => {
  it('free disk, level and credit', () => {
    const m = chipModel({ ...EMPTY_STATE, machine: { free_gb: 412.3, level: 'warning', rows: [] }, credit: { dollars: 12.34, hours_left: 40.2 } })
    expect(m).toEqual({ text: '412 GB free', cloud: false, level: 'warning', credit: '$12.34 · 40 h' })
  })
  it('vast.ai instance', () => {
    expect(chipModel({ ...EMPTY_STATE, instance: { id: 7 }, machine: { free_gb: 90, level: 'ok', rows: [] } })).toMatchObject({ cloud: true, credit: '' })
  })
  it('nothing when unknown', () => {
    expect(chipModel(EMPTY_STATE)).toBeNull()
  })
})
