// @vitest-environment happy-dom
// The run page's progress (4.133.0): one model (runBandModel.ts) for the Overview's band and for the line of the other
// views, in each state a run can be in: waiting, setting up, counting its own work, training, finished, stopped,
// interrupted, failed.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { bandModel, type BandInput } from './runBandModel'
import { RunBand, RunLine } from './RunBand'
import type { Run } from './types'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const live = (over: Partial<Run> = {}): Run => ({
  id: 'history:a', job: 'a', state: 'running', stage: 'training', step: 1200, total: 3000, frac: 0.4, eta_seconds: 6120, setup: false, setup_frac: null, activity: null, ...over
})
const input = (over: Partial<BandInput> = {}): BandInput => ({ state: 'running', interrupted: false, step: 1200, total: 3000, live: live(), ...over })

describe('bandModel', () => {
  it('a training run: the step, the share of the steps and the time left', () => {
    expect(bandModel(input())).toEqual({ kind: 'share', headline: 'Step 1,200 of 3,000', pct: 40, dot: 'running', label: 'Progress', left: '1 h 42 min left', elapsed: '', ended: '', setup: false })
  })

  it('says how long it has trained, from the live run or else from the answer; not in the setup and not once it ended', () => {
    expect(bandModel(input({ live: live({ elapsed_seconds: 740 }) })).elapsed).toBe('12 min elapsed')
    expect(bandModel(input({ live: live({ elapsed_seconds: null }), elapsed: 7800 })).elapsed).toBe('2 h 10 min elapsed')
    expect(bandModel(input({ live: live({ elapsed_seconds: 0 }) })).elapsed).toBe('')
    expect(bandModel(input({ live: live() })).elapsed).toBe('')
    expect(bandModel(input({ step: 0, live: live({ setup: true, setup_frac: 0.2, stage: 'Loading the model', step: 0, frac: 0, elapsed_seconds: 30 }) })).elapsed).toBe('')
    expect(bandModel(input({ step: 3, total: 62, live: live({ stage: 'caching latents', step: 3, total: 62, frac: 3 / 62, elapsed_seconds: 30 }) })).elapsed).toBe('')
    expect(bandModel(input({ state: 'finished', step: 3000, live: null, elapsed: 7800 })).elapsed).toBe('')
  })

  it('a training run with no time estimate says so, and falls back to the answer\'s estimate when the live run has none', () => {
    expect(bandModel(input({ live: live({ eta_seconds: null }) })).left).toBe('Time left unknown')
    expect(bandModel(input({ live: live({ eta_seconds: null }), eta: 300 })).left).toBe('5 min left')
  })

  it('at its last step a running run saves: no time left is given, and none is called unknown', () => {
    expect(bandModel(input({ step: 3000, live: live({ step: 3000, frac: 1, eta_seconds: null }) })).left).toBe('')
    expect(bandModel(input({ step: 3000, live: null })).left).toBe('')
    expect(bandModel(input({ step: 3000, live: live({ step: 3000, frac: 1, eta_seconds: 20 }) })).left).toBe('under a minute left')
    expect(bandModel(input({ step: 0, total: 0, live: live({ step: 0, total: 0, frac: null, eta_seconds: null }) })).left).toBe('Time left unknown')
  })

  it('a run that is setting up: the stage as the headline, the setup\'s share when it has one, a turning ring when not', () => {
    const known = bandModel(input({ step: 0, live: live({ setup: true, setup_frac: 0.25, stage: 'Loading the model', step: 0, frac: 0 }) }))
    expect(known).toMatchObject({ kind: 'share', headline: 'Loading the model', pct: 25, label: 'Setup progress', setup: true })
    const unknown = bandModel(input({ step: 0, live: live({ setup: true, setup_frac: null, stage: null, step: 0, frac: 0 }) }))
    expect(unknown).toMatchObject({ kind: 'busy', headline: 'Setting up', pct: null, label: 'Setup progress', setup: true })
  })

  it('a stage that counts its own work is never called "Step n of m" and never moves the ring by its counts', () => {
    const m = bandModel(input({ step: 3, total: 62, live: live({ stage: 'caching latents', step: 3, total: 62, frac: 3 / 62 }) }))
    expect(m).toMatchObject({ kind: 'busy', headline: 'Caching pictures 3 of 62', pct: null, label: 'Progress', setup: false })
  })

  it('a waiting run has no ring and no percent', () => {
    expect(bandModel(input({ state: 'queued', live: null, step: 0 }))).toMatchObject({ kind: 'queued', headline: 'Queued', pct: null, left: '', ended: '' })
  })

  it('an ended run says how it ended, keeps where it got to, and has no time left', () => {
    expect(bandModel(input({ state: 'finished', live: null, step: 3000 }))).toMatchObject({ kind: 'share', headline: 'Step 3,000 of 3,000', pct: 100, dot: 'neutral', ended: 'Finished', left: '' })
    expect(bandModel(input({ state: 'stopped', live: null, step: 1400 }))).toMatchObject({ pct: 47, ended: 'Stopped', dot: 'neutral' })
    expect(bandModel(input({ state: 'stopped', interrupted: true, live: null, step: 2210, total: 6000 })).ended).toBe('Interrupted: the WebUI or the PC stopped under it')
    expect(bandModel(input({ state: 'failed', live: null, step: 640 }))).toMatchObject({ pct: 21, ended: 'Ended by an error', dot: 'failed' })
  })

  it('a live run of another state is ignored: an ended run never borrows the running job\'s numbers', () => {
    expect(bandModel(input({ state: 'finished', step: 3000, live: live({ frac: 0.1, eta_seconds: 99 }) }))).toMatchObject({ pct: 100, left: '', ended: 'Finished' })
  })

  it('a run with no total has a step and no percent', () => {
    expect(bandModel(input({ state: 'stopped', live: null, step: 500, total: null }))).toMatchObject({ headline: 'Step 500', pct: null })
  })
})

describe('RunBand and RunLine', () => {
  let host: HTMLDivElement
  let root: Root
  beforeEach(() => {
    host = document.createElement('div')
    document.body.appendChild(host)
    root = createRoot(host)
  })
  afterEach(() => {
    act(() => root.unmount())
    host.remove()
  })
  const band = (over: Partial<BandInput>, stage = 'Stage: training') => {
    act(() => root.render(createElement(RunBand, { m: bandModel(input(over)), meta: 'Krea 2 Raw · Keel r32', queuedText: 'Starts when a ends', state: over.state ?? 'running', stage, children: createElement('dl', { className: 'rp-nums' }) })))
    return host.querySelector('.rp-band') as HTMLElement
  }
  const line = (over: Partial<BandInput>) => {
    act(() => root.render(createElement(RunLine, { m: bandModel(input(over)), meta: 'Krea 2 Raw · Keel r32', queuedText: 'Starts when a ends' })))
    return host.querySelector('.rp-line') as HTMLElement
  }
  const texts = (el: HTMLElement) => [...el.querySelectorAll('.rp-band__text p')].map((p) => p.textContent)

  it('the band of a training run: a ring with the share, then the step, the time left, the stage and the model line', () => {
    const el = band({})
    const ring = el.querySelector('[role="progressbar"]') as HTMLElement
    expect([ring.getAttribute('aria-label'), ring.getAttribute('aria-valuenow'), ring.className.includes('rz-ring--busy')]).toEqual(['Progress', '40', false])
    expect(texts(el)).toEqual(['Step 1,200 of 3,000', '1 h 42 min left', 'Stage: training', 'Krea 2 Raw · Keel r32'])
    expect(el.dataset.state).toBe('running')
    expect(el.querySelector('dl.rp-nums')).not.toBeNull()
  })

  it('the band and the line put the elapsed time before the time left', () => {
    const el = band({ live: live({ elapsed_seconds: 740 }) })
    expect(texts(el)).toEqual(['Step 1,200 of 3,000', '12 min elapsed · 1 h 42 min left', 'Stage: training', 'Krea 2 Raw · Keel r32'])
    expect(line({ live: live({ elapsed_seconds: 740 }) }).textContent).toContain('12 min elapsed1 h 42 min left')
  })

  it('the band of a run that is setting up with no share: a turning ring with no number', () => {
    const el = band({ step: 0, live: live({ setup: true, setup_frac: null, stage: 'Loading the model', frac: 0 }) })
    const ring = el.querySelector('[role="progressbar"]') as HTMLElement
    expect([ring.getAttribute('aria-label'), ring.getAttribute('aria-valuenow'), ring.className.includes('rz-ring--busy')]).toEqual(['Setup progress', null, true])
    expect(el.querySelector('.rz-ring__pct')).toBeNull()
    expect(texts(el)[0]).toBe('Loading the model')
  })

  it('the band of a waiting run: no ring, the "Starts when" line, no time left', () => {
    const el = band({ state: 'queued', live: null }, '')
    expect(el.querySelector('[role="progressbar"]')).toBeNull()
    expect(texts(el)).toEqual(['Queued', 'Starts when a ends', 'Krea 2 Raw · Keel r32'])
  })

  it('the band of a finished and of a failed run: the ring keeps the share, the line says how it ended', () => {
    const done = band({ state: 'finished', live: null, step: 3000 })
    expect([done.dataset.state, done.querySelector('[role="progressbar"]')?.getAttribute('aria-valuenow'), texts(done)[1]]).toEqual(['finished', '100', 'Finished'])
    const failed = band({ state: 'failed', live: null, step: 640 })
    expect([failed.dataset.state, failed.querySelector('.rz-ring')?.className.includes('rz-ring--failed'), failed.querySelector('[role="progressbar"]')?.getAttribute('aria-valuenow'), texts(failed)[1]]).toEqual(['failed', true, '21', 'Ended by an error'])
  })

  it('a run with no total shows no ring: a ring at 0% would be a wrong number', () => {
    expect(band({ state: 'stopped', live: null, step: 500, total: null }).querySelector('.rz-ring')).toBeNull()
  })

  it('the line of the other views says the same as the band, with a bar', () => {
    const el = line({})
    const bar = el.querySelector('[role="progressbar"]') as HTMLElement
    expect([bar.getAttribute('aria-label'), bar.getAttribute('aria-valuenow')]).toEqual(['Progress', '40'])
    expect(el.textContent).toBe('Step 1,200 of 3,00040%1 h 42 min leftKrea 2 Raw · Keel r32')
    expect(line({ state: 'queued', live: null }).textContent).toBe('Queued. Starts when a endsKrea 2 Raw · Keel r32')
    const setup = line({ step: 0, live: live({ setup: true, setup_frac: 0.25, stage: 'Loading the model', frac: 0 }) })
    // a setup's share is the bar's, never a "25%" beside "Step": the percent text is the training steps' only
    expect([setup.querySelector('[role="progressbar"]')?.getAttribute('aria-valuenow'), setup.textContent]).toEqual(['25', 'Loading the model1 h 42 min leftKrea 2 Raw · Keel r32'])
    expect(line({ state: 'failed', live: null, step: 640 }).textContent).toBe('Step 640 of 3,00021%Ended by an errorKrea 2 Raw · Keel r32')
  })
})
