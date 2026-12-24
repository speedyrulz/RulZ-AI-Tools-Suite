// @vitest-environment happy-dom
// The run page's Held-out identity tile: only for a run that holds photos out, its latest and best score, a race, and a kept record.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { HeldOutCard, heldOutNow } from './HeldOutCard'
import type { RunRecord, RunStatusData, StatusAnswer } from './runTypes'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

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

const row = (step: number, held: number | null, train = 0.5) => ({ step, train: { subject: train }, held: { subject: held } })
const sweep = { step: 1496, held_pictures: 10, best: [0.413, 1224], history: [row(0, 0), row(1224, 0.413), row(1496, 0.402)] }
const show = (status: RunStatusData | null, record: RunRecord | null = null) =>
  act(() => root.render(createElement('dl', null, createElement(HeldOutCard, { answer: { status, record } as StatusAnswer }))))

describe('the Held-out identity tile', () => {
  it('shows the latest score, the best with its step, and the number of photos', () => {
    show({ region_sweep: sweep })
    expect(host.querySelector('dt')?.textContent).toBe('Held-out identity')
    expect([...host.querySelectorAll('dd')].map((d) => d.textContent)).toEqual([
      '40.2%', 'Best 41.3% at step 1,224', 'at step 1,496', '0% = before training, on 10 photos it never trains on'
    ])
  })
  it('is there from the first sweep, which has no best yet', () => {
    show({ region_sweep: { held_pictures: 1, best: null, history: [row(0, 0)] } })
    expect([...host.querySelectorAll('dd')].map((d) => d.textContent)).toEqual(['0.0%', 'at step 0', '0% = before training, on 1 photo it never trains on'])
  })
  it('is not there when no photos are held out', () => {
    for (const st of [null, {}, { region_sweep: { held_pictures: 0, best: null, history: [row(0, null), row(100, null)] } }] as (RunStatusData | null)[]) {
      show(st)
      expect(host.querySelector('.rp-num')).toBeNull()
    }
  })
  it('a race shows the highest configuration still in it, by name', () => {
    const configs = [
      { index: 0, config: 'slow', history: [row(0, 0), row(100, 0.1)] },
      { index: 1, config: 'fast', history: [row(0, 0), row(100, 0.3)] },
      { index: 2, config: 'out', dropped: true, history: [row(0, 0), row(100, 0.6)] }
    ]
    expect(heldOutNow({ region_sweep_race: { configs } }, null)).toMatchObject({ score: 30, step: 100, config: 'fast' })
    show({ region_sweep_race: { configs } })
    expect(host.textContent).toContain('fast, at step 100')
  })
  it('a run with only its record left reads the kept sweeps', () => {
    expect(heldOutNow(null, { sweeps: [row(0, 0), row(100, 0.25), row(200, 0.2)] })).toEqual({ score: 20, step: 200, best: 25, bestStep: 100, photos: null, config: null })
  })
})
