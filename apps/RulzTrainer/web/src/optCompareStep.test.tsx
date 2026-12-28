// @vitest-environment happy-dom
// Moving the step slider of the Compare page moves the marker over each chart and draws no chart again: the whole charts
// (every line of every run) used to be made and drawn anew for each step. Counted in setOption calls, on the real page
// with a fake server and a fake chart.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { ComparePage } from './ComparePage'
import { forgetCompareKeep } from './useCompare'
import { forgetRunsList } from './useRuns'
import { forgetChoices } from './kept'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

// a chart whose plot is 300 x 200 pixels at 50, 10; `plot.width` is what the next resize() finds
const options = vi.hoisted(() => [] as { xAxis: { max: number } }[])
const plot = vi.hoisted(() => ({ width: 300 }))
vi.mock('./charts', () => ({
  echarts: {
    init: () => {
      let max = 1
      let width = plot.width
      return {
        setOption: (o: { xAxis: { max: number } }) => { options.push(o); max = o.xAxis.max },
        convertToPixel: (_f: unknown, x: number) => 50 + (width * x) / max,
        getModel: () => ({ getComponent: () => ({ coordinateSystem: { getRect: () => ({ x: 50, y: 10, width, height: 200 }) } }) }),
        resize: () => { width = plot.width },
        dispose: () => undefined
      }
    }
  }
}))

const row = (id: string) => ({
  id, kind: 'history', job: id.split(':')[1], label: id, name: id, state: 'finished', interrupted: false, step: 300, total: 300, where: { place: 'This PC', detail: '' },
  adapter: 'lora', lr: null, model: 'm', best: null, last: null, started: 1, updated: 2, error: null, experiment: null, files: true
})
const status = (id: string) => ({
  id, canonical: id, kind: 'history', state: 'finished', interrupted: false, where: '', files: true, status: null,
  record: { step: 300, probes: { combined: [[100, 40], [300, 60]] }, config: {} }, activity: null, notes: {}
})
function answer(path: string): unknown {
  if (path === '/api/v1/runs') return { rev: '1', runs: [row('history:a'), row('history:b')], queue: { paused: false, waiting: [], recent: [], after: null, autostop: null }, history: { folder: '', missing: false, moving: false } }
  const m = /^\/api\/v1\/runs\/([^/]+)\/(status|pictures)$/.exec(path)
  if (m?.[2] === 'status') return status(decodeURIComponent(m[1]))
  if (m) return { rev: '', source: 'folder', samples: [], newest: [], probes: [] }
  return null
}

const flush = () => act(async () => { for (let i = 0; i < 30; i++) await Promise.resolve() })
async function until(cond: () => boolean, what: string): Promise<void> {
  for (let i = 0; i < 100; i++) {
    if (cond()) return
    await act(async () => { await vi.advanceTimersByTimeAsync(50) })
    await flush()
  }
  throw new Error(`timed out waiting for ${what}`)
}

let root: Root | null = null
let host: HTMLElement | null = null
beforeEach(() => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'Date'] })
  forgetCompareKeep()
  forgetRunsList()
  forgetChoices()
  options.length = 0
  plot.width = 300
  vi.stubGlobal('fetch', async (url: string) => {
    const body = answer(String(url).split('?')[0])
    return { ok: body != null, status: body ? 200 : 404, text: async () => JSON.stringify(body ?? { error: 'not_found', message: 'not found' }), headers: new Headers() } as Response
  })
})
afterEach(async () => {
  await act(async () => { root?.unmount() })
  root = null
  host?.remove()
  host = null
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

const marks = () => [...document.querySelectorAll<HTMLElement>('.cp-plot > .cp-mark')]
const slide = async (step: number) => {
  const el = document.querySelector<HTMLInputElement>('input[aria-label="Step to compare at"]')!
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(el, String(step))
    el.dispatchEvent(new Event('input', { bubbles: true }))
  })
  await flush()
}

/** The page with its charts drawn: how many there are, and its slider. */
async function open() {
  history.replaceState(null, '', '/app/compare?runs=history%3Aa,history%3Ab')
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(createElement(ComparePage)) })
  const slider = () => document.querySelector<HTMLInputElement>('input[aria-label="Step to compare at"]')
  await until(() => options.length > 0 && options[options.length - 1].xAxis.max === 300 && slider()?.disabled === false, 'the charts')
  await flush()
  const charts = document.querySelectorAll('.cp-plot').length
  expect(charts).toBeGreaterThan(0)
  return { charts, slider }
}

it('moves the marker of every chart and draws none of them again', async () => {
  const { charts, slider } = await open()
  const drawn = options.length
  for (const [step, left] of [[30, '80px'], [150, '200px'], [300, '350px'], [0, '50px']] as const) {
    await slide(step)
    expect(slider()!.value).toBe(String(step))
    expect(marks().map((m) => [m.hidden, m.style.left])).toEqual(Array.from({ length: charts }, () => [false, left]))
  }
  expect(options.length).toBe(drawn)
})

it('keeps every marker at its step when the charts get another size', async () => {
  const sized: (() => void)[] = []
  vi.stubGlobal('ResizeObserver', class {
    constructor(private cb: () => void) {}
    observe(el: Element) { if (el.classList.contains('cp-plot')) sized.push(this.cb) }
    unobserve() {}
    disconnect() {}
  })
  const { charts } = await open()
  await slide(150)
  expect(marks().map((m) => m.style.left)).toEqual(Array.from({ length: charts }, () => '200px'))
  plot.width = 600
  for (const cb of sized) cb()
  expect(marks().map((m) => m.style.left)).toEqual(Array.from({ length: charts }, () => '350px'))
})
