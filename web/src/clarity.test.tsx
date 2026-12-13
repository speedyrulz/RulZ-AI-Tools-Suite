// @vitest-environment happy-dom
// Clarity in the new UI, through the real parts: the Softer badge and its help line, the Measure clarity action (the
// request with the token, the result text, the server's refusal, hidden for a running run, a Fleet run and a race
// configuration), the race table's Clarity columns with the softer mark.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ClarityCard, ClarityPanel, MeasureClarity, NotComparable, Softer } from './ClarityParts'
import { DataTable } from './ChartsView'
import { softerHelp } from './clarityModel'
import type { RunStatusData, StatusAnswer } from './runTypes'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

let host: HTMLDivElement
let root: Root
const calls: { method: string; path: string; token: string | null }[] = []
let reply: { status: number; body: unknown } = { status: 200, body: { ok: true, steps_measured: 3, pictures_measured: 9, pictures_missing: 2 } }

beforeEach(() => {
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  calls.length = 0
  reply = { status: 200, body: { ok: true, steps_measured: 3, pictures_measured: 9, pictures_missing: 2 } }
  vi.stubGlobal('fetch', async (path: string, init?: { method?: string; headers?: Record<string, string> }) => {
    calls.push({ method: init?.method ?? 'GET', path, token: init?.headers?.['X-RulZ-Token'] ?? null })
    return { ok: reply.status < 400, status: reply.status, text: async () => JSON.stringify(reply.body) } as unknown as Response
  })
})
afterEach(() => {
  act(() => root.unmount())
  host.remove()
  vi.unstubAllGlobals()
})

const flush = async () => { await act(async () => { await new Promise((r) => setTimeout(r, 0)) }) }
const answer = (st: RunStatusData | null, extra: Partial<StatusAnswer> = {}): StatusAnswer => ({
  id: 'history:a', canonical: 'history:a', kind: 'history', state: 'finished', interrupted: false, where: 'this PC', files: true, status: st, record: null, activity: null,
  notes: { near_duplicates: '', working_rate: '', region_watch: '', second_gpu: null }, ...extra
})
const probed = (extra: Partial<StatusAnswer> = {}) => answer({ step: 100, probes: [{ step: 0, combined: 1 }] }, extra)
const button = () => [...host.querySelectorAll('button')].find((b) => /Measure clarity|Measuring/.test(b.textContent ?? ''))

describe('the Softer badge', () => {
  it('says Softer, with the help line as its tooltip', () => {
    act(() => root.render(createElement(Softer, { pct: 37 })))
    const b = host.querySelector('.rz-badge--warn') as HTMLElement
    expect(b.textContent).toBe('Softer')
    expect(b.getAttribute('title')).toBe(softerHelp(37))
    expect(b.getAttribute('title')).toContain('Clarity is 37% below the crispest it is compared with (same picture size).')
    expect(b.getAttribute('title')).toContain('Identical runs differ up to about 20%')
    expect(b.getAttribute('title')).toContain('Nothing is dropped or chosen automatically.')
  })
  it('names the steps that cannot be compared', () => {
    act(() => root.render(createElement(NotComparable, { text: 'Not comparable (different picture size)' })))
    expect(host.textContent).toBe('Not comparable (different picture size)')
  })
})

describe('Measure clarity', () => {
  it('posts to the run\'s clarity route with the token, shows the result and refreshes', async () => {
    const done = vi.fn()
    act(() => root.render(createElement(MeasureClarity, { id: 'history:a b', onDone: done })))
    act(() => button()!.click())
    await flush()
    expect(calls).toHaveLength(1)
    expect(calls[0].method).toBe('POST')
    expect(calls[0].path).toBe('/api/v1/runs/history%3Aa%20b/clarity')
    expect(calls[0].token).not.toBeNull()
    expect(host.querySelector('.cl-measure__t')?.textContent).toBe('Measured 9 pictures over 3 probe steps. 2 pictures were no longer on disk.')
    expect(done).toHaveBeenCalledTimes(1)
  })
  it('leaves out the missing-pictures sentence when none are missing', async () => {
    reply = { status: 200, body: { ok: true, steps_measured: 1, pictures_measured: 4, pictures_missing: 0 } }
    act(() => root.render(createElement(MeasureClarity, { id: 'history:a' })))
    act(() => button()!.click())
    await flush()
    expect(host.querySelector('.cl-measure__t')?.textContent).toBe('Measured 4 pictures over 1 probe step.')
  })
  it('shows the server\'s message for a 409 and does not refresh', async () => {
    reply = { status: 409, body: { error: 'state', message: 'This run is running: measure it when it has ended.' } }
    const done = vi.fn()
    act(() => root.render(createElement(MeasureClarity, { id: 'history:a', onDone: done })))
    act(() => button()!.click())
    await flush()
    expect(host.querySelector('.cl-measure__t')?.textContent).toBe('This run is running: measure it when it has ended.')
    expect(host.querySelector('[role="alert"]')).not.toBeNull()
    expect(done).not.toHaveBeenCalled()
  })
})

describe('the Clarity panel offers Measure clarity only where the server accepts it', () => {
  const panel = (a: StatusAnswer, state: string) => act(() => root.render(createElement(ClarityPanel, { answer: a, state, mode: 'step' })))
  it('shows it for a finished run with probes and no clarity', () => {
    panel(probed(), 'finished')
    expect(button()).toBeDefined()
  })
  it('hides it for a running run, a Fleet run, a race configuration and a run that has clarity', () => {
    panel(probed(), 'running')
    expect(button()).toBeUndefined()
    expect(host.textContent).toContain('Clarity appears after the first probe.')
    panel(probed({ kind: 'fleet', canonical: 'fleet:x' }), 'finished')
    expect(button()).toBeUndefined()
    panel(probed({ canonical: 'history:r~fast' }), 'finished')
    expect(button()).toBeUndefined()
    panel(answer({ step: 100, probes: [{ step: 0, face_clarity: 10 }] }), 'finished')
    expect(button()).toBeUndefined()
  })
  it('lists a softer checkpoint with the badge', () => {
    const rows = [0, 100, 200].map((step, i) => ({ step, face_clarity: [40, 38, 10][i], clarity_detail: { face: [[1, 1, 500]] as [number, number, number][], body: [] } }))
    panel(answer({ step: 200, probes: rows }), 'finished')
    const item = host.querySelector('.cl-softlist li') as HTMLElement
    expect(item.textContent).toContain('Softer')
    expect(item.textContent).toContain('face at step 200: 74% below the crispest')
  })
})

describe('the score card', () => {
  it('shows face / body, "-" when missing', () => {
    act(() => root.render(createElement('dl', null, createElement(ClarityCard, { answer: answer({ step: 5, probes: [{ step: 5, face_clarity: 33.33 }] }) }))))
    expect(host.querySelector('dt')?.textContent).toBe('Clarity face / body')
    expect(host.querySelector('dd')?.textContent).toBe('33.3 / -')
  })
})

describe('the race table columns', () => {
  it('shows the clarity cells with the softer and not-comparable marks and "-" for a missing value', () => {
    const columns = [{ key: 'name', label: 'Configuration', align: 'left' as const }, { key: 'clarityFace', label: 'Clarity face' }, { key: 'clarityBody', label: 'Clarity body' }]
    const rows = [
      { name: 'a', clarityFace: '30.0', clarityBody: '-' },
      { name: 'b', clarityFace: '12.0', clarityFace__softer: 60, clarityBody: '5.0', clarityBody__mixed: true }
    ]
    act(() => root.render(createElement(DataTable, { label: 'Configuration race', columns, rows, pageSize: false, keep: 'test:clarity' })))
    const trs = [...host.querySelectorAll('tbody tr')]
    expect(trs[0].textContent).toBe('a30.0-')
    expect(trs[0].querySelector('.rz-badge--warn')).toBeNull()
    expect(trs[1].querySelector('.rz-badge--warn')?.getAttribute('title')).toBe(softerHelp(60))
    expect(trs[1].textContent).toContain('Not comparable (different picture size)')
    expect([...host.querySelectorAll('th')].map((t) => t.textContent)).toEqual(['Configuration', 'Clarity face', 'Clarity body'])
  })
})
