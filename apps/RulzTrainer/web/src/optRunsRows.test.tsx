// @vitest-environment happy-dom
// The live job's progress comes every second: only its own row is drawn again, not every run of the list.
import { act, createElement } from 'react'
import { createRoot } from 'react-dom/client'
import { expect, it, vi } from 'vitest'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true
const drawn = vi.hoisted(() => ({ rows: 0, step: 10 }))
vi.mock('./ui', async (orig) => ({ ...(await orig<typeof import('./ui')>()), StateBadge: () => { drawn.rows++; return null } }))
const row = (id: string, state: string) => ({ id, kind: 'local', job: id, name: id, label: '', state, model: 'm', adapter: 'lora', step: 10, total: 100, started: 1_796_000_000, where: { place: 'this PC', detail: '' }, best: null })
const list = {
  data: { rev: '1', runs: [row('live', 'running'), ...Array.from({ length: 50 }, (_, i) => row(`old${i}`, 'finished'))], queue: { waiting: [], paused: false }, history: {} },
  error: null, loaded: true, reload: () => undefined
}
vi.mock('./useRuns', async (orig) => ({ ...(await orig<typeof import('./useRuns')>()), useRunsList: () => list, useFleetTopic: () => null }))
vi.mock('./useFleetQueue', () => ({ useFleetQueue: () => ({ data: null, error: null, loaded: true, available: false, reload: () => undefined, apply: () => undefined }) }))
vi.mock('./FleetQueue', () => ({ FleetQueue: () => null }))
vi.mock('./SendProgress', () => ({ SendStrip: () => null }))
vi.mock('./store', async (orig) => ({
  ...(await orig<typeof import('./store')>()), useLiveTopics: () => undefined,
  useSnapshot: () => ({ state: { run: { id: 'live', job: 'live', state: 'running', stage: 'training', step: drawn.step, total: 100, frac: drawn.step / 100, eta_seconds: 60, setup: false, setup_frac: null } } })
}))
const { RunsPage } = await import('./RunsPage')

it('a push draws one row, a tick draws its own', async () => {
  vi.stubGlobal('fetch', () => new Promise(() => undefined))
  const host = document.body.appendChild(document.createElement('div'))
  const root = createRoot(host)
  await act(async () => { root.render(createElement(RunsPage)) })
  expect(drawn.rows).toBe(51)
  drawn.rows = 0
  drawn.step = 11
  await act(async () => { root.render(createElement(RunsPage)) })
  expect(drawn.rows).toBe(1)
  expect(host.textContent).toContain('11 of 100')
  drawn.rows = 0
  await act(async () => { host.querySelector<HTMLElement>('[aria-label="Tick old7"]')!.click() })
  expect(drawn.rows).toBe(2) // (the ticked one, and the live one)
  expect(host.querySelector('[data-id="old7"]')!.getAttribute('data-ticked')).toBe('true')
  await act(async () => { root.unmount() })
})
