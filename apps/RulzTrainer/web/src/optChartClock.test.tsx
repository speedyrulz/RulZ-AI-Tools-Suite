// @vitest-environment happy-dom
// The run's clock changes at every step. By step, a chart whose own numbers did not change is not built again; by time it is.
import { act, createElement } from 'react'
import { createRoot } from 'react-dom/client'
import { afterEach, expect, it, vi } from 'vitest'
import type { StatusAnswer } from './runTypes'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true
const builds: Record<string, number> = {}
vi.mock('./Chart', async () => {
  const { useMemo } = await import('react')
  return { Chart: (p: { label: string; deps: unknown[] }) => { useMemo(() => { builds[p.label] = (builds[p.label] ?? 0) + 1 }, p.deps); return null } }
})
const { ChartsView } = await import('./ChartsView')
const { setXMode } = await import('./xaxis')

const probes = [0, 1].map((step) => ({ step, face: 50, body: 40, combined: 45, combined_ema: 45, face_ema: 50, body_ema: 40, face_clarity: 60, body_clarity: 50 }))
const pools = { labels: ['a'], rows: [[0, 1e-4], [1, 1e-4]] }
const at = (step: number): StatusAnswer => ({
  id: 'local:a', canonical: 'local:a', record: null, notes: {},
  status: { step, total: 9, losses: Array.from({ length: step }, () => 0.1), probes, lr_pools: pools, clock: { rows: Array.from({ length: step + 1 }, (_, i) => [i, i, i]), every: 1, partial: false } }
}) as unknown as StatusAnswer

afterEach(() => { act(() => setXMode('step')); for (const k of Object.keys(builds)) delete builds[k] })

it.each([['step', 1], ['time', 2]] as const)('by %s the likeness, clarity and learning rate charts are built %i time(s) over two steps', async (mode, times) => {
  setXMode(mode)
  const root = createRoot(document.createElement('div'))
  await act(async () => { root.render(createElement(ChartsView, { answer: at(3), job: 'a' })) })
  await act(async () => { root.render(createElement(ChartsView, { answer: at(4), job: 'a' })) })
  expect(builds).toEqual({ Loss: 2, Likeness: times, Clarity: times, 'Learning rate': times })
  await act(async () => { root.unmount() })
})
