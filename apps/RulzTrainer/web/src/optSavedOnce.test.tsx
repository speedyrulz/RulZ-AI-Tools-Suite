// @vitest-environment happy-dom
// The run page reads the list of the run's saved files once when it opens (for its menu; its Files tab shows the same
// list), and again when the run's state changes: a finished run has files that the running one had not.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { emitTopic } from './liveBus'
import { RunPage } from './RunPage'
import { forgetRunsList } from './useRuns'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true
vi.mock('./Chart', () => ({ Chart: () => null }))

const RUN = 'history:a'
const status = (over: Record<string, unknown> = {}) => ({
  id: RUN, canonical: RUN, kind: 'history', state: 'finished', interrupted: false, where: { place: 'This PC', detail: '' }, files: true, status: null,
  record: { step: 3, probes: {}, config: {} }, activity: null, notes: {}, ...over
})
const saved = (...names: string[]) => ({
  groups: [{ title: 'Checkpoints', files: names.map((name) => ({ name, url: `/f/${name}`, size: 1000, modified: null, step: 1, kind: 'lora', likeness: null, best: false })) }], states: [],
  zips: { loras: null, logs: null, probes: null, samples: null }, comfyui: false
})

let answers: Record<string, unknown> = {}
let asked: string[] = []
const reads = () => asked.filter((p) => p === '/api/v1/runs/history%3Aa/saved').length
const flush = () => act(async () => { for (let i = 0; i < 40; i++) await Promise.resolve() })

let root: Root | null = null
let host: HTMLElement | null = null
async function open(view: 'log' | 'files'): Promise<void> {
  history.replaceState(null, '', `/app/runs/history%3Aa/${view}`)
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(createElement(RunPage, { id: RUN, view })) })
  await flush()
}

beforeEach(() => {
  forgetRunsList()
  asked = []
  answers = {
    '/api/v1/runs': { rev: '1', runs: [], queue: { paused: false, waiting: [], recent: [], after: null, autostop: null }, history: { folder: '', missing: false, moving: false } },
    '/api/v1/runs/history%3Aa/status': status(),
    '/api/v1/runs/history%3Aa/saved': saved('a_1.safetensors')
  }
  vi.stubGlobal('fetch', async (url: string) => {
    const path = String(url).split('?')[0]
    asked.push(path)
    const body = answers[path]
    return { ok: body != null, status: body ? 200 : 404, text: async () => JSON.stringify(body ?? { error: 'not_found', message: 'not found' }), headers: new Headers() } as Response
  })
})
afterEach(async () => {
  await act(async () => { root?.unmount() })
  root = null
  host?.remove()
  host = null
  vi.unstubAllGlobals()
})

describe.each(['log', 'files'] as const)('the run page opened on its %s tab', (view) => {
  it('reads the saved files once', async () => {
    await open(view)
    expect(reads()).toBe(1)
  })

  it('reads them again when the run ends, and at nothing else its status says', async () => {
    answers['/api/v1/runs/history%3Aa/status'] = status({ state: 'running' })
    await open(view)
    expect(reads()).toBe(1)
    await act(async () => { emitTopic('run.status', { id: RUN, diff: { set: { step: 4 } } }) })
    await flush()
    expect(reads()).toBe(1)
    answers['/api/v1/runs/history%3Aa/saved'] = saved('a_1.safetensors', 'a_final.safetensors')
    await act(async () => { emitTopic('run.status', { id: RUN, full: status() }) })
    await flush()
    expect(reads()).toBe(2)
  })
})

it('shows the files a run ended with on its open Files tab when the pictures topic says that files changed', async () => {
  await open('files')
  expect(document.body.textContent).toContain('a_1.safetensors')
  answers['/api/v1/runs/history%3Aa/saved'] = saved('a_1.safetensors', 'a_final.safetensors')
  await act(async () => { emitTopic('run.images', { id: RUN, rev: '1' }) })
  await act(async () => { emitTopic('run.images', { id: RUN, rev: '2' }) })
  await flush()
  expect(reads()).toBe(2)
  expect(document.body.textContent).toContain('a_final.safetensors')
})
