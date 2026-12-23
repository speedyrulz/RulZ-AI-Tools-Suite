// @vitest-environment happy-dom
// The frame (App) draws again on every live `current` push and every `gpus` push; the page under it does not, unless its own props
// changed. The GPU reading is read by the rail's meters and the phone's strip, not by App. Counted in renders of the pages.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const renders = vi.hoisted(() => ({ runs: 0, run: 0, settings: 0, compare: 0, test: 0, train: 0, gpus: 0, datasets: 0 }))
vi.mock('./RunsPage', () => ({ RunsPage: () => { renders.runs++; return null } }))
vi.mock('./RunPage', () => ({ RunPage: () => { renders.run++; return null } }))
vi.mock('./SettingsPage', () => ({ SettingsPage: () => { renders.settings++; return null } }))
vi.mock('./ComparePage', () => ({ ComparePage: () => { renders.compare++; return null } }))
vi.mock('./TestPage', () => ({ NoSuchTest: () => null, TestPage: () => { renders.test++; return null } }))
vi.mock('./TrainPage', () => ({ TrainPage: () => { renders.train++; return null } }))
vi.mock('./GpusPage', () => ({ GpusPage: () => { renders.gpus++; return null } }))
vi.mock('./DatasetsPage', () => ({ DatasetsRoute: () => { renders.datasets++; return null } }))
vi.mock('./ModelsPanel', () => ({ ModelCleanupHost: () => null }))
vi.mock('./SentFolders', () => ({ SentFolders: () => null }))

class FakeSocket {
  static all: FakeSocket[] = []
  onopen: ((ev: unknown) => void) | null = null
  onmessage: ((ev: { data: unknown }) => void) | null = null
  onclose: ((ev: { code: number }) => void) | null = null
  onerror: ((ev: unknown) => void) | null = null
  constructor(public url: string) { FakeSocket.all.push(this) }
  send() {}
  close() {}
  recv(o: unknown) { this.onmessage?.({ data: JSON.stringify(o) }) }
}

const RUN = {
  id: 'local:abc', job: 'elena_v3', state: 'running', stage: 'training', step: 1200, total: 3000, frac: 0.4, eta_seconds: 2650, setup: false,
  setup_frac: null, activity: { text: 'training 21 min', line: 'step 1200 loss 0.081', stale: false }
}
const GPUS = {
  gpus: [{ index: 0, name: 'NVIDIA GeForce RTX 5060 Ti', vram_used: 6656, vram_total: 16384, load: 30 }],
  ram: { used: 40.5, total: 96 }
}

let root: Root | null = null
let host: HTMLElement | null = null
const text = () => (host?.textContent ?? '').replace(/\s+/g, ' ')

beforeEach(() => {
  for (const k of Object.keys(renders) as (keyof typeof renders)[]) renders[k] = 0
  FakeSocket.all = []
  vi.stubGlobal('WebSocket', FakeSocket)
  vi.stubGlobal('fetch', () => new Promise(() => undefined))
})
afterEach(() => {
  act(() => root?.unmount())
  root = null
  host?.remove()
  host = null
  vi.unstubAllGlobals()
})

async function open(path: string) {
  history.replaceState(null, '', path)
  vi.resetModules()
  const store = await import('./store')
  const { App } = await import('./App')
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  act(() => root!.render(createElement(App)))
  store.startData()
  const s = FakeSocket.all[0]
  s.onopen?.({})
  act(() => s.recv({ type: 'hello', version: '1' }))
  return s
}

const PAGES: [string, keyof typeof renders][] = [
  ['/app/runs', 'runs'], ['/app/runs/history%3Aa', 'run'], ['/app/settings', 'settings'], ['/app/compare', 'compare'],
  ['/app/compare/test/pc/t1', 'test'], ['/app/train', 'train'], ['/app/gpus', 'gpus'], ['/app/datasets', 'datasets']
]

describe('the page under the frame', () => {
  it.each(PAGES)('%s is not drawn again by a gpus push or a current push, and the frame still shows both', async (path, key) => {
    const s = await open(path)
    expect(renders[key]).toBeGreaterThan(0)
    const before = renders[key]
    act(() => s.recv({ type: 'event', topic: 'gpus', data: GPUS }))
    act(() => s.recv({ type: 'event', topic: 'current', data: { run: RUN, queue: { waiting: 2, paused: false }, autostop: null } }))
    act(() => s.recv({ type: 'event', topic: 'gpus', data: { ...GPUS, ram: { used: 41.5, total: 96 } } }))
    act(() => s.recv({ type: 'event', topic: 'current', data: { run: { ...RUN, step: 1201 }, queue: { waiting: 2, paused: false }, autostop: null } }))
    expect(text()).toContain('elena_v3')
    expect(text()).toContain('1,201 / 3,000')
    expect(text()).toContain('41.5')
    expect(renders[key]).toBe(before)
  })

  it('a move to another address still draws the page that belongs to it', async () => {
    const s = await open('/app/runs')
    act(() => s.recv({ type: 'event', topic: 'gpus', data: GPUS }))
    expect(renders.settings).toBe(0)
    act(() => {
      history.pushState(null, '', '/app/settings')
      window.dispatchEvent(new Event('rulz:navigate'))
    })
    expect(renders.settings).toBeGreaterThan(0)
  })
})
