// @vitest-environment happy-dom
// Back on a page from another tab, through the real pages with a fake server (phase 8, slice M): the Runs page, the
// Settings page and the GPUs page draw what they had at once (no "Loading ...") and read it again behind it, and what
// the person chose (a search, a typed command, a tab) is still there.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { RunsPage } from './RunsPage'
import { SettingsPage, forgetSettingsKeep } from './SettingsPage'
import { GpusPage } from './GpusPage'
import { forgetRunsList } from './useRuns'
import { forgetGpuRoutes } from './useGpus'
import { forgetFleetQueue } from './useFleetQueue'
import { forgetChoices } from './kept'
import { emitTopic } from './liveBus'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

interface Reply { status: number; body: unknown }

const row = (id: string, name: string) => ({
  id, kind: 'history', job: name, label: name, name, state: 'finished', interrupted: false,
  step: 300, total: 300, where: { place: 'This PC', detail: '' }, adapter: 'lora', lr: null, model: 'm', best: null, last: null, started: 1, updated: 2,
  error: null, experiment: null, files: true
})
const runsAnswer = (names: string[]) => ({
  rev: String(names.length),
  runs: names.map((n) => row(`history:${n}`, n)),
  queue: { paused: false, waiting: [], recent: [], after: null, autostop: null },
  history: { folder: '', missing: false, moving: false }
})

class Server {
  runs = ['alpha']
  settingsReads = 0
  /** requests whose path is a key wait for the promise */
  gates: Record<string, Promise<void>> = {}
  handle(path: string): Reply {
    if (path === '/api/v1/runs') return { status: 200, body: runsAnswer(this.runs) }
    if (path === '/api/v1/settings') {
      this.settingsReads++
      return { status: 200, body: { local: true, history: { folder: 'D:/hist', missing: false, moving: false }, notify: { configured: false, channels: 0 }, after: { action: 'nothing', counting: false, seconds_left: null, notice: '' }, autostop: null } }
    }
    if (path === '/api/v1/vast/account') return { status: 200, body: { available: true, local: true, key: true, credit: 5, intents: [] } }
    if (path === '/api/v1/vast/instances') return { status: 200, body: { instances: [], local: true } }
    return { status: 404, body: { error: 'not_found', message: 'not found' } }
  }
}

function install(s: Server): void {
  vi.stubGlobal('fetch', async (url: string) => {
    const path = String(url).split('?')[0]
    const r = s.handle(path)
    const gate = s.gates[path] as Promise<void> | undefined
    if (gate) await gate
    return { ok: r.status < 400, status: r.status, text: async () => JSON.stringify(r.body), headers: new Headers() } as Response
  })
}

const flush = () => act(async () => { for (let i = 0; i < 30; i++) await Promise.resolve() })
let root: Root | null = null
let host: HTMLElement | null = null
async function mount(page: () => ReturnType<typeof createElement>): Promise<void> {
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(page()) })
  await flush()
}
async function unmount(): Promise<void> {
  await act(async () => { root?.unmount() })
  root = null
  host?.remove()
  host = null
}

beforeEach(() => { vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'Date'] }); history.replaceState(null, '', '/app/runs') })
afterEach(async () => {
  await unmount()
  vi.unstubAllGlobals()
  vi.useRealTimers()
  forgetRunsList(); forgetGpuRoutes(); forgetFleetQueue(); forgetSettingsKeep(); forgetChoices()
})

const text = () => document.body.textContent ?? ''
const setValue = async (el: HTMLInputElement, v: string) => {
  const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!
  await act(async () => { set.call(el, v); el.dispatchEvent(new Event('input', { bubbles: true })) })
  await flush()
}

describe('the Runs page', () => {
  it('back from another tab it draws the list at once (no "Loading the runs.") and keeps the search', async () => {
    const s = new Server()
    install(s)
    await mount(() => createElement(RunsPage))
    expect(text()).toContain('alpha')
    await setValue(document.querySelector('input[aria-label="Search runs"]') as HTMLInputElement, 'alp')
    await unmount()

    // the second visit: the server is slow, the page still has what it had
    let release: () => void = () => undefined
    s.gates['/api/v1/runs'] = new Promise<void>((r) => { release = r })
    s.runs = ['alpha', 'alpine']
    await mount(() => createElement(RunsPage))
    expect(text()).not.toContain('Loading the runs.')
    expect(text()).toContain('alpha')
    expect((document.querySelector('input[aria-label="Search runs"]') as HTMLInputElement).value).toBe('alp')
    release()
    await flush()
    expect(text()).toContain('alpine') // refreshed behind the scenes
  })
})

describe('the Settings page', () => {
  it('back from another tab it draws the settings at once, reads them again, and keeps a typed command', async () => {
    const s = new Server()
    install(s)
    await mount(() => createElement(SettingsPage))
    expect(text()).toContain('When the queue ends')
    const select = document.querySelector('select[class*="rz-select"]') as HTMLSelectElement
    await act(async () => { select.value = 'command'; select.dispatchEvent(new Event('change', { bubbles: true })) })
    await flush()
    await setValue(document.querySelector('input[placeholder="The command to run"]') as HTMLInputElement, 'echo hi')
    await unmount()

    let release: () => void = () => undefined
    s.gates['/api/v1/settings'] = new Promise<void>((r) => { release = r })
    const before = s.settingsReads
    await mount(() => createElement(SettingsPage))
    expect(text()).not.toContain('Loading the settings.')
    expect(text()).toContain('When the queue ends')
    expect((document.querySelector('input[placeholder="The command to run"]') as HTMLInputElement).value).toBe('echo hi')
    release()
    await flush()
    expect(s.settingsReads).toBeGreaterThan(before) // read again behind the page
  })
})

describe('the Settings page and a live queue event', () => {
  it('a settings read that was out when a queue event came does not replace the newer value', async () => {
    const s = new Server()
    install(s)
    await mount(() => createElement(SettingsPage))
    await unmount()
    let release: () => void = () => undefined
    s.gates['/api/v1/settings'] = new Promise<void>((r) => { release = r })
    await mount(() => createElement(SettingsPage)) // drawn from the kept settings, the read is out
    await act(async () => { emitTopic('queue', { after: { action: 'shutdown', counting: true, seconds_left: 30, notice: '' } }) })
    expect(text()).toContain('in 30 s')
    release() // the older answer (no countdown) comes late
    await flush()
    expect(text()).toContain('in 30 s')
  })
})

describe('the GPUs page', () => {
  it('back from another tab it keeps the part that was open and the account it had', async () => {
    const s = new Server()
    install(s)
    await mount(() => createElement(GpusPage))
    const tab = (label: string) => [...document.querySelectorAll('.gp-tabs button')].find((b) => b.textContent === label) as HTMLButtonElement
    await act(async () => { tab('Spend').dispatchEvent(new MouseEvent('click', { bubbles: true })) })
    await flush()
    expect(tab('Spend').getAttribute('aria-pressed')).toBe('true')
    await unmount()

    s.gates['/api/v1/vast/account'] = new Promise<void>(() => undefined) // the account read never comes back
    await mount(() => createElement(GpusPage))
    expect(tab('Spend')).toBeTruthy() // the parts are drawn from the kept account, no wait
    expect(tab('Spend').getAttribute('aria-pressed')).toBe('true')
  })
})
