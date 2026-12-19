// @vitest-environment happy-dom
// Phase 6 web through the real components: a picture that answers 202 until the relay has it, the Stop run and Clear
// confirms, and the connection words on the run page.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { RemoteImg } from './RemoteFile'
import { RemotePanel } from './RemotePanel'
import { StopRunDialog } from './RemoteDialogs'
import { AddFleetDialog, ClearFleetQueueDialog, RemoveFleetRunsDialog } from './FleetDialogs'
import { Viewer } from './Viewer'
import type { RemoteBlock } from './runTypes'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const json = (status: number, body: unknown, headers: Record<string, string> = {}) =>
  new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json', ...headers } })
const wait = (ms: number) => act(async () => { await new Promise((r) => setTimeout(r, ms)) })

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
  vi.unstubAllGlobals()
})
const render = (el: React.ReactElement) => act(() => root.render(el))
const click = (label: string) => act(() => {
  const b = [...document.querySelectorAll('button')].find((x) => x.textContent?.includes(label) || x.getAttribute('aria-label') === label)
  if (!b) throw new Error(`no button ${label}`)
  b.dispatchEvent(new MouseEvent('click', { bubbles: true }))
})

const remote = (extra: Partial<RemoteBlock> = {}): RemoteBlock => ({
  instance: 4242, label: 'big', connection: 'live', capability: 'full', stale_since: null, gpu: 'RTX 5090', trainer: '4.100.0', checked_at: 1, error: null,
  identity: 'ok', note: null, queued: false, waiting_for_download: false, summary: { step: 1, total: 2, loss: null, avg_loss: null, lr: null, eta: null, elapsed: null, stage: null, cost: null, best: null, best_step: null, last_probe: null, losses: [], probes: [], error: null },
  history: null, stop: null, download: null, actions: { stop: true, download: true }, ...extra
})

describe('a picture of a run on an instance', () => {
  const url = '/api/v1/runs/fleet%3Ak/files/samples/a.png'
  it('shows a loading state on 202, then the picture once the relay has it', async () => {
    const answers = [json(202, { error: 'pending', queued: true }, { 'Retry-After': '0.5' }), new Response('x', { status: 200 })]
    vi.stubGlobal('fetch', vi.fn(async () => answers.shift()!))
    await render(createElement(RemoteImg, { url }))
    await wait(50)
    expect(host.textContent).toContain('Queued to be fetched from the instance')
    expect(host.querySelector('img')).toBeNull()
    await wait(700)
    expect(host.querySelector('img')?.getAttribute('src')).toBe(url)
  })
  it('shows the error of a 503 with Try again, which asks again', async () => {
    const answers = [json(503, { error: 'failed', message: 'The instance could not send it.', retry_after: 30 }), new Response('x', { status: 200 })]
    vi.stubGlobal('fetch', vi.fn(async () => answers.shift()!))
    await render(createElement(RemoteImg, { url }))
    await wait(20)
    expect(host.textContent).toContain('The instance could not send it.')
    await click('Try again')
    await wait(20)
    expect(host.querySelector('img')).not.toBeNull()
  })
  it('draws a local url as a plain picture without asking', async () => {
    const f = vi.fn()
    vi.stubGlobal('fetch', f)
    await render(createElement(RemoteImg, { url: '/api/v1/runs/history%3Ax/files/a.png' }))
    expect(host.querySelector('img')).not.toBeNull()
    expect(f).not.toHaveBeenCalled()
  })
})

describe('the run page panel', () => {
  it('says live, stale with last seen, the old note, and the stop outcome', async () => {
    await render(createElement(RemotePanel, { remote: remote() }))
    expect(host.textContent).toContain('Instance 4242 (big)')
    expect(host.textContent).toContain('Live')
    await render(createElement(RemotePanel, { remote: remote({ connection: 'unreachable', stale_since: Date.now() / 1000 - 300, capability: 'old', stop: { state: 'refused', error: 'no such job', reply: null, at: Date.now() / 1000 } }) }))
    expect(host.textContent).toContain('Unreachable')
    expect(host.textContent).toContain('last seen 5 min ago')
    expect(host.textContent).toContain('Update the Trainer on this instance to see everything')
    expect(host.textContent).toContain('the instance refused: no such job')
    await render(createElement(RemotePanel, { remote: remote({ history: 'history:h1' }) }))
    expect(host.querySelector('a[href="/app/runs/history%3Ah1"]')).not.toBeNull()
  })
  it('keeps the next look\'s line in place between looks, so the page under it does not jump; none once the instance is gone', async () => {
    await render(createElement(RemotePanel, { remote: remote({ queued: true }) }))
    const line = () => host.querySelector('.rm-wait')
    expect(line()?.textContent).toContain('The next look at the instance is queued.')
    expect(line()?.hasAttribute('data-empty')).toBe(false)
    await render(createElement(RemotePanel, { remote: remote({ queued: false }) }))
    expect(line()).not.toBeNull()
    expect(line()?.hasAttribute('data-empty')).toBe(true)
    expect(line()?.textContent?.trim()).toBe('')
    await render(createElement(RemotePanel, { remote: remote({ queued: false, connection: 'instance_gone' }) }))
    expect(line()).toBeNull()
    const css = readFileSync(join(__dirname, 'runs.css'), 'utf8')
    expect(css).toMatch(/\.rm-wait\[data-empty\] \{ visibility: hidden; \}/)
    expect(css).toMatch(/\.rm-wait > span \{[^}]*white-space: nowrap/)
  })
})

describe('confirms', () => {
  it('Stop run sends the job and instance the page showed', async () => {
    const f = vi.fn(async () => json(202, { ok: true, started: true, message: 'j is stopping.' }))
    vi.stubGlobal('fetch', f)
    const done = vi.fn()
    await render(createElement(StopRunDialog, { id: 'fleet:k', job: 'j', instance: 4242, label: 'big', onClose: () => undefined, onDone: done }))
    expect(document.body.textContent).toContain('Stop j on instance 4242 (big)?')
    await click('Stop run')
    await wait(10)
    const [path, init] = f.mock.calls[0] as unknown as [string, RequestInit]
    expect(path).toBe('/api/v1/runs/fleet%3Ak/fleet/stop')
    expect(JSON.parse(String(init.body))).toEqual({ confirm: true, job: 'j', instance: 4242 })
    expect(done).toHaveBeenCalled()
  })
  it('Stop run keeps the dialog open and shows the refusal on a 409', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => json(409, { error: 'confirm', message: 'Stop j on instance 4242? Confirm with this run.' })))
    const done = vi.fn()
    await render(createElement(StopRunDialog, { id: 'fleet:k', job: 'j', instance: 4242, label: null, onClose: () => undefined, onDone: done }))
    await click('Stop run')
    await wait(10)
    expect(document.body.textContent).toContain('Confirm with this run.')
    expect(done).not.toHaveBeenCalled()
  })
  it('Clear confirms with the count seen; 409 changed closes it and asks for a reload', async () => {
    const f = vi.fn(async () => json(409, { error: 'changed', message: 'The queue has 4 waiting now.' }))
    vi.stubGlobal('fetch', f)
    const changed = vi.fn()
    const closed = vi.fn()
    await render(createElement(ClearFleetQueueDialog, { seen: 3, onClose: closed, onChanged: changed, onDone: () => undefined }))
    expect(document.body.textContent).toContain('Remove 3 waiting runs from the Fleet queue?')
    await click('Remove them')
    await wait(10)
    const [, init] = f.mock.calls[0] as unknown as [string, RequestInit]
    const body = JSON.parse(String(init.body))
    expect(body).toMatchObject({ confirm: true, expect: 3 })
    expect(body.start_key).toMatch(/^[A-Za-z0-9_-]{8,80}$/)
    expect(changed).toHaveBeenCalled()
    expect(closed).toHaveBeenCalled()
  })
})

const setValue = (el: Element, v: string) => act(() => {
  const proto = el instanceof HTMLSelectElement ? HTMLSelectElement.prototype : HTMLInputElement.prototype
  Object.getOwnPropertyDescriptor(proto, 'value')!.set!.call(el, v)
  el.dispatchEvent(new Event(el instanceof HTMLSelectElement ? 'change' : 'input', { bubbles: true }))
})

describe('review fixes', () => {
  it('remove with files sends every key the plan was made for, skipped ones too', async () => {
    const plan = { runs: [{ key: 'a', job: 'a', instance: 1, folder: 'F:/a', mb: 10, skip: '' }, { key: 'b', job: 'b', instance: 1, folder: '', mb: 0, skip: 'still going' }], total_mb: 10, plan_hash: 'H' }
    const f = vi.fn(async (p: string) => (p.endsWith('remove-plan') ? json(200, plan) : json(200, { removed: [], failed: [] })))
    vi.stubGlobal('fetch', f)
    await render(createElement(RemoveFleetRunsDialog, { runKeys: ['a', 'b'], onClose: () => undefined, onDone: () => undefined }))
    await wait(20)
    await click('Remove')
    await wait(20)
    const last = f.mock.calls.at(-1) as unknown as [string, RequestInit]
    expect(last[0]).toBe('/api/v1/fleet/runs/remove')
    expect(JSON.parse(String(last[1].body))).toMatchObject({ keys: ['a', 'b'], plan_hash: 'H' })
  })

  it('add: a new plan gets a new key, and an unanswered add must be retried (same key) or checked, not replaced', async () => {
    const plan = (id: string) => ({ plan: id, entries: [{ id: 'e', job: 'j' }], uploads: [], upload_bytes: 0, upload_text: '', needs_confirm: false, uploads_hash: 'h' })
    let n = 0
    const adds: string[] = []
    let lose = true
    const f = vi.fn(async (p: string, init?: RequestInit) => {
      if (p.endsWith('/queue/plan')) return json(200, plan(`p${++n}`))
      if (p.endsWith('/queue/add')) {
        adds.push(JSON.parse(String(init!.body)).start_key)
        if (lose) { lose = false; throw new TypeError('network') }
        return json(200, { queued: ['e'], paused: false, waiting: [], starting: [], recent: [], instances: [], by_instance: { any: [] }, looking: false, looked: null })
      }
      return json(200, { runs: [] })
    })
    vi.stubGlobal('fetch', f)
    const refresh = vi.fn()
    await render(createElement(AddFleetDialog, { queue: null, onClose: () => undefined, onDone: () => undefined, onRefresh: refresh }))
    await setValue(document.querySelector('select')!, 'file')
    await setValue(document.querySelector('input[placeholder*="yaml"]')!, 'a.yaml')
    await click('Plan')
    await wait(20)
    await click('Add to Fleet queue')
    await wait(20)
    expect(document.body.textContent).toContain('may have gone through')
    expect([...document.querySelectorAll('button')].some((b) => b.textContent === 'Back')).toBe(false)
    await click('Add to Fleet queue')
    await wait(20)
    expect(adds).toHaveLength(2)
    expect(adds[1]).toBe(adds[0])
  })

  it('the viewer waits for a fleet picture that answers 202', async () => {
    const answers = [json(202, { error: 'pending' }, { 'Retry-After': '0.5' }), new Response('x', { status: 200 })]
    vi.stubGlobal('fetch', vi.fn(async () => answers.shift()!))
    await render(createElement(Viewer, { items: [{ url: '/api/v1/runs/fleet%3Ak/files/samples/a.png', caption: 'one' }], index: 0, onIndex: () => undefined, onClose: () => undefined }))
    await wait(50)
    expect(document.querySelector('.rp-view img')).toBeNull()
    expect(document.body.textContent).toContain('Fetching it from the instance')
    await wait(700)
    expect(document.querySelector('.rp-view img')).not.toBeNull()
  })

  it('the viewer is a modal like the others: Tab stays in it, the page behind is inert, Escape closes it once', async () => {
    const behind = document.createElement('button')
    behind.textContent = 'behind'
    document.body.prepend(behind)
    behind.focus()
    let closed = 0
    const items = [{ url: '/api/v1/runs/a/files/samples/a.png', caption: 'one' }, { url: '/api/v1/runs/a/files/samples/b.png', caption: 'two' }]
    await render(createElement(Viewer, { items, index: 0, onIndex: () => undefined, onClose: () => { closed++ } }))
    const close = document.querySelector<HTMLElement>('[aria-label="Close the viewer"]')!
    expect(document.activeElement).toBe(close)
    expect(behind.hasAttribute('inert')).toBe(true)
    // from the last control, Tab goes round to the first; until 4.136.0 it left for the page under the viewer
    document.querySelector<HTMLElement>('[aria-label="Next picture"]')!.focus()
    const tab = new KeyboardEvent('keydown', { key: 'Tab', bubbles: true, cancelable: true })
    await act(async () => { document.dispatchEvent(tab) })
    expect(tab.defaultPrevented).toBe(true)
    expect(document.activeElement).toBe(close)
    await act(async () => { document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true })) })
    expect(closed).toBe(1)
    await act(async () => { root.render(createElement('div')) })
    expect(behind.hasAttribute('inert')).toBe(false)
    expect(document.activeElement).toBe(behind)
    behind.remove()
  })

  it('the viewer leaves Tab alone on the way to a video\'s player: the player is a stop, also when it is the last one', async () => {
    await render(createElement(Viewer, { items: [{ url: '/api/v1/runs/a/files/samples/a.mp4', media: 'video' as const, caption: 'one' }], index: 0, onIndex: () => undefined, onClose: () => undefined }))
    const close = document.querySelector<HTMLElement>('[aria-label="Close the viewer"]')!
    expect(document.querySelector('.rp-view video[controls]')).not.toBeNull()
    expect(document.activeElement).toBe(close)
    // Close is the first stop and the player the last: Tab from Close is the browser's to do, it must not be turned round
    const tab = new KeyboardEvent('keydown', { key: 'Tab', bubbles: true, cancelable: true })
    await act(async () => { document.dispatchEvent(tab) })
    expect(tab.defaultPrevented).toBe(false)
  })
})

describe('fleet log error', () => {
  it('shows remote.log_error in warning style instead of an empty log', async () => {
    const { LogView } = await import('./LogView')
    vi.stubGlobal('fetch', vi.fn(async () => json(200, { lines: [], size: 0, url: null, remote: { connection: 'live', stale_since: null, note: null, log_error: 'the instance sent more than 2 MB for log' } })))
    await act(async () => { root.render(createElement(LogView, { id: 'fleet:abc', live: false, state: 'running' })) })
    await wait(30)
    const el = document.querySelector('[data-testid="log-error"]')
    expect(el?.textContent).toContain('the instance sent more than 2 MB for log')
    expect(document.querySelector('pre.lg-text')).toBeNull()
  })
})

describe('log lines before a failed first read', () => {
  it('shows live lines with the error as a note instead of only the error', async () => {
    const { LogView } = await import('./LogView')
    const { emitTopic } = await import('./liveBus')
    let fail: (e: unknown) => void = () => undefined
    vi.stubGlobal('fetch', vi.fn(() => new Promise((_r, rej) => { fail = rej })))
    await act(async () => { root.render(createElement(LogView, { id: 'run1', live: true, state: 'running' })) })
    await act(async () => { emitTopic('run.log', { id: 'run1', append: ['step 1 done'] }) })
    await act(async () => { fail(new TypeError('network')) })
    await wait(20)
    expect(document.querySelector('pre.lg-text')?.textContent).toContain('step 1 done')
    expect(document.querySelector('[data-testid="log-read-error"]')).not.toBeNull()
  })
})

describe('connecting and counting stages', () => {
  it('a stale connection with no look yet, or a fresh one, says Connecting; an old one stays Not updated lately', async () => {
    const { connectionLook, connectionLine, isConnecting } = await import('./remoteModel')
    const now = 1_000_000
    // a fresh run with no look yet
    expect(connectionLook('stale', { stale_since: null, since: now - 20 }, now).label).toBe('Connecting')
    // old good look + checked_at null: not connecting
    expect(connectionLook('stale', { stale_since: now - 3600, checked_at: null, since: now - 20 }, now).label).toBe('Not updated lately')
    // the relay never succeeded and the run is older than the window; or its age is unknown
    expect(connectionLook('stale', { stale_since: null, since: now - 600 }, now).label).toBe('Not updated lately')
    expect(connectionLook('stale', { stale_since: null }, now).label).toBe('Not updated lately')
    expect(connectionLook('stale', { stale_since: now - 7 }, now).label).toBe('Connecting')
    expect(connectionLine({ connection: 'stale', stale_since: now - 7 }, now)).toBe('Connecting to the instance')
    expect(connectionLook('stale', { stale_since: now - 300 }, now).label).toBe('Not updated lately')
    expect(isConnecting({ connection: 'unreachable', stale_since: null }, now)).toBe(false)
    expect(connectionLook('live').label).toBe('Live')
  })
  it('caching latents is labelled by its own count, not as training steps', async () => {
    const { ownCountText, keyNumbers } = await import('./statusModel')
    const { stepsText, percentText } = await import('./runsModel')
    expect(ownCountText('caching latents', 3, 62)).toBe('Caching pictures 3 of 62')
    expect(ownCountText('training', 3, 40)).toBeNull()
    const n = keyNumbers({ stage: 'caching latents', step: 3, total: 62 }, null, '')
    expect(n.step).toBe('-')
    expect(n.of).toBe('')
    expect(n.pct).toBeNull()
    expect(n.stageSub).toContain('Caching pictures 3 of 62')
    const item = { group: 'running', step: 3, total: 62, row: { state: 'running' }, live: { stage: 'caching latents', frac: 0.05, setup: false, setupFrac: null, etaSeconds: null } } as never
    expect(stepsText(item)).toBe('Caching pictures 3 of 62')
    expect(percentText(item)).toBeNull()
    const train = { group: 'running', step: 3, total: 40, row: { state: 'running' }, live: { stage: 'training', frac: 0.075, setup: false, setupFrac: null, etaSeconds: null } } as never
    expect(stepsText(train)).toBe('3 of 40')
  })
})
