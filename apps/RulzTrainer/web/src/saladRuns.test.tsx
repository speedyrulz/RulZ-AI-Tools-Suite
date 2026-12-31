// @vitest-environment happy-dom
// A run on SaladCloud in the Runs list, on its page and on the GPUs page: it is named for what it is, and offers nothing that only
// vast.ai's Fleet can do. Real components, a fake server (no network).
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { StopRunDialog } from './RemoteDialogs'
import { machineText, rowRemoteLine } from './remoteModel'
import { RunPage } from './RunPage'
import { RemoveDialog } from './RunDialogs'
import { RunsPage } from './RunsPage'
import { applyFilter, buildItems, NO_FILTER, placeText, removeItem } from './runsModel'
import type { RunRow } from './runTypes'
import { SaladSendCard } from './SaladCards'
import { saladSend } from './saladFixtures'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true
vi.mock('./Chart', () => ({ Chart: () => null }))

const MACHINE = 'salad:rulz-trainer-abcd1234'
const LIVE = 'fleet:salad_rulz-trainer-abcd1234-t1-1'
const SAVED = 'history:vast-salad_rulz-trainer-abcd1234-t1-1'
const remote = { instance: MACHINE, label: 'rulz-trainer-abcd1234', connection: 'live' as const, capability: 'full' as const, stale_since: null }
const row = (o: Partial<RunRow> = {}): RunRow => ({
  id: LIVE, kind: 'fleet', job: 't1', label: '', name: 't1', state: 'running', interrupted: false, step: 10, total: 100, where: { place: 'SaladCloud', detail: 'RTX 3090 (24 GB) · $0.32' },
  adapter: 'LoRA r16', lr: 0.0001, model: 'Krea', best: null, last: null, started: 1, updated: 1, error: null, experiment: null, files: false,
  actions: { again: false, continue: false, queue_again: false }, remote, ...o
})
const saved = (): RunRow => row({ id: SAVED, kind: 'history', state: 'finished', remote: undefined, files: true, actions: { again: true, continue: false, queue_again: true } })
const vast = (o: Partial<RunRow> = {}): RunRow => row({ id: 'fleet:42-v1-1', job: 'v1', name: 'v1', where: { place: 'vast.ai', detail: 'RTX 5090' }, remote: { ...remote, instance: 42, label: 'big' }, ...o })
const answer = (...runs: RunRow[]) => ({ rev: '1', runs, queue: { paused: false, waiting: [], recent: [], after: null, autostop: null }, history: { folder: '', missing: false, moving: false } })
const items = (...runs: RunRow[]) => buildItems(runs, null, null)

let root: Root | null = null
let host: HTMLElement
let calls: { method: string; path: string; body: unknown }[] = []
const serve = (routes: Record<string, unknown>) => vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
  const path = String(url).split('?')[0]
  calls.push({ method: init?.method ?? 'GET', path, body: init?.body ? JSON.parse(String(init.body)) : undefined })
  const found = routes[`${init?.method ?? 'GET'} ${path}`]
  return { ok: found !== undefined, status: found === undefined ? 404 : 200, text: async () => JSON.stringify(found ?? { error: 'run', message: 'none' }), headers: new Headers() } as Response
})
const flush = () => act(async () => { for (let i = 0; i < 6; i++) await new Promise((r) => setTimeout(r, 0)) })
async function show(el: React.ReactElement, address = '/app/runs'): Promise<void> {
  history.replaceState(null, '', address)
  root = createRoot(host)
  await act(async () => { root!.render(el) })
  await flush()
}
const text = () => document.body.textContent ?? ''
const labels = () => [...document.querySelectorAll('button, [role="menuitem"]')].map((b) => (b.getAttribute('aria-label') || b.textContent || '').trim())
const click = async (label: string) => {
  const b = [...document.querySelectorAll('button')].find((x) => (x.getAttribute('aria-label') || x.textContent || '').trim() === label)
  if (!b) throw new Error(`no button ${label}: ${labels().join(' | ')}`)
  await act(async () => { b.click() })
  await flush()
}

beforeEach(() => {
  calls = []
  host = document.createElement('div')
  document.body.appendChild(host)
})
afterEach(async () => {
  if (root) await act(async () => { root!.unmount() })
  root = null
  host.remove()
  vi.unstubAllGlobals()
})

describe('the words for it', () => {
  it('names SaladCloud as its place, and finds it by that place', () => {
    const all = items(row(), vast(), row({ id: 'history:pc', kind: 'history', job: 'p1', where: { place: 'this PC', detail: '' }, remote: undefined }))
    expect(all.map((i) => placeText(i.row!))).toEqual(['SaladCloud', 'vast.ai', 'This PC'])
    const of = (place: 'pc' | 'vast' | 'salad') => applyFilter(all, { ...NO_FILTER, place }).map((i) => i.row!.job)
    expect([of('salad'), of('vast'), of('pc')]).toEqual([['t1'], ['v1'], ['p1']])
  })
  it('names a machine by its name, and a vast.ai instance as before', () => {
    expect(machineText({ instance: MACHINE, label: 'rulz-trainer-abcd1234' })).toBe('SaladCloud machine rulz-trainer-abcd1234')
    expect(machineText({ instance: 42, label: 'big' })).toBe('Instance 42 (big)')
    expect(machineText({ instance: 42, label: null })).toBe('Instance 42')
    expect(machineText({ instance: null, label: null })).toBe('')
    expect(rowRemoteLine(remote, 10).text).toBe('SaladCloud machine rulz-trainer-abcd1234: Live')
  })
  it('is removed through the Runs list, never through the Fleet of vast.ai', () => {
    const [mine, other] = items(row({ state: 'finished' }), vast({ state: 'finished' }))
    expect(removeItem(mine)).toEqual({ id: LIVE, name: 't1', running: false })
    expect(removeItem(other).fleet).toBe('42-v1-1')
  })
})

describe('the Runs list', () => {
  const page = async (...runs: RunRow[]) => {
    serve({ 'GET /api/v1/runs': answer(...runs) })
    await show(createElement(RunsPage))
  }
  const places = () => [...document.querySelectorAll('select[aria-label="Place"] option')].map((o) => o.textContent)
  it('offers its place only when there is a run of it', async () => {
    await page(vast())
    expect(places()).toEqual(['All places', 'This PC', 'vast.ai'])
    await act(async () => { root!.unmount() })
    await page(row(), vast())
    expect(places()).toEqual(['All places', 'This PC', 'vast.ai', 'SaladCloud'])
  })
  it('has no menu with what only the Fleet of vast.ai can do', async () => {
    await page(row(), vast())
    expect(labels()).not.toContain('Actions for t1')
    expect(labels()).toContain('Actions for v1')
  })
  it('has the usual menu once it is a saved run', async () => {
    await page(saved())
    await click('Actions for t1')
    expect(labels()).toEqual(expect.arrayContaining(['Run again', 'Queue again']))
    expect(labels()).not.toContain('Forget')
  })
  it('says where a ticked run is when it cannot be compared yet', async () => {
    await page(row())
    await act(async () => { document.querySelector<HTMLElement>(`[data-id="${LIVE}"] [role="checkbox"], [data-id="${LIVE}"] input`)!.click() })
    await flush()
    const why = [...document.querySelectorAll('button')].find((b) => /^Compare/.test((b.textContent ?? '').trim()))!.title
    expect(why).toContain('SaladCloud')
    expect(why).not.toContain('vast.ai')
  })
  it('says what stays when its saved run is removed', async () => {
    serve({})
    await show(createElement(RemoveDialog, { items: [{ id: SAVED, name: 't1', running: false }], hasVast: false, hasSalad: true, onClose: () => undefined, onDone: () => undefined }))
    expect(text()).toContain('The files that came from SaladCloud stay on this PC.')
    expect(text()).not.toContain('vast.ai')
  })
})

describe('its page', () => {
  const status = (o: Record<string, unknown> = {}) => ({
    id: LIVE, canonical: LIVE, kind: 'fleet', state: 'running', interrupted: false, where: { place: 'SaladCloud', detail: 'RTX 3090 (24 GB)' }, files: true, status: { step: 10, total: 100 }, record: null,
    activity: null, notes: {}, remote: {
      ...remote, gpu: 'RTX 3090 (24 GB)', trainer: '5.37.5', checked_at: 1, error: null, identity: 'ok', note: null, queued: false, waiting_for_download: false,
      summary: { step: 10, total: 100, losses: [], probes: [] }, history: null, stop: null, download: null, actions: { stop: true, download: false }
    }, ...o
  })
  const page = async (view: 'overview' | 'maps' | 'files' = 'overview', o: Record<string, unknown> = {}, more: Record<string, unknown> = {}) => {
    const at = `GET /api/v1/runs/${encodeURIComponent(LIVE)}`
    serve({ 'GET /api/v1/runs': answer(row()), [`${at}/status`]: status(o), ...Object.fromEntries(Object.entries(more).map(([k, v]) => [at + k, v])) })
    await show(createElement(RunPage, { id: LIVE, view }), `/app/runs/${encodeURIComponent(LIVE)}`)
    await flush()
  }
  it('shows its machine and the stop, and no download, report or Forget', async () => {
    await page()
    expect(text()).toContain('SaladCloud · RTX 3090 (24 GB)')
    expect(document.querySelector('.rm')!.getAttribute('aria-label')).toBe('SaladCloud machine')
    expect(document.querySelector('.rm-where')!.textContent).toContain('SaladCloud machine rulz-trainer-abcd1234')
    expect(labels()).toContain('Stop run')
    expect(labels()).not.toContain('Download now')
    expect(labels()).not.toContain('More actions')
    expect(labels()).not.toContain('Kill')
    expect(text()).not.toMatch(/vast\.ai|instance/i)
  })
  it('says when its maps can be seen', async () => {
    await page('maps')
    expect(text()).toContain('The maps can be seen here once the run has ended and its files are on this PC.')
    expect(text()).not.toContain('vast.ai')
  })
  it('says how its files come here, and points to no button that it does not have', async () => {
    await page('files', {}, { '/saved': { groups: [{ title: 'LoRA files', files: [{ name: 't1_000010.safetensors', step: 10, size: 5 }] }], states: [], zips: { loras: null, all: null }, comfyui: null } })
    expect(text()).toContain('t1_000010.safetensors')
    expect(text()).toContain('These files are on the SaladCloud machine. They come to this PC by themselves, while the run goes on and after it. Download fetches one now.')
    await act(async () => { root!.unmount() })
    await page('files', { files: false })
    expect(text()).toContain('The LoRA files of this run are listed once the machine has been looked at. They come to this PC by themselves.')
    expect(text()).not.toMatch(/Download now|Fleet/)
  })
  it('stops it with the name of its machine, and says what happens then', async () => {
    const path = `/api/v1/runs/${encodeURIComponent(LIVE)}/fleet/stop`
    serve({ [`POST ${path}`]: { message: 'Stopping t1.' } })
    await show(createElement(StopRunDialog, { id: LIVE, job: 't1', instance: MACHINE, label: 'rulz-trainer-abcd1234', onClose: () => undefined, onDone: () => undefined }))
    expect(text()).toContain('Stop t1 on SaladCloud?')
    expect(text()).toContain('The run saves and stops. Then its files come to this PC, and the machine ends.')
    await click('Stop run')
    expect(calls).toEqual([{ method: 'POST', path, body: { confirm: true, job: 't1', instance: MACHINE } }])
  })
})

describe('the GPUs page', () => {
  it('leads from a send to its run', async () => {
    await show(createElement(SaladSendCard, { send: saladSend({ run_id: LIVE }), onChanged: () => undefined }))
    const link = [...document.querySelectorAll('a')].find((a) => a.textContent === 'Open the run')!
    expect(link.getAttribute('href')).toBe(`/app/runs/${encodeURIComponent(LIVE)}`)
  })
  it('has no link before there is a run', async () => {
    await show(createElement(SaladSendCard, { send: saladSend({ run_id: null }), onChanged: () => undefined }))
    expect(text()).not.toContain('Open the run')
  })
})
