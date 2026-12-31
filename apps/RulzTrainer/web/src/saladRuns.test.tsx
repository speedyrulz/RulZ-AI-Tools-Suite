// @vitest-environment happy-dom
// A run on SaladCloud in the Runs list, on its page and on the GPUs page: it is named for what it is, and offers nothing that only
// vast.ai's Fleet can do. Real components, a fake server (no network).
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { forgetChoices } from './kept'
import { StopRunDialog } from './RemoteDialogs'
import { machineText, rowRemoteLine } from './remoteModel'
import { RemotePanel } from './RemotePanel'
import { RunPage } from './RunPage'
import { RemoveDialog } from './RunDialogs'
import { RunsPage } from './RunsPage'
import { applyFilter, buildItems, NO_FILTER, placeText, removeItem } from './runsModel'
import type { RemoteBlock, RunRow } from './runTypes'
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
  forgetChoices() // (the ticks of the Runs page come back when it is shown again)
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
    expect(rowRemoteLine({ ...remote, connection: 'moving', stale_since: 300 }, 600).text).toBe('SaladCloud machine rulz-trainer-abcd1234: Last seen 5 min ago')
    expect(rowRemoteLine({ ...remote, connection: 'moving', stale_since: null }, 600).text).toBe('SaladCloud machine rulz-trainer-abcd1234')
  })
  it('is removed through the Runs list, never through the Fleet of vast.ai', () => {
    const [mine, other] = items(row({ state: 'finished' }), vast({ state: 'finished' }))
    expect(removeItem(mine)).toEqual({ id: LIVE, name: 't1', running: false, salad: true })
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
    expect(why).toBe('Compare reads runs saved on this PC: untick the run on SaladCloud (it is saved here when it has ended)')
  })
  it('says which runs cannot be compared when both clouds are ticked', async () => {
    await page(row(), row({ id: LIVE + '2', job: 't2', name: 't2' }), vast())
    const tick = async (id: string) => { await act(async () => { document.querySelector<HTMLElement>(`[data-id="${id}"] [role="checkbox"], [data-id="${id}"] input`)!.click() }); await flush() }
    const why = () => [...document.querySelectorAll('button')].find((b) => /^Compare/.test((b.textContent ?? '').trim()))!.title
    await tick(LIVE)
    await tick(LIVE + '2')
    expect(why()).toBe('Compare reads runs saved on this PC: untick the 2 runs on SaladCloud (they are saved here when they have ended)')
    await tick('fleet:42-v1-1')
    expect(why()).toBe('Compare reads runs saved on this PC: untick the 3 runs on SaladCloud and vast.ai')
  })
  it('says what stays when its saved run is removed', async () => {
    serve({})
    await show(createElement(RemoveDialog, { items: [{ id: SAVED, name: 't1', running: false, salad: true }], hasVast: false, onClose: () => undefined, onDone: () => undefined }))
    expect(text()).toContain('What came from SaladCloud stays on this PC, in the folder .rulz_salad of your user. Import old runs does not bring back a run from SaladCloud.')
    expect(text()).not.toContain('vast.ai')
    expect(text()).not.toMatch(/Import old runs brings back|Also delete the files/) // (nothing of it could be deleted from here)
  })
  it('says nothing of SaladCloud when only its running runs are ticked', async () => {
    serve({})
    await show(createElement(RemoveDialog, { items: [removeItem(items(row())[0]), { id: 'history:p1', name: 'p1', running: false }], hasVast: false, onClose: () => undefined, onDone: () => undefined }))
    expect(text()).toContain('1 ticked run is running now')
    expect(text()).not.toContain('SaladCloud')
    expect(text()).toContain('Also delete the files')
  })
})

describe('its page', () => {
  const status = (o: Record<string, unknown> = {}) => ({
    id: LIVE, canonical: LIVE, kind: 'fleet', state: 'running', interrupted: false, where: { place: 'SaladCloud', detail: 'RTX 3090 (24 GB)' }, files: true, status: { step: 10, total: 100 }, record: null,
    activity: null, notes: {}, remote: {
      ...remote, gpu: 'RTX 3090 (24 GB)', machine: 'ours', alert: null, trainer: '5.37.5', checked_at: 1, error: null, identity: 'ok', note: null, queued: false, waiting_for_download: false,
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
  it('speaks of a machine in every line about it, and shows what must be known about its cost', async () => {
    const st = status()
    await page('overview', { remote: {
      ...st.remote, connection: 'instance_gone', stale_since: 1, error: 'The instance did not answer.', queued: true, alert: 'It MAY STILL BE RUNNING AND BILLING.',
      stop: { state: 'sent', error: null, reply: 'stopping', at: 1 }, ask: { what: 'save', state: 'sending', note: null, error: null, at: 1 }
    } })
    expect(text()).toContain('Machine gone')
    expect(text()).toContain('The machine is gone, last seen')
    expect(text()).toContain('Stop run: the machine got it and says stopping')
    expect(text()).toContain('Then its files come to this PC, and the machine ends.')
    expect(text()).toContain('Save now: asking the machine.')
    expect(document.querySelector('.rm [role="alert"]')!.textContent).toBe('It MAY STILL BE RUNNING AND BILLING.')
    expect(text()).not.toMatch(/instance/i)
    expect([...document.querySelectorAll('button')].map((b) => b.title).join(' ')).not.toMatch(/instance/i)
  })
  it('says that the run goes on while no machine has it', async () => {
    const st = status()
    const note = 'SaladCloud took the machine away at step 55. The run continues from step 40 on another machine, once its files are there.'
    await page('overview', { remote: { ...st.remote, connection: 'moving', stale_since: 1, note, actions: { stop: false, download: false } } })
    expect(text().split('Moving to another machine')).toHaveLength(2) // (said once)
    expect(document.querySelector('.rm-seen')!.textContent).toMatch(/^Last seen /)
    expect(text()).toContain(note)
    expect(text()).not.toMatch(/gone|instance/i)
    expect(text()).toContain('To end the run, open the GPUs page and press Stop the machine.')
    expect(document.querySelector('.rm a')!.getAttribute('href')).toBe('/app/gpus')
    const button = (name: string) => [...document.querySelectorAll('button')].find((b) => b.textContent === name)!
    expect(button('Stop run').disabled).toBe(true)
    expect(button('Stop run').title).toBe('No machine has this run now. To end it, open the GPUs page and press Stop the machine.')
    for (const name of ['Save now', 'Sample now']) expect(button(name).title).toBe('No machine has this run now. This works again once another one trains it.')
  })
  it('leaves the words about a vast.ai instance as they were', async () => {
    const st = status()
    await show(createElement(RemotePanel, { remote: { ...st.remote, instance: 42, label: 'big', connection: 'unreachable', stale_since: null } as unknown as RemoteBlock }), '/app/runs/x')
    expect(document.querySelector('.rm-seen')!.textContent).toBe('Unreachable')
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
    expect(text()).toContain('The LoRA files of this run are listed once the machine has been looked at. The files come to this PC by themselves.')
    expect(text()).not.toMatch(/Download now|Fleet/)
    await act(async () => { root!.unmount() })
    await page('files', { files: false, state: 'finished' })
    expect(text()).toContain('This run has ended. What came to this PC is shown here once it is a saved run, about a minute after its end.')
    await act(async () => { root!.unmount() })
    await page('maps', { state: 'finished' })
    expect(text()).toContain('This run has ended.')
  })
  const LORAS = { '/saved': { groups: [{ title: 'LoRA files', files: [{ name: 't1_000010.safetensors', step: 10, size: 5 }] }], states: [], zips: { loras: null, all: null }, comfyui: null } }
  const fate = (machine: string | null, o: Record<string, unknown> = {}) => ({ ...o, remote: { ...status().remote, machine } })
  it('promises no files and no end of a machine that this app does not look after', async () => {
    await page('files', fate('other'), LORAS)
    expect(text()).toContain('This app does not look after the machine. Some files come to this PC by themselves, but not every LoRA: use Download for the ones that you want to keep.')
    await click('Stop run')
    expect(text()).toContain('The run saves and stops. This app does not look after the machine, so it goes on and costs money until you stop it on the GPUs page.')
    expect(text()).not.toContain('the machine ends')
  })
  it('keeps the way to the files of a run that has ended on such a machine', async () => {
    await page('files', fate('other', { state: 'finished' }), LORAS)
    expect(text()).toContain('t1_000010.safetensors')
    expect(text()).toContain('This run has ended, but this app does not look after its machine: it goes on and costs money. Download the LoRA files that you want to keep, then stop the machine on the GPUs page.')
    await act(async () => { root!.unmount() })
    await page('maps', fate('other', { state: 'finished' }))
    expect(text()).toContain('This run has ended. What came to this PC is shown here once its machine is stopped.')
  })
  it('promises nothing while its machine is being ended, or while nobody knows', async () => {
    await page('files', fate('ending'), LORAS)
    expect(text()).toContain('The machine is being ended, and no more files come by themselves. Use Download now for the ones that you want to keep.')
    await click('Stop run')
    expect(text()).toContain('Its machine is being ended already. What is not on this PC by then is lost.')
    await act(async () => { root!.unmount() })
    await page('files', fate(null), LORAS)
    expect(text()).toContain('It is not known now whether they come to this PC by themselves: use Download for the ones that you want to keep.')
    await click('Stop run')
    expect(text()).toContain('The run saves and stops. It is not known now whether its machine ends after that: look at it on the GPUs page.')
  })
  it('says why a saved run has no files, and not that a later run has its folder', async () => {
    serve({ 'GET /api/v1/runs': answer(saved()), [`GET /api/v1/runs/${encodeURIComponent(SAVED)}/status`]: status({ id: SAVED, canonical: SAVED, kind: 'history', state: 'finished', files: false, status: null, remote: null }) })
    await show(createElement(RunPage, { id: SAVED, view: 'files' }), `/app/runs/${encodeURIComponent(SAVED)}`)
    await flush()
    expect(text()).toContain("This run's files are not here. They may still be on their way from SaladCloud. Otherwise they did not come, or they were moved.")
    expect(text()).not.toContain('later run')
  })
  it('stops it with the name of its machine, and says what happens then', async () => {
    const path = `/api/v1/runs/${encodeURIComponent(LIVE)}/fleet/stop`
    serve({ [`POST ${path}`]: { message: 'Stopping t1.' } })
    await show(createElement(StopRunDialog, { id: LIVE, job: 't1', instance: MACHINE, label: 'rulz-trainer-abcd1234', machine: 'ours', onClose: () => undefined, onDone: () => undefined }))
    expect(text()).toContain('Stop t1 on SaladCloud?')
    expect(text()).toContain('The run saves and stops. Then its files come to this PC, and the machine ends. It costs money until the files are here.')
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
