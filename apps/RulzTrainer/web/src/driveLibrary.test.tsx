// @vitest-environment happy-dom
// The files in Google Drive (docs/drive-to-rentals-contract.md, sections 9 and 14): the list, Check, Rebuild, Remove,
// upload and download, and the Train page's "From Google Drive", against a fake server.
import { act, createElement, useState } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { readFileSync } from 'node:fs'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DriveLibrary } from './DriveLibrary'
import { DriveLoraBox, HERE_REASON, NONE_TEXT, PICKED } from './DriveLibraryLora'
import { JOB_GONE } from './DriveLibraryJob'
import { driveLoraText, offerRebuild, parseDriveLora, type DriveItem, type DriveJob, type LibraryAnswer } from './driveLibraryModel'
import { changeText } from './TrainSummary'
import { ItemView } from './TrainControls'
import { Ctx, type TrainCtx } from './trainCtx'
import { buildLayout } from './trainModel'
import { draftFixture, optionsFixture, schemaFixture, setting } from './trainFixtures'
import { whenText } from './format'
import { forgetGpuRoutes } from './useGpus'
import type { DriveState } from './gpusModel'

const said = vi.hoisted(() => ({ toast: vi.fn(), local: { local: true, native_dialog: true } }))
vi.mock('./toast', () => ({ toast: said.toast }))
vi.mock('./useDatasets', async (real) => ({ ...(await real<typeof import('./useDatasets')>()), useLocalViewer: () => said.local }))

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const UID = '0123456789abcdef'
const VALUE = `drive-lora:${UID}/elena_v4.safetensors`
const item = (over: Partial<DriveItem> = {}): DriveItem => ({
  uid: UID, name: 'elena_v4.safetensors', kind: 'lora', size: 3 * 1024 * 1024, at: 1_800_000_000, from: 'elena_v4', state: 'ready', problem: null,
  used_by: [], removable: true, reason: null, dataset: null, value: VALUE, pair: false, ...over
})
const library = (over: Partial<LibraryAnswer> = {}): LibraryAnswer => ({
  state: 'ready', connected: true, local: true, line: '', problem: null, items: [item()], checked_at: null, lent: [], lent_error: null, jobs: [], ...over
})
const job = (over: Partial<DriveJob> = {}): DriveJob => ({ id: 'j1', kind: 'upload', state: 'running', progress: 0.25, text: 'Uploading anna.safetensors', name: 'anna.safetensors', uid: null, ...over })

interface Call { method: string; path: string; body: unknown }
const json = (status: number, body: unknown) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })
let calls: Call[] = []
function serve(answer: (c: Call) => Response | Promise<Response>) {
  vi.stubGlobal('fetch', vi.fn(async (path: string, init?: RequestInit) => {
    const c = { method: init?.method ?? 'GET', path: String(path), body: init?.body ? JSON.parse(String(init.body)) : undefined }
    calls.push(c)
    return answer(c)
  }))
}
const changes = () => calls.filter((c) => c.method !== 'GET').map((c) => [c.method, c.path, c.body])

let host: HTMLDivElement
let root: Root
beforeEach(() => {
  calls = []
  said.toast.mockReset()
  said.local = { local: true, native_dialog: true }
  forgetGpuRoutes()
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
})
afterEach(() => {
  act(() => root.unmount())
  host.remove()
  vi.unstubAllGlobals()
})
const wait = (ms = 20) => act(async () => { await new Promise((r) => setTimeout(r, ms)) })
const show = async (el: React.ReactElement) => {
  await act(async () => root.render(el))
  await wait()
}
const list = (state: DriveState = 'ready') => show(createElement(DriveLibrary, { state }))
const text = () => document.body.textContent ?? ''
const dialog = () => document.querySelector('[role="dialog"]')
const button = (label: string) => [...document.querySelectorAll('button')].find((b) => b.textContent === label || b.getAttribute('aria-label') === label)
const press = async (label: string, times = 1) => {
  const b = button(label)
  if (!b) throw new Error(`no button ${label}`)
  await act(async () => { for (let i = 0; i < times; i++) b.dispatchEvent(new MouseEvent('click', { bubbles: true })) })
  await wait()
}
const type = async (el: HTMLInputElement, value: string) => {
  const set = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(el), 'value')!.set!
  await act(async () => {
    set.call(el, value)
    el.dispatchEvent(new Event('input', { bubbles: true }))
  })
}
const pathBox = () => document.querySelector<HTMLInputElement>('.drl__pathrow input')!
/** Waits for what the job's own clock (one second) brings, for up to five. */
const until = async (ok: () => boolean) => {
  for (let i = 0; i < 200 && !ok(); i++) await wait(25)
  expect(ok()).toBe(true)
}

describe('the words', () => {
  it('knows a LoRA of Google Drive as the server does, and names it', () => {
    expect(parseDriveLora(`  ${VALUE} `)).toEqual({ uid: UID, name: 'elena_v4.safetensors' })
    for (const v of ['', 'D:/x/a.safetensors', 'drive-lora:123/a.safetensors', `drive-lora:${UID}/..`, `drive-lora:${UID}/a/b`, 7, null]) expect(parseDriveLora(v)).toBeNull()
    expect(driveLoraText(VALUE)).toBe('elena_v4.safetensors in Google Drive')
    expect(changeText(VALUE)).toBe('elena_v4.safetensors in Google Drive')
    expect(changeText('D:/x/a.safetensors')).toContain('a.safetensors')
  })
  it('offers a rebuild only for a list that a rebuild mends', () => {
    expect(offerRebuild('The library is damaged. Rebuild it from Google Drive.')).toBe(true)
    expect(offerRebuild('It was written by a newer RulZ AI Trainer: update this one.')).toBe(false)
    expect(offerRebuild(null)).toBe(false)
  })
})

describe('the list in Google Drive', () => {
  it('lists each kind with size, date, job, what uses it and its problem, and what is shared now', async () => {
    serve(() => json(200, library({
      items: [
        item({ problem: 'it is in the trash of Google Drive' }),
        item({ uid: 'b'.repeat(16), name: 'anna.zip', kind: 'dataset', dataset: 'anna', from: '', value: null, removable: false, reason: 'The dataset anna uses it.', used_by: [{ kind: 'dataset', name: 'anna', text: 'The dataset anna uses it.' }] }),
        item({ uid: 'c'.repeat(16), name: 'anna.rulzcache.zip', kind: 'cache', value: null, removable: false, reason: 'It belongs to a run: it goes when the run\'s files are removed.', used_by: [{ kind: 'send', name: '', text: 'A send to vast.ai may still need it.' }] })
      ],
      lent: [{ name: 'anna.zip', since: 1_800_000_000, until: 1_800_003_600, here: false }],
      checked_at: 1_800_000_000
    })))
    await list()
    expect(text()).toContain('In Google Drive')
    expect(text()).toContain(`LoRA · 3.0 MB · ${whenText(1_800_000_000)} · from elena_v4`)
    expect(text()).toContain('Dataset zip')
    expect(text()).toContain('Saved cache')
    expect(text()).toContain('It is in the trash of Google Drive')
    expect(text()).toContain('Cannot be removed: The dataset anna uses it.')
    expect(text().split('The dataset anna uses it.')).toHaveLength(2) // said once
    expect(text()).toContain('A send to vast.ai may still need it.')
    expect(text()).toContain(`anna.zip, until ${whenText(1_800_003_600)} at the latest (started on another PC)`)
    expect(text()).toContain(`Checked ${whenText(1_800_000_000)}`)
    expect(button('Remove anna.zip')?.disabled).toBe(true)
    expect(button('Remove elena_v4.safetensors')?.disabled).toBe(false)
    expect(button('Download to this PC: elena_v4.safetensors')?.disabled).toBe(true) // Google no longer has it
    expect(button('Download to this PC: anna.zip')).toBeUndefined()
    expect(button('Rebuild')).toBeUndefined()
    expect(text()).not.toContain(UID)
  })
  it('says when Google could not tell what is shared', async () => {
    serve(() => json(200, library({ lent: null, lent_error: 'Google Drive does not answer.' })))
    await list()
    expect(text()).toContain('What is shared with a rental now could not be read. Google Drive does not answer.')
  })
  it('draws nothing while Drive is off and nothing is listed, or the server has no list', async () => {
    serve(() => json(200, library({ state: 'off', connected: false, line: 'Google Drive is not connected.', items: [] })))
    await list('off')
    expect(host.textContent).toBe('')
    forgetGpuRoutes()
    serve(() => json(404, { error: 'not_found', message: 'no such route' }))
    await list('ready')
    expect(host.textContent).toBe('')
  })
  it('says why the list could not be read', async () => {
    serve(() => json(500, { error: 'x', message: 'The server broke.' }))
    await list()
    expect(text()).toContain('could not be read: The server broke.')
  })
  it('turns the changes off with the reason while Drive is not connected', async () => {
    serve(() => json(200, library({ state: 'again', connected: false, line: 'Google no longer accepts the sign-in: connect Google Drive again.' })))
    await list('again')
    expect(text()).toContain('connect Google Drive again')
    for (const label of ['Check', 'Upload to Google Drive', 'Download to this PC: elena_v4.safetensors', 'Remove elena_v4.safetensors']) expect(button(label)?.disabled, label).toBe(true)
  })
  it('keeps upload and download for this PC, with the reason', async () => {
    serve(() => json(200, library({ local: false })))
    await list()
    expect(text()).toContain('Upload and Download to this PC: Only from a browser on this PC.')
    expect(button('Upload to Google Drive')?.disabled).toBe(true)
    expect(button('Download to this PC: elena_v4.safetensors')?.disabled).toBe(true)
    expect(button('Check')?.disabled).toBe(false)
  })
  it('checks and rebuilds, once for a double press, and shows a refusal', async () => {
    let fail = false
    serve((c) => {
      if (c.method === 'GET') return json(200, library({ problem: 'The list is damaged. Rebuild it from Google Drive.', items: [] }))
      if (fail) return json(409, { error: 'drive', message: 'Google Drive does not answer.' })
      return json(200, c.path.endsWith('rebuild') ? { ...library(), added: 2 } : library({ checked_at: 1_800_000_000 }))
    })
    await list()
    await press('Rebuild', 2)
    expect(changes()).toEqual([['POST', '/api/v1/drive/library/rebuild', {}]])
    expect(said.toast).toHaveBeenCalledWith('2 files were added to the list.')
    expect(text()).toContain('elena_v4.safetensors')
    await press('Check', 2)
    expect(changes().slice(1)).toEqual([['POST', '/api/v1/drive/library/check', {}]])
    fail = true
    await press('Check')
    expect(text()).toContain('Google Drive does not answer.')
    expect(button('Check')?.disabled).toBe(false)
  })
  it('asks before Remove, naming the file, and sends it once', async () => {
    serve((c) => json(200, c.method === 'DELETE' ? { ...library({ items: [] }), message: 'elena_v4.safetensors is deleted from Google Drive.' } : library()))
    await list()
    await press('Remove elena_v4.safetensors')
    expect(dialog()?.textContent).toContain('Remove elena_v4.safetensors from Google Drive?')
    await press('Keep it')
    expect(dialog()).toBeNull()
    expect(changes()).toEqual([])
    await press('Remove elena_v4.safetensors')
    await press('Delete from Google Drive', 2)
    expect(changes()).toEqual([['DELETE', `/api/v1/drive/library/${UID}`, { confirm: true }]])
    expect(dialog()).toBeNull()
    expect(said.toast).toHaveBeenCalledWith('elena_v4.safetensors is deleted from Google Drive.')
    expect(text()).toContain('Nothing is listed yet.')
    expect(document.activeElement?.textContent).toBe('In Google Drive')
  })
  it('keeps the question open and says what uses the file when Remove is refused', async () => {
    serve((c) => c.method === 'DELETE'
      ? json(409, { error: 'in_use', message: 'x y', uses: [{ kind: 'lent', name: '', text: 'A rental downloads it now.' }] })
      : json(200, library()))
    await list()
    await press('Remove elena_v4.safetensors')
    await press('Delete from Google Drive')
    expect(dialog()?.textContent).toContain('A rental downloads it now.')
    expect(button('Delete from Google Drive')?.disabled).toBe(false)
  })
  it('uploads a LoRA of this PC, shows its progress, and says when it is there', async () => {
    let now = job()
    serve((c) => {
      if (c.path === '/api/v1/drive/loras') return json(200, { job: job() })
      if (c.path === '/api/v1/drive/jobs/j1') return json(200, { job: now })
      return json(200, library())
    })
    await list()
    expect(button('Upload to Google Drive')?.disabled).toBe(true)
    expect(text()).toContain('Choose a LoRA file first.')
    await type(pathBox(), ' D:/loras/anna.safetensors ')
    await press('Upload to Google Drive', 2)
    expect(changes()).toEqual([['POST', '/api/v1/drive/loras', { path: 'D:/loras/anna.safetensors' }]])
    expect(pathBox().value).toBe('')
    expect(text()).toContain('Uploading anna.safetensors 25%')
    expect(document.querySelector('[role="progressbar"]')?.getAttribute('aria-valuenow')).toBe('25')
    now = job({ state: 'done', progress: 1, result: { uid: 'u', name: 'anna.safetensors', already: false } })
    const before = calls.filter((c) => c.path === '/api/v1/drive/library').length
    await until(() => said.toast.mock.calls.length > 0)
    expect(said.toast).toHaveBeenCalledWith('anna.safetensors is uploaded to Google Drive.')
    expect(document.querySelector('[role="progressbar"]')).toBeNull()
    expect(calls.filter((c) => c.path === '/api/v1/drive/library').length).toBe(before + 1)
  })
  it('cancels a job, once', async () => {
    serve((c) => {
      if (c.path.endsWith('/cancel')) return json(200, { job: job({ state: 'cancelled' }) })
      if (c.method === 'GET' && c.path.includes('/jobs/')) return json(200, { job: job() })
      return json(200, library({ jobs: [job()] }))
    })
    await list()
    await press('Cancel the upload of anna.safetensors', 2)
    expect(changes()).toEqual([['POST', '/api/v1/drive/jobs/j1/cancel', {}]])
    expect(said.toast).toHaveBeenCalledWith('The upload of anna.safetensors was cancelled.', 'info')
    expect(document.querySelector('.drl-job')).toBeNull()
  })
  it('stays ended when the answer to Cancel comes later than the end', async () => {
    let release: (r: Response) => void = () => undefined
    let ended = false
    serve((c) => {
      if (c.path.endsWith('/cancel')) return new Promise<Response>((res) => { release = res })
      if (c.path.includes('/jobs/')) return json(200, { job: job({ state: ended ? 'failed' : 'running', ...(ended ? { error: 'Google Drive is full.' } : {}) }) })
      return json(200, library({ jobs: [job()] }))
    })
    await list()
    await press('Cancel the upload of anna.safetensors')
    ended = true
    await until(() => text().includes('Google Drive is full.'))
    await act(async () => { release(json(200, { job: job() })) })
    expect(text()).toContain('Google Drive is full.')
    expect(document.querySelector('.drl-job [role="progressbar"]')).toBeNull()
  })
  it('keeps a failed job with its reason until it is hidden, and says when a job is gone', async () => {
    serve((c) => {
      if (c.path.includes('/jobs/')) return json(404, { error: 'job', message: 'No such job' })
      return json(200, library({ jobs: [job({ id: 'j0', state: 'failed', error: 'Google Drive is full.' }), job()] }))
    })
    await list()
    expect(text()).toContain('Google Drive is full.')
    await until(() => text().includes(JOB_GONE))
    await press('Hide: Upload of anna.safetensors')
    expect(document.querySelectorAll('.drl-job')).toHaveLength(1)
  })
  it('downloads a LoRA to this PC without showing where with its ids', async () => {
    const going = job({ kind: 'download', name: 'elena_v4.safetensors', text: 'Downloading elena_v4.safetensors', uid: UID })
    serve((c) => {
      if (c.path.endsWith('/download')) return json(200, { job: going })
      if (c.path.includes('/jobs/')) return json(200, { job: { ...going, state: 'done', result: { uid: UID, name: 'elena_v4.safetensors', path: `D:/pulls/Google Drive/${UID}/elena_v4.safetensors`, already: false } } })
      return json(200, library())
    })
    await list()
    await press('Download to this PC: elena_v4.safetensors', 2)
    expect(changes()).toEqual([['POST', `/api/v1/drive/loras/${UID}/download`, {}]])
    await until(() => said.toast.mock.calls.length > 0)
    expect(said.toast).toHaveBeenCalledWith('elena_v4.safetensors is downloaded into the Google Drive folder of your downloads.')
    expect(text()).not.toContain(UID)
  })
})

describe('continue from a LoRA of Google Drive', () => {
  const box = (value: string, onPick = vi.fn(), disabled = false) =>
    createElement(DriveLoraBox, { value, disabled, label: 'Resume from LoRA weights', onPick, children: createElement('input', { 'aria-label': 'the path box' }) })

  it('offers only LoRAs that can be continued from, and writes the value of the one picked', async () => {
    serve(() => json(200, library({
      items: [
        item(),
        item({ uid: 'b'.repeat(16), name: 'gone.safetensors', value: `drive-lora:${'b'.repeat(16)}/gone.safetensors`, problem: 'Google Drive no longer has it' }),
        item({ uid: 'c'.repeat(16), name: 'wan_high_noise.safetensors', value: null, pair: true }),
        item({ uid: 'd'.repeat(16), name: 'anna.zip', kind: 'dataset', value: null })
      ]
    })))
    const onPick = vi.fn()
    await show(box('', onPick))
    expect(document.querySelector('[aria-label="the path box"]')).not.toBeNull()
    expect(text()).not.toContain(HERE_REASON)
    expect(calls).toEqual([]) // the list is read when it is asked for
    await press('From Google Drive')
    const rows = [...document.querySelectorAll<HTMLButtonElement>('.drl-pick__row')]
    expect(rows.map((r) => r.querySelector('.drl__name')?.textContent)).toEqual(['elena_v4.safetensors', 'gone.safetensors'])
    expect(rows[1].disabled).toBe(true)
    expect(rows[1].textContent).toContain('Google Drive no longer has it')
    expect(dialog()?.textContent).toContain('1 LoRA is left out')
    await act(async () => { rows[0].click(); rows[0].click() })
    expect(onPick.mock.calls).toEqual([[VALUE]])
    expect(dialog()).toBeNull()
  })
  it('says why nothing can be picked: not connected, none there, or no list', async () => {
    let answer = json.bind(null, 200, library({ state: 'off', connected: false, line: 'Google Drive is not connected: connect it on the GPUs page first.' }))
    serve(() => answer())
    await show(box(''))
    await press('From Google Drive')
    expect(dialog()?.textContent).toContain('connect it on the GPUs page first')
    expect(document.querySelector<HTMLButtonElement>('.drl-pick__row')?.disabled).toBe(true)
    await press('Cancel')
    answer = () => json(200, library({ items: [] }))
    await press('From Google Drive')
    expect(dialog()?.textContent).toContain(NONE_TEXT)
    await press('Cancel')
    answer = () => json(500, { error: 'x', message: 'The server broke.' })
    await press('From Google Drive')
    expect(dialog()?.textContent).toContain('The server broke.')
    answer = () => json(200, library())
    await press('Try again')
    expect(document.querySelectorAll('.drl-pick__row')).toHaveLength(1)
  })
  it('shows the chosen one by name, says why this PC cannot use it, and uses the downloaded file', async () => {
    const going = job({ kind: 'download', name: 'elena_v4.safetensors', text: 'Downloading elena_v4.safetensors', uid: UID })
    const path = 'D:/pulls/Google Drive/elena_v4.safetensors'
    serve((c) => {
      if (c.method === 'POST') return json(200, { job: going })
      return json(200, { job: { ...going, state: 'done', result: { path } } })
    })
    const onPick = vi.fn()
    await show(box(VALUE, onPick))
    expect(text()).toContain('elena_v4.safetensors in Google Drive')
    expect(host.innerHTML).not.toContain('drive-lora:')
    expect(document.querySelector('[aria-label="the path box"]')).toBeNull()
    expect(text()).toContain(HERE_REASON)
    await press('Download to this PC', 2)
    expect(changes()).toEqual([['POST', `/api/v1/drive/loras/${UID}/download`, {}]])
    expect(text()).toContain('Downloading elena_v4.safetensors 25%')
    expect(button('Downloading...')?.disabled).toBe(true)
    await until(() => onPick.mock.calls.length > 0)
    expect(onPick.mock.calls).toEqual([[path]])
    expect(said.toast).toHaveBeenCalledWith(PICKED)
  })
  it('leaves a setting that was changed meanwhile alone', async () => {
    serve((c) => json(200, { job: job({ kind: 'download', state: c.method === 'POST' ? 'running' : 'done', result: { path: 'D:/x.safetensors' } }) }))
    const onPick = vi.fn()
    await show(box(VALUE, onPick))
    await press('Download to this PC')
    await show(box('D:/own.safetensors', onPick))
    await wait(1500) // longer than the job's clock: its line is gone, so nothing asks
    expect(onPick).not.toHaveBeenCalled()
  })
  it('keeps the focus in the box when the chosen one goes', async () => {
    serve(() => json(200, {}))
    function Held() {
      const [value, setValue] = useState(VALUE)
      return box(value, vi.fn(setValue))
    }
    await show(createElement(Held))
    button('Clear Resume from LoRA weights')!.focus()
    await press('Clear Resume from LoRA weights')
    expect(document.activeElement?.textContent).toBe('From Google Drive')
  })
  it('shows a refused or failed download, and clears the choice', async () => {
    let refuse = true
    serve((c) => {
      if (c.method === 'POST') return refuse ? json(409, { error: 'folder', message: 'The downloads folder is not there.' }) : json(200, { job: job({ kind: 'download' }) })
      return json(200, { job: job({ kind: 'download', state: 'failed', error: 'No room on this PC.' }) })
    })
    const onPick = vi.fn()
    await show(box(VALUE, onPick))
    await press('Download to this PC')
    expect(text()).toContain('The downloads folder is not there.')
    refuse = false
    await press('Download to this PC')
    await until(() => text().includes('No room on this PC.'))
    expect(onPick).not.toHaveBeenCalled()
    await press('Clear Resume from LoRA weights')
    expect(onPick.mock.calls).toEqual([['']])
  })
  it('gives the reason on another device, and is off with the setting', async () => {
    said.local = { local: false, native_dialog: false }
    serve(() => json(200, {}))
    await show(box(VALUE))
    expect(button('Download to this PC')?.disabled).toBe(true)
    expect(text()).toContain('Download to this PC: Only from a browser on this PC.')
    await show(box(VALUE, vi.fn(), true))
    expect(button('From Google Drive')?.disabled).toBe(true)
  })
  it('stands beside the file button of the setting on the Train page', () => {
    // the control's kind as the server serves it (schema.py: kind is the control's ui_kind)
    const real = (JSON.parse(readFileSync('../rulztrainer/app/form_controls.json', 'utf8')).controls as { key: string; ui_kind: string }[]).find((c) => c.key === 'resume_from')!
    expect(real.ui_kind).toBe('file')
    const schema = schemaFixture()
    schema.settings.push(setting({ key: 'resume_from', type: 'str', label: 'Resume from LoRA weights' }))
    schema.controls.resume_from = { kind: real.ui_kind as 'file', label: 'Resume from LoRA weights' }
    const layout = buildLayout(schema)
    const html = (value: string) => {
      const draft = draftFixture()
      draft.values.resume_from = value
      draft.fields.resume_from = { visible: true, enabled: true } as (typeof draft.fields)[string]
      const ctx: TrainCtx = { schema, layout, draft, shown: {}, marks: {}, options: optionsFixture, changed: new Set(), unsent: {}, epochs: {}, resetting: {} }
      return renderToStaticMarkup(createElement(Ctx.Provider, { value: ctx }, createElement(ItemView, { item: layout.byControl.get('resume_from')! })))
    }
    expect(html('')).toContain('From Google Drive')
    expect(html('')).toContain('Browse for Resume from LoRA weights')
    const chosen = html(VALUE)
    expect(chosen).toContain('elena_v4.safetensors in Google Drive')
    expect(chosen).not.toContain('drive-lora:')
  })
})
