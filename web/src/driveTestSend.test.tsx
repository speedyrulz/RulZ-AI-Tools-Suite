// @vitest-environment happy-dom
// The send dialog and the send's steps with files of Google Drive (docs/drive-to-rentals-contract.md, section 14): a zip and
// a LoRA that the instance downloads are not shown as uploads, blockers stand where the thing is, and the steps the backend
// words for the download read as they are.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { blockerText, currentStep, STEP_LABEL, type Send, type SendPreview, type SendTargetInstance } from './sendModel'

vi.mock('./trainData', () => ({
  draftStore: { settle: async () => true, current: () => ({ id: 'd1', rev: 7 }), load: async () => undefined, getSnapshot: () => ({ unsent: {} }) }
}))
vi.mock('./TrainConfigMenu', () => ({ ConfigMenu: () => null }))
import { SendDialog } from './SendDialog'
import { SendCard } from './SendProgress'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true
const json = (status: number, body: unknown) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })

const inst: SendTargetInstance = {
  id: 11, gpu_name: 'RTX 5090', num_gpus: 1, gpu_ram_mb: 32000, per_hour: 0.5, dph_total: 0.5, storage_per_hour: 0, status: 'running', label: 'a', ours: true, is_rulz: true,
  free_gb: 100, version: '4.100.0', job: null, waiting: 0, sends: 0, selectable: true, needs_start: false, why: '', route: '/sends'
}
const preview = (o: Partial<SendPreview> = {}): SendPreview => ({
  preview: 'pv1', expires_in: 600, job: 'my-lora', uploads_hash: 'h1', needs_confirm: false, datasets: [], files: [], changes: [], blockers: [], notes: [],
  datasets_upload_bytes: 0, datasets_disk_bytes: 0, files_bytes: 0, link_bytes: 0, warnings: [], zip_notes: [], gpus: null, target: inst, upload_text: '', assumed_mbps: null,
  after: { options: [{ key: 'stop', label: 'Stop it', available: true, why: '' }], default: 'stop', idle_minutes: 60, note: '' },
  cost: { per_hour: 0.5, disk_per_hour: 0, adds_per_hour: 0.5, credit: 10, burn_per_hour: 0, hours_now: null, hours_after: 20, run_hours: null, run_cost: null, note: '' },
  bucket: { default: '', signed_in: false }, update: { version_here: '4.100.0' }, can_send: true, local: true, ...o
})
const zip = (name: string, encrypted: boolean, cache: boolean): SendPreview['datasets'][number] => ({
  name, path: null, files: 0, bytes: 3 * 1024 ** 3, kind: 'hf_zip', uploads: false, label: 'Google Drive zip, downloaded by the instance',
  source: { store: 'drive', uid: '0123456789abcdef', size: 3 * 1024 ** 3, name: `${name}.zip`, encrypted, cache }
})
const loraFile: SendPreview['files'][number] = {
  key: 'f0', name: 'anna.safetensors', path: null, keys: ['resume_from'], bytes: 150 * 1024 ** 2, kind: 'link', standard: null, default: 'link',
  options: [{ key: 'link', label: 'The instance downloads it from Google Drive' }], source: { store: 'drive', uid: 'fedcba9876543210', size: 150 * 1024 ** 2, name: 'anna.safetensors' }
}

let host: HTMLDivElement
let root: Root
beforeEach(() => { host = document.createElement('div'); document.body.appendChild(host); root = createRoot(host) })
afterEach(() => { act(() => root.unmount()); host.remove(); vi.unstubAllGlobals() })
const flush = () => act(async () => { await new Promise((r) => setTimeout(r, 20)) })
const text = () => document.body.textContent ?? ''
const section = (label: string) => document.querySelector(`section[aria-label="${label}"]`)
const send = () => [...document.querySelectorAll('button')].find((b) => b.textContent === 'Send') as HTMLButtonElement

async function open(p: SendPreview): Promise<void> {
  vi.stubGlobal('fetch', vi.fn(async (url: string) => {
    if (url.endsWith('/sends/targets')) return json(200, { local: true, key: true, instances: [inst], rent: { available: true, why: '', offers_route: '', mode: 'fit', route: '' }, version_here: '4.100.0' })
    if (url.endsWith('/sends/preview')) return json(200, p)
    return json(404, { code: 'nf', message: 'nf' })
  }))
  await act(async () => { root.render(createElement(SendDialog, { onClose: () => undefined })) })
  await flush()
  await act(async () => { (document.querySelector('[data-instance="11"] button') as HTMLElement).dispatchEvent(new MouseEvent('click', { bubbles: true })) })
  await flush()
}

describe('the send dialog with files of Google Drive', () => {
  it('shows zips and the LoRA as downloads of the instance with size and marks, not as uploads', async () => {
    await open(preview({ datasets: [zip('anna', true, true), zip('beth', false, false)], files: [loraFile], zip_notes: ['Google Drive could not be asked whether the datasets\' zips are still there.'] }))
    const rows = [...section('Datasets')!.querySelectorAll('li')]
    expect(rows[0].textContent).toContain('Google Drive zip, downloaded by the instance · 3.00 GB')
    expect([...rows[0].querySelectorAll('.rz-badge')].map((b) => b.textContent)).toEqual(['Encrypted', 'Saved cache'])
    expect(rows[1].querySelectorAll('.rz-badge')).toHaveLength(0)
    expect(section('Datasets')!.textContent).not.toContain('Hugging Face')
    expect(section('Datasets')!.textContent).not.toContain('uploaded')
    expect(section('Model files')!.textContent).toContain('Google Drive, downloaded by the instance · 150.0 MB')
    expect(section('Model files')!.textContent).not.toContain('Model link')
    expect(section('Uploads')!.textContent).toContain('Nothing of this PC is uploaded.')
    expect(document.querySelector('[data-confirm="uploads"]')).toBeNull()
    expect(text()).toContain('Google Drive could not be asked whether')
    expect(text()).not.toContain('0123456789abcdef')
    expect(send().disabled).toBe(false)
  })

  it('puts a dataset blocker at its row and the LoRA\'s in the model files, also when the blocked thing has no row', async () => {
    await open(preview({
      datasets: [zip('anna', false, false)],
      blockers: [
        { key: 'datasets', path: 'anna', reason: 'its zip is in Google Drive, which is not connected' },
        // (the plan sends this one under the setting that named the dataset, not under "datasets")
        { key: 'dataset_dir', path: 'carl', reason: 'the password of its zip in Google Drive is not on this PC: enter it on the dataset\'s page' },
        { key: 'resume_from', path: 'anna.safetensors', reason: 'LoRA in Google Drive: it is not in the list of files in Google Drive' }
      ]
    }))
    const rows = [...section('Datasets')!.querySelectorAll('li')]
    expect(rows).toHaveLength(2)
    expect(rows[0].querySelector('[data-blocker="datasets"]')!.textContent).toBe('Its zip is in Google Drive, which is not connected')
    expect(rows[1].textContent).toContain('carl')
    expect(rows[1].textContent).toContain('The password of its zip in Google Drive is not on this PC')
    expect(section('Model files')!.querySelector('[data-blocker="resume_from"]')!.textContent).toContain('LoRA in Google Drive: it is not in the list')
    expect(section('Model files')!.textContent).toContain('anna.safetensors')
    expect(document.querySelector('.sd-block')!.textContent).toContain('anna: its zip is in Google Drive, which is not connected')
    expect(send().disabled).toBe(true)
    expect(document.querySelector('.rz-dialog__foot .sd-why')!.textContent).toBe('anna: its zip is in Google Drive, which is not connected')
  })

  it('words a blocker of a dataset with its name, and leaves the known reasons as they were', () => {
    // a blocker about a file of this PC keeps its words: its path is not a dataset's or a LoRA's name
    expect(blockerText({ key: 'resume_from', path: 'D:\\loras\\x.safetensors', reason: 'unreadable: boom' })).toBe('unreadable: boom')
    expect(blockerText({ key: 'datasets', path: 'anna', reason: 'its zip is in Google Drive, which is not connected' })).toBe('anna: its zip is in Google Drive, which is not connected')
    expect(blockerText({ key: 'resume_from', path: 'D:/x.safetensors', reason: 'missing file or folder' })).toBe('A file or folder in the settings is not on this PC (resume_from).')
  })
})

describe('the steps of a send that downloads from Google Drive', () => {
  const step = (key: string, label: string, state: 'done' | 'going' | 'waiting', t: string, frac: number | null) => ({ key, label, state, text: t, frac, started: null, ended: null })
  const sent: Send = {
    id: 's1', job: 'my-lora', created: 0, instance: 11, label: null, after: 'stop', idle_minutes: 60, state: 'going', step: 'datasets',
    steps: [
      step('files', 'Model files', 'done', '1 file(s) on the instance', null),
      step('datasets', 'Datasets', 'going', 'anna: the instance downloads the zip from Google Drive', 0.25),
      step('cache', 'Save dataset caches', 'waiting', '', null)
    ],
    error: null, warnings: ['Google Drive did not hand out anna.safetensors, so it is sent from this PC.'], per_hour: 0.5, rented: false, started: 0, run_id: null, entry: null, countdown: null, action: null, result: null, origin: 'this_pc',
    actions: { cancel: true, retry: false, keep: false, dismiss: false, after: false, destroy: false }
  }

  it('shows the download with its progress and the fallback warning', async () => {
    await act(async () => { root.render(createElement(SendCard, { send: sent, local: true, onChanged: () => undefined })) })
    const row = document.querySelector('[data-step="datasets"]')!
    expect(row.textContent).toContain('Datasets anna: the instance downloads the zip from Google Drive')
    expect(row.querySelector('[role="progressbar"]')!.getAttribute('aria-valuenow')).toBe('25')
    expect(document.querySelector('.sd-warn')!.textContent).toBe('Google Drive did not hand out anna.safetensors, so it is sent from this PC.')
    expect(currentStep(sent)!.key).toBe('datasets')
    expect(STEP_LABEL.cache).toBe('Save dataset caches')
  })
})
