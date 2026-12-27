// @vitest-environment happy-dom
// Datasets in Google Drive through the real pages with a fake server (docs/drive-to-rentals-contract.md, section 14):
// Save and Save again with its password choices, the save's job, the saved cache, the zip's password, Remove, a dataset
// whose folder is not on this PC, and Zip to Google Drive.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const toasts = vi.hoisted(() => [] as [string, string][])
vi.mock('./toast', async (orig) => ({ ...(await orig<typeof import('./toast')>()), toast: (text: string, tone = 'ok') => { toasts.push([text, tone]); return 1 } }))

import { DatasetPage } from './DatasetPage'
import { DatasetsPage } from './DatasetsPage'
import { forgetDatasetKeep, forgetLocal } from './useDatasets'
import { forgetChoices } from './kept'
import { forgetDatasetStores } from './datasetStore'
import { forgetDriveDataset } from './driveDataset'
import { LINK_READABLE, LOST_PASSWORD } from './DriveDatasetDialogs'
import { ZIP_PC_ONLY, ZIP_READABLE, zipName } from './DriveDatasetZip'
import type { DatasetDrive, DatasetItem, DriveView, Job } from './datasetModel'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const item = (over: Partial<DatasetItem> = {}): DatasetItem => ({
  id: 'd1', name: 'elena', path: 'D:/data/elena', source: 'folder', owned: true, deletable: true, network: false, exists: true, images: 2, captions: 2, videos: 0,
  thumbs: [], training: false, check: null, hf: null, in_use: null, drive: null, drive_save: 'save', ...over
})
const zip = (over: Partial<DatasetDrive> = {}): DatasetDrive => ({
  name: 'elena', uid: '0123456789abcdef', size: 1024 ** 3, encrypted: false, has_password: false, missing_password: false, packed: true,
  changed_here: false, save_cache: false, cache: null, note: '', ...over
})
const away = (over: Partial<DatasetItem> = {}): DatasetItem => item({ source: 'drive', exists: false, deletable: false, images: null, captions: null, videos: null, drive: zip({ packed: false }), drive_save: null, ...over })
const OFF_LINE = 'Google Drive is not connected: connect it on the GPUs page first.'
const view = (over: Partial<DriveView> = {}): DriveView => ({ available: true, connected: true, line: '', jobs: [], ...over })
const job = (over: Partial<Job> = {}): Job => ({ id: 'j1', dataset_id: 'd1', kind: 'drive', state: 'running', progress: 0.25, text: 'Zipping elena...', name: 'elena', ...over })
const PICS = { total: 0, offset: 0, pictures: [], pairs: null, videos: 0, json_captions: false, family: 'flux' }

interface Reply { status: number; body: unknown }
type Handler = (method: string, path: string, body: unknown) => Reply | Promise<Reply> | undefined
interface Call { method: string; path: string; body: unknown }
const ok = (body: unknown): Reply => ({ status: 200, body })
const refused = (status: number, error: string, message: string): Reply => ({ status, body: { error, message } })

class Server {
  calls: Call[] = []
  datasets: DatasetItem[] = [item()]
  drive: DriveView | undefined = view()
  settings = { local: true, native_dialog: true }
  job: Job = job()
  handlers: Handler[] = []
  handle(url: string, method: string, raw: unknown): Reply | Promise<Reply> {
    const path = url.split('?')[0]
    const body: unknown = typeof raw === 'string' ? JSON.parse(raw) : raw
    this.calls.push({ method, path, body })
    for (const h of this.handlers) {
      const r = h(method, path, body)
      if (r) return r
    }
    if (method === 'GET' && path === '/api/v1/datasets') return ok({ datasets: this.datasets, root: 'D:/data', ...(this.drive ? { drive: this.drive } : {}) })
    if (method === 'GET' && path === '/api/v1/settings') return ok(this.settings)
    if (method === 'GET' && path === '/api/v1/datasets/d1/pictures') return ok(PICS)
    if (method === 'GET' && path.startsWith('/api/v1/datasets/jobs/')) return ok({ job: this.job })
    return refused(404, 'not_found', 'not found')
  }
  to(method: string, re: RegExp): Call[] { return this.calls.filter((c) => c.method === method && re.test(c.path)) }
  on(method: string, path: string, reply: Reply | (() => Reply | Promise<Reply>)): void {
    this.handlers.push((m, p) => (m === method && p === path ? (typeof reply === 'function' ? reply() : reply) : undefined))
  }
}

const flush = () => act(async () => { for (let i = 0; i < 30; i++) await Promise.resolve() })
const advance = async (ms: number) => { await act(async () => { await vi.advanceTimersByTimeAsync(ms) }); await flush() }

let root: Root | null = null
let host: HTMLElement | null = null
async function mount(s: Server, el: ReturnType<typeof createElement>): Promise<void> {
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    const r = await s.handle(String(url), init?.method ?? 'GET', init?.body)
    return { ok: r.status < 400, status: r.status, text: async () => JSON.stringify(r.body), headers: new Headers() } as Response
  })
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(el) })
  await flush()
  await advance(50)
}
const onClose = vi.fn()
const page = (s: Server) => mount(s, createElement(DatasetPage, { id: 'd1', panel: true, onClose }))
const list = (s: Server) => mount(s, createElement(DatasetsPage))

beforeEach(() => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] })
  forgetLocal(); forgetDatasetStores(); forgetDatasetKeep(); forgetChoices(); forgetDriveDataset()
  toasts.length = 0
  onClose.mockReset()
})
afterEach(async () => {
  if (root) await act(async () => { root!.unmount() })
  root = null
  host?.remove()
  host = null
  document.body.innerHTML = ''
  forgetDriveDataset()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

const text = () => document.body.textContent ?? ''
const click = async (el: Element | null | undefined) => { if (!el) throw new Error('no element to click'); await act(async () => { el.dispatchEvent(new MouseEvent('click', { bubbles: true })) }); await flush() }
const within = (scope: ParentNode, label: string) => [...scope.querySelectorAll<HTMLButtonElement>('button')].find((b) => (b.textContent ?? '').trim() === label || b.getAttribute('aria-label') === label) ?? null
const btn = (label: string) => within(document, label)
const dialog = () => [...document.querySelectorAll('[role="dialog"][aria-modal="true"]')].pop() as HTMLElement | undefined
const inDialog = (label: string) => within(dialog()!, label)
const section = () => document.querySelector<HTMLElement>('section[aria-label="Google Drive"]')
const field = (label: string) => [...document.querySelectorAll('label')].find((l) => l.querySelector('span')?.textContent === label)?.querySelector('input') ?? null
async function type(el: HTMLInputElement | null, value: string): Promise<void> {
  if (!el) throw new Error('no field')
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(el, value)
    el.dispatchEvent(new Event('input', { bubbles: true }))
  })
  await flush()
}
/** Two presses in one go, as a double click makes them. */
const twice = async (el: Element | null) => { await click(el); await click(el) }

const SAVE = '/api/v1/datasets/d1/drive'

describe('the Google Drive part of a dataset page', () => {
  it('is not there on an older server, on an instance, or for a dataset that cannot be saved', async () => {
    for (const change of [(s: Server) => { s.drive = undefined }, (s: Server) => { s.drive = view({ available: false, line: 'x' }) }, (s: Server) => { s.datasets = [item({ drive_save: null })] }]) {
      const s = new Server()
      change(s)
      await page(s)
      expect(section()).toBeNull()
      await act(async () => { root!.unmount() })
      root = null
      document.body.innerHTML = ''
      forgetDriveDataset(); forgetDatasetKeep()
    }
  })

  it('shows why Save is off when Drive is not connected, with a link to the GPUs page', async () => {
    const s = new Server()
    s.drive = view({ connected: false, line: OFF_LINE })
    await page(s)
    expect(btn('Save to Google Drive')!.disabled).toBe(true)
    expect(section()!.textContent).toContain(OFF_LINE)
    expect(section()!.querySelector('a')?.getAttribute('href')).toBe('/app/gpus')
  })

  it('saves with a password typed twice, once however often the button is pressed, and shows the job', async () => {
    const s = new Server()
    let release: (r: Reply) => void = () => undefined
    s.on('POST', SAVE, () => new Promise<Reply>((r) => { release = r }))
    await page(s)
    await click(btn('Save to Google Drive'))
    expect(dialog()!.textContent).toContain(LOST_PASSWORD)
    expect(dialog()!.textContent).toContain(LINK_READABLE)
    await type(field('Password (you can leave it empty)'), 'secret one')
    expect(dialog()!.textContent).not.toContain(LINK_READABLE)
    expect(inDialog('Save to Google Drive')!.disabled).toBe(true)
    expect(dialog()!.textContent).toContain('Type the password a second time.')
    await type(field('The same password again'), 'secret on')
    expect(dialog()!.textContent).toContain('The two passwords are not the same.')
    await click(inDialog('Save to Google Drive'))
    expect(s.to('POST', /\/drive$/)).toHaveLength(0)
    await type(field('The same password again'), 'secret one')
    await twice(inDialog('Save to Google Drive'))
    expect(s.to('POST', /\/drive$/)).toHaveLength(1)
    expect(s.to('POST', /\/drive$/)[0].body).toEqual({ password: 'secret one' })
    const before = s.to('GET', /^\/api\/v1\/datasets$/).length
    await act(async () => { release(ok({ job: job(), remote_note: 'Saved on that PC.' })) })
    await flush()
    expect(dialog()).toBeUndefined()
    expect(toasts).toContainEqual(['Saved on that PC.', 'info'])
    expect(s.to('GET', /^\/api\/v1\/datasets$/).length).toBeGreaterThan(before)
    expect(section()!.textContent).toContain('Save to Google Drive: running')
    expect(section()!.textContent).toContain('Zipping elena...')
    expect(btn('Save to Google Drive')!.disabled).toBe(true)
    expect(text()).not.toContain('secret one')
  })

  it('sends no password as "", and shows a refusal in the dialog', async () => {
    const s = new Server()
    s.on('POST', SAVE, refused(409, 'busy', 'A copy runs on this dataset.'))
    await page(s)
    await click(btn('Save to Google Drive'))
    await click(inDialog('Save to Google Drive'))
    expect(s.to('POST', /\/drive$/)[0].body).toEqual({ password: '' })
    expect(dialog()!.textContent).toContain('A copy runs on this dataset.')
    expect(inDialog('Save to Google Drive')!.disabled).toBe(false)
  })

  it('follows a save that runs already, cancels it, and reads the list again when it ends', async () => {
    const s = new Server()
    s.drive = view({ jobs: [job()] })
    await page(s)
    expect(section()!.textContent).toContain('Save to Google Drive: running')
    expect(btn('Save to Google Drive')!.disabled).toBe(true)
    expect(btn('Save to Google Drive')!.title).toBe('A save to Google Drive is running.')
    await click(within(section()!, 'Cancel'))
    expect(s.to('POST', /\/datasets\/jobs\/j1\/cancel$/)).toHaveLength(1)
    s.datasets = [item({ drive: zip(), drive_save: 'same' })]
    s.drive = view()
    s.job = job({ state: 'done', progress: 1, text: '' })
    await advance(1100)
    expect(toasts).toContainEqual(['elena is saved in Google Drive.', 'ok'])
    expect(section()!.textContent).toContain('Zip in Google Drive: 1.00 GB, with no password.')
    expect(section()!.textContent).toContain('Nothing changed since the zip was made.')
  })

  it('shows why a save failed', async () => {
    const s = new Server()
    s.drive = view({ jobs: [job()] })
    s.job = job({ state: 'failed', error: 'Google Drive is full.', error_kind: 'quota', text: 'Google Drive is full.' })
    await page(s)
    expect(section()!.querySelector('[role="alert"]')!.textContent).toContain('Google Drive is full.')
    expect(btn('Save to Google Drive')!.disabled).toBe(false)
  })

  it.each([
    ['Keep the password', null, {}],
    ['Change the password', 'new one', { password: 'new one' }],
    ['Remove the password', null, { password: '' }]
  ])('Save again, "%s", sends what it means', async (choice, typed, body) => {
    const s = new Server()
    s.datasets = [item({ drive: zip({ encrypted: true, has_password: true, changed_here: true }), drive_save: 'again' })]
    s.on('POST', SAVE, ok({ job: job() }))
    await page(s)
    expect(section()!.textContent).toContain('The folder changed since the zip was made. Until you save it again, a send to vast.ai uploads the folder from this PC.')
    await click(btn('Save again'))
    await click(inDialog(choice))
    if (typed) {
      expect(inDialog('Save again')!.disabled).toBe(true)
      await type(field('New password'), typed)
      await type(field('The same password again'), typed)
    }
    if (choice === 'Remove the password') expect(dialog()!.textContent).toContain(LINK_READABLE)
    await click(inDialog('Save again'))
    expect(s.to('POST', /\/drive$/)[0].body).toEqual(body)
  })

  it('opens on a new password when nothing changed, and can still upload the same files again', async () => {
    const s = new Server()
    s.datasets = [item({ drive: zip(), drive_save: 'same' })]
    s.on('POST', SAVE, ok({ job: job() }))
    await page(s)
    await click(btn('Save again'))
    expect(inDialog('Add a password')!.getAttribute('aria-pressed')).toBe('true')
    expect(inDialog('Save again')!.disabled).toBe(true)
    await click(inDialog('No password, as now'))
    expect(dialog()!.textContent).toContain('Nothing changed since the zip was made, so this uploads the same files again.')
    await click(inDialog('Save again'))
    expect(s.to('POST', /\/drive$/)[0].body).toEqual({})
  })

  it('cannot keep a password this PC does not have, and says a zip without one is readable', async () => {
    const s = new Server()
    s.datasets = [item({ drive: zip({ encrypted: true, missing_password: true }), drive_save: 'same' })]
    await page(s)
    await click(btn('Save again'))
    expect(inDialog('Keep the password')!.disabled).toBe(true)
    expect(dialog()!.textContent).toContain('This PC does not have the zip\'s password, so it cannot be kept.')
    expect(inDialog('Save again')!.disabled).toBe(true)
    expect(dialog()!.textContent).toContain('Type the new password twice.')
  })

  it('asks for a missing password, shows the refusal, then sends it', async () => {
    const s = new Server()
    s.datasets = [away({ drive: zip({ encrypted: true, missing_password: true, packed: false }) })]
    let n = 0
    s.on('PUT', '/api/v1/datasets/d1/drive/password', () => (n++ === 0 ? refused(409, 'drive', 'Could not save that.') : ok({ id: 'd1', name: 'elena', has_password: true, datasets: s.datasets })))
    await page(s)
    expect(section()!.textContent).toContain('This PC does not have the zip\'s password.')
    await click(btn('Give the password'))
    expect(inDialog('Save the password')!.disabled).toBe(true)
    await type(field('Password'), 'pw')
    await click(inDialog('Save the password'))
    expect(dialog()!.textContent).toContain('Could not save that.')
    await click(inDialog('Save the password'))
    expect(s.to('PUT', /password$/).map((c) => c.body)).toEqual([{ password: 'pw' }, { password: 'pw' }])
    expect(dialog()).toBeUndefined()
    expect(toasts).toContainEqual(['The password is saved.', 'ok'])
  })

  it('forgets a saved password with the box left empty', async () => {
    const s = new Server()
    s.datasets = [item({ drive: zip({ encrypted: true, has_password: true }), drive_save: 'same' })]
    s.on('PUT', '/api/v1/datasets/d1/drive/password', ok({ id: 'd1', name: 'elena', has_password: false }))
    await page(s)
    await click(btn('Change the saved password'))
    await twice(inDialog('Forget the password'))
    expect(s.to('PUT', /password$/).map((c) => c.body)).toEqual([{ password: '' }])
  })

  it('turns the saved cache on once, shows its size and date, and a refusal', async () => {
    const s = new Server()
    s.datasets = [item({ drive: zip({ cache: { size: 2 * 1024 ** 3, saved: Date.UTC(2026, 11, 17) / 1000 } }), drive_save: 'same' })]
    let release: (r: Reply) => void = () => undefined
    s.on('PUT', `${SAVE}/save_cache`, () => new Promise<Reply>((r) => { release = r }))
    await page(s)
    expect(section()!.textContent).toContain('The next instance downloads the prepared data instead of computing it again.')
    expect(section()!.textContent).toContain('Saved cache: 2.00 GB, 2026-12-17')
    const sw = () => section()!.querySelector<HTMLButtonElement>('[role="switch"]')!
    expect(sw().getAttribute('aria-checked')).toBe('false')
    await twice(sw())
    expect(s.to('PUT', /save_cache$/).map((c) => c.body)).toEqual([{ on: true }])
    expect(sw().disabled).toBe(true)
    await act(async () => { release(refused(409, 'drive', 'That could not be saved.')) })
    await flush()
    expect(section()!.textContent).toContain('That could not be saved.')
    expect(sw().disabled).toBe(false)
  })

  it('shows the note of a zip that was not made from the folder, and offers no Save', async () => {
    const s = new Server()
    s.datasets = [item({ drive: zip({ packed: false, changed_here: true, note: 'The zip in Google Drive was not made from this folder.' }), drive_save: null })]
    await page(s)
    expect(section()!.textContent).toContain('The zip in Google Drive was not made from this folder.')
    expect(section()!.textContent).toContain('A send to vast.ai uploads the folder from this PC, not this zip.')
    expect(btn('Save again')).toBeNull()
    expect(btn('Save to Google Drive')).toBeNull()
  })
})

describe('Remove the Google Drive zip', () => {
  const REMOVE = `${SAVE}/remove`
  const plan = (del: boolean, over: Record<string, unknown> = {}) => ({ id: 'd1', name: 'elena', folder: true, size: 1024 ** 3, cache_size: 1024 ** 2, changed_here: false, message: 'The dataset\'s folder stays on this PC and in the list.', token: del ? 'tok-del' : 'tok-keep', ...over })
  const serve = (s: Server, apply: (body: { delete_file: boolean }) => Reply, over: Record<string, unknown> = {}) =>
    s.handlers.push((m, p, b) => {
      if (m !== 'POST' || p !== REMOVE) return undefined
      const body = b as { delete_file: boolean; apply?: boolean }
      return body.apply ? apply(body) : ok(plan(body.delete_file, over))
    })
  const zipped = () => { const s = new Server(); s.datasets = [item({ drive: zip(), drive_save: 'same' })]; return s }

  it('forgets the zip with the plan\'s token, and keeps the page when the folder is here', async () => {
    const s = zipped()
    serve(s, () => ok({ id: 'd1', name: 'elena', deleted_file: false, message: 'elena no longer uses its zip. The file stays in Google Drive.', draft_rev: null }))
    await page(s)
    await click(btn('Remove Google Drive zip'))
    expect(dialog()!.textContent).toContain('The dataset\'s folder stays on this PC and in the list.')
    expect(dialog()!.textContent).toContain('The zip is 1.00 GB. The saved cache is 1.0 MB.')
    await twice(inDialog('Remove it'))
    expect(s.to('POST', /remove$/).map((c) => c.body)).toEqual([{ delete_file: false }, { delete_file: false, apply: true, token: 'tok-keep' }])
    expect(toasts).toContainEqual(['elena no longer uses its zip. The file stays in Google Drive.', 'ok'])
    expect(dialog()).toBeUndefined()
    expect(onClose).not.toHaveBeenCalled()
  })

  it('asks for a new plan when the file is to be deleted too, and says so when Google did not delete it', async () => {
    const s = zipped()
    serve(s, () => ok({ id: 'd1', name: 'elena', deleted_file: false, message: 'The file in Google Drive could not be deleted: no answer.', draft_rev: null }))
    await page(s)
    await click(btn('Remove Google Drive zip'))
    await click(inDialog('Delete the file too'))
    await click(inDialog('Delete the file and remove it'))
    expect(s.to('POST', /remove$/).map((c) => c.body)).toEqual([{ delete_file: false }, { delete_file: true }, { delete_file: true, apply: true, token: 'tok-del' }])
    expect(toasts).toContainEqual(['The file in Google Drive could not be deleted: no answer.', 'error'])
  })

  it('shows the plan again when the dataset changed, before anything more is sent', async () => {
    const s = zipped()
    serve(s, () => refused(409, 'changed', 'The dataset changed since the plan: look at it again.'))
    await page(s)
    await click(btn('Remove Google Drive zip'))
    await click(inDialog('Remove it'))
    expect(dialog()!.textContent).toContain('The dataset changed. This is what Remove does now.')
    expect(s.to('POST', /remove$/).map((c) => c.body)).toEqual([{ delete_file: false }, { delete_file: false, apply: true, token: 'tok-keep' }, { delete_file: false }])
  })

  it('shows a refusal of the plan and of the removal', async () => {
    const s = zipped()
    s.on('POST', REMOVE, refused(409, 'in_use', 'A send to vast.ai may still need the zip of elena.'))
    await page(s)
    await click(btn('Remove Google Drive zip'))
    expect(dialog()!.textContent).toContain('A send to vast.ai may still need the zip of elena.')
    expect(inDialog('Remove it')).toBeNull()
    await click(inDialog('Cancel'))
    s.handlers = []
    serve(s, () => refused(409, 'not_connected', 'Google Drive is not connected.'))
    await click(btn('Remove Google Drive zip'))
    await click(inDialog('Remove it'))
    expect(dialog()!.textContent).toContain('Google Drive is not connected.')
    expect(inDialog('Remove it')!.disabled).toBe(false)
  })

  it('cannot delete the file while Drive is not connected, and closes a dataset that leaves the list', async () => {
    const s = new Server()
    s.datasets = [away()]
    s.drive = view({ connected: false, line: OFF_LINE })
    serve(s, () => ok({ id: 'd1', name: 'elena', deleted_file: false, message: 'Removed.', draft_rev: null }), { folder: false })
    await page(s)
    await click(btn('Remove Google Drive zip'))
    expect(dialog()!.textContent).toContain(`The file cannot be deleted now. ${OFF_LINE}`)
    await click(inDialog('Delete the file too'))
    expect(inDialog('Delete the file too')!.getAttribute('aria-checked')).toBe('false')
    await click(inDialog('Remove it'))
    expect(s.to('POST', /remove$/).map((c) => c.body)).toEqual([{ delete_file: false }, { delete_file: false, apply: true, token: 'tok-keep' }])
    expect(onClose).toHaveBeenCalledTimes(1)
  })
})

describe('a dataset whose folder is not on this PC', () => {
  it('has the Drive actions only', async () => {
    const s = new Server()
    s.datasets = [away()]
    await page(s)
    expect(text()).toContain('This dataset is a zip in Google Drive.')
    expect(text()).not.toContain('0 pictures')
    expect(text()).not.toContain('D:/data/elena')
    for (const label of ['Upload', 'Copy from a folder', 'Delete dataset', 'Save again', 'Save to Google Drive']) expect(btn(label)).toBeNull()
    expect(btn('Remove Google Drive zip')).not.toBeNull()
    expect(s.to('GET', /pictures$/)).toHaveLength(0)
  })

  it('has a card that says where it is', async () => {
    const s = new Server()
    s.datasets = [away({ drive: zip({ encrypted: true, missing_password: true }) })]
    await list(s)
    expect(text()).toContain('In Google Drive (1.00 GB). The folder is not on this PC.')
    expect(text()).toContain('This PC does not have the zip\'s password: open it and give it.')
    expect(document.querySelector('a[aria-label="Open elena"]')).not.toBeNull()
  })
})

describe('Delete dataset, with a zip in Google Drive', () => {
  it('says what stays, and stays on the page that is left', async () => {
    const s = new Server()
    s.datasets = [item({ drive: zip(), drive_save: 'same' })]
    s.handlers.push((m, p, b) => {
      if (m !== 'POST' || p !== '/api/v1/datasets/d1/delete') return undefined
      if ((b as { apply: boolean }).apply) { s.datasets = [away()]; return ok({ deleted: true }) }
      return ok({ token: 't', images: 2, why: 'It goes to the Recycle Bin. Its zip stays in Google Drive, and the dataset stays in the list.' })
    })
    await page(s)
    await click(btn('Delete dataset'))
    expect(dialog()!.textContent).toContain('Its zip stays in Google Drive, and the dataset stays in the list.')
    await click(inDialog('Delete dataset'))
    expect(onClose).not.toHaveBeenCalled()
    expect(toasts).toContainEqual(['Deleted the folder of elena. Its zip stays in Google Drive.', 'ok'])
    expect(text()).toContain('This dataset is a zip in Google Drive.')
  })
})

describe('Zip to Google Drive', () => {
  const ZIP = '/api/v1/datasets/drive-zip'
  const started = () => ok({ id: 'd2', job: job({ dataset_id: 'd2', name: 'mia' }) })
  const open = async () => { await click(btn('Zip to Google Drive')) }
  const zipBox = () => document.querySelector<HTMLInputElement>('#dsd-zip')
  const send = () => inDialog('Zip to Google Drive')!

  it('is off on another device and without a connection, with the reason, and absent on an instance', async () => {
    const s = new Server()
    s.settings = { local: false, native_dialog: false }
    await list(s)
    expect(btn('Zip to Google Drive')!.disabled).toBe(true)
    expect(text()).toContain(ZIP_PC_ONLY)
    await act(async () => { root!.unmount() })
    document.body.innerHTML = ''
    forgetLocal(); forgetDriveDataset()
    const off = new Server()
    off.drive = view({ connected: false, line: OFF_LINE })
    await list(off)
    expect(btn('Zip to Google Drive')!.disabled).toBe(true)
    expect(text()).toContain(OFF_LINE)
    await act(async () => { root!.unmount() })
    document.body.innerHTML = ''
    forgetDriveDataset()
    const instance = new Server()
    instance.drive = view({ available: false })
    await list(instance)
    expect(btn('Zip to Google Drive')).toBeNull()
  })

  it('takes a zip from the browser (folders and zips only), names it after the file and sends it once', async () => {
    const s = new Server()
    s.on('POST', '/api/v1/browse/list', ok({ path: 'D:/zips', parent: 'D:/', folders: [{ name: 'old', path: 'D:/zips/old' }], files: [{ name: 'mia.zip', path: 'D:/zips/mia.zip', size: 5 }, { name: 'model.safetensors', path: 'D:/zips/model.safetensors', size: 5 }], error: '', limit: 2000, limited: true, types: ['.safetensors'], all: true, shortcuts: [] }))
    s.on('POST', '/api/v1/browse/choose', ok({ path: 'D:/zips/mia.zip', value: 'D:/zips/mia.zip' }))
    s.on('POST', ZIP, started)
    s.job = job({ dataset_id: 'd2', name: 'mia', text: 'Reading mia.zip...' })
    await list(s)
    await open()
    expect(dialog()!.textContent).toContain(ZIP_READABLE)
    expect(dialog()!.textContent).toContain('Choose a zip file.')
    expect(send().disabled).toBe(true)
    await click(inDialog('Browse'))
    expect(s.to('POST', /browse\/list$/)[0].body).toEqual({ kind: 'file', initial: '', all: true })
    expect(dialog()!.textContent).not.toContain('model.safetensors')
    expect(dialog()!.textContent).toContain('Only the first 2000 entries are listed.')
    await click([...dialog()!.querySelectorAll('button')].find((b) => b.textContent === 'mia.zip'))
    await click(inDialog('Select'))
    expect(zipBox()!.value).toBe('D:/zips/mia.zip')
    expect(field('Name')!.value).toBe('mia')
    await twice(send())
    expect(s.to('POST', /drive-zip$/).map((c) => c.body)).toEqual([{ path: 'D:/zips/mia.zip', name: 'mia' }])
    expect(dialog()).toBeUndefined()
    expect(text()).toContain('Zip to Google Drive: mia: running')
    expect(text()).toContain('Reading mia.zip...')
    s.job = job({ dataset_id: 'd2', name: 'mia', state: 'done', progress: 1, text: '' })
    const before = s.to('GET', /^\/api\/v1\/datasets$/).length
    await advance(1100)
    expect(toasts).toContainEqual(['mia is saved in Google Drive.', 'ok'])
    expect(s.to('GET', /^\/api\/v1\/datasets$/).length).toBeGreaterThan(before)
    await click(btn('Hide Zip to Google Drive: mia'))
    expect(text()).not.toContain('Zip to Google Drive: mia')
  })

  it('shows a taken name at the name and a bad file at the path', async () => {
    const s = new Server()
    let n = 0
    s.on('POST', ZIP, () => (n++ === 0 ? refused(409, 'name', 'There is already a dataset called mia.') : refused(400, 'file', 'Choose a .zip file of this PC.')))
    await list(s)
    await open()
    await type(zipBox(), 'D:/zips/mia.zip')
    await click(send())
    expect(dialog()!.textContent).toContain('There is already a dataset called mia.')
    await type(field('Name'), 'mia two')
    await click(send())
    expect(dialog()!.textContent).toContain('Choose a .zip file of this PC.')
    await type(zipBox(), 'D:/zips/other.zip')
    expect(field('Name')!.value).toBe('mia two')
  })

  it('asks again for a password that did not fit, keeping the file and the name', async () => {
    const s = new Server()
    s.on('POST', ZIP, started)
    s.job = job({ dataset_id: 'd2', name: 'mia', state: 'failed', error: 'The zip is password-protected: enter its password.', error_kind: 'password', text: '' })
    await list(s)
    await open()
    await type(zipBox(), 'D:/zips/mia.zip')
    await click(send())
    await advance(50)
    expect(dialog()!.textContent).toContain('The zip is password-protected: enter its password.')
    expect(zipBox()!.value).toBe('D:/zips/mia.zip')
    expect(field('Name')!.value).toBe('mia')
    await click(inDialog('Cancel'))
    await click(btn('Type the password again'))
    s.job = job({ dataset_id: 'd2', name: 'mia', id: 'j2' })
    s.handlers = []
    s.on('POST', ZIP, ok({ id: 'd2', job: s.job }))
    await type(field('Password (only if the zip has one)'), 'right')
    await click(send())
    expect(s.to('POST', /drive-zip$/).map((c) => c.body)).toEqual([{ path: 'D:/zips/mia.zip', name: 'mia' }, { path: 'D:/zips/mia.zip', name: 'mia', password: 'right' }])
    expect(text()).toContain('Zip to Google Drive: mia: running')
    expect(text()).not.toContain('right')
  })

  it('shows a zip that was started before the page was loaded, and cancels it', async () => {
    const s = new Server()
    s.drive = view({ jobs: [job({ dataset_id: 'd9', name: 'noor' })] })
    s.job = job({ dataset_id: 'd9', name: 'noor' })
    await list(s)
    expect(text()).toContain('Zip to Google Drive: noor: running')
    await click(btn('Cancel'))
    expect(s.to('POST', /\/datasets\/jobs\/j1\/cancel$/)).toHaveLength(1)
  })

  it('names a dataset after its zip file', () => {
    expect(zipName('D:\\zips\\My set.ZIP')).toBe('My set')
    expect(zipName('a/b/c.zip')).toBe('c')
  })
})
