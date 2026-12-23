// @vitest-environment happy-dom
// Parity release 4.105.0, slices B, H, I: the Hugging Face sign-in and buckets in the Send dialog, the GPUs page's key text,
// and "Open the instance's WebUI" on the instance cards.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { LOCAL_REASON, openInstanceWebui, webuiGate, WEBUI_NO_TOKEN, WEBUI_NOT_RUNNING, type TabLike, type VastInstance, type WebuiLink } from './gpusModel'
import { bucketCheckText, bucketValid, hfSignInNote, initialChoice, sendBlocked, type SendPreview } from './sendModel'
import { pressKeys } from './useGpus'

const acct = { data: { available: true, local: true, key: false, intents: [] } as Record<string, unknown>, loaded: true, missing: false, reload: () => undefined }
vi.mock('./trainData', () => ({
  draftStore: { settle: async () => true, current: () => ({ id: 'd1', rev: 7 }), load: async () => undefined, getSnapshot: () => ({ unsent: {} }) }
}))
vi.mock('./TrainConfigMenu', () => ({ ConfigMenu: () => null }))
vi.mock('./store', async (orig) => ({ ...(await orig<typeof import('./store')>()), useSnapshot: () => ({ state: {} }) }))
const live = vi.hoisted(() => ({ gpus: null as unknown }))
vi.mock('./useRuns', () => ({ useGpus: () => live.gpus, useRunStatus: () => ({ data: null }) }))
vi.mock('./GpusRent', () => ({ IntentsBar: () => null, RentPanel: () => null, OfferRow: () => null }))
vi.mock('./GpusMore', () => ({ AutomationPanel: () => null, SpendPanel: () => null }))
vi.mock('./GpusInstances', async (orig) => ({ ...(await orig<typeof import('./GpusInstances')>()), InstancesPanel: () => null }))
vi.mock('./useGpus', async (orig) => ({
  ...(await orig<typeof import('./useGpus')>()), useAccount: () => acct, useCreditTopic: () => null, refreshAccount: async () => undefined
}))
import { SendDialog } from './SendDialog'
import { GpusPage } from './GpusPage'
import { InstanceCard } from './GpusInstances'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true
const json = (status: number, body: unknown) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })

const SECRET = 'hf_' + 'abcdefghijklmnop0123456789'
const instance = (over: Partial<VastInstance> = {}): VastInstance => ({
  id: 4242, label: 'rig', status: 'running', gpu_name: 'RTX 5090', num_gpus: 1, dph_total: 0.45, per_hour: 0.45, billing: true, ours: true, machine_id: 777, up: true, stopped: false,
  on_account: true, in_fleet: true, mark: '', stopping: false, send: null, update_job: null, fleet: null,
  actions: { stop: true, start: false, destroy: true, reboot: true, update: true, remove_from_fleet: true, favorite: true, ignore: true }, local_only: ['start', 'destroy'], ...over
})
const target = (o: Record<string, unknown> = {}) => ({
  id: 11, gpu_name: 'RTX 5090', num_gpus: 1, gpu_ram_mb: 32000, per_hour: 0.5, dph_total: 0.5, storage_per_hour: 0, status: 'running', label: 'a', ours: true, is_rulz: true,
  free_gb: 100, version: '4.100.0', job: null, waiting: 0, sends: 0, selectable: true, needs_start: false, why: '', route: '/sends', ...o
})
const modelFile = { key: 'f0', name: 'm.safetensors', path: 'C:/m', keys: null, bytes: 5, kind: 'file', standard: null, source: null, options: [{ key: 'upload', label: 'Upload' }, { key: 'bucket', label: 'Bucket' }], default: 'bucket' }
const preview = (o: Partial<SendPreview> = {}): SendPreview => ({
  preview: 'pv1', expires_in: 600, job: 'my-lora', uploads_hash: 'h1', needs_confirm: false, datasets: [], files: [modelFile as never], changes: [], blockers: [], notes: [],
  datasets_upload_bytes: 0, datasets_disk_bytes: 0, files_bytes: 5, link_bytes: 0, warnings: [], zip_notes: [], gpus: null, target: target() as never, upload_text: '', assumed_mbps: 50,
  after: { options: [{ key: 'stop', label: 'Stop it', available: true, why: '' }, { key: 'leave', label: 'Leave it', available: true, why: '' }], default: 'stop', idle_minutes: 60, note: '' },
  cost: { per_hour: 0.5, disk_per_hour: 0, adds_per_hour: 0.5, credit: 10, burn_per_hour: 0, hours_now: null, hours_after: 20, run_hours: null, run_cost: null, note: '' },
  bucket: { default: '', signed_in: false }, update: { version_here: '4.100.0' }, can_send: true, local: true, ...o
})

beforeEach(() => { pressKeys['held'].clear() })

describe('bucket model', () => {
  it('owner/name only, as the server reads it', () => {
    expect(bucketValid('me/models')).toBe(true)
    expect(bucketValid(' me/models ')).toBe(true)
    for (const bad of ['', 'me', 'me/', '/m', 'me/a/b', 'me/ m', '-me/m', 'me/' + 'x'.repeat(97)]) expect(bucketValid(bad), bad).toBe(false)
  })
  it('a bucket that is named but not valid blocks the send with its own words', () => {
    const p = preview()
    const c = { ...initialChoice(p), bucket: 'nobucket', bucketConfirmed: true }
    expect(sendBlocked(p, c, true, null)).toBe('A bucket is named owner/name.')
    expect(sendBlocked(p, { ...c, bucket: 'me/models' }, true, null)).toBe('')
  })
  it('says what a check came to: private, public (warned), missing (can be created), unknown', () => {
    const base = { bucket: 'me/b', exists: true, private: true, saved_default: false, error: null, warning: null }
    expect(bucketCheckText(base)).toEqual({ text: 'Using me/b.', tone: 'ok', canCreate: false })
    expect(bucketCheckText({ ...base, saved_default: true }).text).toContain('Saved as your default bucket.')
    const pub = bucketCheckText({ ...base, private: false, warning: 'It is a public bucket: anyone with the link can download your model files.' })
    expect(pub.tone).toBe('warn')
    expect(pub.text).toContain('public bucket')
    expect(bucketCheckText({ ...base, exists: false, private: null })).toEqual({ text: 'me/b does not exist yet.', tone: 'warn', canCreate: true })
    expect(bucketCheckText({ ...base, exists: false, error: 'Hugging Face could not tell if it exists.' })).toMatchObject({ tone: 'err', canCreate: false })
  })
  it('the sign-in sentence: nothing while unknown or signed in; the PC rule elsewhere', () => {
    expect(hfSignInNote(null, true)).toBe('')
    expect(hfSignInNote(true, true)).toBe('')
    expect(hfSignInNote(false, true)).toContain('Paste an access token')
    expect(hfSignInNote(false, false)).toContain('needs a browser on this PC')
  })
})

describe('Send dialog: the bucket box', () => {
  let host: HTMLDivElement
  let root: Root
  beforeEach(() => { host = document.createElement('div'); document.body.appendChild(host); root = createRoot(host) })
  afterEach(() => { act(() => root.unmount()); host.remove(); vi.unstubAllGlobals() })
  const flush = () => act(async () => { await new Promise((r) => setTimeout(r, 20)) })
  const click = (el: Element | null) => act(() => { (el as HTMLElement).dispatchEvent(new MouseEvent('click', { bubbles: true })) })
  const btn = (label: string) => [...document.querySelectorAll('button')].find((b) => b.textContent?.includes(label)) as HTMLButtonElement | undefined
  const type = (el: HTMLInputElement, value: string) => act(() => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(el, value)
    el.dispatchEvent(new Event('input', { bubbles: true }))
  })

  interface Server { signed: boolean; local: boolean; calls: { method: string; url: string; body: Record<string, unknown> | null }[]; exists: Record<string, boolean | 'public'>; loginFails: boolean }
  const serve = (s: Server) => vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const body = init?.body ? JSON.parse(String(init.body)) : null
    const method = init?.method ?? 'GET'
    s.calls.push({ method, url, body })
    if (url.endsWith('/sends/targets')) return json(200, { local: s.local, key: true, instances: [target()], rent: { available: false, why: '', offers_route: '', mode: 'fit', route: '' }, version_here: null })
    if (url.endsWith('/sends/preview')) return json(200, preview())
    if (url.includes('/sends/hf/state')) {
      return json(200, { signed_in: s.signed, default: null, local: s.local, error: null, buckets: s.signed ? [{ id: 'me/models', private: true }, { id: 'me/open', private: false }] : [] })
    }
    if (url.endsWith('/sends/hf/login')) {
      if (s.loginFails) return json(409, { error: 'hf', message: 'Hugging Face did not accept that token.' })
      s.signed = true
      return json(200, { signed_in: true, user: 'me' })
    }
    if (url.endsWith('/sends/hf/bucket')) {
      const e = s.exists[String(body.bucket)] ?? false
      return json(200, { bucket: body.bucket, exists: !!e, private: e === 'public' ? false : e ? true : null, saved_default: !!e && body.save_default === true, error: null, warning: e === 'public' ? 'It is a public bucket: anyone with the link can download your model files.' : null })
    }
    if (url.endsWith('/sends/hf/buckets')) { s.exists[String(body.bucket)] = true; return json(200, { bucket: body.bucket, created: true, private: true, message: 'Created.' }) }
    return json(404, { error: 'nf', message: 'nf' })
  }))
  const open = async (s: Server) => {
    serve(s)
    await act(async () => { root.render(createElement(SendDialog, { onClose: () => undefined })) })
    await flush()
    await click(document.querySelector('[data-instance="11"] button'))
    await flush()
  }
  const fresh = (o: Partial<Server> = {}): Server => ({ signed: false, local: true, calls: [], exists: {}, loginFails: false, ...o })

  it('signs in with a typed token: the box is cleared at once, the token goes only in the login body and is never shown', async () => {
    const s = fresh()
    await open(s)
    expect(document.querySelector('[data-hf="sign-in"]')).not.toBeNull()
    expect(document.body.textContent).toContain('Not signed in to Hugging Face')
    expect(document.body.textContent).not.toContain('only from the classic Send dialog')
    const box = document.querySelector('input[aria-label="Hugging Face access token"]') as HTMLInputElement
    expect(box.type).toBe('password')
    expect(btn('Sign in')!.disabled).toBe(true)
    await type(box, SECRET)
    await click(btn('Sign in')!)
    await flush()
    const login = s.calls.filter((c) => c.url.endsWith('/hf/login'))
    expect(login).toHaveLength(1)
    expect(login[0].body).toEqual({ token: SECRET })
    expect(s.calls.filter((c) => c.url.includes('hf/state')).length).toBeGreaterThanOrEqual(2) // asked again after the sign-in
    expect(document.querySelector('[data-hf="sign-in"]')).toBeNull()
    expect(document.querySelector('[data-hf="signed-in"]')).not.toBeNull()
    expect(document.body.innerHTML).not.toContain(SECRET)
    expect((document.querySelector('select[aria-label="Your Hugging Face buckets"]') as HTMLSelectElement).options.length).toBe(3)
  })

  it('a refused token says so, clears the box and stays on the sign-in', async () => {
    const s = fresh({ loginFails: true })
    await open(s)
    await type(document.querySelector('input[aria-label="Hugging Face access token"]') as HTMLInputElement, SECRET)
    await click(btn('Sign in')!)
    await flush()
    expect(document.body.textContent).toContain('Hugging Face did not accept that token.')
    expect((document.querySelector('input[aria-label="Hugging Face access token"]') as HTMLInputElement).value).toBe('')
    expect(document.body.innerHTML).not.toContain(SECRET)
  })

  it('on another device there is no token box: the reason and the Settings link instead', async () => {
    const s = fresh({ local: false })
    await open(s)
    expect(document.querySelector('input[aria-label="Hugging Face access token"]')).toBeNull()
    expect(document.body.textContent).toContain('needs a browser on this PC')
    const link = document.querySelector('[data-hf="sign-in"] a') as HTMLAnchorElement
    expect(link.getAttribute('href')).toBe('/app/settings')
    expect(link.target).toBe('_blank')
    expect(link.rel).toContain('noopener')
  })

  it('picks one of your buckets, checks it and saves it as the default; a public bucket is warned about; the right-bucket confirm stays', async () => {
    const s = fresh({ signed: true, exists: { 'me/models': true, 'me/open': 'public' } })
    await open(s)
    const pick = document.querySelector('select[aria-label="Your Hugging Face buckets"]') as HTMLSelectElement
    await act(async () => { pick.value = 'me/open'; pick.dispatchEvent(new Event('change', { bubbles: true })) })
    expect((document.querySelector('.sd-bucket input.rz-input:not([type=password])') as HTMLInputElement).value).toBe('me/open')
    await click(btn('Use this bucket')!)
    await flush()
    const check = s.calls.filter((c) => c.url.endsWith('/hf/bucket'))
    expect(check[0].body).toEqual({ bucket: 'me/open', save_default: true }) // no default saved yet: saving is on
    expect(document.querySelector('[data-bucket-note="warn"]')!.textContent).toContain('public bucket')
    expect(btn('Send')!.disabled).toBe(true) // still needs the right-bucket confirmation
    expect(document.body.textContent).toContain('This is the bucket to use. The send checks it again.')
    expect(document.querySelector('.sd-bucket .sd-confirm [role="checkbox"]')).not.toBeNull()
    await act(async () => { pick.value = 'me/models'; pick.dispatchEvent(new Event('change', { bubbles: true })) })
    expect(document.querySelector('[data-bucket-note]')).toBeNull() // a new bucket forgets the old check
    await click(document.querySelector('.sd-bucket .sd-after [role="checkbox"]'))
    await click(btn('Use this bucket')!)
    await flush()
    expect(s.calls.filter((c) => c.url.endsWith('/hf/bucket'))[1].body).toEqual({ bucket: 'me/models', save_default: false })
    expect(document.querySelector('[data-bucket-note="ok"]')!.textContent).toBe('Using me/models.')
    await click(document.querySelector('.sd-bucket .sd-confirm [role="checkbox"]'))
    expect(btn('Send')!.disabled).toBe(false)
  })

  it('a bucket that does not exist can be created, private, from this PC; then it is checked again', async () => {
    const s = fresh({ signed: true })
    await open(s)
    await type(document.querySelector('.sd-bucket input.rz-input:not([type=password])') as HTMLInputElement, 'me/new')
    await click(btn('Use this bucket')!)
    await flush()
    expect(document.querySelector('[data-bucket-note="warn"]')!.textContent).toBe('me/new does not exist yet.')
    await click(btn('Create it (private)')!)
    await flush()
    const made = s.calls.filter((c) => c.url.endsWith('/hf/buckets'))
    expect(made).toHaveLength(1)
    expect(made[0].body).toEqual({ bucket: 'me/new', confirm: true })
    expect(s.calls.filter((c) => c.url.endsWith('/hf/bucket')).length).toBe(2)
    expect(document.querySelector('[data-bucket-note="ok"]')!.textContent).toContain('Using me/new.')
    expect(btn('Create it (private)')).toBeUndefined()
  })

  it('on another device a missing bucket cannot be created from here', async () => {
    const s = fresh({ signed: true, local: false })
    await open(s)
    await type(document.querySelector('.sd-bucket input.rz-input:not([type=password])') as HTMLInputElement, 'me/new')
    await click(btn('Use this bucket')!)
    await flush()
    expect(btn('Create it (private)')).toBeUndefined()
    expect(s.calls.some((c) => c.url.endsWith('/hf/buckets'))).toBe(false)
  })
})

describe('GPUs page: no vast.ai key', () => {
  it('points to Settings, Keys on this PC', () => {
    acct.data = { available: true, local: true, key: false, intents: [] }
    const html = renderToStaticMarkup(createElement(GpusPage))
    expect(html).toContain('This PC has no vast.ai key yet.')
    expect(html).toContain('href="/app/settings"')
    expect(html).toContain('Settings, Keys')
    expect(html).not.toContain('classic UI first')
    expect(html).not.toContain('never takes or shows keys')
  })
  it('says it needs a browser on this PC on another device', () => {
    acct.data = { available: true, local: false, key: false, intents: [] }
    const html = renderToStaticMarkup(createElement(GpusPage))
    expect(html).toContain('needs a browser on this PC')
    expect(html).toContain('href="/app/settings"')
  })
  it('shows nothing when the key is there', () => {
    acct.data = { available: true, local: true, key: true, intents: [] }
    expect(renderToStaticMarkup(createElement(GpusPage))).not.toContain('no vast.ai key')
  })
  it('has no leftover Back to the classic UI button, and does not repeat the GPU rows the bar shows', () => {
    acct.data = { available: true, local: true, key: true, intents: [] }
    const html = renderToStaticMarkup(createElement(GpusPage))
    expect(html).not.toContain('classic UI')
    expect(html).not.toContain('gp-gpu')
    expect(html).toContain('This PC')
  })
  it('keeps the reading and no-GPU states in the card while the bar has nothing to show, and points to the bar otherwise', () => {
    acct.data = { available: true, local: true, key: true, intents: [] }
    try {
      live.gpus = null
      let html = renderToStaticMarkup(createElement(GpusPage))
      expect(html).toContain('Reading the GPUs.')
      expect(html).not.toContain('are in the left rail')
      live.gpus = { gpus: [] }
      html = renderToStaticMarkup(createElement(GpusPage))
      expect(html).toContain('No GPU was found.')
      expect(html).not.toContain('are in the left rail')
      live.gpus = { gpus: [{ index: 0, name: 'RTX 5090', vram_used: 1024, vram_total: 32768, load: 5 }], ram: { used: 1, total: 32 } }
      html = renderToStaticMarkup(createElement(GpusPage))
      expect(html).toContain('are in the left rail (under the top bar on a phone)')
      expect(html).not.toContain('Reading the GPUs')
      expect(html).not.toContain('No GPU was found')
    } finally {
      live.gpus = null
    }
  })
})

describe("Open the instance's WebUI", () => {
  const tab = (): TabLike & { urls: string[]; closedNow: boolean } => {
    const t = { closed: false, opener: 'page', urls: [] as string[], closedNow: false, location: { replace: (u: string) => { t.urls.push(u) } }, close: () => { t.closed = true; t.closedNow = true } }
    return t
  }
  const link = (o: Partial<WebuiLink> = {}): WebuiLink => ({ instance: 4242, url: 'https://1.2.3.4:5000/?token=x', signed_in: true, https: true, webui_running: true, ...o })

  it('is shown for a running Fleet instance only, and greyed with the reason on another device', () => {
    expect(webuiGate(instance(), true)).toEqual({ show: true, disabled: false, reason: '' })
    expect(webuiGate(instance(), false)).toEqual({ show: true, disabled: true, reason: LOCAL_REASON })
    for (const o of [{ in_fleet: false }, { up: false }, { stopped: true }, { stopping: true }, { placeholder: true }]) expect(webuiGate(instance(o), true).show, JSON.stringify(o)).toBe(false)
  })

  it('opens a blank tab at the press, cuts its opener, then points it at the address the server gave', async () => {
    const t = tab()
    const opened: string[][] = []
    const r = await openInstanceWebui(4242, async () => link(), (u, target, f) => { opened.push([u, target, f ?? '']); return t })
    expect(r).toEqual({ ok: true, notes: [] })
    expect(opened).toEqual([['', '_blank', '']])
    expect(t.opener).toBeNull()
    expect(t.urls).toEqual(['https://1.2.3.4:5000/?token=x'])
  })

  it('closes the blank tab and says why when the instance gave no address', async () => {
    const t = tab()
    const r = await openInstanceWebui(4242, async () => { throw Object.assign(new Error('Instance 4242 did not say where its WebUI is.'), { status: 409 }) }, () => t)
    expect(r).toEqual({ ok: false, text: 'Instance 4242 did not say where its WebUI is.' })
    expect(t.closedNow).toBe(true)
    expect(t.urls).toEqual([])
  })

  it('says the same words as the classic page for a WebUI that is not running or an address without its portal token', async () => {
    const down = await openInstanceWebui(4242, async () => link({ webui_running: false }), () => tab())
    expect(down).toEqual({ ok: true, notes: [WEBUI_NOT_RUNNING(4242)] })
    const bare = await openInstanceWebui(4242, async () => link({ signed_in: false }), () => tab())
    expect(bare).toEqual({ ok: true, notes: [WEBUI_NO_TOKEN] })
  })

  it('opens a new tab with no opener when the blank one was blocked', async () => {
    const opened: string[][] = []
    const r = await openInstanceWebui(4242, async () => link(), (u, t, f) => { opened.push([u, t, f ?? '']); return null })
    expect(r.ok).toBe(true)
    expect(opened[1]).toEqual(['https://1.2.3.4:5000/?token=x', '_blank', 'noopener,noreferrer'])
  })

  it('the card has the button, greyed with the reason elsewhere, and never prints an address', () => {
    const here = renderToStaticMarkup(createElement(InstanceCard, { inst: instance(), topic: null, local: true, render: null, onPick: () => undefined }))
    expect(here).toContain("Open the instance&#x27;s WebUI")
    expect(here).toContain('data-webui="4242"')
    expect(here).not.toContain('token=')
    const away = renderToStaticMarkup(createElement(InstanceCard, { inst: instance(), topic: null, local: false, render: null, onPick: () => undefined }))
    expect(away).toMatch(/<button[^>]*data-webui="4242"[^>]*disabled=""|<button[^>]*disabled=""[^>]*data-webui="4242"/)
    expect(away).toContain(LOCAL_REASON)
    const stopped = renderToStaticMarkup(createElement(InstanceCard, { inst: instance({ stopped: true, up: false }), topic: null, local: true, render: null, onPick: () => undefined }))
    expect(stopped).not.toContain('data-webui')
  })
})
