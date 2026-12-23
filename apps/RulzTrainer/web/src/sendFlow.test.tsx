// @vitest-environment happy-dom
// Phase 6 slice S4: Send to vast.ai. The model (target gating, uploads confirm, body, start key reuse, polling) and the
// real dialog against a stubbed server.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { LOCAL_REASON } from './gpusModel'
import { pressKeys } from './useGpus'
import {
  initialChoice, instanceGate, pollDelay, postSend, sendBlocked, sendBody, sendResult, sendRoute, type Send, type SendPreview, type SendTargetInstance
} from './sendModel'

const store = { settleOk: true, unsent: {} as Record<string, string> }
vi.mock('./trainData', () => ({
  draftStore: { settle: async () => store.settleOk, current: () => ({ id: 'd1', rev: 7 }), load: async () => undefined, getSnapshot: () => ({ unsent: store.unsent }) }
}))
vi.mock('./TrainConfigMenu', () => ({ ConfigMenu: () => null }))
import { SendDialog } from './SendDialog'
import { Buttons, sendGate, type Gate, type Actions } from './TrainSummary'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true
const json = (status: number, body: unknown) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })

const inst = (o: Partial<SendTargetInstance> = {}): SendTargetInstance => ({
  id: 11, gpu_name: 'RTX 5090', num_gpus: 1, gpu_ram_mb: 32000, per_hour: 0.5, dph_total: 0.5, storage_per_hour: 0, status: 'running', label: 'a', ours: true, is_rulz: true,
  free_gb: 100, version: '4.100.0', job: null, waiting: 0, sends: 0, selectable: true, needs_start: false, why: '', route: '/sends', ...o
})
const preview = (o: Partial<SendPreview> = {}): SendPreview => ({
  preview: 'pv1', expires_in: 600, job: 'my-lora', uploads_hash: 'h1', needs_confirm: true, datasets: [], files: [], changes: [], blockers: [], notes: [],
  datasets_upload_bytes: 1000, datasets_disk_bytes: 1000, files_bytes: 0, link_bytes: 0, warnings: [], zip_notes: [], gpus: null, target: inst(), upload_text: 'About 1 KB goes up.', assumed_mbps: 50,
  after: { options: [{ key: 'stop', label: 'Stop it', available: true, why: '' }, { key: 'destroy', label: 'Destroy it', available: false, why: 'Not rented by this app.' }, { key: 'leave', label: 'Leave it', available: true, why: '' }], default: 'stop', idle_minutes: 60, note: '' },
  cost: { per_hour: 0.5, disk_per_hour: 0, adds_per_hour: 0.5, credit: 10, burn_per_hour: 0, hours_now: null, hours_after: 20, run_hours: null, run_cost: null, note: '' },
  bucket: { default: 'mine/bucket', signed_in: true }, update: { version_here: '4.100.0' }, can_send: true, local: true, ...o
})

beforeEach(() => { pressKeys['held'].clear(); store.settleOk = true; store.unsent = {} })

describe('send model', () => {
  it('a stopped instance is greyed on another device; a running one is not', () => {
    expect(instanceGate(inst({ needs_start: true, status: 'exited' }), false)).toEqual({ disabled: true, reason: LOCAL_REASON })
    expect(instanceGate(inst({ needs_start: true }), true).disabled).toBe(false)
    expect(instanceGate(inst(), false).disabled).toBe(false)
    expect(instanceGate(inst({ selectable: false, why: 'Busy.' }), true)).toEqual({ disabled: true, reason: 'Busy.' })
  })
  it('routes: running -> /sends, stopped -> /sends/start with shown, rent -> /sends/rent with price', () => {
    const p = preview()
    expect(sendRoute(p).path).toBe('/api/v1/sends')
    const stopped = preview({ target: inst({ needs_start: true, status: 'exited' }) })
    expect(sendRoute(stopped).path).toBe('/api/v1/sends/start')
    expect(sendBody(stopped, initialChoice(stopped), 'k12345678').shown).toEqual({ status: 'exited', dph_total: 0.5 })
    const rent = preview({ target: { kind: 'rent', offer: { id: 9 }, bid: null, price_per_hour: 0.77, disk_gb: 80, can_send: true, why: '', route: '/sends/rent' } })
    expect(sendRoute(rent).path).toBe('/api/v1/sends/rent')
    const b = sendBody(rent, initialChoice(rent), 'k12345678')
    expect(b.price).toBe(0.77)
    expect(b.target).toEqual({ kind: 'rent', offer_id: 9 })
  })
  it('uploads must be confirmed; a bucket choice needs a confirmed bucket; destroy needs availability', () => {
    const p = preview({ files: [{ key: 'f0', name: 'm.safetensors', path: 'C:/m', keys: null, bytes: 5, kind: 'file', standard: null, source: null, options: [{ key: 'upload', label: 'Upload' }, { key: 'bucket', label: 'Bucket' }], default: null }] })
    const c = initialChoice(p)
    expect(sendBlocked(p, c, true, null)).toMatch(/Choose how m.safetensors/)
    c.choices.f0 = 'bucket'
    expect(sendBlocked(p, c, true, null)).toMatch(/Confirm the Hugging Face bucket/)
    c.bucketConfirmed = true
    expect(sendBlocked(p, c, true, null)).toMatch(/Confirm the uploads: tick "Upload these files" under Uploads/)
    c.confirmUploads = true
    expect(sendBlocked(p, c, true, null)).toBe('')
    expect(sendBody(p, c, 'k12345678')).toMatchObject({ confirm_uploads: true, uploads_hash: 'h1', bucket: 'mine/bucket', bucket_confirmed: true, choices: { f0: 'bucket' } })
    c.after = 'destroy'
    expect(sendBlocked(p, c, true, null)).toMatch(/Not rented/)
  })
  it('local-only routes are blocked from another device with the shared reason', () => {
    const stopped = preview({ target: inst({ needs_start: true }) })
    const c = { ...initialChoice(stopped), confirmUploads: true }
    expect(sendBlocked(stopped, c, false, null)).toBe(LOCAL_REASON)
    expect(sendBlocked(preview(), { ...initialChoice(preview()), confirmUploads: true }, false, null)).toBe('')
  })
  it('the same press after no answer reuses its start key; a changed choice or a clear answer takes a new one', async () => {
    const keys: string[] = []
    let n = 0
    vi.stubGlobal('fetch', vi.fn(async (_u: string, init: RequestInit) => {
      keys.push(JSON.parse(String(init.body)).start_key)
      n += 1
      if (n === 1) throw new TypeError('network')
      return json(200, { state: 'sent', send: null, message: 'ok' })
    }))
    const p = preview()
    const c = { ...initialChoice(p), confirmUploads: true }
    const r1 = await postSend(p, c)
    expect(r1.outcome).toBe('no_answer')
    const r2 = await postSend(p, c)
    expect(r2.outcome).toBe('done')
    expect(keys[1]).toBe(keys[0])
    await postSend(p, c)
    expect(keys[2]).not.toBe(keys[0])
  })
  it('uncertain and unknown answers are final and never resent', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => json(409, { state: 'uncertain', code: 'uncertain', message: 'x', send: { id: 's1' } })))
    const r = sendResult(await postSend(preview(), { ...initialChoice(preview()), confirmUploads: true }))
    expect(r.kind).toBe('uncertain')
    vi.stubGlobal('fetch', vi.fn(async () => json(502, { state: 'unknown', code: 'unknown', message: 'x' })))
    expect(sendResult(await postSend(preview(), { ...initialChoice(preview()), confirmUploads: true, after: 'leave' })).kind).toBe('unknown')
  })
  it('polling runs only while a send is active and the page is shown', () => {
    const s = (state: Send['state']) => ({ state }) as Send
    expect(pollDelay([s('going')], false)).toBe(2000)
    expect(pollDelay([s('running')], false)).toBe(2000)
    expect(pollDelay([s('done')], false)).toBeNull()
    expect(pollDelay([], false)).toBeNull()
    expect(pollDelay([s('going')], true)).toBeNull()
  })
})

describe('send dialog', () => {
  let host: HTMLDivElement
  let root: Root
  beforeEach(() => { host = document.createElement('div'); document.body.appendChild(host); root = createRoot(host) })
  afterEach(() => { act(() => root.unmount()); host.remove(); vi.unstubAllGlobals() })
  const flush = () => act(async () => { await new Promise((r) => setTimeout(r, 20)) })
  const click = (sel: string) => act(() => { (document.querySelector(sel) as HTMLElement).dispatchEvent(new MouseEvent('click', { bubbles: true })) })
  const btn = (label: string) => [...document.querySelectorAll('button')].find((b) => b.textContent?.includes(label)) as HTMLButtonElement | undefined

  it('picks an instance, previews, needs the upload confirm, then sends with the start key', async () => {
    const posts: { url: string; body: Record<string, unknown> }[] = []
    vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
      if (url.endsWith('/sends/targets')) return json(200, { local: true, key: true, instances: [inst()], rent: { available: true, why: '', offers_route: '', mode: 'fit', route: '' }, version_here: '4.100.0' })
      if (url.endsWith('/sends/preview')) { posts.push({ url, body: JSON.parse(String(init?.body)) }); return json(200, preview()) }
      if (url.endsWith('/api/v1/sends')) { posts.push({ url, body: JSON.parse(String(init?.body)) }); return json(200, { state: 'sent', send: null, message: 'Sent it.' }) }
      if (url.includes('/sends?active')) return json(200, { available: true, local: true, runs_here: true, sends: [] })
      return json(404, { code: 'nf', message: 'nf' })
    }))
    await act(async () => { root.render(createElement(SendDialog, { onClose: () => undefined })) })
    await flush()
    expect(document.body.textContent).toContain('RTX 5090')
    await click('[data-instance="11"] button')
    await flush()
    expect(posts[0].body).toMatchObject({ id: 'd1', rev: 7, target: { kind: 'instance', id: 11 } })
    expect(btn('Send')!.disabled).toBe(true)
    await click('[data-confirm="uploads"] [role="checkbox"]')
    expect(btn('Send')!.disabled).toBe(false)
    await act(async () => { btn('Send')!.dispatchEvent(new MouseEvent('click', { bubbles: true })) })
    await flush()
    expect(posts[1].url).toBe('/api/v1/sends')
    expect(posts[1].body).toMatchObject({ confirm: true, confirm_uploads: true, uploads_hash: 'h1', preview: 'pv1', after: 'stop' })
    expect(String(posts[1].body.start_key)).toMatch(/^[A-Za-z0-9_-]{8,80}$/)
    expect(document.body.textContent).toContain('Sent it.')
  })

  it('a plan that changed since it was read is read again, and the refusal stays on the page', async () => {
    let previews = 0
    vi.stubGlobal('fetch', vi.fn(async (url: string) => {
      if (url.endsWith('/sends/targets')) return json(200, { local: true, key: true, instances: [inst()], rent: { available: true, why: '', offers_route: '', mode: 'fit', route: '' }, version_here: '4.100.0' })
      if (url.endsWith('/sends/preview')) { previews += 1; return json(200, preview()) }
      if (url.endsWith('/api/v1/sends')) return json(409, { error: 'changed', message: 'A dataset changed since the preview.' })
      return json(404, { code: 'nf', message: 'nf' })
    }))
    await act(async () => { root.render(createElement(SendDialog, { onClose: () => undefined })) })
    await flush()
    await click('[data-instance="11"] button')
    await flush()
    await click('[data-confirm="uploads"] [role="checkbox"]')
    await act(async () => { btn('Send')!.dispatchEvent(new MouseEvent('click', { bubbles: true })) })
    await flush()
    expect(previews).toBe(2)
    expect(document.querySelector('.sd-err')?.textContent).toBe('A dataset changed since the preview. Look at the plan again before sending.')
  })

  it('does not preview when a change could not be saved or an editor holds unsent text', async () => {
    const previews: string[] = []
    vi.stubGlobal('fetch', vi.fn(async (url: string) => {
      if (url.endsWith('/sends/targets')) return json(200, { local: true, key: true, instances: [inst()], rent: { available: true, why: '', offers_route: '', mode: 'fit', route: '' }, version_here: null })
      if (url.endsWith('/sends/preview')) { previews.push(url); return json(200, preview()) }
      return json(404, { code: 'nf', message: 'nf' })
    }))
    await act(async () => { root.render(createElement(SendDialog, { onClose: () => undefined })) })
    await flush()
    store.settleOk = false
    await click('[data-instance="11"] button')
    await flush()
    expect(previews.length).toBe(0)
    expect(document.body.textContent).toContain('could not be sent')
    store.settleOk = true
    store.unsent = { lr: 'Learning rate' }
    await click('[data-instance="11"] button')
    await flush()
    expect(previews.length).toBe(0)
    expect(document.body.textContent).toContain('Fix Learning rate first')
  })

  it('greys a stopped instance and Rent on another device', async () => {
    vi.stubGlobal('fetch', vi.fn(async (url: string) => {
      if (url.endsWith('/sends/targets')) return json(200, { local: false, key: true, instances: [inst({ id: 12, needs_start: true, status: 'exited' })], rent: { available: false, why: '', offers_route: '', mode: 'fit', route: '' }, version_here: null })
      return json(404, { code: 'nf', message: 'nf' })
    }))
    await act(async () => { root.render(createElement(SendDialog, { onClose: () => undefined })) })
    await flush()
    expect((document.querySelector('[data-instance="12"] button') as HTMLButtonElement).disabled).toBe(true)
    expect(document.body.textContent).toContain(LOCAL_REASON)
    expect(btn('Find offers')!.disabled).toBe(true)
  })
})

describe('Send button gate', () => {
  it('is independent of Start: on while Start is blocked by this PC, off for no draft or a seeds set', () => {
    expect(sendGate({ id: 'd1', run_as: { mode: 'one' } }).can).toBe(true)
    expect(sendGate(null).can).toBe(false)
    expect(sendGate({ id: 'd1' }, 'Fix Learning rate first')).toEqual({ can: false, why: 'Fix Learning rate first' })
    expect(sendGate({ id: 'd1', run_as: { mode: 'seeds' } }).can).toBe(false)
  })
  it('the real buttons: Start off for a running LoRA test, Send to vast.ai still on', () => {
    const host = document.createElement('div')
    document.body.appendChild(host)
    const root = createRoot(host)
    const g: Gate = { startCan: false, startWhy: 'LoRA test is running and uses the GPUs', queueCan: false, queueWhy: 'x', issues: [] }
    const a = { busy: null, refusal: null, start: () => undefined, queue: () => undefined, clear: () => undefined } as Actions
    act(() => root.render(createElement(Buttons, { g, a, send: sendGate({ id: 'd1' }) })))
    const b = (t: string) => [...host.querySelectorAll('button')].find((x) => x.textContent?.includes(t)) as HTMLButtonElement
    expect(b('Start').disabled).toBe(true)
    expect(b('Send to vast.ai').disabled).toBe(false)
    act(() => root.unmount())
    host.remove()
  })
})

describe('Send dialog layout rules', () => {
  it('wraps: no fixed minimum width, wrapping rows and text, no sideways scroll', async () => {
    const { readFileSync } = await import('node:fs')
    const css = readFileSync(`${process.cwd()}/src/train.css`, 'utf8')
    const rule = (sel: string) => css.split(/\r?\n/).filter((l) => l.startsWith(sel)).join(' ')
    expect(rule('.sd {')).toContain('min-width: 0')
    expect(rule('.sd {')).toContain('overflow-x: hidden')
    expect(rule('.sd-inst, .sd-file {')).toContain('flex-wrap: wrap')
    expect(css).toMatch(/\.sd p, \.sd li[^{]*\{[^}]*overflow-wrap: anywhere/)
  })
})
