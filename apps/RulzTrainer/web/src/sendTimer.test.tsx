// @vitest-environment happy-dom
// What the send dialog and the Rent GPUs dialog say about the machine's own start-up timer (docs/vast-send-contract.md section 14).
// The sentences come from the server (scripts/vast/rulz_boot.py); the ones below are test copies of them. The page only puts the minutes in.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { initialChoice, timerLine, type AfterTimer, type SendPreview, type SendTargetInstance } from './sendModel'
import type { Offer, RentPreview } from './gpusModel'
import { pressKeys } from './useGpus'

const store = { unsent: {} as Record<string, string> }
vi.mock('./trainData', () => ({
  draftStore: { settle: async () => true, current: () => ({ id: 'd1', rev: 7 }), load: async () => undefined, getSnapshot: () => ({ unsent: store.unsent }) }
}))
vi.mock('./TrainConfigMenu', () => ({ ConfigMenu: () => null }))
import { SendDialog } from './SendDialog'
import { RentDialog } from './GpusRent'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true
const json = (status: number, body: unknown) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })

const COVERED = 'It also has its own timer from its start-up: if this PC does not connect within {minutes} minutes, it stops itself.'
const NO_TIMER = 'This machine has no timer of its own at start-up. Keep this PC on until the run has started.'
const LEAVE = 'Nothing stops this machine by itself: it bills until you stop it.'
const timer = (o: Partial<AfterTimer> = {}): AfterTimer => ({ floor: 30, leave: LEAVE, armed: { text: COVERED, warn: false, follows_idle: true }, ...o })

const inst = (o: Partial<SendTargetInstance> = {}): SendTargetInstance => ({
  id: 11, gpu_name: 'RTX 5090', num_gpus: 1, gpu_ram_mb: 32000, per_hour: 0.5, dph_total: 0.5, storage_per_hour: 0, status: 'running', label: 'a', ours: true, is_rulz: true,
  free_gb: 100, version: '4.100.0', job: null, waiting: 0, sends: 0, selectable: true, needs_start: false, why: '', route: '/sends', ...o
})
const preview = (t: AfterTimer | null | undefined, o: Partial<SendPreview> = {}): SendPreview => ({
  preview: 'pv1', expires_in: 600, job: 'my-lora', uploads_hash: 'h1', needs_confirm: false, datasets: [], files: [], changes: [], blockers: [], notes: [],
  datasets_upload_bytes: 0, datasets_disk_bytes: 0, files_bytes: 0, link_bytes: 0, warnings: [], zip_notes: [], gpus: null, target: inst(), upload_text: '', assumed_mbps: 50,
  after: { options: [{ key: 'stop', label: 'Stop it', available: true, why: '' }, { key: 'destroy', label: 'Destroy it', available: true, why: '' }, { key: 'leave', label: 'Leave it', available: true, why: '' }], default: 'stop', idle_minutes: 60, note: '', ...(t === undefined ? {} : { timer: t }) },
  cost: { per_hour: 0.5, disk_per_hour: 0, adds_per_hour: 0.5, credit: 10, burn_per_hour: 0, hours_now: null, hours_after: 20, run_hours: null, run_cost: null, note: '' },
  bucket: { default: 'mine/bucket', signed_in: true }, update: { version_here: '4.100.0' }, can_send: true, local: true, ...o
})

describe('timerLine', () => {
  it('puts max(floor, idle minutes) where the server left {minutes}, as the idle field stands', () => {
    const p = preview(timer())
    const line = (idleMinutes: number, after = 'stop') => timerLine(p, { ...initialChoice(p), after, idleMinutes })
    expect(line(60)).toEqual({ text: COVERED.replace('{minutes}', '60'), warn: false })
    expect(line(10)?.text).toContain('within 30 minutes') // under the floor
    expect(line(0)?.text).toContain('within 30 minutes') // an emptied field counts as the lowest, as the send does
    expect(line(200, 'destroy')?.text).toContain('within 200 minutes')
    expect(line(9999)?.text).toContain('within 1440 minutes') // the send clamps to 1440
    expect(line(60)?.text).not.toContain('{minutes}')
  })
  it('a text without the placeholder is shown as it is, a warning stays a warning', () => {
    const p = preview(timer({ armed: { text: NO_TIMER, warn: true, follows_idle: false } }))
    expect(timerLine(p, { ...initialChoice(p), idleMinutes: 500 })).toEqual({ text: NO_TIMER, warn: true })
  })
  it('leave says the leave text, whatever the target; no line without a server answer or for a running instance', () => {
    const p = preview(timer())
    expect(timerLine(p, { ...initialChoice(p), after: 'leave' })).toEqual({ text: LEAVE, warn: false })
    const running = preview(timer({ armed: null }))
    expect(timerLine(running, initialChoice(running))).toBeNull()
    expect(timerLine(running, { ...initialChoice(running), after: 'leave' })?.text).toBe(LEAVE)
    expect(timerLine(preview(null), initialChoice(preview(null)))).toBeNull()
    expect(timerLine(preview(undefined), initialChoice(preview(undefined)))).toBeNull() // an older server: as before
  })
})

describe('the dialogs', () => {
  let host: HTMLDivElement
  let root: Root
  beforeEach(() => { host = document.createElement('div'); document.body.appendChild(host); root = createRoot(host); pressKeys['held'].clear(); store.unsent = {} })
  afterEach(() => { act(() => root.unmount()); host.remove(); vi.unstubAllGlobals() })
  const flush = () => act(async () => { await new Promise((r) => setTimeout(r, 20)) })
  const click = (sel: string) => act(() => { (document.querySelector(sel) as HTMLElement).dispatchEvent(new MouseEvent('click', { bubbles: true })) })
  const type = (el: HTMLInputElement, value: string) => act(() => {
    const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!
    set.call(el, value)
    el.dispatchEvent(new Event('input', { bubbles: true }))
  })
  const open = async (p: SendPreview) => {
    vi.stubGlobal('fetch', vi.fn(async (url: string) => {
      if (url.endsWith('/sends/targets')) return json(200, { local: true, key: true, instances: [inst()], rent: { available: true, why: '', offers_route: '', mode: 'fit', route: '' }, version_here: null })
      if (url.endsWith('/sends/preview')) return json(200, p)
      return json(404, { code: 'nf', message: 'nf' })
    }))
    await act(async () => { root.render(createElement(SendDialog, { onClose: () => undefined })) })
    await flush()
    await click('[data-instance="11"] button')
    await flush()
  }
  const note = () => document.querySelector('[data-timer]') as HTMLElement | null
  const idleField = () => [...document.querySelectorAll('input')].find((i) => i.closest('label')?.textContent?.includes('idle minutes')) as HTMLInputElement
  const after = () => document.querySelector('select[aria-label="After the run"]') as HTMLSelectElement
  const choose = (value: string) => act(() => {
    const set = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value')!.set!
    set.call(after(), value)
    after().dispatchEvent(new Event('change', { bubbles: true }))
  })

  it('the send dialog shows the covered text and follows the idle minutes as they are typed, then the leave text for leave', async () => {
    await open(preview(timer()))
    expect(note()?.dataset.timer).toBe('info')
    expect(note()?.textContent).toBe(COVERED.replace('{minutes}', '60'))
    await type(idleField(), '45')
    expect(note()?.textContent).toBe(COVERED.replace('{minutes}', '45'))
    await type(idleField(), '12')
    expect(note()?.textContent).toBe(COVERED.replace('{minutes}', '30'))
    await choose('leave')
    expect(note()?.textContent).toBe(LEAVE)
    await choose('destroy')
    expect(note()?.textContent).toContain('within 30 minutes')
  })

  it('the send dialog shows a target without a timer as a warning with a word and an icon', async () => {
    await open(preview(timer({ armed: { text: NO_TIMER, warn: true, follows_idle: false } })))
    const n = note()!
    expect(n.dataset.timer).toBe('warn')
    expect(n.textContent).toContain('No start-up timer')
    expect(n.textContent).toContain(NO_TIMER)
    expect(n.querySelector('svg')).not.toBeNull()
  })

  it('a running instance has no line for stop, and an older server none at all', async () => {
    await open(preview(timer({ armed: null })))
    expect(note()).toBeNull()
    act(() => root.unmount())
    root = createRoot(host)
    await open(preview(undefined))
    expect(note()).toBeNull()
  })

  it('the Rent GPUs dialog (a rent without a run) says what the server sent, and nothing from an older server', async () => {
    const offer = { id: 100, gpu_name: 'RTX 5090', num_gpus: 1, type: 'ask', min_bid: null, dph_total: 0.9 } as unknown as Offer
    const rp = (extra: Partial<RentPreview>): RentPreview => ({
      offer, disk_gb: 200, price_per_hour: 0.9, per_day: 21.6, bid: null, min_bid: null, credit: 10, burn_per_hour: 0, hours_after: 9, warnings: [], ssh: 'on_account',
      templates: [{ key: 'builtin', name: 'Built-in', current: true }], template: 'builtin', templates_error: null, intents: [], blocked: [], can_rent: true, local: true,
      billing_note: 'It keeps billing until you stop or destroy it.', ...extra
    })
    vi.stubGlobal('fetch', vi.fn(async () => json(200, rp({ no_timer_note: LEAVE }))))
    await act(async () => { root.render(createElement(RentDialog, { offer, onChanged: () => undefined, onClose: () => undefined, onRented: () => undefined, onSearchAgain: () => undefined })) })
    await flush()
    expect(note()?.textContent).toBe(LEAVE)
    act(() => root.unmount())
    root = createRoot(host)
    vi.stubGlobal('fetch', vi.fn(async () => json(200, rp({}))))
    await act(async () => { root.render(createElement(RentDialog, { offer, onChanged: () => undefined, onClose: () => undefined, onRented: () => undefined, onSearchAgain: () => undefined })) })
    await flush()
    expect(note()).toBeNull()
  })
})
