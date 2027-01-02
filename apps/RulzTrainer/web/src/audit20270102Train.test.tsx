// @vitest-environment happy-dom
// The 2 January 2027 audit of the screens: menus that fit the window, no answer from the Trainer, the number boxes, the
// way to the LoRA test that holds Start, and the Send dialog.
import { readFileSync } from 'node:fs'
import { act, createElement, type ReactElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { getJson, sendJson } from './api'
import { fixFor } from './blockers'
import { MapsView } from './MapsView'
import { RunsPage } from './RunsPage'
import { SendDialog } from './SendDialog'
import { SendCard } from './SendProgress'
import { ItemView } from './TrainControls'
import { Buttons, SummaryPanel, type Gate } from './TrainSummary'
import { Ctx, type TrainCtx } from './trainCtx'
import { draftStore } from './trainData'
import { draftFixture, schemaFixture, summaryFixture } from './trainFixtures'
import { buildLayout } from './trainModel'
import * as model from './trainModel'
import { PopMenu } from './ui'
import * as ui from './ui'
import { forgetRunsList } from './useRuns'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

let root: Root | null = null
const flush = () => act(async () => { for (let i = 0; i < 40; i++) await Promise.resolve() })
async function show(el: ReactElement) {
  root ??= createRoot(document.body.appendChild(document.createElement('div')))
  await act(async () => { root!.render(el) })
  await flush()
}
const all = <T extends HTMLElement = HTMLElement>(sel: string) => [...document.querySelectorAll<T>(sel)]
const click = async (el: HTMLElement) => { await act(async () => { el.focus(); el.click() }); await flush() }
const button = (text: string) => all<HTMLButtonElement>('button').find((b) => b.textContent === text)!
const type = (el: HTMLInputElement, v: string) => act(async () => {
  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(el, v)
  el.dispatchEvent(new Event('input', { bubbles: true }))
})
const json = (status: number, body: unknown) => new Response(JSON.stringify(body), { status })
const down = () => vi.stubGlobal('fetch', vi.fn(async () => { throw new TypeError('Failed to fetch') }))
const css = (f: string) => readFileSync(new URL(f, import.meta.url), 'utf8')

afterEach(async () => {
  if (root) await act(async () => { root!.unmount() })
  root = null
  document.body.innerHTML = ''
  forgetRunsList()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe('a menu and the window', () => {
  const win = { width: 1366, height: 768 }
  const size = { width: 260, height: 300 }
  const btn = (top: number, left = 1200) => ({ top, bottom: top + 40, left, right: left + 100 })
  const inside = (p: { top: number; maxHeight: number }, h: number) => p.top >= 0 && p.top + Math.min(h, p.maxHeight) <= win.height
  it('opens on the side with room, and scrolls where neither side holds it', () => {
    expect(ui.menuPlace(btn(100), size, win, {}).top).toBe(146)
    expect(ui.menuPlace(btn(700), size, win, {}).top).toBe(700 - 6 - 300)
    expect(ui.menuPlace(btn(100), size, win, { up: true }).top).toBe(146)
    expect(ui.menuPlace(btn(600), size, win, { up: true }).top).toBe(294)
    const tall = { width: 260, height: 900 }
    for (const t of [80, 400, 700]) expect(inside(ui.menuPlace(btn(t), tall, win, {}), 900)).toBe(true)
    expect(ui.menuPlace(btn(100, 1300), size, win, { left: true }).left).toBe(1366 - 260 - 8)
    expect(ui.menuPlace(btn(100, 10), size, win, {}).left).toBe(8)
  })
  it('is placed in the window, not in the panel that clips it', async () => {
    await show(createElement(PopMenu, { label: 'Config files', text: 'Config', icon: 'FolderOpen', items: [{ label: 'Load a config file...' }], up: true }))
    await click(button('Config'))
    expect(all('.rz-popmenu')[0].style.position).toBe('fixed')
  })
})

describe('no answer from the Trainer', () => {
  it('says so in words, for a read and a write, and is no answer of the server', async () => {
    down()
    for (const call of [() => getJson('/x'), () => sendJson('POST', '/x')]) {
      const e = await call().then(() => null, (x: unknown) => x as Error)
      expect(e!.message).toBe('RulZ AI Trainer does not answer. Check that it is running; this page reconnects by itself.')
      expect(e!.constructor.name).toBe('OfflineError') // (not an ApiError: a press that may have gone through keeps its start key)
    }
  })
  it('leaves a cancelled request as it is', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => { throw new DOMException('gone', 'AbortError') }))
    await expect(getJson('/x')).rejects.toMatchObject({ name: 'AbortError' })
  })
  it('Runs shows no counts before the first answer', async () => {
    down()
    await show(createElement(RunsPage))
    expect(all('.rn-chips .rz-chip').map((c) => c.textContent)).toEqual(['All', 'Running', 'Queued', 'Finished', 'Stopped or failed'])
    expect(all('.rn-err')[0].textContent).toContain('RulZ AI Trainer does not answer.')
  })
})

describe('a number box', () => {
  const base = schemaFixture()
  const schema = { ...base, settings: [...base.settings, { ...base.settings.find((s) => s.form_key === 'lora_rank')!, key: 'batch_size', form_key: 'batch_size', form_keys: ['batch_size'], label: 'Batch size', default: 1 }], controls: { ...base.controls, batch_size: { kind: 'number' as const } } }
  const layout = buildLayout(schema)
  async function box(key: string, value: unknown, over: Partial<TrainCtx> = {}): Promise<{ el: () => HTMLInputElement; set: ReturnType<typeof vi.spyOn>; line: () => string }> {
    const draft = draftFixture()
    draft.values[key] = value
    const set = vi.spyOn(draftStore, 'set').mockImplementation(() => undefined)
    const ctx: TrainCtx = { schema, layout, draft, shown: {}, marks: {}, options: null, changed: new Set(), unsent: {}, epochs: {}, resetting: {}, ...over }
    await show(createElement(Ctx.Provider, { value: ctx }, createElement(ItemView, { item: layout.byControl.get(key)!, rows: true })))
    return { el: () => document.querySelector<HTMLInputElement>(`[data-key="${key}"] input`)!, set, line: () => document.querySelector(`[data-key="${key}"] .tf-num__e`)?.textContent ?? '' }
  }

  it('reads a comma as the decimal point, and refuses it where only whole numbers go', () => {
    expect(model.readNumber('0,0002')).toEqual({ value: 0.0002 })
    expect(model.readNumber('2,5')).toEqual({ value: 2.5 })
    expect(model.readNumber('1,2,3')).toEqual({ why: 'That is not a number.' })
    expect(model.readNumber('2,000', { integer: true })).toEqual({ why: 'Only whole numbers here, without a comma.' })
    expect(model.readNumber('', { integer: true, min: 1 })).toEqual({ value: null })
  })
  it('is a text box (the browser\'s number box drops a comma without a word); the arrow keys still step it', async () => {
    const b = await box('lora_rank', 32)
    expect(b.el().type).toBe('text')
    expect(b.el().inputMode).toBe('decimal')
    await act(async () => { b.el().dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowUp', bubbles: true })) })
    expect(b.set).toHaveBeenLastCalledWith('lora_rank', 33, true)
  })
  it('refuses a fraction in a whole-number setting under the box, sends nothing, and says so after it took the saved value back', async () => {
    const b = await box('lora_rank', 32)
    await act(async () => { b.el().focus() })
    await type(b.el(), '12.5')
    expect(b.el().getAttribute('aria-invalid')).toBe('true')
    expect(b.line()).toBe('Only whole numbers here.')
    expect(document.getElementById(b.el().getAttribute('aria-describedby')!.split(' ').pop()!)!.textContent).toBe('Only whole numbers here.')
    expect(b.set).not.toHaveBeenCalled()
    await act(async () => { b.el().blur() })
    expect(b.el().value).toBe('32')
    expect(b.el().getAttribute('aria-invalid')).toBeNull()
    expect(b.line()).toBe('12.5 was not used. Only whole numbers here.')
  })
  it('puts the value back that stood there when the start of a refused text was taken already ("12" of "12.5")', async () => {
    const b = await box('lora_rank', 32)
    await act(async () => { b.el().focus() })
    for (const t of ['1', '12', '12.5']) await type(b.el(), t)
    expect(b.set.mock.calls.at(-1)).toEqual(['lora_rank', 32, true])
    await type(b.el(), '12.50')
    expect(b.set).toHaveBeenCalledTimes(3) // (1, 12, and 32 once)
  })
  it('refuses a value under the lowest, and marks one that a loaded file brought', async () => {
    const b = await box('batch_size', 1)
    await act(async () => { b.el().focus() })
    await type(b.el(), '-5')
    expect(b.line()).toBe('It must be 1 or more.')
    expect(b.set).not.toHaveBeenCalled()
    await act(async () => { root!.unmount() })
    root = null
    document.body.innerHTML = ''
    const held = await box('batch_size', 0)
    expect(held.el().getAttribute('aria-invalid')).toBe('true')
    expect(held.line()).toBe('It must be 1 or more.')
  })
  it('says what an emptied box uses, in the box, under it and in Your changes', async () => {
    schema.settings.find((s) => s.form_key === 'lora_rank')!.default = 16
    const b = await box('lora_rank', null)
    expect(b.el().placeholder).toBe('16')
    expect(b.line()).toBe('Empty: uses 16.')
    const summary = summaryFixture({ changes: [{ key: 'lora_rank', label: 'Rank', value: null, app: 16 }] })
    const ctx: TrainCtx = { schema, layout, draft: draftFixture(), shown: {}, marks: {}, options: null, changed: new Set(), unsent: {}, epochs: {}, resetting: {} }
    await show(createElement(Ctx.Provider, { value: ctx }, createElement(SummaryPanel, { st: { summary, unsupported: false, error: null, loading: false } as never, a: { busy: null, refusal: null, start: () => undefined, queue: () => undefined, clear: () => undefined } })))
    expect(all('.sp-chg__val')[0].textContent).toBe('empty, uses 16')
  })
})

describe('what holds Start', () => {
  const schema = schemaFixture()
  const ctx: TrainCtx = { schema, layout: buildLayout(schema), draft: draftFixture(), shown: {}, marks: {}, options: null, changed: new Set(), unsent: {}, epochs: {}, resetting: {} }
  const buttons = (props: Parameters<typeof Buttons>[0]) => createElement(Ctx.Provider, { value: ctx }, createElement(Buttons, props))
  it('a running LoRA test is opened itself', () => {
    expect(fixFor('Not started: LoRA test t20261130-090000-d0e1 is running and uses the GPUs. Wait for it or stop it first.')!.go)
      .toEqual({ href: '/app/compare/test/pc/t20261130-090000-d0e1', link: 'Open the test' })
  })
  it('a pressed Start or Add to queue keeps the focus while it works', async () => {
    const g: Gate = { startCan: true, startWhy: '', queueCan: true, queueWhy: '', issues: [] }
    const a = { refusal: null, start: () => undefined, queue: () => undefined, noise: () => undefined, clear: () => undefined }
    await show(buttons({ g, a: { ...a, busy: null }, noise: true }))
    const queue = button('Add to queue')
    queue.focus()
    await show(buttons({ g, a: { ...a, busy: 'queue' }, noise: true }))
    expect(document.activeElement).toBe(queue)
    expect(queue.disabled).toBe(false)
    expect(queue.getAttribute('aria-disabled')).toBe('true')
    expect(button('Start').getAttribute('aria-disabled')).toBe('true')
  })
  it('the focus comes back to the pressed button when the check after it is done', async () => {
    const g: Gate = { startCan: true, startWhy: '', queueCan: true, queueWhy: '', issues: [] }
    const a = { busy: null, refusal: null, start: () => undefined, queue: () => undefined, clear: () => undefined }
    await show(buttons({ g, a }))
    await click(button('Add to queue'))
    ;(document.activeElement as HTMLElement).blur() // (what a browser does with a button that goes off)
    await show(buttons({ g: { ...g, startCan: false, queueCan: false }, a }))
    expect(document.activeElement).toBe(document.body)
    await show(buttons({ g, a }))
    expect(document.activeElement).toBe(button('Add to queue'))
  })
})

describe('the Send dialog', () => {
  const inst = { id: 11, label: 'home', gpu_name: 'RTX 5090', num_gpus: 1, status: 'running', dph_total: 0.35, free_gb: 100, version: null, job: null, waiting: 0, needs_start: false, selectable: true, why: '' }
  const offer = { id: 7, type: 'ask', gpu_name: 'RTX 4090', num_gpus: 1, dph_total: 0.12, min_bid: null, can_rent: true, why_not: '', recommended: true, favorite: true, fit: 'fits' }
  const preview = (target: unknown, over: Record<string, unknown> = {}) => ({
    preview: 'pv1', job: 'anna', target, files: [], datasets: [], uploads_hash: 'h1', needs_confirm: false, datasets_upload_bytes: 0, datasets_disk_bytes: 0, files_bytes: 0, link_bytes: 0, upload_text: '', bucket: { default: null, signed_in: null }, changes: [], local: true, notes: [], blockers: [], sources: [], zip_notes: [], warnings: [], can_send: true,
    cost: { per_hour: null, adds_per_hour: null, credit: null, hours_after: null, note: '' }, after: { default: 'stop', idle_minutes: 60, options: [{ key: 'stop', label: 'Stop', available: true, why: '' }], note: '' }, ...over
  })
  const rent = { kind: 'rent', offer, bid: null, price_per_hour: 0.12, disk_gb: 60, can_send: true, why: '', route: '', warnings: [] }
  async function open(over: Record<string, unknown> = {}) {
    await act(async () => { draftStore.adopt(draftFixture({ id: 'send' })) })
    let wait: (() => void) | null = null
    vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
      if (url.endsWith('/sends/targets')) return json(200, { local: true, key: true, instances: [inst], rent: { available: true, why: '', offers_route: '', mode: 'fit', route: '' }, version_here: null })
      if (url.includes('/offers') || url.includes('/search')) return json(200, { offers: [offer] })
      if (url.endsWith('/sends/preview')) {
        await new Promise<void>((r) => { wait = r })
        const t = JSON.parse(String(init!.body)).target
        return json(200, preview(t.kind === 'rent' ? rent : { kind: 'instance', ...inst, can_send: true }, over))
      }
      return json(404, { error: 'nf', message: 'nf' })
    }))
    await show(createElement(SendDialog, { onClose: () => undefined }))
    return { answer: async () => { await act(async () => { wait!() }); await flush() } }
  }

  it('keeps the focus while it reads the plan, then puts it on the new step\'s title', async () => {
    const d = await open()
    const here = button('Send here')
    await click(here)
    expect(document.activeElement).toBe(here)
    await d.answer()
    expect(document.activeElement).toBe(all('.rz-dialog__title')[0])
    expect(document.activeElement!.textContent).toContain('anna')
    expect(button('Send')).toBeTruthy()
    await click(button('Back'))
    expect(document.activeElement).toBe(all('.rz-dialog__title')[0])
  })
  it('a rental says its price on the last button; offers keep their badges in one row, and every button its own name', async () => {
    const d = await open()
    expect(all('[data-instance="11"] button')[0].getAttribute('aria-label')).toBe('Send here: RTX 5090, home, instance 11, $0.350/h')
    await click(button('Find offers that fit this run'))
    expect(document.activeElement).toBe(button('Search again'))
    const row = all('[data-offer="7"] .sd-inst__name')[0]
    expect(row.querySelectorAll('.rz-badge').length).toBeGreaterThanOrEqual(2)
    expect(all('[data-offer="7"] button')[0].getAttribute('aria-label')).toMatch(/^Choose: .*RTX 4090.*\$0\.12/)
    await click(button('Choose'))
    await d.answer()
    expect(button('Rent for $0.120/h and send')).toBeTruthy()
    expect(all('.rz-dialog__desc')[0].textContent).toBe('Nothing is sent, rented or started until you press "Rent for $0.120/h and send".')
  })
  it('the reason Send is off is beside it, not at the end of the scrolling text', async () => {
    const d = await open({ blockers: [{ key: 'x', path: '', reason: 'It does not fit.' }] })
    await click(button('Send here'))
    await d.answer()
    expect(all('.rz-dialog__foot .sd-why')[0].textContent).toBe('It does not fit.')
    expect(all('.rz-dialog__body .sd-why')).toHaveLength(0)
  })
  it('the way out of Destroy says what it does', async () => {
    const send = { id: 's', job: 'anna', state: 'running', instance: 11, label: '', steps: [], warnings: [], error: '', after: 'stop', action: null, countdown: null, destroy_why: '', run_id: null, actions: { destroy: true } }
    await show(createElement(SendCard, { send: send as never, local: true, onChanged: () => undefined }))
    await click(button('Destroy after the run'))
    expect(button('Keep the instance')).toBeTruthy()
  })
})

it('the maps view names the place of Training maps', async () => {
  await show(createElement(MapsView, { id: 'a', state: 'finished', maps: { data: null, loaded: true, error: null } } as never))
  expect(document.body.textContent).toContain('Train, Previews and saving')
})

describe('the style sheets', () => {
  const phone = (f: string) => css(f).split('/* ---------- phone')[1]
  it('a phone: the folder box keeps its height, the (i) its line, a folded card its name', () => {
    expect(phone('./train.css')).toMatch(/\.tf-ds__add > \.tf-in, \.tf-ds__add > \.rz-input \{ flex: none; width: 100%; \}/)
    expect(phone('./train.css')).toMatch(/\.tp \.tf__head > \.hp-info[^{]*\{ margin-block: calc\(\(28px - var\(--control-lg\)\) \/ 2\); \}/)
    expect(phone('./allSettings.css')).toMatch(/\.tbk__s \{ display: none; \}/)
  })
  it('the open section\'s tile carries its mark on the panel colour (4.2:1 on the tint)', () => {
    expect(css('./train.css')).toMatch(/\.tp-sec\[aria-current="true"\] \.tp-mark--changed \{ background: var\(--panel\); \}/)
  })
  it('a low window: the ticket scrolls as one', () => {
    expect(css('./guided.css')).toMatch(/@media \(max-height: 799\.98px\) and \(min-width: 1240px\) \{\s*\.tp-sum \.sp \{ overflow: auto; \}/)
  })
})
