// @vitest-environment happy-dom
// The fourth round of the 2 January 2027 audit: the number boxes of a dataset row, a race and the GPU warning, the
// Send dialog and the ticket in a low window, a menu with no room, and the focus after Save.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { act, createElement, type ReactElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ComfyFolderForm } from './ComfyFolder'
import { FleetQueue } from './FleetQueue'
import { KeyRow } from './KeysSection'
import { SaladSettings } from './SaladSettings'
import { forgetSettingsKeep, SettingsPage } from './SettingsPage'
import { TestLorasPanel } from './TestLoras'
import { TrainPage } from './TrainPage'
import { draftStore, forgetFetched } from './trainData'
import { draftFixture, optionsFixture, schemaFixture, setting, summaryFixture } from './trainFixtures'
import { newPair, pairValue, raceSpecs, raceValueFromRows } from './trainModel'
import { Dialog, menuPlace } from './ui'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

type Reply = [number, unknown] | Promise<[number, unknown]>
let on: Record<string, (body: never) => Reply> = {}
let root: Root | null = null
const wait = (ms: number) => act(async () => { await new Promise((r) => setTimeout(r, ms)) })
async function show(el: ReactElement) {
  root ??= createRoot(document.body.appendChild(document.createElement('div')))
  await act(async () => { root!.render(el) })
  await wait(20)
}
const text = () => document.body.textContent ?? ''
const byLabel = (label: string) => document.querySelector<HTMLInputElement>(`[aria-label="${label}"]`)!
const button = (label: string, box: ParentNode = document) => [...box.querySelectorAll('button')].find((b) => b.textContent === label) as HTMLButtonElement
const type = (el: HTMLElement, v: string) => act(async () => {
  Object.getOwnPropertyDescriptor(Object.getPrototypeOf(el), 'value')!.set!.call(el, v)
  el.dispatchEvent(new Event(el instanceof HTMLSelectElement ? 'change' : 'input', { bubbles: true }))
})
const describedBy = (el: HTMLElement) => (el.getAttribute('aria-describedby') ?? '').split(' ').map((i) => document.getElementById(i)?.textContent ?? '').join(' ')
const css = (f: string) => readFileSync(join(process.cwd(), 'src', f), 'utf8')
/** A promise and its answer: what a button looks like while the server has not answered yet. */
function later() {
  let answer: (r: [number, unknown]) => void = () => undefined
  const reply = new Promise<[number, unknown]>((r) => { answer = r })
  return { reply, answer: async (r: [number, unknown]) => { answer(r); await wait(20) } }
}

beforeEach(() => {
  on = {}
  forgetSettingsKeep()
  forgetFetched()
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    const key = `${init?.method ?? 'GET'} ${String(url).split('?')[0].replace('/api/v1', '')}`
    const [status, body] = await (on[key]?.((init?.body ? JSON.parse(String(init.body)) : undefined) as never) ?? [404, { error: 'not_found', message: 'not found' }])
    return { ok: status < 400, status, text: async () => JSON.stringify(body), headers: new Headers() } as Response
  })
})
afterEach(async () => {
  await act(async () => { root?.unmount() })
  root = null
  document.body.innerHTML = ''
  await draftStore.settle()
  vi.unstubAllGlobals()
})

describe('the number boxes of a dataset row', () => {
  const open = async (id: string, row: Record<string, unknown>) => {
    let draft = draftFixture({ id, values: { ...draftFixture().values, datasets: [{ path: 'D:/x/elena', resolutions: [1], ...row }] } })
    const sent: Record<string, unknown>[] = []
    on['GET /draft'] = () => [200, draft]
    on['PATCH /draft'] = (b: { set?: { datasets?: Record<string, unknown>[] } }) => {
      if (b.set?.datasets) sent.push(b.set.datasets[0])
      draft = { ...draft, rev: draft.rev + 1, values: { ...draft.values, ...b.set } }
      return [200, draft]
    }
    on['GET /schema'] = () => [200, schemaFixture()]
    on['GET /train/options'] = () => [200, optionsFixture]
    on['GET /draft/summary'] = () => [200, summaryFixture({ id, rev: draft.rev })]
    history.replaceState(null, '', '/app/train/dataset')
    await show(createElement(TrainPage))
    for (let i = 0; i < 50 && !byLabel('Repeats'); i++) await wait(20)
    return sent
  }
  it.each([[['2', '2.', '2.5'], '2.5'], [['1', '12', '12,5'], '12,5'], [['3', ''], 'That']])('keep the old value when %j is refused, and say so', async (keys, said) => {
    const sent = await open(`r4-${keys.length}-${keys[0]}`, { repeats: 10 })
    await act(async () => { byLabel('Repeats').focus() })
    for (const k of keys) await type(byLabel('Repeats'), k)
    await act(async () => { byLabel('Repeats').blur() })
    await wait(500)
    expect(byLabel('Repeats').value).toBe('10')
    expect(sent.at(-1)?.repeats ?? 10).toBe(10)
    expect(document.querySelector('.tf-ds__err')?.textContent).toContain(`${said} was not used.`)
    expect(describedBy(byLabel('Repeats'))).toContain('was not used.')
    await act(async () => { byLabel('Repeats').focus() })
    await type(byLabel('Repeats'), '4')
    expect(document.querySelector('.tf-ds__err')).toBeNull()
  })
})

describe('the number boxes of a race configuration', () => {
  const base = schemaFixture()
  const schema = { ...base, settings: [...base.settings, setting({ key: 'seed', type: 'int', section: 'Training', label: 'Seed' })], controls: { ...base.controls, seed: { kind: 'number', label: 'Seed', min: 1 } } } as typeof base
  const specs = raceSpecs(schema, draftFixture())
  const of = (key: string, text: string, value: unknown = 7) => pairValue(specs.get(key), { key, value, text, odd: false })
  it('read a number as the boxes of the settings do', () => {
    expect(of('learning_rate', '0,0002')).toEqual({ ok: true, value: 0.0002 })
    expect(of('seed', '12.5')).toEqual({ ok: false, error: 'Only whole numbers here.' })
    expect(of('seed', '12,5')).toEqual({ ok: false, error: 'Only whole numbers here, without a comma.' })
    expect(of('seed', '0')).toEqual({ ok: false, error: 'It must be 1 or more.' })
    expect(of('seed', '')).toEqual({ ok: false, error: 'Needs a number.' })
    expect(of('seed', '12')).toEqual({ ok: true, value: 12 })
  })
  it('do not make up a 0 for a setting that starts at 1', () => {
    const p = newPair(specs.get('seed')!, undefined)
    expect(p.text).toBe('')
    expect(pairValue(specs.get('seed'), p)).toEqual({ ok: false, error: 'Needs a number.' })
  })
  it('take the value a pair came with, as the app set it', () => {
    const p = newPair(specs.get('seed')!, 0)
    expect(raceValueFromRows([{ name: 'c1', pairs: [p] }], specs)).toEqual({ value: [{ name: 'c1', seed: 0 }], errors: [''] })
  })
})

describe('Settings', () => {
  const settings = { local: true, history: { folder: 'E:/runs', missing: false, moving: false }, notify: { configured: false, channels: 0 }, after: { action: 'command', command: 'echo hi' }, autostop: null, pc: { keep_awake: true, gpu_busy_warn_gb: 2, windows: true }, native_dialog: false }
  const warnBox = () => [...document.querySelectorAll<HTMLInputElement>('.st-card .rz-input')].find((i) => i.closest('label')!.textContent!.includes('GPU is already in use'))!
  const card = (title: string) => [...document.querySelectorAll('.st-card')].find((c) => c.querySelector('h2')?.textContent === title)!
  const open = async () => {
    on['GET /settings'] = () => [200, settings]
    await show(createElement(SettingsPage))
  }
  it('the instance stop can be switched off while another request is out', async () => {
    const put: unknown[] = []
    const pc = later()
    on['GET /settings'] = () => [200, { ...settings, autostop: { armed: true, can_stop: true, seconds_left: 90, text: '' } }]
    on['PUT /settings/pc'] = () => pc.reply
    on['PUT /settings/autostop'] = (b) => { put.push(b); return [200, {}] }
    await show(createElement(SettingsPage))
    await act(async () => { byLabel('Keep this PC awake while it works').click() })
    await act(async () => { byLabel('Stop the instance when the runs are done').click() })
    expect(put).toEqual([{ armed: false }])
    await pc.answer([200, {}])
  })
  it('the GPU warning takes 2,5 as 2.5', async () => {
    const put: unknown[] = []
    on['PUT /settings/pc'] = (b) => { put.push(b); return [200, {}] }
    await open()
    expect(warnBox().type).toBe('text')
    expect(warnBox().inputMode).toBe('decimal')
    await type(warnBox(), '2,5')
    expect(text()).not.toContain('A number from 0 to 64.')
    await act(async () => { button('Save the warning').click() })
    await wait(20)
    expect(put).toEqual([{ gpu_busy_warn_gb: 2.5 }])
    await type(warnBox(), '2,5,1')
    expect(describedBy(warnBox())).toBe('A number from 0 to 64.')
  })
  /** Pressed with the focus on it, the button keeps the focus while it works and after, and a second press sends nothing. */
  async function keeps(b: () => HTMLButtonElement, key: string, ok: [number, unknown] = [200, {}]) {
    const l = later()
    let calls = 0
    on[key] = () => { calls++; return l.reply }
    b().focus()
    await act(async () => { b().click() })
    expect(b().disabled).toBe(false)
    expect(b().getAttribute('aria-disabled')).toBe('true')
    await act(async () => { b().click() })
    expect(calls).toBe(1)
    await l.answer(ok)
    expect(document.activeElement).toBe(b())
    expect(b().disabled).toBe(false)
  }
  it('Save of "When the queue ends" and of the GPU warning keep the focus', async () => {
    await open()
    await keeps(() => button('Save', card('When the queue ends')), 'PUT /settings/after')
    await type(warnBox(), '3')
    await keeps(() => button('Save the warning'), 'PUT /settings/pc')
    // nothing is left to save: a press sends nothing
    on['PUT /settings/pc'] = () => { throw new Error('sent') }
    await act(async () => { button('Save the warning').click() })
  })
  it('Save of the notifications keeps the focus when it is refused', async () => {
    on['GET /settings/notify'] = () => [200, { channels: [], kinds: { ntfy: 'ntfy' }, events: { local: {}, fleet: {}, spend: {} }, defaults: [], errors: {} }]
    await open()
    await act(async () => { button('Edit notifications').click() })
    await wait(20)
    await keeps(() => button('Save', document.querySelector('[role="dialog"]')!), 'PUT /settings/notify', [500, { error: 'x', message: 'The disk is full.' }])
    expect(text()).toContain('The disk is full.')
  })
  it('Save of the ComfyUI folder keeps the focus when it is refused', async () => {
    await show(createElement(ComfyFolderForm, { initial: { folder: 'D:/x', subfolders: false, card: true, available: true } as never, onCancel: () => undefined, onSaved: () => undefined }))
    await keeps(() => button('Save'), 'PUT /settings/comfyui', [400, { error: 'x', message: 'No such folder.' }])
  })
  it('Set of a key keeps the focus, for the button and for Enter in the box', async () => {
    await show(createElement(KeyRow, { def: { id: 'hf', label: 'Hugging Face token' }, st: { set: false, from: null, line: '', local: true } as never, onChanged: () => undefined }))
    const box = () => byLabel('New Hugging Face token')
    await type(box(), 'abc')
    await keeps(() => button('Set'), 'PUT /settings/keys/hf')
    await type(box(), 'def')
    box().focus()
    const l = later()
    on['PUT /settings/keys/hf'] = () => l.reply
    await act(async () => { box().dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true })) })
    expect(box().disabled).toBe(false)
    expect(box().readOnly).toBe(true)
    await l.answer([200, {}])
    expect(document.activeElement).toBe(box())
  })
  it('"Save the names" of SaladCloud keeps the focus', async () => {
    const a = { local: true, ready: false, organization: '', project: '', from_env: [], portal: 'https://x' }
    on['GET /salad'] = () => [200, a]
    on['GET /settings/keys'] = () => [200, { keys: {} }]
    await show(createElement(SaladSettings))
    await type(byLabel('Organization'), 'o')
    await type(byLabel('Project'), 'p')
    await keeps(() => button('Save the names'), 'PUT /salad/account', [200, { ...a, organization: 'o', project: 'p' }])
  })
})

describe('Test LoRAs', () => {
  it('marks wrong seeds and strengths, with the reason right under the box', async () => {
    const f = { key: 'run:a::a', label: 'final', name: 'a', step: null, size: 1, unavailable: null }
    on['GET /tests/options'] = () => [200, { target: 'pc', targets: [{ id: 'pc', label: 'This PC' }], runs: [{ id: 'history:a', run_id: 'a', label: 'Run A', ok: true, reason: null, files: [f], default: f.key }], others: [], presets: [], trigger_found: false, defaults: { name: 'T', seeds: [1], strengths: [1], devices: [] }, gpus: [], live: null, contact: null, on_instance: false }]
    on['GET /tests'] = () => [200, { tests: [], live: null }]
    await show(createElement(TestLorasPanel, { runs: [{ id: 'history:a', name: 'Run A', slot: 1 }], step: 0, search: '', onClose: () => undefined }))
    for (const [label, bad] of [['Seeds', 'abc'], ['Strengths', '-3, x']]) {
      expect(byLabel(label).getAttribute('aria-invalid')).toBeNull()
      await type(byLabel(label), bad)
      expect(byLabel(label).getAttribute('aria-invalid')).toBe('true')
      expect(describedBy(byLabel(label))).toContain(`${label}: `)
      expect(byLabel(label).nextElementSibling!.textContent).toContain(`${label}: `)
    }
    expect(document.querySelectorAll('.tl-two .cp-err')).toHaveLength(2)
    expect(css('tests.css')).toMatch(/\.tl-two \.rz-input\[aria-invalid="true"\] \{ border-color: var\(--danger\); \}/)
  })
})

describe('a menu that neither side holds', () => {
  const win = { width: 1366, height: 768 }
  const size = { width: 267, height: 485 }
  const btn = (left: number, top = 402) => ({ top, bottom: top + 36, left, right: left + 36 })
  it('stands whole beside its button where the window has room', () => {
    const p = menuPlace(btn(1287), size, win, {})
    expect(p.maxHeight).toBeGreaterThanOrEqual(size.height)
    expect(p.top).toBeGreaterThanOrEqual(8)
    expect(p.top + size.height).toBeLessThanOrEqual(win.height - 8)
    expect(p.left + size.width).toBeLessThanOrEqual(1287 - 6)
    expect(menuPlace(btn(20), size, win, { left: true }).left).toBe(20 + 36 + 6)
  })
  it('covers its button on a phone, and scrolls only when the window is lower than the menu', () => {
    const phone = { width: 390, height: 700 }
    const p = menuPlace(btn(200, 330), size, phone, {})
    expect(p.maxHeight).toBeGreaterThanOrEqual(size.height)
    expect(p.top + size.height).toBeLessThanOrEqual(692)
    expect(menuPlace(btn(200, 150), size, { width: 390, height: 400 }, {})).toMatchObject({ top: 8, maxHeight: 384 })
  })
})

describe('the Fleet queue while the server is off', () => {
  const queue = (data: unknown, error: string | null) => createElement(FleetQueue, { state: { data, error, loaded: true, available: true } as never, reload: () => undefined, apply: () => undefined })
  it('shows no count before it was read once', async () => {
    await show(queue(null, 'RulZ AI Trainer does not answer.'))
    expect(document.querySelector('.fq-title')!.textContent).toBe('Queued per instance')
    await show(queue({ paused: false, waiting: [], starting: [], recent: [], instances: [], by_instance: {}, looking: false, looked: null }, null))
    expect(document.querySelector('.fq-title')!.textContent).toBe('Queued per instance0')
  })
})

describe('the Send dialog and the ticket in a low window', () => {
  it('only the body of the Send dialog scrolls, so its footer stays in view', () => {
    const c = css('train.css')
    expect(c).not.toContain('max-height: 70vh')
    expect(c).toMatch(/body \.rz-dialog:has\(\.sd-dlg\) \{ overflow: hidden; \}/)
    expect(c).toMatch(/body \.rz-dialog:has\(\.sd-dlg\) > \.rz-dialog__body \{[^}]*min-height: 0;[^}]*overflow: hidden auto;/)
  })
  it('a dialog with steps starts each step at its top', async () => {
    const at = (step: string) => createElement(Dialog, { title: 'Send', step, foot: null, onClose: () => undefined, children: step })
    await show(at('offers'))
    const body = document.querySelector('.rz-dialog__body')!
    body.scrollTop = 120
    await show(at('offers'))
    expect(body.scrollTop).toBe(120)
    await show(at('plan'))
    expect(body.scrollTop).toBe(0)
  })
  it('the whole foot of the ticket stays in view, its other ways in one low row', () => {
    const low = css('guided.css').split('@media (max-height: 799.98px) and (min-width: 1240px) {')[1].split('\n}')[0]
    expect(low).toMatch(/\.tp-sum \.sp-foot \{ position: sticky; bottom: 0;/)
    expect(low).not.toContain('calc(-1')
    expect(low).toMatch(/\.sp-pair \{ grid-template-columns: repeat\(4, /)
  })
})
