// @vitest-environment happy-dom
// SaladCloud's screens over a stubbed server: the card in Settings, the part of the GPUs page, and the dialog that sends a run.
import { act, createElement, type ReactElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { LOCAL_REASON } from './gpusModel'
import { big, saladAccount, saladMachine, saladPreview, saladSend } from './saladFixtures'
import type { SaladAccount, SaladMachine, SaladPreview, SaladSend } from './saladModel'
import { forgetGpuRoutes, pressKeys } from './useGpus'

vi.mock('./trainData', () => ({
  draftStore: { settle: async () => true, current: () => ({ id: 'd1', rev: 7 }), load: async () => undefined, getSnapshot: () => ({ unsent: {} }) }
}))
import { SaladPanel } from './SaladPanel'
import { SaladSendDialog } from './SaladSendDialog'
import { SaladSettings } from './SaladSettings'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

interface Call { method: string; path: string; body: Record<string, unknown> | null }
class Server {
  account: SaladAccount = saladAccount()
  sends: SaladSend[] = []
  machines: SaladMachine[] = []
  others: SaladMachine[] = []
  preview: SaladPreview = saladPreview()
  key = { set: true, from: 'saved', line: 'Saved on this PC (…1234).', local: true }
  check: unknown = { ok: true, machines: 0, message: null }
  answers: Record<string, [number, unknown]> = {}
  calls: Call[] = []
  of = (method: string, path: string) => this.calls.filter((c) => c.method === method && c.path === path)
  fetch = async (url: string, init?: RequestInit): Promise<Response> => {
    const method = init?.method ?? 'GET'
    const path = url.replace('/api/v1', '')
    this.calls.push({ method, path, body: init?.body ? JSON.parse(String(init.body)) : null })
    const [status, body] = this.answers[`${method} ${path}`] ?? this.usual(method, path)
    return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })
  }
  usual(method: string, path: string): [number, unknown] {
    if (path === '/salad') return [200, this.account]
    if (path === '/salad/account') return [200, this.account]
    if (path === '/salad/check') return [200, this.check]
    if (path === '/salad/ssh') return [200, { key: 'ssh-ed25519 AAAA made-up', message: null }]
    if (path === '/salad/free') return [200, { free: { high: 3, medium: 12 } }]
    if (path === '/salad/preview') return [200, this.preview]
    if (path === '/salad/sends') return method === 'POST' ? [200, { state: 'sent', send: this.sends[0] ?? saladSend(), message: 'On its way.', repeat: false }] : [200, { sends: this.sends, runs_here: true }]
    if (path === '/salad/machines') return [200, { machines: this.machines }]
    if (path === '/salad/machines?look=1') return [200, { machines: [...this.machines, ...this.others] }]
    if (path === '/settings/keys') return [200, { keys: { salad: this.key } }]
    if (path === '/settings/keys/salad') return [200, this.key]
    if (path.startsWith('/salad/sends/')) return [200, { send: this.sends[0] }]
    if (path.endsWith('/limit')) return [200, { machine: this.machines[0] }]
    if (path.startsWith('/salad/machines/')) return [200, { ok: true }]
    return [404, { error: 'not_found', message: 'nf' }]
  }
}

let s: Server
let host: HTMLDivElement
let root: Root
const flush = () => act(async () => { await new Promise((r) => setTimeout(r, 15)) })
const show = async (el: ReactElement) => { await act(async () => { root.render(el) }); await flush() }
const q = <T extends HTMLElement = HTMLElement>(sel: string): T => {
  const e = document.querySelector<T>(sel)
  if (!e) throw new Error(`nothing at ${sel} in ${document.body.textContent?.slice(0, 400)}`)
  return e
}
const btn = (text: string, within = 'body') => [...q(within).querySelectorAll('button')].find((b) => b.textContent?.trim() === text) as HTMLButtonElement
const click = async (e: HTMLElement) => { await act(async () => { e.dispatchEvent(new MouseEvent('click', { bubbles: true })) }); await flush() }
const type = async (label: string, value: string) => {
  const e = q<HTMLInputElement | HTMLSelectElement>(`[aria-label="${label}"]`)
  await act(async () => {
    Object.getOwnPropertyDescriptor(Object.getPrototypeOf(e), 'value')!.set!.call(e, value)
    e.dispatchEvent(new Event(e instanceof HTMLSelectElement ? 'change' : 'input', { bubbles: true }))
  })
  await flush()
}
const text = () => document.body.textContent ?? ''

beforeEach(() => {
  forgetGpuRoutes()
  pressKeys['held'].clear()
  s = new Server()
  vi.stubGlobal('fetch', vi.fn(s.fetch))
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
})
afterEach(() => { act(() => root.unmount()); host.remove(); vi.unstubAllGlobals() })

describe('Settings > SaladCloud', () => {
  it('saves the two names, and asks SaladCloud whether all of it is right', async () => {
    s.account = saladAccount({ ready: false, organization: '', project: '' })
    await show(<SaladSettings />)
    expect(btn('Save the names').disabled).toBe(true)
    await type('Organization', ' my-org ')
    await type('Project', 'my-project')
    s.account = saladAccount()
    await click(btn('Save the names'))
    expect(s.of('PUT', '/salad/account')[0].body).toEqual({ organization: 'my-org', project: 'my-project' })
    expect(s.of('POST', '/salad/check')).toHaveLength(1)
    expect(q('[data-salad-check]').textContent).toBe('Connected. SaladCloud accepts the key, the organization and the project.')
  })
  it('a new key is checked at once, and never shown', async () => {
    s.check = { ok: false, machines: null, message: 'SaladCloud does not accept this API key.' }
    await show(<SaladSettings />)
    await type('New SaladCloud API key', 'wrong-paste')
    await click(btn('Set'))
    expect(s.of('PUT', '/settings/keys/salad')[0].body).toEqual({ token: 'wrong-paste' })
    expect(q('[data-salad-check]').textContent).toBe('SaladCloud does not accept this API key.')
    expect(q('[data-salad-check]').getAttribute('role')).toBe('alert')
    expect(document.body.innerHTML).not.toContain('wrong-paste')
  })
  it('does not ask while something is still missing', async () => {
    s.account = saladAccount({ ready: false, organization: '', project: '' })
    await show(<SaladSettings />)
    expect(btn('Check the connection').disabled).toBe(true)
    await type('New SaladCloud API key', 'k')
    await click(btn('Set'))
    expect(s.of('POST', '/salad/check')).toHaveLength(0)
  })
  it('says before a removal that a machine could not be stopped any more, not that other apps lose the key', async () => {
    await show(<SaladSettings />)
    await click(btn('Remove'))
    expect(q('.rz-dialog').textContent).toContain('cannot stop a SaladCloud machine without it')
    expect(q('.rz-dialog').textContent).not.toContain('Hugging Face')
  })
  it('shows the public ssh key only after a click, with the steps', async () => {
    await show(<SaladSettings />)
    expect(s.of('GET', '/salad/ssh')).toHaveLength(0)
    await click(btn('Show the ssh key'))
    expect(q<HTMLTextAreaElement>('[aria-label="Public ssh key of this PC"]').value).toBe('ssh-ed25519 AAAA made-up')
    expect(text()).toContain('SSH Keys')
  })
  it('names that come from the environment are not edited here', async () => {
    s.account = saladAccount({ from_env: ['organization', 'project'] })
    await show(<SaladSettings />)
    expect(q<HTMLInputElement>('[aria-label="Organization"]').disabled).toBe(true)
    expect(text()).toContain('environment variable')
  })
  it('is only to be looked at from another device', async () => {
    s.account = saladAccount({ local: false })
    s.key = { ...s.key, local: false }
    await show(<SaladSettings />)
    expect([...document.querySelectorAll('button')].filter((b) => !b.disabled)).toEqual([])
    expect([...document.querySelectorAll('input')].filter((b) => !b.disabled)).toEqual([])
    expect(text()).toContain('Only from a browser on this PC')
  })
})

describe('GPUs > SaladCloud', () => {
  it('leads to Settings while it is not set up', async () => {
    s.account = saladAccount({ ready: false, key: false })
    await show(<SaladPanel />)
    expect(text()).toContain('SaladCloud is not set up yet')
    expect(q('a[href="/app/settings"]')).toBeTruthy()
  })
  it('shows what runs and what it costs, and stops a machine from any device after a question', async () => {
    s.account = saladAccount({ open: 1, per_hour: 0.25, local: false })
    s.machines = [saladMachine()]
    s.sends = [saladSend()]
    await show(<SaladPanel />)
    expect(q('[aria-label="SaladCloud account"]').textContent).toContain('$0.250/h')
    const card = `[data-machine="${s.machines[0].id}"]`
    expect(q(card).textContent).toContain('$1.25 of $5.00 spent')
    expect(btn('Change the limit', card).disabled).toBe(true)
    await click(btn('Stop the machine', card))
    expect(s.calls.some((c) => c.method === 'POST')).toBe(false)
    expect(q('.rz-dialog').textContent).toContain('What is not on this PC yet is lost')
    await click(btn('Stop it now', '.rz-dialog'))
    expect(s.of('POST', '/salad/machines/salad%3Arulz-trainer-abcd1234/stop')[0].body).toEqual({ confirm: true, project: 'aaaa1111' })
  })
  it('stops a run so that its files come first', async () => {
    s.sends = [saladSend()]
    await show(<SaladPanel />)
    await click(btn('Stop the run'))
    expect(q('.rz-dialog').textContent).toContain('its files come to this PC')
    await click(btn('Stop the run', '.rz-dialog'))
    expect(s.of('POST', '/salad/sends/s1/stop')[0].body).toEqual({ confirm: true })
  })
  it('an alert of a machine is loud, and a stop can be asked again', async () => {
    s.machines = [saladMachine({ want: 'stop', state: 'stopping', alert: 'It is still running after 10 minutes. Stop it in the SaladCloud Portal (portal.salad.com).' })]
    await show(<SaladPanel />)
    expect(q('[data-machine] [role="alert"]').textContent).toContain('still running')
    expect(q('[data-machine] a').getAttribute('href')).toBe('https://portal.salad.com')
    expect(btn('Stop the machine', '[data-machine]')).toBeTruthy()
  })
  it('changes the limit, and refuses one that is spent already', async () => {
    s.machines = [saladMachine()]
    await show(<SaladPanel />)
    await click(btn('Change the limit'))
    await type('New spending limit in dollars', '1')
    expect(btn('Save the limit', '.rz-dialog').disabled).toBe(true)
    await type('New spending limit in dollars', '8')
    expect(q('.rz-dialog').textContent).toContain('27.0 h')
    await click(btn('Save the limit', '.rz-dialog'))
    expect(s.of('POST', '/salad/machines/salad%3Arulz-trainer-abcd1234/limit')[0].body).toEqual({ dollars: 8, project: 'aaaa1111' })
  })
  it('leaves a machine alone only after saying that it may still cost money', async () => {
    s.machines = [saladMachine({ alert: 'It cannot be seen.', can_forget: true })]
    await show(<SaladPanel />)
    await click(btn('Leave it alone'))
    expect(q('.rz-dialog').textContent).toContain('may still cost money')
    await click(btn('I have checked it', '.rz-dialog'))
    expect(s.of('POST', '/salad/machines/salad%3Arulz-trainer-abcd1234/forget').map((c) => c.body)).toEqual([{ confirm: true, project: 'aaaa1111' }])
  })
  it('asks SaladCloud for machines that are not in this app\'s list only on a click', async () => {
    s.others = [saladMachine({ id: 'salad:by-hand', label: 'by-hand', ours: false, limit: null, spent: null, send: null, job: null })]
    await show(<SaladPanel />)
    expect(s.of('GET', '/salad/machines?look=1')).toHaveLength(0)
    await click(btn('Look on SaladCloud'))
    expect(q('[data-machine="salad:by-hand"]').textContent).toContain('made by hand, or by this app on another PC')
  })
  it('shows machines of one name in two projects, and stops the one that was clicked', async () => {
    s.machines = [saladMachine({ open: false, on: false, state: 'gone', want: 'gone' })]
    s.others = [saladMachine({ project: 'bbbb2222', ours: false, want: null, limit: null, spent: null, send: null, job: null })]
    await show(<SaladPanel />)
    await click(btn('Look on SaladCloud'))
    expect(q('.gp-sd summary').textContent).toBe('1 machine has ended')
    expect(document.querySelectorAll('[aria-label="SaladCloud machines"] [data-machine]')).toHaveLength(1)
    await click(btn('Stop the machine', '[aria-label="SaladCloud machines"]'))
    await click(btn('Stop it now', '.rz-dialog'))
    expect(s.of('POST', '/salad/machines/salad%3Arulz-trainer-abcd1234/stop')[0].body).toEqual({ confirm: true, project: 'bbbb2222' })
  })
  it('a machine that ended since the look is not shown as one that still runs', async () => {
    s.machines = [saladMachine()]
    s.sends = [saladSend()]
    await show(<SaladPanel />)
    await click(btn('Look on SaladCloud'))
    s.machines = [saladMachine({ open: false, on: false, state: 'gone', want: 'gone' })]
    await click(btn('Stop the run')) // (its machine ends with it)
    await click(btn('Stop the run', '.rz-dialog'))
    expect(q('.gp-sd summary').textContent).toBe('1 machine has ended')
    expect(document.querySelector('[aria-label="SaladCloud machines"]')).toBeNull()
    expect(s.of('GET', '/salad/machines?look=1')).toHaveLength(2)
  })
})

describe('Send to SaladCloud', () => {
  const open = () => show(createElement(SaladSendDialog, { onClose: () => undefined }))
  const pick = (id: string) => click(q(`[data-gpu="${id}"] [role="checkbox"]`))
  const press = async (status: number, answer: object) => {
    await open()
    await pick('g3090')
    await type('Spending limit in dollars', '5')
    await click(q('[data-confirm="uploads"] [role="checkbox"]'))
    s.answers['POST /salad/sends'] = [status, answer]
    const seen: string[] = []
    Element.prototype.scrollIntoView = function (this: Element) { seen.push(this.textContent ?? '') }
    await click(btn('Send'))
    return seen
  }

  it('says why nothing was ordered beside the button that was pressed', async () => {
    const seen = await press(409, { state: 'refused', error: 'quota', message: 'All machines are taken.' })
    expect(q('.sd-prev > :last-child').textContent).toBe('All machines are taken.')
    expect(q('.sd-prev > :last-child').getAttribute('role')).toBe('alert')
    expect(seen).toEqual(['All machines are taken.'])
  })
  it('says at the top of the new plan why it was read again', async () => {
    const seen = await press(409, { error: 'changed', message: 'What goes up changed.' })
    expect(q('.sd-err').textContent).toContain('What goes up changed.')
    expect(seen).toEqual([q('.sd-err').textContent])
    expect(s.of('POST', '/salad/preview')).toHaveLength(2)
  })

  it('orders what was shown, and only after a GPU, a limit and the uploads are confirmed', async () => {
    await open()
    expect(s.of('POST', '/salad/preview')[0].body).toEqual({ id: 'd1', rev: 7 })
    expect(text()).toContain('belongs to someone else')
    expect(btn('Send').disabled).toBe(true)
    await pick('g3090')
    expect(q('[data-blocked]').textContent).toBe('Type a spending limit in dollars.')
    await type('Spending limit in dollars', '5')
    expect(text()).toContain('Pays for about 20.0 h at $0.250/h.')
    await click(q('[data-confirm="uploads"] [role="checkbox"]'))
    expect(btn('Send').disabled).toBe(false)
    expect(s.of('POST', '/salad/sends')).toHaveLength(0)
    s.sends = [saladSend()]
    await click(btn('Send'))
    const [press] = s.of('POST', '/salad/sends')
    expect(press.body).toMatchObject({ confirm: true, preview: 'pv1', uploads_hash: 'h1', confirm_uploads: true, order: { gpus: ['g3090'], price: 0.25, dollars: 5, priority: 'high' } })
    expect(text()).toContain('On its way.')
    expect(document.querySelector('[data-salad-send="s1"]')).toBeTruthy()
    expect(btn('Send')).toBeUndefined()
  })
  it('another priority changes the prices, and a second GPU makes the higher price count', async () => {
    await open()
    await pick('g3090')
    await type('Spending limit in dollars', '6')
    await type('Priority', 'low')
    expect(text()).toContain('Pays for about 40.0 h at $0.150/h.')
    await pick('g4090')
    expect(text()).toContain('Pays for about 20.0 h at $0.300/h.')
  })
  it('a price that went up is shown again with the form as it was, and nothing goes without another press', async () => {
    await open()
    await pick('g4090')
    await type('Spending limit in dollars', '5')
    await click(q('[data-confirm="uploads"] [role="checkbox"]'))
    s.answers['POST /salad/sends'] = [409, { state: 'refused', error: 'price', message: 'The price is $0.500 per hour now, not $0.400: nothing was ordered.', new_price: 0.5 }]
    s.preview = saladPreview({ preview: 'pv2', gpus: [big({ prices: { high: 0.5 } })] })
    await click(btn('Send'))
    expect(s.of('POST', '/salad/preview')).toHaveLength(2)
    expect(q('.sd-err').textContent).toContain('$0.500 per hour now')
    expect(q<HTMLInputElement>('[aria-label="Spending limit in dollars"]').value).toBe('5')
    expect(text()).toContain('Pays for about 10.0 h at $0.500/h.')
    expect(btn('Send').disabled).toBe(true) // the uploads of the new plan are confirmed anew
    expect(s.of('POST', '/salad/sends')).toHaveLength(1)
  })
  it('counts the free machines on a click, for the chosen GPUs', async () => {
    await open()
    expect(btn('How many are free?').disabled).toBe(true)
    await pick('g3090')
    await click(btn('How many are free?'))
    expect(s.of('POST', '/salad/free')[0].body).toMatchObject({ order: { gpus: ['g3090'] } })
    expect(q('[data-free]').textContent).toContain('3')
    await pick('g4090')
    expect(document.querySelector('[data-free]')).toBeNull()
  })
  it('after no clear answer there is no second Send', async () => {
    await open()
    await pick('g3090')
    await type('Spending limit in dollars', '5')
    await click(q('[data-confirm="uploads"] [role="checkbox"]'))
    s.answers['POST /salad/sends'] = [502, { state: 'unknown', error: 'unknown', message: 'x' }]
    await click(btn('Send'))
    expect(text()).toContain('a machine may have been ordered')
    expect(btn('Send')).toBeUndefined()
  })
  it('from another device it can be read, but not sent', async () => {
    s.preview = saladPreview({ local: false })
    await open()
    expect(q('[data-blocked]').textContent).toBe(LOCAL_REASON)
    expect(btn('Send').disabled).toBe(true)
  })
  it('says when SaladCloud is not set up, or gives no list of GPUs', async () => {
    s.answers['POST /salad/preview'] = [200, saladPreview({ gpus: [], gpus_message: 'Set SALAD_API_KEY first.' })]
    await open()
    expect(q('[data-blocked]').textContent).toBe('Set SALAD_API_KEY first.')
    expect(q('a[href="/app/settings"]')).toBeTruthy()
  })
})
