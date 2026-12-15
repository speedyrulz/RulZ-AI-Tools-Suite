// @vitest-environment happy-dom
// Send to (docs/send-to-contract.md, docs/new-ui-contract.md "Send to") through the real components with a fake server:
// the "Folder sent from <app>" line with Use as dataset and Dismiss (shown to a page on this PC only, no primary button),
// Use as dataset ADDS the folder to the ticked datasets and changes no other setting, the app's own refusal keeps the line,
// a folder another window took first is said, a failed check is a dismissable message; and the Files list's Send to
// RulZ Studio button (one file, this PC only, the same replace question and folder dialog as Copy to ComfyUI).
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { SentFolders } from './SentFolders'
import { FilesView, STUDIO_PAIR_REASON } from './FilesView'
import { forgetSent, sentText, type SentEntry, type SentState } from './sentModel'
import { draftStore } from './trainData'
import { useToasts } from './toast'
import { draftFixture } from './trainFixtures'
import type { SavedAnswer, StatusAnswer } from './runTypes'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const entry = (over: Partial<SentEntry> = {}): SentEntry => ({ id: 'e1', sender: 'training-captioner', from: 'RulZ Training Captioner', path: 'F:\\cats', problem: null, ...over })

interface Reply { status: number; body: unknown }
class Server {
  calls: { method: string; path: string; body: unknown }[] = []
  sendto: SentState = { local: true, receiving: true, inbox: [entry()], version: 1 }
  use: Reply = { status: 200, body: { ok: true, added: 'datasets\\cats', message: 'Added datasets\\cats to the datasets ticked for the next run. Your other datasets and settings are unchanged.' } }
  dismissed: Reply = { status: 200, body: { ok: true, already: false } }
  studio: Reply[] = []
  saved: SavedAnswer = { groups: [], states: [], zips: { loras: null, logs: null, probes: null, samples: null }, comfyui: true, send_studio: true }
  rev = 12
  values: Record<string, unknown> = { ...draftFixture().values }
  handle(url: string, method: string, body: unknown): Reply {
    const [path] = url.split('?')
    this.calls.push({ method, path, body })
    if (path === '/api/v1/sendto') return { status: 200, body: this.sendto }
    if (path.endsWith('/use')) {
      if (this.use.status < 400) this.sendto = { ...this.sendto, inbox: [] }
      return this.use
    }
    if (path.endsWith('/dismiss')) { this.sendto = { ...this.sendto, inbox: [] }; return this.dismissed }
    if (path === '/api/v1/draft' && method === 'GET') return { status: 200, body: draftFixture({ rev: this.rev, values: this.values }) }
    if (path === '/api/v1/draft' && method === 'PATCH') {
      const b = body as { set?: Record<string, unknown> }
      this.rev += 1
      this.values = { ...this.values, ...(b.set ?? {}) }
      return { status: 200, body: draftFixture({ rev: this.rev, values: this.values }) }
    }
    if (path.endsWith('/saved')) return { status: 200, body: this.saved }
    if (path.endsWith('/send-to-studio')) return this.studio.shift() ?? { status: 200, body: { sent: true, result: 'copied', copied: ['C:\\loras\\a.safetensors'], message: 'Asked the launcher to open this in RulZ Studio' } }
    return { status: 404, body: { error: 'not_found', message: 'not found' } }
  }
  count(re: RegExp): number { return this.calls.filter((c) => re.test(c.path)).length }
  last(re: RegExp) { return [...this.calls].reverse().find((c) => re.test(c.path)) }
}
function install(s: Server): void {
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    const r = s.handle(String(url), init?.method ?? 'GET', init?.body ? JSON.parse(String(init.body)) : undefined)
    return { ok: r.status < 400, status: r.status, text: async () => JSON.stringify(r.body), headers: new Headers() } as Response
  })
}

const flush = () => act(async () => { for (let i = 0; i < 30; i++) await Promise.resolve() })
const advance = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms) })
async function until(cond: () => boolean, what: string): Promise<void> {
  for (let i = 0; i < 60; i++) {
    if (cond()) return
    await advance(100)
    await flush()
  }
  throw new Error(`timed out waiting for ${what}`)
}
let root: Root | null = null
let host: HTMLElement | null = null
async function mount(node: ReturnType<typeof createElement>): Promise<void> {
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(node) })
  await flush()
}
beforeEach(() => { vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] }); forgetSent(); history.replaceState(null, '', '/app/runs') })
afterEach(async () => {
  if (root) await act(async () => { root!.unmount() })
  root = null
  host?.remove()
  host = null
  vi.unstubAllGlobals()
  vi.useRealTimers()
})
const click = async (el: Element) => { await act(async () => { el.dispatchEvent(new MouseEvent('click', { bubbles: true })) }); await flush() }
const text = () => host?.textContent ?? ''
const button = (label: string): HTMLButtonElement | undefined => [...(host ?? document.body).querySelectorAll('button')].find((b) => (b.textContent ?? '').trim() === label)

function Toaster() {
  const t = useToasts()
  return createElement('div', { id: 'toasts' }, t.map((x) => createElement('p', { key: x.id, className: `toast-${x.tone}` }, x.text)))
}
const toasts = () => [...document.querySelectorAll('#toasts p')].map((p) => p.textContent)
/** The newest notice (the toast store outlives a test, so an older test's notice may still be in the list). */
const newest = (): { text: string; error: boolean; info: boolean } => {
  const p = [...document.querySelectorAll('#toasts p')].at(-1)
  return { text: p?.textContent ?? '', error: !!p?.classList.contains('toast-error'), info: !!p?.classList.contains('toast-info') }
}
const said = (part: string) => () => toasts().some((t) => (t ?? '').includes(part))
const withToasts = () => createElement('div', null, createElement(SentFolders), createElement(Toaster))

describe('the line for a folder another RulZ app sent', () => {
  it('says where it came from and has no primary button', async () => {
    const s = new Server(); install(s)
    await mount(createElement(SentFolders))
    await until(() => text().includes('Folder sent from'), 'the line')
    expect(text()).toContain('Folder sent from RulZ Training Captioner: F:\\cats')
    expect(sentText(entry())).toBe('Folder sent from RulZ Training Captioner: F:\\cats')
    expect(button('Use as dataset')).toBeTruthy()
    expect(button('Dismiss')).toBeTruthy()
    expect(host!.querySelector('.rz-btn--primary')).toBeNull()
  })

  it('shows nothing to a page that is not on this PC, or when the inbox is empty', async () => {
    const s = new Server(); install(s)
    s.sendto = { local: false, receiving: true, inbox: [entry()], version: 1 } // (the server sends none; a stray one is not shown)
    await mount(createElement(SentFolders))
    await advance(100); await flush()
    expect(text()).toBe('')
    s.sendto = { local: true, receiving: true, inbox: [], version: 2 }
    await advance(2100); await flush()
    expect(text()).toBe('')
  })

  it('reads the inbox again every 2 seconds, and a line another window answered goes away', async () => {
    const s = new Server(); install(s)
    s.sendto = { local: true, receiving: true, inbox: [], version: 0 }
    await mount(createElement(SentFolders))
    const before = s.count(/\/sendto$/)
    s.sendto = { local: true, receiving: true, inbox: [entry()], version: 1 }
    await advance(2100); await flush()
    expect(s.count(/\/sendto$/)).toBeGreaterThan(before)
    expect(text()).toContain('F:\\cats')
    s.sendto = { local: true, receiving: true, inbox: [], version: 2 }
    await advance(2100); await flush()
    expect(text()).toBe('')
  })

  it('Use as dataset adds the folder to the ticked datasets, changes no other setting and shows the Train page', async () => {
    const s = new Server(); install(s)
    await mount(withToasts())
    await until(() => !!button('Use as dataset'), 'the button')
    await draftStore.load()
    draftStore.set('datasets', [{ path: 'datasets\\old', resolutions: [1], repeats: 1 }])
    await draftStore.flush()
    const patchesBefore = s.count(/\/draft$/)
    let changed = 0
    window.addEventListener('rulz:datasets-changed', () => { changed += 1 })
    await click(button('Use as dataset')!)
    await until(() => s.count(/\/use$/) === 1 && location.pathname === '/app/train' && said('Your other datasets')(), 'the answer')
    expect(s.last(/\/use$/)!.method).toBe('POST')
    const patch = s.last(/\/draft$/)!
    expect(s.count(/\/draft$/)).toBeGreaterThan(patchesBefore)
    const set = (patch.body as { set: Record<string, unknown[]> }).set
    expect(Object.keys(set)).toEqual(['datasets']) // nothing else changes
    expect((set.datasets as { path: string }[]).map((r) => r.path)).toEqual(['datasets\\old', 'datasets\\cats'])
    expect(toasts().join(' ')).toContain('Your other datasets and settings are unchanged')
    expect(changed).toBe(1) // (an open dataset list reads the server's list again)
    await until(() => text() === '', 'the line to go')
  })

  it('keeps the line when the app refuses the folder, and says the app\'s own words', async () => {
    const s = new Server(); install(s)
    s.use = { status: 400, body: { error: 'dataset', message: 'That is the datasets folder itself. Pick a folder inside it.' } }
    await mount(withToasts())
    await until(() => !!button('Use as dataset'), 'the button')
    const patches = s.count(/\/draft$/)
    s.sendto = { ...s.sendto, inbox: [entry()] }
    await click(button('Use as dataset')!)
    await until(said('datasets folder itself'), 'the refusal')
    expect(newest()).toEqual({ text: 'That is the datasets folder itself. Pick a folder inside it.', error: true, info: false })
    expect(s.last(/\/draft$/)?.method).not.toBe('PATCH')
    expect(s.count(/\/draft$/)).toBe(patches + 1) // (the draft was only read)
    expect(location.pathname).toBe('/app/runs') // (stays where it was)
    await until(() => text().includes('F:\\cats'), 'the line still there')
    expect(button('Dismiss')).toBeTruthy()
  })

  it('says so when another window answered first', async () => {
    const s = new Server(); install(s)
    s.use = { status: 409, body: { error: 'gone', message: 'Another window already answered this one.' } }
    await mount(withToasts())
    await until(() => !!button('Use as dataset'), 'the button')
    await click(button('Use as dataset')!)
    await until(said('Another window already'), 'the notice')
    expect(newest()).toEqual({ text: 'Another window already answered this one.', error: false, info: true })
    expect(s.count(/\/draft$/)).toBeGreaterThanOrEqual(1)
    expect(s.calls.some((c) => c.method === 'PATCH')).toBe(false)
  })

  it('Dismiss drops the line and sends nothing else', async () => {
    const s = new Server(); install(s)
    await mount(createElement(SentFolders))
    await until(() => !!button('Dismiss'), 'the button')
    await click(button('Dismiss')!)
    await until(() => s.count(/\/dismiss$/) === 1, 'the dismissal')
    await until(() => text() === '', 'the line to go')
    expect(s.count(/\/use$/)).toBe(0)
    expect(s.calls.some((c) => c.method === 'PATCH')).toBe(false)
  })

  it('a hand-over that failed its check is its message with Dismiss only', async () => {
    const s = new Server(); install(s)
    s.sendto = { local: true, receiving: true, version: 1, inbox: [entry({ path: null, problem: 'RulZ Training Captioner sent something that cannot be used: it is damaged.' })] }
    await mount(createElement(SentFolders))
    await until(() => text().includes('damaged'), 'the message')
    expect(button('Use as dataset')).toBeUndefined()
    expect(button('Dismiss')).toBeTruthy()
  })
})

// ---------------------------------------------------------------- the Files list

const file = (name: string) => ({ name, url: `/dl/${name}`, size: 1024, modified: null, step: 100, kind: 'lora', likeness: null, best: false })
const answer = (): StatusAnswer => ({ id: 'history:a', canonical: 'history:a', kind: 'run', state: 'finished', interrupted: false, where: 'pc', files: true, status: null, record: null, activity: null, notes: {} } as unknown as StatusAnswer)
const filesView = () => createElement('div', null, createElement(FilesView, { answer: answer(), isLive: false }), createElement(Toaster))
const studioButtons = () => [...host!.querySelectorAll('button')].filter((b) => (b.textContent ?? '').includes('Send to RulZ Studio')) as HTMLButtonElement[]

describe('Send to RulZ Studio in the Files list', () => {
  it('is a secondary button beside Copy to ComfyUI, on this PC with a launcher only', async () => {
    const s = new Server(); install(s)
    s.saved.groups = [{ title: 'LoRA files', files: [file('a.safetensors')] }]
    await mount(filesView())
    await until(() => text().includes('a.safetensors'), 'the files')
    const [b] = studioButtons()
    expect(b).toBeTruthy()
    expect(b.className).toContain('rz-btn--secondary')
    expect(b.className).not.toContain('rz-btn--primary')
    expect(text()).toContain('Copy to ComfyUI')
  })

  it('is hidden when the server does not offer it (a remote page, no launcher, no ComfyUI copy)', async () => {
    for (const over of [{ send_studio: false }, { send_studio: undefined }, { comfyui: false }]) {
      const s = new Server(); install(s)
      s.saved = { ...s.saved, ...over, groups: [{ title: 'LoRA files', files: [file('a.safetensors')] }] }
      await mount(filesView())
      await until(() => text().includes('a.safetensors'), 'the files')
      expect(studioButtons()).toHaveLength(0)
      await act(async () => { root!.unmount() }); root = null; host!.remove(); host = null
    }
  })

  it('copies and asks the launcher in one request, and says what it did', async () => {
    const s = new Server(); install(s)
    s.saved.groups = [{ title: 'LoRA files', files: [file('a.safetensors')] }]
    await mount(filesView())
    await until(() => studioButtons().length === 1, 'the button')
    await click(studioButtons()[0])
    await until(() => s.count(/send-to-studio$/) === 1, 'the request')
    expect(s.last(/send-to-studio$/)!.body).toEqual({ name: 'a.safetensors' })
    expect(s.count(/\/comfyui$/)).toBe(0) // (the one request does the copy too)
    await until(said('Asked the launcher'), 'the notices')
    expect(toasts()).toContain('Asked the launcher to open this in RulZ Studio')
    expect(toasts().join(' ')).toContain('Copied a.safetensors')
  })

  it('asks the same replace question and sends again with the answer', async () => {
    const s = new Server(); install(s)
    s.saved.groups = [{ title: 'LoRA files', files: [file('a.safetensors')] }]
    s.studio = [{ status: 409, body: { error: 'exists', message: 'a.safetensors is already in the ComfyUI folder and is a different file.' } }]
    await mount(filesView())
    await until(() => studioButtons().length === 1, 'the button')
    await click(studioButtons()[0])
    await until(() => text().includes('A different file is already there') || document.body.textContent!.includes('A different file is already there'), 'the question')
    const keep = [...document.body.querySelectorAll('button')].find((b) => b.textContent === 'Keep both')!
    await click(keep)
    await until(() => s.count(/send-to-studio$/) === 2, 'the second request')
    expect(s.last(/send-to-studio$/)!.body).toEqual({ name: 'a.safetensors', how: 'both' })
    expect(s.count(/\/comfyui$/)).toBe(0)
  })

  it('shows the refusal in the app\'s words and nothing was copied', async () => {
    const s = new Server(); install(s)
    s.saved.groups = [{ title: 'LoRA files', files: [file('a.safetensors')] }]
    s.studio = [{ status: 409, body: { error: 'refused', message: 'Not sent to RulZ Studio. a.safetensors is a fine-tune delta file. Extract a LoRA from it first.' } }]
    await mount(filesView())
    await until(() => studioButtons().length === 1, 'the button')
    await click(studioButtons()[0])
    await until(said('Not sent to RulZ Studio.'), 'the refusal')
    expect(newest().error).toBe(true)
  })

  it('is off for an expert pair, with the reason', async () => {
    const s = new Server(); install(s)
    s.saved.groups = [{ title: 'Wan pair', files: [file('j_high_noise.safetensors'), file('j_low_noise.safetensors')] }]
    await mount(filesView())
    await until(() => text().includes('j_high_noise'), 'the files')
    const bs = studioButtons()
    expect(bs).toHaveLength(2)
    expect(bs.every((b) => b.disabled && b.title === STUDIO_PAIR_REASON)).toBe(true)
    await click(bs[0])
    expect(s.count(/send-to-studio$/)).toBe(0)
  })
})

