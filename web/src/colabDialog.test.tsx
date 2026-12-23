// @vitest-environment happy-dom
// Google Colab's window on the Train page against a stubbed server: pack with progress, bring back, what is refused.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const store = { settleOk: true }
vi.mock('./trainData', () => ({
  draftStore: { settle: async () => store.settleOk, current: () => ({ id: 'd1', rev: 7 }), load: async () => undefined, getSnapshot: () => ({ unsent: {} }) }
}))
import { ColabDialog, resultText, type ColabResult } from './ColabDialog'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true
const json = (status: number, body: unknown) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })
const row = (o: Partial<ColabResult> = {}): ColabResult => ({ job: 'old-run', step: 40, total: 40, state: 'done', updated: 1, here: false, blocked: false, ...o })
const info = (o = {}) => ({ folder: 'G:/My Drive/RulzTrainer', on_drive: true, drive_found: true, runs: '', notebook: 'https://colab.research.google.com/x', results: [row(), row({ job: 'mine', blocked: true })], task: { state: 'idle' }, ...o })
const plan = (o = {}) => ({
  job: 'anna', can_pack: true, warnings: ['It starts again.'], notes: [], zips: [], datasets_bytes: 5, blockers: [],
  datasets: [{ name: 'anna', files: 3, bytes: 5, kind: 'folder' }],
  files: [{ key: 'f0', name: 'm.safetensors', bytes: 9, kind: 'file', options: [{ key: 'include', label: 'Put it in the package' }, { key: 'standard', label: 'Use the standard file' }], default: 'standard' }], ...o
})

describe('the Google Colab window', () => {
  let host: HTMLDivElement
  let root: Root
  beforeEach(() => { store.settleOk = true; host = document.createElement('div'); document.body.appendChild(host); root = createRoot(host) })
  afterEach(() => { act(() => root.unmount()); host.remove(); vi.unstubAllGlobals() })
  const wait = (ms = 20) => act(async () => { await new Promise((r) => setTimeout(r, ms)) })
  const press = (el: Element) => act(async () => { el.dispatchEvent(new MouseEvent('click', { bubbles: true })) })
  const btn = (label: string) => [...document.querySelectorAll('button')].find((b) => b.textContent === label) as HTMLButtonElement
  const open = async (answers: Record<string, (body: Record<string, unknown>) => Response>) => {
    const posts: Record<string, Record<string, unknown>> = {}
    vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
      const path = url.split('/api/v1')[1]
      const body = init?.body ? JSON.parse(String(init.body)) : {}
      if (init?.method === 'POST') posts[path] = body
      return answers[path]?.(body) ?? json(404, { code: 'nf', message: 'nf' })
    }))
    await act(async () => { root.render(createElement(ColabDialog, { onClose: () => undefined })) })
    await wait()
    return posts
  }

  it('packs the draft into the folder with the choices, and says when it is packed', async () => {
    let asked = 0
    const posts = await open({
      '/colab': () => json(200, info()), '/colab/preview': () => json(200, plan()), '/colab/results': () => json(200, info()),
      '/colab/pack': () => json(202, { state: 'going', kind: 'pack', job: 'anna', done: 0, total: 10 }),
      '/colab/task': () => { asked += 1; return json(200, { state: 'done', kind: 'pack', job: 'anna', path: 'G:/x/anna.rulzrun.zip', bytes: 14, on_drive: true }) }
    })
    expect(document.body.textContent).toContain('It starts again.')
    expect(document.querySelector('a[href="https://colab.research.google.com/x"]')!.getAttribute('rel')).toContain('noopener')
    await press(btn('Pack the run'))
    expect(posts['/colab/pack']).toEqual({ id: 'd1', rev: 7, folder: 'G:/My Drive/RulzTrainer', choices: { f0: 'standard' } })
    expect(document.querySelector('[role="progressbar"]')).toBeTruthy()
    expect(btn('Pack the run').disabled).toBe(true)
    await wait(400)
    expect(asked).toBe(1)
    expect(document.body.textContent).toContain('Packed anna')
    expect(btn('Pack the run').disabled).toBe(false)
  })
  it('copies a saved run back, never one whose name is taken', async () => {
    const posts = await open({ '/colab': () => json(200, info()), '/colab/preview': () => json(200, plan()), '/colab/bring': () => json(202, { state: 'going', kind: 'bring', job: 'old-run' }) })
    expect(document.querySelector<HTMLButtonElement>('[data-result="mine"] button')!.disabled).toBe(true)
    await press(document.querySelector('[data-result="old-run"] button')!)
    expect(posts['/colab/bring']).toEqual({ folder: 'G:/My Drive/RulzTrainer', job: 'old-run' })
  })
  it('says what blocks the package, and still offers the results', async () => {
    await open({ '/colab': () => json(200, info({ on_drive: false, drive_found: false })), '/colab/preview': () => json(200, plan({ can_pack: false, blockers: [{ key: 'datasets', path: 'x', reason: 'missing dataset folder' }] })) })
    expect(btn('Pack the run').disabled).toBe(true)
    expect(document.body.textContent).toContain('The dataset folder is not on this PC')
    expect(document.querySelector('[data-colab="not-drive"]')!.textContent).toContain('drive.google.com')
    expect(document.querySelector('[data-colab="by-hand"]')!.textContent).toContain('G:/My Drive/RulzTrainer')
    expect(document.querySelector<HTMLButtonElement>('[data-result="old-run"] button')!.disabled).toBe(false)
  })
  it('an unsaved edit is never packed; another device gets the reason', async () => {
    store.settleOk = false
    await open({ '/colab': () => json(403, { error: 'local_only', message: 'Only on this PC.' }) })
    expect(document.querySelector('.sd-err')!.textContent).toContain('Only on this PC.')
    expect(document.querySelector('.cb-pack')).toBeNull()
  })
  it('names the state of a saved run', () => {
    expect(resultText(row({ state: 'unfinished', step: 5, here: true }))).toBe('Not finished · step 5 of 40 · already on this PC')
    expect(resultText(row({ state: 'error', total: 0 }))).toBe('Ended with an error')
  })
})
