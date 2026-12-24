// @vitest-environment happy-dom
// The ComfyUI folder form's info-card switch (on unless saved off, sent with Save) and what a copy says about the card.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { COMFY_CARD_HINT, COMFY_CARD_LABEL, ComfyFolderForm, type ComfyFolderState } from './ComfyFolder'
import { cardToast } from './FilesView'
import * as toasts from './toast'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

let root: Root | null = null
let host: HTMLElement | null = null
afterEach(async () => {
  if (root) await act(async () => { root!.unmount() })
  root = null
  host?.remove()
  host = null
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

const click = async (el: Element) => { await act(async () => { el.dispatchEvent(new MouseEvent('click', { bubbles: true })); for (let i = 0; i < 30; i++) await Promise.resolve() }) }

async function mount(initial: ComfyFolderState): Promise<unknown[]> {
  const sent: unknown[] = []
  vi.stubGlobal('fetch', async (_url: string, init?: RequestInit) => {
    if (init?.method === 'PUT') sent.push(JSON.parse(String(init.body)))
    return { ok: true, status: 200, text: async () => JSON.stringify({ ok: true }), headers: new Headers() } as Response
  })
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(createElement(ComfyFolderForm, { initial, onCancel: () => undefined, onSaved: () => undefined })) })
  return sent
}

const box = () => document.querySelector(`[role="checkbox"][aria-label="${COMFY_CARD_LABEL}"]`)!
const save = () => [...document.querySelectorAll('button')].find((b) => b.textContent === 'Save')!

describe('the info card switch of the ComfyUI folder', () => {
  it('is ticked when nothing is saved, has its hint, and is sent with Save', async () => {
    const sent = await mount({ folder: 'D:\\loras', subfolders: false, available: true })
    expect(box().getAttribute('aria-checked')).toBe('true')
    expect(document.body.textContent).toContain(COMFY_CARD_HINT)
    await click(box())
    await click(save())
    expect(sent).toEqual([{ folder: 'D:\\loras', subfolders: false, card: false }])
  })

  it('stays off when it was saved off', async () => {
    const sent = await mount({ folder: '', subfolders: true, card: false, available: true })
    expect(box().getAttribute('aria-checked')).toBe('false')
    await click(save())
    expect(sent).toEqual([{ folder: '', subfolders: true, card: false }])
  })

  it('says what became of the card after a copy, and nothing when there is no note', () => {
    const toast = vi.spyOn(toasts, 'toast').mockReturnValue(1)
    const answer = { ok: true, result: 'copied', targets: [], copied: [], note: '' }
    cardToast(answer as never)
    cardToast({ ...answer, card: { written: true, note: 'Info card written.' } } as never)
    cardToast({ ...answer, card: { written: false, note: 'No card.' } } as never)
    expect(toast.mock.calls).toEqual([['Info card written.', 'info'], ['No card.', 'error']])
  })
})
