// @vitest-environment happy-dom
// The log's Copy button, also where the browser gives the page no clipboard (plain http from another device).
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { LogView } from './LogView'
import * as toasts from './toast'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const LOG = { lines: ['step 1', 'step 2'], size: 12, url: null, console: ['a warning'] }
const TEXT = 'step 1\nstep 2\n--- console.log ---\na warning'

let host: HTMLDivElement
let root: Root
beforeEach(async () => {
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(LOG), { status: 200, headers: { 'content-type': 'application/json' } })))
  await act(async () => { root.render(createElement(LogView, { id: 'run1', live: false, state: 'done' })) })
  await act(async () => { await new Promise((r) => setTimeout(r, 30)) })
})
afterEach(() => {
  act(() => root.unmount())
  host.remove()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  Reflect.deleteProperty(document, 'execCommand')
})

const setClipboard = (clipboard: unknown) => vi.spyOn(navigator, 'clipboard', 'get').mockReturnValue(clipboard as Clipboard)
const setExecCommand = (f: () => boolean) => Object.defineProperty(document, 'execCommand', { value: f, configurable: true })
const pressCopy = async () => {
  const said = vi.spyOn(toasts, 'toast')
  const button = [...host.querySelectorAll('button')].find((b) => b.textContent === 'Copy')!
  await act(async () => { button.click() })
  return said.mock.calls
}

describe('the log Copy button', () => {
  it('uses the clipboard where there is one', async () => {
    const writeText = vi.fn(async () => undefined)
    setClipboard({ writeText })
    expect(await pressCopy()).toEqual([['The log is copied.']])
    expect(writeText).toHaveBeenCalledWith(TEXT)
  })
  it('copies through a selection when the page has no clipboard', async () => {
    let copied = ''
    setClipboard(undefined)
    setExecCommand(() => { copied = document.querySelector('textarea')?.value ?? ''; return true })
    expect(await pressCopy()).toEqual([['The log is copied.']])
    expect(copied).toBe(TEXT)
    expect(document.querySelector('textarea')).toBeNull()
  })
  it('says so when the browser copies neither way', async () => {
    const no = [['The browser would not copy the log.', 'error']]
    setClipboard(undefined)
    setExecCommand(() => false)
    expect(await pressCopy()).toEqual(no)
    setExecCommand(() => { throw new Error('refused') })
    vi.mocked(toasts.toast).mockClear()
    expect(await pressCopy()).toEqual(no)
    expect(document.querySelector('textarea')).toBeNull()
  })
})
