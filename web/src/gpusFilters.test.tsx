// @vitest-environment happy-dom
// The filters of Rent: on a phone they are a sheet over the page, which must behave as a dialog (focus in, Tab inside, Escape,
// focus back); on a wide page they are a plain column.
import { act, createElement, useState } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { FiltersPanel } from './GpusRent'
import type { FiltersAnswer } from './gpusModel'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const schema = { filters: [], groups: [], defaults: {}, catalog: null, saved: null } as unknown as FiltersAnswer
let root: Root
let host: HTMLElement

function Page() {
  const [open, setOpen] = useState(false)
  const no = () => undefined
  return createElement('div', null,
    createElement('button', { id: 'open', onClick: () => setOpen(true) }, 'Filters'),
    createElement('button', { id: 'rent' }, 'Rent'),
    createElement(FiltersPanel, { schema, values: {}, onChange: no, onSearch: no, onSave: no, disabled: false, open, onClose: () => setOpen(false) }))
}

function draw(phone: boolean) {
  vi.stubGlobal('matchMedia', () => ({ matches: phone, addEventListener: () => undefined, removeEventListener: () => undefined }))
  act(() => root.render(createElement(Page)))
  const open = host.querySelector<HTMLElement>('#open')!
  open.focus()
  act(() => open.click())
  return { open, panel: host.querySelector<HTMLElement>('.gp-filters')! }
}
const press = (key: string, shiftKey = false) => act(() => { document.activeElement!.dispatchEvent(new KeyboardEvent('keydown', { key, shiftKey, bubbles: true, cancelable: true })) })

beforeEach(() => {
  host = document.body.appendChild(document.createElement('div'))
  root = createRoot(host)
})
afterEach(() => {
  act(() => root.unmount())
  host.remove()
  vi.unstubAllGlobals()
})

describe('the filters of Rent', () => {
  it('on a phone take the focus, keep it, and give it back on Escape', () => {
    const { open, panel } = draw(true)
    expect(panel.getAttribute('role')).toBe('dialog')
    expect(document.activeElement?.getAttribute('aria-label')).toBe('Close the filters')
    expect(host.querySelector('#rent')!.hasAttribute('inert')).toBe(true)
    press('Tab', true)
    expect(document.activeElement?.textContent).toBe('Search')
    press('Tab')
    expect(document.activeElement?.getAttribute('aria-label')).toBe('Close the filters')
    press('Escape')
    expect(panel.hasAttribute('data-open')).toBe(false)
    expect(panel.hasAttribute('role')).toBe(false)
    expect(host.querySelector('#rent')!.hasAttribute('inert')).toBe(false)
    expect(document.activeElement).toBe(open)
  })

  it('on a wide page are no dialog and leave the page alone', () => {
    const { open, panel } = draw(false)
    expect(panel.hasAttribute('role')).toBe(false)
    expect(host.querySelector('#rent')!.hasAttribute('inert')).toBe(false)
    expect(document.activeElement).toBe(open)
  })
})
