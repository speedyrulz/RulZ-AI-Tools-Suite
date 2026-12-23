// @vitest-environment happy-dom
// ScrollBox (ui.tsx): a box that scrolls by itself is a Tab stop with a name while it holds more than fits, and no
// stop while everything fits (a wide table is only wider than a phone).
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { ScrollBox } from './ui'

;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true

let host: HTMLElement
let root: Root
const sizes = { scroll: 0, client: 0 }
const own = (name: 'scrollWidth' | 'clientWidth', from: 'scroll' | 'client') =>
  Object.defineProperty(HTMLElement.prototype, name, { configurable: true, get() { return (this as HTMLElement).classList?.contains('box') ? sizes[from] : 0 } })

beforeEach(() => {
  own('scrollWidth', 'scroll')
  own('clientWidth', 'client')
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
})
afterEach(() => {
  act(() => root.unmount())
  host.remove()
  delete (HTMLElement.prototype as { scrollWidth?: number }).scrollWidth
  delete (HTMLElement.prototype as { clientWidth?: number }).clientWidth
})

const draw = (pre = false) => act(() => root.render(createElement(ScrollBox, { className: 'box', label: pre ? 'Summary' : undefined, pre, children: createElement('span', null, 'rows') })))

describe('a box that scrolls by itself', () => {
  it('is a named Tab stop while it holds more than fits', () => {
    sizes.scroll = 900; sizes.client = 300
    draw()
    const box = host.querySelector('.box')!
    expect([box.tagName, box.getAttribute('tabindex'), box.getAttribute('role'), box.getAttribute('aria-label')]).toEqual(['DIV', '0', 'region', 'Table'])
  })
  it('is no stop while everything fits', () => {
    sizes.scroll = 300; sizes.client = 300
    draw()
    const box = host.querySelector('.box')!
    expect([box.getAttribute('tabindex'), box.getAttribute('role'), box.getAttribute('aria-label')]).toEqual([null, null, null])
  })
  it('a summary keeps its tag and its name', () => {
    sizes.scroll = 300; sizes.client = 300
    draw(true)
    const box = host.querySelector('.box')!
    expect([box.tagName, box.getAttribute('aria-label'), box.getAttribute('tabindex')]).toEqual(['PRE', 'Summary', null])
  })
})
