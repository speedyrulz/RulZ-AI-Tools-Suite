// Open points of the interface audit (30 December 2026): the message under a name field is scrolled into the visible part
// of the list. miniDom has no layout, so the boxes are given here; the real layout was measured in a browser.
import { act, createElement } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { RenameState } from '@renderer/store'
import { focused, miniDom, MiniNode } from './miniDom'

type Box = { top: number; bottom: number }

/** The list is 600 high on the screen at the top left; the field and its message are where each test says. */
let field: Box
let message: Box
let listOnScreen: number
let list: MiniNode
let show: (state: RenameState) => Promise<void>
let unmount: () => void
let selected: number

beforeEach(async () => {
  field = { top: 300, bottom: 328 }
  message = { top: 332, bottom: 372 }
  listOnScreen = 600
  selected = 0
  const root = miniDom()
  Object.assign(MiniNode.prototype, { setSelectionRange: () => void selected++ })
  vi.spyOn(MiniNode.prototype, 'getBoundingClientRect').mockImplementation(function (this: MiniNode) {
    const cls = this.getAttribute('class') ?? ''
    const box = cls === 'fm-scroll' ? { top: 0, bottom: listOnScreen } : cls === 'fm-rename__error' ? message : cls.includes('fm-rename__input') ? field : { top: 0, bottom: 0 }
    return { left: 0, right: 300, width: 300, ...box, height: box.bottom - box.top }
  })
  vi.resetModules()
  const { createRoot } = await import('react-dom/client')
  const { RenameField } = await import('@renderer/RenameField')
  const r = createRoot(root as unknown as Element)
  unmount = () => r.unmount()
  const entry = { name: 'one.zip', path: 'C:\\a\\one.zip', isFolder: false, isLink: false, hidden: false, size: 10, modified: 1000 }
  show = (state) =>
    act(async () =>
      r.render(
        createElement('div', { className: 'fm-scroll' },
          createElement('div', { className: 'fm-head' }),
          createElement(RenameField, { entry, state, showExtensions: true, onSave: () => undefined, onCancel: () => undefined }))
      )
    )
  await show(state(null, 1))
  list = root.querySelector('.fm-scroll')!
})
afterEach(async () => {
  await act(() => unmount())
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

const state = (error: string | null, nonce: number): RenameState => ({ path: 'C:\\a\\one.zip', busy: false, error, nonce })
const BAD = 'A name cannot have any of these.'

describe('the message under a name field', () => {
  it('is scrolled into view when it is below the list, and not otherwise', async () => {
    list.scrollTop = 120
    await show(state(BAD, 2))
    expect(list.scrollTop, 'in view already: no jump').toBe(120)

    await show(state(null, 2))
    field = { top: 570, bottom: 598 }
    message = { top: 602, bottom: 642 }
    const before = selected
    await show(state(BAD, 3))
    expect(list.scrollTop).toBe(162)
    expect(focused()?.getAttribute('class')).toContain('fm-rename__input')
    expect(selected, 'the cursor in the field is left alone').toBe(before)

    // scrolled away again: only a new failed save brings it back, not another drawing of the same state
    list.scrollTop = 0
    await show(state(BAD, 3))
    expect(list.scrollTop).toBe(0)
    await show(state(BAD, 4))
    expect(list.scrollTop).toBe(42)
  })

  it('counts the page size, which zooms the pixels on the screen', async () => {
    listOnScreen = 750 // 600 high in the list's own pixels, at 125%
    Object.assign(list, { offsetHeight: 600 })
    field = { top: 710, bottom: 745 }
    message = { top: 750, bottom: 800 }
    await show(state(BAD, 2))
    expect(list.scrollTop).toBe(40)
  })

  it('comes down with its field from under the column headings', async () => {
    Object.assign(list.querySelector('.fm-head')!, { offsetHeight: 32 })
    list.scrollTop = 500
    field = { top: -60, bottom: -32 }
    message = { top: -28, bottom: 12 }
    await show(state(BAD, 2))
    expect(list.scrollTop).toBe(408)
  })
})
