import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { pickSection, replaceAddress } from './TrainPage'
import { trainHref } from './trainModel'

// The tests run in node: a small stand-in for the address bar and the history.
describe('the address of the Train page', () => {
  const push = vi.fn()
  const replace = vi.fn()
  beforeEach(() => {
    vi.stubGlobal('location', { pathname: '/app/train/dataset', search: '?open=datasets' })
    vi.stubGlobal('history', { pushState: push, replaceState: replace })
    vi.stubGlobal('window', { dispatchEvent: () => true })
    push.mockClear()
    replace.mockClear()
  })
  afterEach(() => vi.unstubAllGlobals())

  it('opening or closing a card replaces the address: no history entry', () => {
    replaceAddress(trainHref('dataset', ['datasets', 'pictures']))
    expect(replace).toHaveBeenCalledWith(null, '', '/app/train/dataset?open=datasets,pictures')
    expect(push).not.toHaveBeenCalled()
  })

  it('a change of section pushes a history entry, so Back returns to the section before', () => {
    pickSection('adapter')
    expect(push).toHaveBeenCalledWith(null, '', '/app/train/adapter')
    expect(replace).not.toHaveBeenCalled()
    pickSection(null)
    expect(push).toHaveBeenLastCalledWith(null, '', '/app/train')
  })
})
