// @vitest-environment happy-dom
// The run page's cards fold away (4.138.0, FoldCard.tsx): the chevron hides everything under the head, and which cards
// are folded is kept per browser by the card's kind.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { FOLD_KEY, FoldCard, foldSlug, forgetFolds, isFolded, parseFolded, setFolded } from './FoldCard'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

describe('the stored list of folded cards', () => {
  it('reads a list of ids and nothing else', () => {
    expect(parseFolded('["charts:loss","files:lora-files"]')).toEqual(['charts:loss', 'files:lora-files'])
    expect(parseFolded('["a","a",3,null,"","b"]')).toEqual(['a', 'b'])
    for (const bad of [null, undefined, '', 'x', '{"a":1}', '"charts:loss"', '[']) expect(parseFolded(bad)).toEqual([])
    expect(parseFolded(JSON.stringify(['x'.repeat(121), 'ok']))).toEqual(['ok'])
    expect(parseFolded(JSON.stringify(Array.from({ length: 500 }, (_, i) => `c${i}`)))).toHaveLength(400)
  })

  it('makes the id part of a card from its title', () => {
    expect(foldSlug('Likeness, steps 100 to 2,000')).toBe('likeness-steps-100-to-2-000')
    expect(foldSlug('  LoRA files ')).toBe('lora-files')
    expect(foldSlug('!!!')).toBe('card')
  })
})

describe('a card that folds', () => {
  let host: HTMLDivElement
  let root: Root
  beforeEach(() => {
    localStorage.clear()
    forgetFolds()
    host = document.createElement('div')
    document.body.appendChild(host)
    root = createRoot(host)
  })
  afterEach(() => {
    act(() => root.unmount())
    host.remove()
    localStorage.clear()
    forgetFolds()
  })
  const card = (fold: string, title: string) => createElement(FoldCard, { fold, title, head: createElement('span', { className: 'note' }, 'a note') }, createElement('p', null, `the body of ${title}`))
  const btn = (name: string) => host.querySelector(`button[aria-label="${name}"]`) as HTMLButtonElement | null

  it('is open at first: the body and the head\'s extras are drawn', () => {
    act(() => root.render(card('charts:loss', 'Loss')))
    const section = host.querySelector('section.rp-card') as HTMLElement
    expect(section.getAttribute('aria-label')).toBe('Loss')
    expect(section.hasAttribute('data-folded')).toBe(false)
    expect(host.textContent).toContain('the body of Loss')
    expect(host.querySelector('.note')).not.toBeNull()
    expect(btn('Fold Loss')?.getAttribute('aria-expanded')).toBe('true')
    expect(document.getElementById(btn('Fold Loss')!.getAttribute('aria-controls')!)?.textContent).toBe('the body of Loss')
  })

  it('folds with the chevron: only the title is left, and the browser keeps it', () => {
    act(() => root.render(card('charts:loss', 'Loss')))
    act(() => btn('Fold Loss')!.click())
    expect(host.querySelector('section.rp-card')?.hasAttribute('data-folded')).toBe(true)
    expect(host.textContent).toBe('Loss')
    expect(host.querySelector('.note')).toBeNull()
    expect(btn('Show Loss')?.getAttribute('aria-expanded')).toBe('false')
    expect(JSON.parse(localStorage.getItem(FOLD_KEY)!)).toEqual(['charts:loss'])
    act(() => btn('Show Loss')!.click())
    expect(host.textContent).toContain('the body of Loss')
    expect(JSON.parse(localStorage.getItem(FOLD_KEY)!)).toEqual([])
  })

  it('comes back folded on the next page load, and on every run (the id has no run in it)', () => {
    localStorage.setItem(FOLD_KEY, '["charts:loss"]')
    forgetFolds()
    act(() => root.render(createElement('div', null, card('charts:loss', 'Loss'), card('charts:likeness', 'Likeness'))))
    expect(host.textContent).not.toContain('the body of Loss')
    expect(host.textContent).toContain('the body of Likeness')
    expect(isFolded('charts:loss')).toBe(true)
    expect(isFolded('charts:likeness')).toBe(false)
  })

  it('folds every card of the same kind that is on the page at once', () => {
    act(() => root.render(createElement('div', null, card('overview:loss', 'Loss'), card('overview:loss', 'Loss'))))
    act(() => setFolded('overview:loss', true))
    expect(host.querySelectorAll('section[data-folded]')).toHaveLength(2)
  })

  it('still folds when the storage is blocked', () => {
    const real = Storage.prototype.setItem
    Storage.prototype.setItem = () => { throw new Error('blocked') }
    try {
      act(() => root.render(card('files:lora-files', 'LoRA files')))
      act(() => btn('Fold LoRA files')!.click())
      expect(host.textContent).toBe('LoRA files')
    } finally {
      Storage.prototype.setItem = real
    }
  })
})
