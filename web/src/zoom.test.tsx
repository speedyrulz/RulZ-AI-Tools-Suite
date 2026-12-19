// @vitest-environment happy-dom
// The page size (4.138.0): Settings > Display draws the whole page at 50 to 100%, kept per browser (zoom.ts), and
// index.html sets the same size before the first paint.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DisplayCard } from './SettingsPage'
import { applyZoom, cleanZoom, readZoom, scaleOf, writeZoom, ZOOM_KEY, ZOOM_MAX, ZOOM_MIN, ZOOM_STEP } from './zoom'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const fakeStore = (start: Record<string, string> = {}) => {
  const m = new Map(Object.entries(start))
  return { m, getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => { m.set(k, v) }, removeItem: (k: string) => { m.delete(k) } }
}
const rootZoom = () => (document.documentElement.style as CSSStyleDeclaration & { zoom?: string }).zoom ?? ''

describe('the stored page size', () => {
  it('is 50 to 100 in steps of five; anything else reads as 100', () => {
    expect([ZOOM_MIN, ZOOM_MAX, ZOOM_STEP]).toEqual([50, 100, 5])
    expect(cleanZoom(70)).toBe(70)
    expect(cleanZoom('85')).toBe(85)
    expect(cleanZoom(72)).toBe(70)
    expect(cleanZoom(73)).toBe(75)
    expect(cleanZoom(10)).toBe(50)
    expect(cleanZoom(250)).toBe(100)
    for (const bad of [null, undefined, '', '  ', 'small', NaN, Infinity, {}, true]) expect(cleanZoom(bad)).toBe(100)
  })

  it('is read from and written to rulz.zoom, and 100 takes the key away', () => {
    const s = fakeStore({ [ZOOM_KEY]: '65' })
    expect(readZoom(s)).toBe(65)
    writeZoom(80, s)
    expect(s.m.get(ZOOM_KEY)).toBe('80')
    writeZoom(100, s)
    expect(s.m.has(ZOOM_KEY)).toBe(false)
    expect(readZoom(s)).toBe(100)
    expect(readZoom(fakeStore({ [ZOOM_KEY]: 'huge' }))).toBe(100)
  })

  it('reads as 100 and writes nothing when the storage is blocked', () => {
    const blocked = { getItem: () => { throw new Error('blocked') }, setItem: () => { throw new Error('blocked') } }
    expect(readZoom(blocked)).toBe(100)
    expect(() => writeZoom(70, blocked)).not.toThrow()
  })
})

describe('drawing the page at a size', () => {
  afterEach(() => applyZoom(100))

  it('sets the zoom of the page root, tells the pages that measure the window, and 100 takes it away', () => {
    const heard = vi.fn()
    window.addEventListener('resize', heard)
    applyZoom(70)
    expect(rootZoom()).toBe('0.7')
    expect(heard).toHaveBeenCalledTimes(1)
    applyZoom(100)
    expect(rootZoom()).toBe('')
    window.removeEventListener('resize', heard)
  })

  it('measures one for an element that has no size', () => {
    expect(scaleOf(document.createElement('div'))).toBe(1)
  })

  it('is set by index.html before the first paint, from the same key and range', () => {
    const html = readFileSync(join(__dirname, '..', 'index.html'), 'utf8')
    expect(html).toContain(`localStorage.getItem('${ZOOM_KEY}')`)
    expect(html).toContain(`z >= ${ZOOM_MIN} && z < ${ZOOM_MAX}`)
    expect(html).toContain('document.documentElement.style.zoom = String(z / 100)')
    // before the app's own script, so the page is never drawn at full size first
    expect(html.indexOf(ZOOM_KEY)).toBeLessThan(html.indexOf('src="/src/main.tsx"'))
  })
})

describe('Settings > Display', () => {
  let host: HTMLDivElement
  let root: Root
  beforeEach(() => {
    localStorage.clear()
    host = document.createElement('div')
    document.body.appendChild(host)
    root = createRoot(host)
  })
  afterEach(() => {
    act(() => root.unmount())
    host.remove()
    applyZoom(100)
    localStorage.clear()
    vi.useRealTimers()
  })
  const slider = () => host.querySelector('input[aria-label="Page size"]') as HTMLInputElement
  const drag = (v: string) => act(() => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(slider(), v)
    slider().dispatchEvent(new Event('input', { bubbles: true }))
  })
  const back = () => [...host.querySelectorAll('button')].find((b) => b.textContent === 'Back to 100%') as HTMLButtonElement

  it('starts at the stored size', () => {
    localStorage.setItem(ZOOM_KEY, '60')
    act(() => root.render(createElement(DisplayCard)))
    expect(slider().value).toBe('60')
    expect([slider().min, slider().max, slider().step]).toEqual(['50', '100', '5'])
    expect(host.textContent).toContain('60%')
    expect(back().disabled).toBe(false)
  })

  it('shows the number while the slider is dragged, and redraws the page only when it is let go', () => {
    act(() => root.render(createElement(DisplayCard)))
    expect(back().disabled).toBe(true)
    drag('70')
    expect(host.textContent).toContain('70%')
    expect(host.querySelector('[role="status"]')?.textContent).toBe('Let go to apply 70%.')
    expect(rootZoom()).toBe('')
    expect(localStorage.getItem(ZOOM_KEY)).toBeNull()
    act(() => { slider().dispatchEvent(new Event('pointerup', { bubbles: true })) })
    expect(rootZoom()).toBe('0.7')
    expect(localStorage.getItem(ZOOM_KEY)).toBe('70')
    expect(host.querySelector('[role="status"]')).toBeNull()
  })

  it('applies a size that was set without letting go (a click on the track) a moment later', () => {
    vi.useFakeTimers()
    act(() => root.render(createElement(DisplayCard)))
    drag('55')
    expect(rootZoom()).toBe('')
    act(() => { vi.advanceTimersByTime(700) })
    expect(rootZoom()).toBe('0.55')
    expect(localStorage.getItem(ZOOM_KEY)).toBe('55')
  })

  it('goes back to 100% with one button', () => {
    localStorage.setItem(ZOOM_KEY, '50')
    applyZoom(50)
    act(() => root.render(createElement(DisplayCard)))
    act(() => back().click())
    expect(rootZoom()).toBe('')
    expect(localStorage.getItem(ZOOM_KEY)).toBeNull()
    expect(slider().value).toBe('100')
    expect(back().disabled).toBe(true)
  })
})
