// @vitest-environment happy-dom
// The page size (4.138.0): Settings > Display draws the whole page at 75 to 110% (the design guide's range since
// 4.150.0; it was 50 to 100), kept per browser (zoom.ts), and index.html sets the same size before the first paint.
// 90% until a size is chosen (4.142.0; it was 100%).
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DisplayCard } from './SettingsPage'
import { applyZoom, cleanZoom, readZoom, ringWidth, scaleOf, writeZoom, ZOOM_DEFAULT, ZOOM_KEY, ZOOM_MAX, ZOOM_MIN, ZOOM_NONE, ZOOM_STEP } from './zoom'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const fakeStore = (start: Record<string, string> = {}) => {
  const m = new Map(Object.entries(start))
  return { m, getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => { m.set(k, v) }, removeItem: (k: string) => { m.delete(k) } }
}
const rootZoom = () => (document.documentElement.style as CSSStyleDeclaration & { zoom?: string }).zoom ?? ''

describe('the stored page size', () => {
  it('is 75 to 110 in steps of five; anything that is no number reads as the default, 90', () => {
    expect([ZOOM_MIN, ZOOM_MAX, ZOOM_STEP, ZOOM_DEFAULT, ZOOM_NONE]).toEqual([75, 110, 5, 90, 100])
    expect(cleanZoom(100)).toBe(100)
    expect(cleanZoom('110')).toBe(110)
    expect(cleanZoom(80)).toBe(80)
    expect(cleanZoom('85')).toBe(85)
    expect(cleanZoom(82)).toBe(80)
    expect(cleanZoom(83)).toBe(85)
    expect(cleanZoom(107)).toBe(105)
    // a size kept from the old 50 to 100 range reads as the nearest end
    expect(cleanZoom(50)).toBe(75)
    expect(cleanZoom('60')).toBe(75)
    expect(cleanZoom(10)).toBe(75)
    expect(cleanZoom(250)).toBe(110)
    for (const bad of [null, undefined, '', '  ', 'small', NaN, Infinity, {}, true]) expect(cleanZoom(bad)).toBe(90)
  })

  it('is 90 while nothing is stored', () => {
    expect(readZoom(fakeStore())).toBe(90)
  })

  it('is read from and written to rulz.zoom; the default takes the key away and 100 is kept like any other size', () => {
    const s = fakeStore({ [ZOOM_KEY]: '85' })
    expect(readZoom(s)).toBe(85)
    writeZoom(80, s)
    expect(s.m.get(ZOOM_KEY)).toBe('80')
    writeZoom(100, s)
    expect(s.m.get(ZOOM_KEY)).toBe('100')
    expect(readZoom(s)).toBe(100)
    writeZoom(90, s)
    expect(s.m.has(ZOOM_KEY)).toBe(false)
    expect(readZoom(s)).toBe(90)
    expect(readZoom(fakeStore({ [ZOOM_KEY]: 'huge' }))).toBe(90)
  })

  it('reads as the default and writes nothing when the storage is blocked', () => {
    const blocked = { getItem: () => { throw new Error('blocked') }, setItem: () => { throw new Error('blocked') } }
    expect(readZoom(blocked)).toBe(90)
    expect(() => writeZoom(80, blocked)).not.toThrow()
  })
})

describe('drawing the page at a size', () => {
  afterEach(() => applyZoom(100))

  it('sets the zoom of the page root, tells the pages that measure the window, and 100 takes it away', () => {
    const heard = vi.fn()
    window.addEventListener('resize', heard)
    applyZoom(80)
    expect(rootZoom()).toBe('0.8')
    expect(heard).toHaveBeenCalledTimes(1)
    applyZoom(110)
    expect(rootZoom()).toBe('1.1')
    applyZoom(100)
    expect(rootZoom()).toBe('')
    window.removeEventListener('resize', heard)
  })

  it('keeps the focus ring two screen pixels thick at every size', () => {
    // a browser draws an outline in whole screen pixels, rounded down: 2 px at 90% was 1.8, drawn as 1
    for (let p = ZOOM_MIN; p < ZOOM_NONE; p += ZOOM_STEP) {
      const onScreen = parseFloat(ringWidth(p)) * (p / 100)
      expect([p, Math.floor(onScreen)]).toEqual([p, 2])
      expect(onScreen).toBeLessThan(2.1)
    }
    expect(ringWidth(100)).toBe('')
    // above 100 the sheets' own 2 px draws over two screen pixels already
    for (const p of [105, 110]) {
      expect(ringWidth(p)).toBe('')
      expect(Math.floor(2 * (p / 100))).toBe(2)
    }
    applyZoom(90)
    expect(document.documentElement.style.getPropertyValue('--rz-ring')).toBe(ringWidth(90))
    applyZoom(100)
    expect(document.documentElement.style.getPropertyValue('--rz-ring')).toBe('')
  })

  it('measures one for an element that has no size', () => {
    expect(scaleOf(document.createElement('div'))).toBe(1)
  })

  it('is set by index.html before the first paint, from the same key, range and default', () => {
    const html = readFileSync(join(__dirname, '..', 'index.html'), 'utf8')
    expect(html).toContain(`localStorage.getItem('${ZOOM_KEY}')`)
    expect(html).toContain(`var z = ${ZOOM_DEFAULT}`)
    expect(html).toContain(`Math.max(${ZOOM_MIN}, Math.min(${ZOOM_MAX}, Math.round(n / ${ZOOM_STEP}) * ${ZOOM_STEP}))`)
    expect(html).toContain(`if (z !== ${ZOOM_NONE}) document.documentElement.style.zoom = String(z / 100)`)
    // before the app's own script, so the page is never drawn at full size first
    expect(html.indexOf(ZOOM_KEY)).toBeLessThan(html.indexOf('src="/src/main.tsx"'))
  })

  it('index.html draws the same size as zoom.ts for whatever is stored', () => {
    const html = readFileSync(join(__dirname, '..', 'index.html'), 'utf8')
    const code = html.slice(html.indexOf('<script>') + 8, html.indexOf('</script>'))
    const ring: { v: string } = { v: '' }
    const drawn = (stored: string | null, blocked = false) => {
      ring.v = ''
      const style: { zoom?: string; setProperty: (k: string, v: string) => void } = { setProperty: (k, v) => { if (k === '--rz-ring') ring.v = v } }
      const doc = { documentElement: { style, setAttribute: () => undefined } }
      const ls = { getItem: (k: string) => { if (blocked) throw new Error('blocked'); return k === ZOOM_KEY ? stored : null } }
      new Function('document', 'localStorage', code)(doc, ls)
      return style.zoom ?? ''
    }
    const want = (p: number) => (p === ZOOM_NONE ? '' : String(p / 100))
    for (const stored of [null, '', '  ', 'huge', '110', '105', '100', '95', '90', '80', '82', '75', '50', '10', '250']) {
      expect([stored, drawn(stored)]).toEqual([stored, want(cleanZoom(stored))])
      // and the focus ring's width with it
      expect([stored, ring.v]).toEqual([stored, ringWidth(cleanZoom(stored))])
    }
    expect(drawn(null)).toBe('0.9')
    expect(drawn('100')).toBe('')
    expect(drawn('110')).toBe('1.1')
    expect(drawn('50')).toBe('0.75')
    expect(drawn(null, true)).toBe('0.9')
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
  const back = () => [...host.querySelectorAll('button')].find((b) => b.textContent === 'Back to 90%') as HTMLButtonElement

  it('starts at the stored size', () => {
    localStorage.setItem(ZOOM_KEY, '80')
    act(() => root.render(createElement(DisplayCard)))
    expect(slider().value).toBe('80')
    expect([slider().min, slider().max, slider().step]).toEqual(['75', '110', '5'])
    expect(host.textContent).toContain('80%')
    expect(back().disabled).toBe(false)
  })

  it('starts at 90% when nothing is stored, and says so', () => {
    act(() => root.render(createElement(DisplayCard)))
    expect(slider().value).toBe('90')
    expect(host.textContent).toContain('90%')
    expect(host.textContent).toContain('It is 90% until you choose another size.')
    expect(back().disabled).toBe(true)
  })

  it('keeps 100% when it is chosen', () => {
    act(() => root.render(createElement(DisplayCard)))
    drag('100')
    act(() => { slider().dispatchEvent(new Event('pointerup', { bubbles: true })) })
    expect(rootZoom()).toBe('')
    expect(localStorage.getItem(ZOOM_KEY)).toBe('100')
    expect(back().disabled).toBe(false)
  })

  it('shows the number while the slider is dragged, and redraws the page only when it is let go', () => {
    act(() => root.render(createElement(DisplayCard)))
    expect(back().disabled).toBe(true)
    drag('80')
    expect(host.textContent).toContain('80%')
    expect(host.querySelector('[role="status"]')?.textContent).toBe('Let go to apply 80%.')
    expect(rootZoom()).toBe('')
    expect(localStorage.getItem(ZOOM_KEY)).toBeNull()
    act(() => { slider().dispatchEvent(new Event('pointerup', { bubbles: true })) })
    expect(rootZoom()).toBe('0.8')
    expect(localStorage.getItem(ZOOM_KEY)).toBe('80')
    expect(host.querySelector('[role="status"]')).toBeNull()
  })

  it('applies a size that was set without letting go (a click on the track) a moment later', () => {
    vi.useFakeTimers()
    act(() => root.render(createElement(DisplayCard)))
    drag('105')
    expect(rootZoom()).toBe('')
    act(() => { vi.advanceTimersByTime(700) })
    expect(rootZoom()).toBe('1.05')
    expect(localStorage.getItem(ZOOM_KEY)).toBe('105')
  })

  it('goes back to the default, 90%, with one button', () => {
    localStorage.setItem(ZOOM_KEY, '75')
    applyZoom(75)
    act(() => root.render(createElement(DisplayCard)))
    act(() => back().click())
    expect(rootZoom()).toBe('0.9')
    expect(localStorage.getItem(ZOOM_KEY)).toBeNull()
    expect(slider().value).toBe('90')
    expect(back().disabled).toBe(true)
  })
})
