// @vitest-environment happy-dom
// The mouse over a chart under a page size (4.142.0): the chart gets the place in its own pixels.
import { afterEach, describe, expect, it } from 'vitest'
import { fixChartPointer, ownPoint } from './chartPointer'

/** A chart host drawn at `scale` of its own 800 x 300 pixels, 100 screen pixels in and 50 down, with a canvas in it. */
function host(scale: number) {
  const el = document.createElement('div')
  const canvas = document.createElement('canvas')
  el.appendChild(canvas)
  document.body.appendChild(el)
  const rect = { left: 100, top: 50, width: 800 * scale, height: 300 * scale, right: 100 + 800 * scale, bottom: 50 + 300 * scale, x: 100, y: 50, toJSON: () => ({}) }
  for (const node of [el, canvas]) {
    Object.defineProperty(node, 'offsetWidth', { configurable: true, value: 800 })
    node.getBoundingClientRect = () => rect as DOMRect
  }
  return { el, canvas }
}

function move(target: HTMLElement, type: string, x: number, y: number): MouseEvent {
  const e = new MouseEvent(type, { bubbles: true, clientX: x, clientY: y })
  target.dispatchEvent(e)
  return e
}

afterEach(() => {
  document.body.innerHTML = ''
})

describe('the mouse over a chart under a page size', () => {
  it('works out a place in the element in its own pixels', () => {
    expect(ownPoint(500, 100, 0.5)).toBe(800)
    expect(ownPoint(500, 100, 1)).toBe(400)
    expect(ownPoint(500, 100, 0.5, 2)).toBe(798)
    expect(ownPoint(500, 100, 0)).toBe(400)
  })

  it('gives the chart the mouse in the chart own pixels at 50%', () => {
    const { el, canvas } = host(0.5)
    const seen: number[][] = []
    canvas.addEventListener('mousemove', (e) => seen.push([e.offsetX, e.offsetY]))
    fixChartPointer(el)
    // three quarters of the way across what is on the screen is three quarters of the chart's own 800
    const e = move(canvas, 'mousemove', 100 + 400 * 0.75, 50 + 150 * 0.5)
    expect([e.offsetX, e.offsetY]).toEqual([600, 150])
    expect(seen).toEqual([[600, 150]])
  })

  it('does it for every event the chart reads a place from', () => {
    const { el, canvas } = host(0.9)
    fixChartPointer(el)
    for (const type of ['click', 'dblclick', 'contextmenu', 'wheel', 'mousedown', 'mousemove', 'mouseup', 'mouseout', 'pointerdown', 'pointermove', 'pointerup', 'pointerout']) {
      const e = move(canvas, type, 100 + 360, 50 + 90)
      expect([type, Math.round(e.offsetX), Math.round(e.offsetY)]).toEqual([type, 400, 100])
    }
  })

  it('leaves the event alone at 100%', () => {
    const { el, canvas } = host(1)
    fixChartPointer(el)
    const plain = move(document.body, 'mousemove', 500, 100)
    const e = move(canvas, 'mousemove', 500, 100)
    // what the browser put there stays (the test browser puts the same on both)
    expect([e.offsetX, e.offsetY]).toEqual([plain.offsetX, plain.offsetY])
  })

  it('leaves an event from outside the chart alone, and every event once it is taken away', () => {
    const { el, canvas } = host(0.5)
    const off = fixChartPointer(el)
    const out = move(document.body, 'mousemove', 500, 100)
    expect(move(canvas, 'mousemove', 500, 100).offsetX).toBe(800)
    off()
    const e = move(canvas, 'mousemove', 500, 100)
    expect([e.offsetX, e.offsetY]).toEqual([out.offsetX, out.offsetY])
    expect(e.offsetX).not.toBe(800)
  })
})
