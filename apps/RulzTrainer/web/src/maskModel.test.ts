// The "Ignore areas" rules without a browser: strokes, the share, the undo list's packing and the 1-bit PNG.
import { inflateSync } from 'node:zlib'
import { describe, expect, it } from 'vitest'
import { brushRadius, encodeMaskPng, ignoredText, maskPath, pack, paintedCount, sameBits, stroke, unpack, workSize } from './maskModel'

/** (width, height, 1 = black) of a 1-bit grey PNG with unfiltered rows. */
function decode(png: Uint8Array): { width: number; height: number; black: number[][] } {
  const view = new DataView(png.buffer, png.byteOffset)
  expect([...png.slice(0, 8)]).toEqual([137, 80, 78, 71, 13, 10, 26, 10])
  const width = view.getUint32(16)
  const height = view.getUint32(20)
  expect([png[24], png[25]]).toEqual([1, 0]) // one bit, grey
  let at = 8
  const data: number[] = []
  while (at < png.length) {
    const n = view.getUint32(at)
    if (String.fromCharCode(...png.slice(at + 4, at + 8)) === 'IDAT') data.push(...png.slice(at + 8, at + 8 + n))
    at += n + 12
  }
  const raw = inflateSync(Uint8Array.from(data))
  const row = 1 + Math.ceil(width / 8)
  expect(raw.length).toBe(row * height)
  const black = Array.from({ length: height }, (_, y) => {
    expect(raw[y * row]).toBe(0)
    return Array.from({ length: width }, (_, x) => (raw[y * row + 1 + (x >> 3)] & (128 >> (x & 7)) ? 0 : 1))
  })
  return { width, height, black }
}

describe('the painted bitmap', () => {
  it('paints a dot and a line, counts what changed, and erases it again', () => {
    const bits = new Uint8Array(40 * 20)
    const dot = stroke(bits, 40, 20, { x: 5, y: 5 }, { x: 5, y: 5 }, 2, 1)
    expect(dot.changed).toBe(paintedCount(bits))
    expect(bits[5 * 40 + 5]).toBe(1)
    expect(bits[5 * 40 + 8]).toBe(0)
    expect(stroke(bits, 40, 20, { x: 5, y: 5 }, { x: 5, y: 5 }, 2, 1).changed).toBe(0)
    const line = stroke(bits, 40, 20, { x: 5, y: 10 }, { x: 35, y: 10 }, 2, 1)
    for (let x = 5; x < 35; x++) expect(bits[10 * 40 + x]).toBe(1)
    expect(dot.changed + line.changed).toBe(paintedCount(bits))
    expect(stroke(bits, 40, 20, { x: 0, y: 0 }, { x: 40, y: 20 }, 60, 0).changed).toBe(-(dot.changed + line.changed))
    expect(paintedCount(bits)).toBe(0)
  })

  it('stays inside the picture', () => {
    const bits = new Uint8Array(10 * 10)
    expect(stroke(bits, 10, 10, { x: -50, y: -50 }, { x: -50, y: -50 }, 3, 1)).toEqual({ changed: 0, box: null })
    expect(stroke(bits, 10, 10, { x: 0, y: 0 }, { x: 0, y: 0 }, 3, 1).box).toEqual({ x0: 0, y0: 0, x1: 3, y1: 3 })
  })

  it('packs for the undo list and comes back the same', () => {
    const bits = Uint8Array.from({ length: 37 }, (_, i) => (i % 3 ? 0 : 1))
    expect(pack(bits).length).toBe(5)
    expect(sameBits(unpack(pack(bits), 37), bits)).toBe(true)
    expect(sameBits(bits, new Uint8Array(37))).toBe(false)
  })

  it('works at the photo size up to 2048 on the longer side, and the brush follows that size', () => {
    expect(workSize(800, 600)).toEqual([800, 600])
    expect(workSize(4000, 6000)).toEqual([1365, 2048])
    expect(brushRadius(10, 1000, 500)).toBe(50)
  })

  it('says the share without rounding up to all of it', () => {
    expect([ignoredText(0.1234), ignoredText(0.001), ignoredText(0.999), ignoredText(1), ignoredText(0)]).toEqual(['12% ignored', 'Under 1% ignored', '99% ignored', '100% ignored', 'Nothing ignored'])
  })

  it('addresses a picture in a folder part by part', () => {
    expect(maskPath('d 1', 'sub folder/a#.png')).toBe('/api/v1/datasets/d%201/mask/sub%20folder/a%23.png')
  })
})

describe('the mask PNG', () => {
  it('is exactly the photo size, white where it trains and black where painted', async () => {
    const bits = new Uint8Array(3 * 2)
    bits[0] = 1 // top left
    bits[5] = 1 // bottom right
    const got = decode(await encodeMaskPng(bits, 3, 2, 3, 2))
    expect([got.width, got.height]).toEqual([3, 2])
    expect(got.black).toEqual([[1, 0, 0], [0, 0, 1]])
  })

  it('makes a smaller bitmap the photo size again', async () => {
    const bits = Uint8Array.of(1, 0, 0, 0) // the top left quarter
    const got = decode(await encodeMaskPng(bits, 2, 2, 19, 11))
    expect([got.width, got.height]).toEqual([19, 11])
    got.black.forEach((row, y) => row.forEach((v, x) => expect(v).toBe(Math.floor((x * 2) / 19) === 0 && Math.floor((y * 2) / 11) === 0 ? 1 : 0)))
  })
})
