import { describe, expect, it } from 'vitest'
import { cameraProblem, frameSize, interpretScan, SCAN_INTERVAL_MS, shouldDecode } from '../src/lib/qrScan'

describe('interpretScan', () => {
  it('pairs from a pairing link, like the paste field', () => {
    const r = interpretScan('rulzagent://pair?host=100.88.114.32&port=7420&token=abc&name=Office')
    expect(r.kind).toBe('pair')
    if (r.kind === 'pair') expect(r.computer).toMatchObject({ host: '100.88.114.32', port: 7420, token: 'abc', name: 'Office' })
  })
  it('ignores anything else', () => {
    expect(interpretScan('https://example.com').kind).toBe('other')
    expect(interpretScan('rulzagent://pair?host=1.2.3.4').kind).toBe('other')
    expect(interpretScan('').kind).toBe('other')
  })
})

describe('shouldDecode', () => {
  it('throttles frames', () => {
    expect(shouldDecode(1000, null)).toBe(true)
    expect(shouldDecode(1000 + SCAN_INTERVAL_MS - 1, 1000)).toBe(false)
    expect(shouldDecode(1000 + SCAN_INTERVAL_MS, 1000)).toBe(true)
  })
})

describe('frameSize', () => {
  it('shrinks wide frames and keeps the shape', () => {
    expect(frameSize(1280, 720)).toEqual({ width: 640, height: 360 })
  })
  it('keeps small frames as they are', () => {
    expect(frameSize(320, 240)).toEqual({ width: 320, height: 240 })
  })
  it('gives zero before the video has a size', () => {
    expect(frameSize(0, 0)).toEqual({ width: 0, height: 0 })
    expect(frameSize(NaN, 10)).toEqual({ width: 0, height: 0 })
  })
})

describe('cameraProblem', () => {
  it('says plainly why', () => {
    expect(cameraProblem({ name: 'NotAllowedError' })).toContain('Camera access is off. Allow it in Android settings')
    expect(cameraProblem(new DOMException('x', 'NotFoundError'))).toContain('No camera found')
    expect(cameraProblem(new DOMException('x', 'NotReadableError'))).toContain('busy')
    expect(cameraProblem(null)).toContain('could not start')
  })
})
