import { describe, expect, it } from 'vitest'
import { firstLinePreview, inIntRange, moreLines, nearBottom, validContext, validGpuLayers } from '../src/lib/uiLogic'

describe('B11 nearBottom', () => {
  it('follows only when the reader was at the end', () => {
    expect(nearBottom(960, 400, 1400)).toBe(true) // exactly at the end
    expect(nearBottom(962, 400, 1400)).toBe(true) // 38 px away
    expect(nearBottom(900, 400, 1400)).toBe(false) // 100 px away: scrolled up
    expect(nearBottom(0, 400, 1400)).toBe(false)
  })
  it('uses the slack given', () => {
    expect(nearBottom(910, 400, 1400, 100)).toBe(true)
    expect(nearBottom(910, 400, 1400, 40)).toBe(false)
  })
  it('a box with no overflow counts as at the bottom', () => {
    expect(nearBottom(0, 200, 150)).toBe(true)
  })
})

describe('B14 validContext', () => {
  it('accepts null (fit) and whole numbers from 512 to the model limit', () => {
    expect(validContext(null, 131072)).toBe(true)
    expect(validContext(512, 131072)).toBe(true)
    expect(validContext(131072, 131072)).toBe(true)
  })
  it('turns down tiny, negative, fractional and too big values', () => {
    expect(validContext(5, 131072)).toBe(false)
    expect(validContext(-5, 131072)).toBe(false)
    expect(validContext(511, 131072)).toBe(false)
    expect(validContext(1024.5, 131072)).toBe(false)
    expect(validContext(131073, 131072)).toBe(false)
    expect(validContext(99999999, 131072)).toBe(false)
  })
  it('without a known limit it stops at 1,048,576', () => {
    expect(validContext(1048576)).toBe(true)
    expect(validContext(1048577, undefined)).toBe(false)
    expect(validContext(99999999, null)).toBe(false)
    expect(validContext(99999999, 0)).toBe(false)
  })
})

describe('B14 validGpuLayers', () => {
  it('is a whole number from 0 to 1000', () => {
    expect(validGpuLayers(0)).toBe(true)
    expect(validGpuLayers(1000)).toBe(true)
    expect(validGpuLayers(1001)).toBe(false)
    expect(validGpuLayers(-1)).toBe(false)
    expect(validGpuLayers(2.5)).toBe(false)
  })
})

describe('B15 inIntRange', () => {
  it('checks the Settings ranges', () => {
    expect(inIntRange(5, 5, 500)).toBe(true)
    expect(inIntRange(500, 5, 500)).toBe(true)
    expect(inIntRange(4, 5, 500)).toBe(false)
    expect(inIntRange(501, 5, 500)).toBe(false)
    expect(inIntRange(0, 1, 120)).toBe(false) // an emptied box reads as 0
    expect(inIntRange(Number.NaN, 1, 120)).toBe(false)
  })
})

describe('B10 firstLinePreview', () => {
  it('shows the first line of the command', () => {
    expect(firstLinePreview('npm test\n--watch\nmore')).toBe('npm test')
    expect(firstLinePreview('\r\n  rm -rf build  \r\nnext')).toBe('rm -rf build')
  })
  it('cuts a long line to 120 characters with an ellipsis', () => {
    const out = firstLinePreview('x'.repeat(300))
    expect(out.length).toBe(120)
    expect(out.endsWith('…')).toBe(true)
  })
  it('counts the lines it leaves out', () => {
    expect(moreLines('echo ok\r\n\r\nrm -rf C:\\x\nexit')).toBe(2)
    expect(moreLines('npm test')).toBe(0)
    expect(moreLines(undefined)).toBe(0)
  })
  it('is empty when there is no detail', () => {
    expect(firstLinePreview(undefined)).toBe('')
    expect(firstLinePreview('')).toBe('')
    expect(firstLinePreview('   \n  ')).toBe('')
  })
})
