import { describe, expect, it } from 'vitest'
import { bytesOf, bytesText, countText, dateText, fpsText, leftText, lengthText, sizeText, speedText, stem, timeText, tookText } from '@renderer/lib/format'

describe('sizes', () => {
  it('counts in thousands, as the model pages do', () => {
    expect(bytesText(0)).toBe('0 bytes')
    expect(bytesText(1)).toBe('1 byte')
    expect(bytesText(999)).toBe('999 bytes')
    expect(bytesText(1500)).toBe('1.5 KB')
    expect(bytesText(19.5e9)).toBe('19.5 GB')
    expect(bytesText(128e9)).toBe('128 GB')
    expect(bytesText(999.7e6)).toBe('1 GB')
    expect(bytesText(-5)).toBe('0 bytes')
  })
  it('names the unit once when both have the same one', () => {
    expect(bytesOf(12.3e9, 19.5e9)).toBe('12.3 of 19.5 GB')
    expect(bytesOf(300e6, 19.5e9)).toBe('300 MB of 19.5 GB')
    expect(bytesOf(300e6, null)).toBe('300 MB')
    expect(speedText(48.2e6)).toBe('48.2 MB per second')
  })
})

describe('times', () => {
  it('says how long something took', () => {
    expect(tookText(0.2)).toBe('less than a second')
    expect(tookText(59.4)).toBe('59 s')
    expect(tookText(59.6)).toBe('1 min')
    expect(tookText(3600)).toBe('1 h')
    expect(tookText(3900)).toBe('1 h 5 min')
  })
  it('never tells a guess to the second', () => {
    expect(leftText(5)).toBe('less than a minute left')
    expect(leftText(50)).toBe('about 1 minute left')
    expect(leftText(200)).toBe('about 3 minutes left')
    expect(leftText(3600)).toBe('about 1 hour left')
    expect(leftText(2 * 3600 + 12 * 60)).toBe('about 2 hours 10 minutes left')
    expect(leftText(3600 + 59 * 60)).toBe('about 2 hours left')
  })
  it('writes lengths and places', () => {
    expect(lengthText(5)).toBe('5.0 s')
    expect(lengthText(59.97)).toBe('1:00')
    expect(lengthText(83)).toBe('1:23')
    expect(lengthText(3723)).toBe('1:02:03')
    expect(timeText(0)).toBe('0:00.00')
    expect(timeText(3.42)).toBe('0:03.42')
    expect(timeText(82 / 24)).toBe('0:03.41')
    expect(timeText(61.5)).toBe('1:01.50')
    expect(timeText(Number.NaN)).toBe('0:00.00')
  })
})

it('writes the small facts', () => {
  expect(fpsText(23.976)).toBe('23.98 fps')
  expect(fpsText(24)).toBe('24 fps')
  expect(sizeText({ width: 1920, height: 1088 })).toBe('1920 x 1088')
  expect(countText(1, 'shot')).toBe('1 shot')
  expect(countText(2, 'box', 'boxes')).toBe('2 boxes')
  expect(dateText(Date.UTC(2026, 11, 30, 14, 5), 'UTC')).toBe('Dec 30, 2026, 2:05 PM')
  expect(stem('C:\\a.b\\clip.final.mp4')).toBe('clip.final')
  expect(stem('noending')).toBe('noending')
})
