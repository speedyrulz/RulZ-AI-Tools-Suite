import { describe, expect, it } from 'vitest'
import { displayName, formatCount, formatPercent, formatSize, formatSizeColumn, splitName, typeName } from '@renderer/format'

describe('sizes', () => {
  it('the column is KB rounded up, as Explorer shows it', () => {
    expect(formatSizeColumn(0, 'en-US')).toBe('0 KB')
    expect(formatSizeColumn(1, 'en-US')).toBe('1 KB')
    expect(formatSizeColumn(1025, 'en-US')).toBe('2 KB')
    expect(formatSizeColumn(1_234_567, 'en-US')).toBe('1,206 KB')
    expect(formatSizeColumn(null)).toBe('')
  })
  it('words use KB, MB, GB with three digits', () => {
    expect(formatSize(0, 'en-US')).toBe('0 bytes')
    expect(formatSize(1, 'en-US')).toBe('1 byte')
    expect(formatSize(1536, 'en-US')).toBe('1.5 KB')
    expect(formatSize(12.34 * 1024 * 1024, 'en-US')).toBe('12.3 MB')
    expect(formatSize(123.4 * 1024 * 1024, 'en-US')).toBe('123 MB')
    expect(formatSize(3 * 1024 ** 3, 'en-US')).toBe('3 GB')
  })
  it('1023.99 KB does not show as 1,024 KB', () => {
    expect(formatSize(1024 * 1023.99, 'en-US')).toBe('1 MB')
  })
})

describe('names and counts', () => {
  it('type names', () => {
    expect(typeName({ name: 'a', isFolder: true })).toBe('File folder')
    expect(typeName({ name: 'a.txt', isFolder: false })).toBe('Text document')
    expect(typeName({ name: 'a.xyz', isFolder: false })).toBe('XYZ file')
    expect(typeName({ name: 'README', isFolder: false })).toBe('File')
    expect(typeName({ name: '.gitignore', isFolder: false })).toBe('File')
  })
  it('splits a name into its base and extension', () => {
    expect(splitName('photo.final.png', false)).toEqual({ base: 'photo.final', ext: '.png' })
    expect(splitName('.env', false)).toEqual({ base: '.env', ext: '' })
    expect(splitName('v1.2', true)).toEqual({ base: 'v1.2', ext: '' })
  })
  it('shows names without the extension when asked', () => {
    expect(displayName({ name: 'a.png', isFolder: false }, false)).toBe('a')
    expect(displayName({ name: 'a.png', isFolder: false }, true)).toBe('a.png')
  })
  it('counts', () => {
    expect(formatCount(1)).toBe('1 item')
    expect(formatCount(2)).toMatch(/^2 items$/)
  })
  it('percent is rounded down', () => {
    expect(formatPercent(999, 1000)).toBe(99)
    expect(formatPercent(1, 0)).toBeNull()
    expect(formatPercent(5, null)).toBeNull()
    expect(formatPercent(2000, 1000)).toBe(100)
  })
})
