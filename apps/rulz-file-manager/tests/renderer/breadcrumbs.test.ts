import { describe, expect, it } from 'vitest'
import { baseName, breadcrumbs, dirName, isRoot, joinPath, samePath } from '@renderer/breadcrumbs'

describe('breadcrumbs', () => {
  it('splits a drive path', () => {
    expect(breadcrumbs('C:\\Users\\Demo')).toEqual([
      { label: 'C:', path: 'C:\\' }, { label: 'Users', path: 'C:\\Users' }, { label: 'Demo', path: 'C:\\Users\\Demo' }
    ])
  })
  it('a drive root is one piece', () => {
    expect(breadcrumbs('c:\\')).toEqual([{ label: 'C:', path: 'C:\\' }])
    expect(breadcrumbs('D:')).toEqual([{ label: 'D:', path: 'D:\\' }])
  })
  it('a network share starts at the share', () => {
    expect(breadcrumbs('\\\\server\\share\\a\\b')).toEqual([
      { label: '\\\\server\\share', path: '\\\\server\\share\\' }, { label: 'a', path: '\\\\server\\share\\a' }, { label: 'b', path: '\\\\server\\share\\a\\b' }
    ])
  })
  it('a WSL path starts at the distribution', () => {
    const c = breadcrumbs('\\\\wsl.localhost\\Ubuntu\\home\\me')
    expect(c[0]).toEqual({ label: '\\\\wsl.localhost\\Ubuntu', path: '\\\\wsl.localhost\\Ubuntu\\' })
    expect(c.map((x) => x.label)).toEqual(['\\\\wsl.localhost\\Ubuntu', 'home', 'me'])
  })
  it('forward slashes are accepted', () => {
    expect(breadcrumbs('C:/Users/Demo').map((c) => c.label)).toEqual(['C:', 'Users', 'Demo'])
  })
  it('something that is no path is one piece', () => {
    expect(breadcrumbs('weird')).toEqual([{ label: 'weird', path: 'weird' }])
    expect(breadcrumbs('')).toEqual([])
  })
})

describe('path helpers', () => {
  it('dirName and baseName', () => {
    expect(dirName('C:\\Users\\Demo')).toBe('C:\\Users')
    expect(dirName('C:\\Users')).toBe('C:\\')
    expect(dirName('C:\\')).toBeNull()
    expect(dirName('\\\\server\\share\\a')).toBe('\\\\server\\share\\')
    expect(baseName('C:\\Users\\Demo')).toBe('Demo')
  })
  it('isRoot', () => {
    expect(isRoot('C:\\')).toBe(true)
    expect(isRoot('\\\\server\\share')).toBe(true)
    expect(isRoot('C:\\a')).toBe(false)
  })
  it('joinPath', () => {
    expect(joinPath('C:\\', 'a')).toBe('C:\\a')
    expect(joinPath('C:\\x', 'a')).toBe('C:\\x\\a')
  })
  it('samePath ignores case and a trailing backslash', () => {
    expect(samePath('C:\\Users\\', 'c:\\users')).toBe(true)
    expect(samePath('C:\\a', 'C:\\b')).toBe(false)
    expect(samePath(null, 'C:\\')).toBe(false)
  })
})
