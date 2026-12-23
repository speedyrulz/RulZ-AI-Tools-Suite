import { describe, expect, it } from 'vitest'
import { copyNames, keepBothNames, newFolderNames } from '../../src/main/names'
import { addressCandidates, folderArgument, fullPath, isAtOrInside, isRoot, isShellSafe, nameProblem, parentOf } from '../../src/main/paths'

const env = { USERPROFILE: 'C:\\Users\\Zoë', TEMP: 'D:\\tmp' }
const first = (typed: string): string => addressCandidates(typed, env).at(-1)!

describe('full paths', () => {
  it('tidies what is one', () => {
    expect(fullPath('c:/a//b/../c/')).toBe('C:\\a\\c')
    expect(fullPath('C:\\')).toBe('C:\\')
    expect(fullPath('\\\\server\\share')).toBe('\\\\server\\share\\')
    expect(fullPath('\\\\server\\share\\a\\')).toBe('\\\\server\\share\\a')
    expect(fullPath('\\\\wsl.localhost\\Ubuntu\\home')).toBe('\\\\wsl.localhost\\Ubuntu\\home')
    expect(fullPath('\\\\?\\C:\\a')).toBe('C:\\a')
    expect(fullPath('\\\\?\\UNC\\server\\share\\a')).toBe('\\\\server\\share\\a')
    expect(fullPath('C:\\a\\name.')).toBe('C:\\a\\name.')
  })
  it('refuses everything else', () => {
    for (const bad of ['', 'a', '.', '\\a', 'C:', 'C:a', '\\\\server', '\\\\.\\C:\\a', '\\\\?\\Volume{x}\\', 'C:\\a:stream', 'C:\\a*', 'C:\\a\0b', 'https://x/y']) {
      expect(fullPath(bad), bad).toBeNull()
    }
  })
  it('knows the top of a drive or share', () => {
    for (const root of ['C:\\', 'c:/', '\\\\server\\share', '\\\\wsl$\\Ubuntu\\', 'C:\\a\\..']) expect(isRoot(root), root).toBe(true)
    expect(isRoot('C:\\a')).toBe(false)
    expect(parentOf('C:\\')).toBeNull()
    expect(parentOf('\\\\server\\share\\')).toBeNull()
    expect(parentOf('\\\\server\\share\\a')).toBe('\\\\server\\share\\')
    expect(parentOf('C:\\a')).toBe('C:\\')
  })
  it('compares folders by whole names', () => {
    expect(isAtOrInside('C:\\A\\b', 'c:\\a')).toBe(true)
    expect(isAtOrInside('C:\\ab', 'C:\\a')).toBe(false)
    expect(isAtOrInside('C:\\ab', 'C:\\')).toBe(true)
  })
})

describe('the address bar', () => {
  it('takes what people type', () => {
    expect(first(' "C:\\Program Files" ')).toBe('C:\\Program Files')
    expect(first('%userprofile%\\Documents')).toBe('C:\\Users\\Zoë\\Documents')
    expect(first('d:')).toBe('D:\\')
    expect(first('D:/pictures/2026')).toBe('D:\\pictures\\2026')
    expect(first('//server/share')).toBe('\\\\server\\share\\')
    expect(first('file:///C:/My%20files')).toBe('C:\\My files')
  })
  it('tries a folder that is really called %TEMP% first', () => {
    expect(addressCandidates('C:\\%TEMP%', { TEMP: 'x' })).toEqual(['C:\\%TEMP%', 'C:\\x'])
  })
  it('says what is missing', () => {
    expect(() => first('')).toThrow('Type the path')
    expect(() => first('documents')).toThrow('full path')
    expect(() => first('\\\\server')).toThrow('shared folder')
    expect(() => first('D:folder')).toThrow('full path')
  })
})

describe('the command line', () => {
  it('takes the first folder, against the working directory of the sender', () => {
    expect(folderArgument(['app.exe', '--x', 'sub', 'other'], 'D:\\work', 1)).toBe('D:\\work\\sub')
    expect(folderArgument(['electron.exe', '--inspect', '.', 'C:\\a b'], 'D:\\work', 2)).toBe('C:\\a b')
    expect(folderArgument(['app.exe', '--flag=C:\\x'], 'D:\\work', 1)).toBeNull()
    expect(folderArgument(['app.exe', 'C:"'], 'D:\\work', 1)).toBe('C:\\')
    expect(folderArgument(['app.exe', '..'], 'D:\\work\\a', 1)).toBe('D:\\work')
  })
})

describe('names', () => {
  it('are checked as Windows wants them (rule 11)', () => {
    for (const good of ['a', '.gitignore', 'Zażółć 日本.txt', 'console.txt', 'com10', ' x']) expect(nameProblem(good), good).toBeNull()
    for (const bad of ['', '  ', '.', '..', 'a/b', 'a\\b', 'a:b', 'a*', 'a?', '"', '<', '>', '|', 'a\n', 'CON', 'con.txt', 'Aux', 'com1.a.b', 'LPT9', 'a.', 'a ', 'x'.repeat(256)]) {
      expect(nameProblem(bad), bad).not.toBeNull()
    }
  })
  it('go to the Windows shell only when it takes them as they are', () => {
    expect(isShellSafe('C:\\a.b\\c')).toBe(true)
    for (const bad of ['C:\\a.\\c', 'C:\\a ', 'C:\\nul', 'C:\\a\\...']) expect(isShellSafe(bad), bad).toBe(false)
  })
  it('get numbers', () => {
    const some = (s: (n: number) => string): string[] => [0, 1].map(s)
    expect(some(keepBothNames('a.b.txt', false))).toEqual(['a.b (2).txt', 'a.b (3).txt'])
    expect(some(keepBothNames('a.b', true))).toEqual(['a.b (2)', 'a.b (3)'])
    expect(some(keepBothNames('.env', false))).toEqual(['.env (2)', '.env (3)'])
    expect(some(copyNames('a.txt', false))).toEqual(['a - Copy.txt', 'a - Copy (2).txt'])
    expect(some(newFolderNames)).toEqual(['New folder', 'New folder (2)'])
  })
})
