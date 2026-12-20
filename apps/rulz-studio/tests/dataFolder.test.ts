import { describe, expect, it } from 'vitest'
import { readFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { dataFolder, defaultLibraryFolder } from '../src/main/dataFolder'

describe('dataFolder (settings and jobs keep the old folder name)', () => {
  it('is %APPDATA%\\RulZ Studio, as before the rename to RulZ Render', () => {
    expect(dataFolder(join('C:', 'Users', 'me', 'AppData', 'Roaming'), false)).toBe(join('C:', 'Users', 'me', 'AppData', 'Roaming', 'RulZ Studio'))
  })
  it('is left alone when the process was started with --user-data-dir', () => {
    expect(dataFolder(join('C:', 'Users', 'me', 'AppData', 'Roaming'), true)).toBeUndefined()
  })
})

describe('defaultLibraryFolder', () => {
  const pictures = join('C:', 'Users', 'me', 'Pictures')
  it('uses <Pictures>\\RulZ Studio when that folder exists', () => {
    const seen: string[] = []
    const dir = defaultLibraryFolder(pictures, (p) => (seen.push(p), p === join(pictures, 'RulZ Studio')))
    expect(dir).toBe(join(pictures, 'RulZ Studio'))
    expect(seen).toEqual([join(pictures, 'RulZ Studio')])
  })
  it('makes <Pictures>\\RulZ Render on a new install', () => {
    expect(defaultLibraryFolder(pictures, () => false)).toBe(join(pictures, 'RulZ Render'))
  })
  it('does not care whether a RulZ Render folder exists: the old one wins when both are there', () => {
    expect(defaultLibraryFolder(pictures, () => true)).toBe(join(pictures, 'RulZ Studio'))
  })
})

describe('the wiring in the main process', () => {
  const index = readFileSync(resolve(__dirname, '../src/main/index.ts'), 'utf8')
  const apply = readFileSync(resolve(__dirname, '../src/main/useDataFolder.ts'), 'utf8')
  it('imports the data folder module before every other import', () => {
    const first = index.split(/\r?\n/).find((l) => l.trim() !== '' && !l.startsWith('//'))
    expect(first).toBe("import './useDataFolder'")
  })
  it('sets userData and sessionData to the same folder, unless --user-data-dir is given', () => {
    expect(apply).toContain("app.commandLine.hasSwitch('user-data-dir')")
    expect(apply).toMatch(/setPath\('userData', folder\)/)
    expect(apply).toMatch(/setPath\('sessionData', folder\)/)
  })
  it('asks for the library folder through defaultLibraryFolder', () => {
    expect(index).toContain("defaultLibraryDir: defaultLibraryFolder(app.getPath('pictures'), existsSync)")
  })
})
