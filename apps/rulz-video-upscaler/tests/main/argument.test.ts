import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { projectArgument, startArguments } from '../../src/main/argument'
import { backgroundLockData, sentInBackground, sentMinimized } from '../../src/main/backgroundMode'
import { PROJECT_TYPE } from '../../src/main/projectFile'
import { APP_DIR } from './helpers'

const given = (...argv: string[]): string | null => projectArgument(['C:\\App\\app.exe', ...argv], 1, 'win32')

describe('a double click in Explorer', () => {
  it('gives the one project in the command line', () => {
    expect(given('C:\\My films\\Anna.rulzupscale')).toBe('C:\\My films\\Anna.rulzupscale')
    for (const server of ['\\\\192.168.1.5\\films\\a.rulzupscale', '\\\\nas.local\\films\\a.rulzupscale']) expect(given(server)).toBe(server)
    expect(given('--allow-file-access', 'C:\\a.RULZUPSCALE', '--original-process-start-time=1')).toBe('C:\\a.RULZUPSCALE')
    expect(projectArgument(['electron.exe', '--inspect', '.', 'C:\\a.rulzupscale'], 2, 'win32')).toBe('C:\\a.rulzupscale')
  })
  it('gives nothing for anything else', () => {
    expect(given()).toBeNull()
    for (const no of ['a.rulzupscale', 'C:\\a.mp4', 'C:a.rulzupscale', '\\\\.\\pipe\\a.rulzupscale', '\\\\?\\C:\\a.rulzupscale', '--open=C:\\a.rulzupscale', 'https://example.com/a.rulzupscale', 'C:\\a.rulzupscale\0.mp4']) expect(given(no), no).toBeNull()
    expect(given('C:\\a.rulzupscale', 'C:\\b.rulzupscale')).toBeNull()
  })
  it('is not done again when the app starts once more', () => {
    const argv = ['C:\\App\\app.exe', 'C:\\a.rulzupscale']
    expect(startArguments(argv, 1, null)).toEqual([])
    expect(startArguments(argv, 1, 'C:\\b.rulzupscale')).toEqual(['C:\\b.rulzupscale'])
    expect(startArguments(['electron.exe', '.', 'C:\\a.rulzupscale'], 2, null)).toEqual(['.'])
    expect(startArguments(['app.exe', '--minimized'], 1, null)).toEqual([])
    expect(startArguments(argv, 1, 'C:\\b.rulzupscale', true)).toEqual(['--minimized', 'C:\\b.rulzupscale'])
  })
  it('is found beside --minimized, and the running app is told who sent it', () => {
    expect(given('--minimized', 'C:\\a.rulzupscale')).toBe('C:\\a.rulzupscale')
    const quiet = backgroundLockData({}, ['app.exe', '--minimized'])
    expect([sentMinimized(quiet), sentInBackground(quiet)]).toEqual([true, false])
    for (const other of [backgroundLockData({ RULZ_BACKGROUND: '1' }, ['app.exe']), null, [], { minimized: 'yes' }]) expect(sentMinimized(other)).toBe(false)
  })
  it('is set up for the ending the app saves', () => {
    expect(readFileSync(join(APP_DIR, 'electron-builder.yml'), 'utf8')).toMatch(new RegExp(`- ext: ${PROJECT_TYPE}\\r?\\n\\s+name: RulZVideoUpscaler\\.Project`))
  })
})
