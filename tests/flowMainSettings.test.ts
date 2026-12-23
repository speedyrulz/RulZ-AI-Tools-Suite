import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { FLOW_SETTINGS_DEFAULTS, readFlowSettings } from '@shared/flow/settings'
import { FlowSettingsStore, readSettingsChange } from '../src/main/flowSettings'
import { tempDir } from './flowMainRun'

// The Workflows window's settings, <userData>/flow/settings.json (src/main/flowSettings.ts).

let dir = ''
beforeEach(() => (dir = tempDir('rulz-flowsettings-')))
afterEach(() => rmSync(dir, { recursive: true, force: true }))

const store = (): FlowSettingsStore => new FlowSettingsStore({ userData: join(dir, 'userData'), documents: join(dir, 'Documents') })
const file = (): string => join(dir, 'userData', 'flow', 'settings.json')

describe('the settings of the Workflows window', () => {
  it('are kept awake, dark, and Documents\\RulZ Workflows by default', async () => {
    const s = store()
    expect(await s.view()).toEqual({ keepAwake: true, theme: 'dark' })
    expect(await s.runsFolder()).toBe(join(dir, 'Documents', 'RulZ Workflows'))
    expect(FLOW_SETTINGS_DEFAULTS).toEqual({ keepAwake: true, theme: 'dark', runsFolder: null })
    expect(existsSync(file())).toBe(false)
  })

  it('take each field that can be used from the file, and the default for any other', () => {
    expect(readFlowSettings(undefined)).toEqual(FLOW_SETTINGS_DEFAULTS)
    expect(readFlowSettings({ keepAwake: false, theme: 'neon', runsFolder: 7 })).toEqual({ keepAwake: false, theme: 'dark', runsFolder: null })
    expect(readFlowSettings({ keepAwake: 'no', theme: 'light', runsFolder: 'D:\\runs' })).toEqual({ keepAwake: true, theme: 'light', runsFolder: 'D:\\runs' })
    expect(readFlowSettings({ runsFolder: '' }).runsFolder).toBeNull()
  })

  it('are read from a damaged file as the defaults', async () => {
    mkdirSync(join(dir, 'userData', 'flow'), { recursive: true })
    writeFileSync(file(), '{ damaged')
    expect(await store().view()).toEqual({ keepAwake: true, theme: 'dark' })
  })

  it('change only by known keys with values of their kind, written whole with nothing left half-written', async () => {
    const s = store()
    expect(readSettingsChange({ theme: 'light' })).toEqual({ theme: 'light' })
    for (const bad of [{ theme: 'neon' }, { keepAwake: 1 }, { runsFolder: 'C:\\' }, { __proto__: { keepAwake: false } }, [], 'x']) {
      await expect(s.change(bad)).rejects.toThrow('That setting cannot be changed.')
    }
    await Promise.all([s.change({ keepAwake: false }), s.change({ theme: 'light' })])
    expect(JSON.parse(readFileSync(file(), 'utf8'))).toEqual({ version: 1, keepAwake: false, theme: 'light', runsFolder: null })
    expect(existsSync(`${file()}.part`)).toBe(false)
    await s.setRunsFolder(join(dir, 'mine'))
    // read again by a new launcher
    const again = store()
    expect(await again.view()).toEqual({ keepAwake: false, theme: 'light' })
    expect(await again.runsFolder()).toBe(join(dir, 'mine'))
  })
})
