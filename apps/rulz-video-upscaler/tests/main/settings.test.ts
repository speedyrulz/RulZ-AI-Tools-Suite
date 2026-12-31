import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { checkPatch, defaultSettings, mergeSettings, SettingsStore } from '../../src/main/settings'
import { put, tempFolder } from './helpers'

const full = (name: string): string => (process.platform === 'win32' ? `C:\\${name}` : `/${name}`)
const folders = { outputDir: full('out'), engineDir: full('engine') }
const defaults = defaultSettings(folders)

describe('settings', () => {
  it('start with the documented defaults', () => {
    expect(new SettingsStore(join(tempFolder(), 'settings.json'), folders).get()).toEqual({
      theme: 'dark',
      ...folders,
      engineSource: 'app',
      ownWangp: null,
      extraModels: null,
      gpu: null,
      keepLoaded: 15,
      licences: { ltx: null, wangp: null },
      h3Licence: null
    })
  })

  it('keep the H3 license only with a reason why it covers the person', () => {
    const agreed = { version: '2026-08-02', basis: 'permission' as const }
    expect(mergeSettings(defaults, { h3Licence: agreed }).h3Licence).toEqual(agreed)
    expect(mergeSettings({ ...defaults, h3Licence: agreed }, { theme: 'light' }).h3Licence).toEqual(agreed)
    for (const bad of [null, 'yes', {}, { version: '2026-08-02' }, { version: '2026-08-02', basis: 'us' }, { version: 3, basis: 'outside' }]) expect(mergeSettings({ ...defaults, h3Licence: agreed }, { h3Licence: bad }).h3Licence).toBeNull()
  })

  it('from before the H3 license are not taken for damaged', () => {
    const { h3Licence: _, ...older } = defaults
    const path = put(join(tempFolder(), 'settings.json'), JSON.stringify(older))
    expect(new SettingsStore(path, folders).get()).toEqual(defaults)
    expect(existsSync(`${path}.bak`)).toBe(false)
  })

  it('come back after a restart', async () => {
    const path = join(tempFolder(), 'data', 'settings.json')
    const store = new SettingsStore(path, folders)
    await store.set({ theme: 'light', gpu: 'GPU-1', keepLoaded: 60, engineSource: 'own', ownWangp: full('WanGP'), licences: { ltx: 'a', wangp: null } })
    expect(new SettingsStore(path, folders).get()).toEqual(store.get())
    expect(store.get()).toMatchObject({ theme: 'light', engineSource: 'own', licences: { ltx: 'a' } })
  })

  it('replace one wrong field at a time and keep the file they were in', () => {
    const wrong = { theme: 'pink', outputDir: 'relative', engineDir: 5, engineSource: 'own', ownWangp: '..', extraModels: full('more'), gpu: 'x; rm', keepLoaded: 7, licences: { ltx: 3, wangp: '2.0' }, unknown: 1 }
    expect(mergeSettings(defaults, wrong)).toEqual({ ...defaults, extraModels: full('more'), licences: { ltx: null, wangp: '2.0' } })
    const path = put(join(tempFolder(), 'settings.json'), JSON.stringify(wrong))
    new SettingsStore(path, folders)
    expect(JSON.parse(readFileSync(`${path}.bak`, 'utf8'))).toEqual(wrong)
  })

  it('survive a damaged file, which is kept', () => {
    const path = put(join(tempFolder(), 'settings.json'), '{"theme": "li')
    expect(new SettingsStore(path, folders).get()).toEqual(defaults)
    expect(readFileSync(`${path}.bak`, 'utf8')).toBe('{"theme": "li')
  })

  it('leave no copy of a file that is fine', async () => {
    const path = join(tempFolder(), 'settings.json')
    await new SettingsStore(path, folders).set({ theme: 'system' })
    new SettingsStore(path, folders)
    expect(existsSync(`${path}.bak`)).toBe(false)
  })

  it('let the window change only what it may', () => {
    expect(checkPatch({ theme: 'system', gpu: null, keepLoaded: 0 })).toEqual({ theme: 'system', gpu: null, keepLoaded: 0 })
    for (const bad of [null, 'x', [], { theme: 'blue' }, { gpu: '../x' }, { keepLoaded: 1 }, { outputDir: full('x') }, { licences: { ltx: 'x', wangp: 'x' } }, { h3Licence: { version: '2026-08-02', basis: 'outside' } }, { engineSource: 'own' }]) expect(checkPatch(bad)).toBeNull()
  })
})
