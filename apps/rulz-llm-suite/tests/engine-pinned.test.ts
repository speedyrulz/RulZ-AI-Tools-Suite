// A llama.cpp build per model (0.73.0): the engine resolves a pinned folder on its own, settings name the pinned
// folders so Clean up keeps them, and the saved setting survives a round trip. Fake llama-server runs; temp folders.
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import { EngineService } from '../src/main/engine/engine'
import { parseLoadConfig } from '../src/main/settings/schema'
import { SettingsStore } from '../src/main/settings/store'
import { choiceLabel, shortVersion } from '../src/renderer/src/lib/engineBuilds'

const EXE = process.platform === 'win32' ? 'llama-server.exe' : 'llama-server'
const dirs: string[] = []
afterEach(() => {
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true })
})
function build(version: number): string {
  const d = mkdtempSync(join(tmpdir(), `rulz-b${version}-`))
  dirs.push(d)
  writeFileSync(join(d, EXE), '')
  return d
}

/** A fake run: the version is read from the folder name. */
function fakeRun(calls: string[]) {
  return async (exe: string, args: string[]) => {
    calls.push(`${exe} ${args.join(' ')}`)
    const n = /rulz-b(\d+)/.exec(exe)?.[1]
    return n ? { code: 0, output: args[0] === '--version' ? `version: ${n} (abc1234)\nbuilt with x` : '' } : { code: 1, output: 'boom' }
  }
}

describe('a pinned build', () => {
  it('loads from the pinned folder only, while an empty setting keeps the app engine', async () => {
    const app = build(13400)
    const pinned = build(13171)
    const calls: string[] = []
    const engine = new EngineService(() => app, fakeRun(calls) as never)
    expect(await engine.resolveExeFor('')).toBe(join(app, EXE))
    expect(await engine.resolveExeFor(pinned)).toBe(join(pinned, EXE))
    expect((await engine.getInfoAt(pinned)).version).toBe('13171 (abc1234)')
    // A working answer is kept.
    const before = calls.length
    await engine.resolveExeFor(pinned)
    expect(calls.length).toBe(before)
  })

  it('says which folder does not work instead of falling back to another build', async () => {
    const app = build(13400)
    const empty = mkdtempSync(join(tmpdir(), 'rulz-empty-'))
    dirs.push(empty)
    const engine = new EngineService(() => app, fakeRun([]) as never)
    await expect(engine.resolveExeFor(empty)).rejects.toThrow(new RegExp(`set to load with the llama.cpp build in .*${empty.split(/[\\/]/).pop()}.*was not found`, 's'))
  })

  it('is refused while the engine is being switched', async () => {
    const engine = new EngineService(() => '', fakeRun([]) as never)
    engine.setSwitching(true)
    await expect(engine.resolveExeFor(build(1))).rejects.toThrow(/being switched/)
  })
})

describe('the saved setting', () => {
  it('round-trips, and a bad value falls back to the app engine', () => {
    expect(parseLoadConfig({ ...DEFAULT_LOAD_CONFIG, engineDir: 'C:\\b\\bin' }).engineDir).toBe('C:\\b\\bin')
    expect(parseLoadConfig({ ...DEFAULT_LOAD_CONFIG, engineDir: 42 }).engineDir).toBe('')
    expect(parseLoadConfig({}).engineDir).toBe('')
  })

  it('names every pinned folder, from a model default or a mode, so Clean up keeps them', async () => {
    const d = mkdtempSync(join(tmpdir(), 'rulz-settings-'))
    dirs.push(d)
    mkdirSync(join(d, 'x'))
    const s = new SettingsStore(d)
    await s.init()
    await s.setModelDefaults('a.gguf', { ...DEFAULT_LOAD_CONFIG, engineDir: 'C:\\builds\\b1\\bin' })
    await s.setModelDefaults('b.gguf', { ...DEFAULT_LOAD_CONFIG })
    await s.setModeDefaults('c.gguf', 'coding', { load: { ...DEFAULT_LOAD_CONFIG, engineDir: 'C:\\builds\\b2\\bin' }, sampling: null, systemPrompt: '' })
    expect(s.pinnedEngineDirs().sort()).toEqual(['C:\\builds\\b1\\bin', 'C:\\builds\\b2\\bin'])
  })
})

describe('the picker words', () => {
  it('shows the build number and folder', () => {
    expect(shortVersion('13411 (a1b2c3d)')).toBe('b13411')
    expect(shortVersion(undefined)).toBe('version unknown')
    expect(choiceLabel({ dir: '', source: 'app', ok: true, version: '13411 (x)' })).toBe("The app's engine (Settings) · b13411")
    expect(choiceLabel({ dir: 'C:\\b', source: 'updater', ok: true, version: '13000 (x)' })).toBe('b13000 · C:\\b')
    expect(choiceLabel({ dir: 'C:\\b', source: 'updater', ok: false })).toBe('C:\\b: does not work')
  })
})
