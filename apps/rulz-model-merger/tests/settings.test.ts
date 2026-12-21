import { mkdtempSync, readFileSync, writeFileSync, existsSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { defaultSettingsFor, isLegacySettings, SettingsStore } from '../src/main/settings'
import { DEFAULT_SETTINGS } from '../src/shared/types'

let dir: string
let file: string
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'merger-settings-'))
  file = join(dir, 'sub', 'settings.json')
})
afterEach(() => rmSync(dir, { recursive: true, force: true }))

describe('SettingsStore', () => {
  it('returns defaults when the file is missing', async () => {
    const s = new SettingsStore(file)
    expect(await s.load()).toEqual(defaultSettingsFor(dirname(file)))
    expect(s.get().ownServer.baseDir).toBe(join(dir, 'sub', 'comfy'))
    expect(s.get().ownServer.comfyDir).toBe('C:\\ai\\ComfyUI')
    expect(s.get().ownServer.python).toBe('venv\\Scripts\\python.exe')
    expect(new SettingsStore(file, { userData: 'D:\\data' }).get().ownServer.baseDir).toBe('D:\\data\\comfy')
  })

  it('keeps a .bak copy of a corrupt file and uses defaults', async () => {
    const bad = join(dir, 'bad.json')
    writeFileSync(bad, '{ nope')
    const s = new SettingsStore(bad)
    expect(await s.load()).toEqual(defaultSettingsFor(dir))
    expect(readFileSync(bad + '.bak', 'utf8')).toBe('{ nope')
  })

  it('merges loaded data over defaults, one level deep for ownServer', async () => {
    const f = join(dir, 'a.json')
    writeFileSync(f, JSON.stringify({ settingsVersion: 2, theme: 'light', ownServer: { comfyDir: 'D:\\ComfyUI' } }))
    const got = await new SettingsStore(f).load()
    expect(got.theme).toBe('light')
    expect(got.ownServer.comfyDir).toBe('D:\\ComfyUI')
    expect(got.ownServer.portStart).toBe(DEFAULT_SETTINGS.ownServer.portStart)
    expect(existsSync(f + '.wsl.bak')).toBe(false)
  })

  it('clamps and validates values', async () => {
    const s = new SettingsStore(file)
    await s.load()
    const got = await s.set({
      theme: 'purple' as never,
      connection: { mode: 'weird' } as never,
      ownServer: {
        ...DEFAULT_SETTINGS.ownServer,
        portStart: 80,
        minFreeRamGiB: 5000,
        stopTimeoutSec: 0,
        device: { kind: 'gpu', index: -1, name: 'x' }
      }
    })
    expect(got.theme).toBe('dark')
    expect(got.connection).toEqual({ mode: 'own', url: '' })
    expect(got.ownServer.portStart).toBe(1024)
    expect(got.ownServer.minFreeRamGiB).toBe(1024)
    expect(got.ownServer.stopTimeoutSec).toBe(1)
    expect(got.ownServer.device).toEqual({ kind: 'cpu' })
    const ok = await s.set({ ownServer: { device: { kind: 'gpu', index: 1, name: 'RTX' } } as never })
    expect(ok.ownServer.device).toEqual({ kind: 'gpu', index: 1, name: 'RTX' })
    expect(ok.ownServer.portStart).toBe(1024)
  })

  it('persists with an atomic write and no temp file left behind', async () => {
    const s = new SettingsStore(file)
    await s.set({ connection: { mode: 'url', url: 'http://127.0.0.1:8188' } })
    const again = await new SettingsStore(file).load()
    expect(again.connection).toEqual({ mode: 'url', url: 'http://127.0.0.1:8188' })
    expect(existsSync(`${file}.${process.pid}.tmp`)).toBe(false)
  })

  it('serialises concurrent set calls', async () => {
    const s = new SettingsStore(file)
    await s.load()
    await Promise.all([2000, 3000, 4000, 5000].map((p) => s.set({ ownServer: { portStart: p } as never })))
    expect(s.get().ownServer.portStart).toBe(5000)
    expect(JSON.parse(readFileSync(file, 'utf8')).ownServer.portStart).toBe(5000)
  })

  it('shows new settings to readers while the write is still running', async () => {
    const s = new SettingsStore(file)
    await s.load()
    const pending = s.set({ ownServer: { portStart: 9000 } as never })
    // The queued job starts on the next tick; the disk write after it takes longer.
    await new Promise((r) => setImmediate(r))
    expect(s.get().ownServer.portStart).toBe(9000)
    expect(existsSync(file)).toBe(false)
    await pending
  })

  it('rolls back and leaves no temp file when the write fails', async () => {
    const blocker = join(dir, 'blocker')
    writeFileSync(blocker, 'x')
    const s = new SettingsStore(join(blocker, 'settings.json'))
    await s.load()
    await expect(s.set({ ownServer: { portStart: 9000 } as never })).rejects.toThrow()
    expect(s.get().ownServer.portStart).toBe(DEFAULT_SETTINGS.ownServer.portStart)
    // The queue keeps working after a failure.
    await expect(s.set({ theme: 'light' })).rejects.toThrow()
  })

  it('runs load after queued sets', async () => {
    const s = new SettingsStore(file)
    await s.load()
    void s.set({ theme: 'light' })
    const loaded = await s.load()
    expect(loaded.theme).toBe('light')
  })
})

describe('settings from the WSL version', () => {
  const wslFile = {
    theme: 'light',
    connection: { mode: 'url', url: 'http://127.0.0.1:8189' },
    ownServer: {
      distro: 'Ubuntu-24.04',
      comfyDir: '~/ComfyUI',
      python: 'venv/bin/python',
      baseDir: '~/.rulz-model-merger/comfy',
      modelsDir: '/mnt/d/models',
      portStart: 8300,
      device: { kind: 'gpu', index: 1, name: 'NVIDIA GeForce RTX 4060 Ti' },
      loadCustomNodes: true,
      extraArgs: '--fast',
      minFreeRamGiB: 12,
      stopTimeoutSec: 30
    }
  }

  it('tells a WSL-era file from a Windows one', () => {
    expect(isLegacySettings(wslFile)).toBe(true)
    expect(isLegacySettings({ settingsVersion: 2, ownServer: { distro: 'Ubuntu' } })).toBe(true)
    expect(isLegacySettings({ settingsVersion: 2, ownServer: { comfyDir: '/home/x/ComfyUI' } })).toBe(true)
    expect(isLegacySettings({ settingsVersion: 2, ownServer: { python: 'venv/bin/python' } })).toBe(true)
    expect(isLegacySettings({ settingsVersion: 2, ownServer: { baseDir: '~/x' } })).toBe(true)
    expect(isLegacySettings({ settingsVersion: 2, theme: 'light' })).toBe(false)
    expect(isLegacySettings({ settingsVersion: 2, ownServer: { comfyDir: 'C:\\ai\\ComfyUI', modelsDir: '' } })).toBe(false)
  })

  it('keeps a copy, resets the paths to Windows defaults and keeps the rest', async () => {
    const original = JSON.stringify(wslFile)
    const f = join(dir, 'w.json')
    writeFileSync(f, original)
    const s = new SettingsStore(f)
    const got = await s.load()
    expect(readFileSync(f + '.wsl.bak', 'utf8')).toBe(original)
    expect(s.migratedBackup()).toBe(f + '.wsl.bak')
    expect(got.settingsVersion).toBe(2)
    expect(got.ownServer).toEqual({
      distro: '',
      comfyDir: 'C:\\ai\\ComfyUI',
      python: 'venv\\Scripts\\python.exe',
      baseDir: join(dirname(f), 'comfy'),
      modelsDir: '',
      portStart: 8300,
      device: { kind: 'gpu', index: 1, name: 'NVIDIA GeForce RTX 4060 Ti' },
      loadCustomNodes: true,
      extraArgs: '--fast',
      minFreeRamGiB: 12,
      stopTimeoutSec: 30
    })
    expect(got.theme).toBe('light')
    expect(got.connection).toEqual({ mode: 'url', url: 'http://127.0.0.1:8189' })
    // The file itself is replaced by the Windows settings, without the WSL distro.
    const onDisk = JSON.parse(readFileSync(f, 'utf8'))
    expect(onDisk.settingsVersion).toBe(2)
    expect('distro' in onDisk.ownServer).toBe(false)
    expect(isLegacySettings(onDisk)).toBe(false)
  })

  it('is migrated once: a reload and a later change do not count as WSL settings again', async () => {
    const f = join(dir, 'm.json')
    writeFileSync(f, JSON.stringify(wslFile))
    await new SettingsStore(f).load()
    const again = new SettingsStore(f)
    const loaded = await again.load()
    expect(again.migratedBackup()).toBeNull()
    expect(loaded.ownServer.portStart).toBe(8300)
    const changed = await again.set({ ownServer: { modelsDir: 'E:/models', baseDir: '~/rulz' } as never })
    expect(changed.ownServer.modelsDir).toBe('E:\\models')
    expect(changed.ownServer.baseDir.startsWith('~')).toBe(false)
    const third = new SettingsStore(f)
    expect((await third.load()).ownServer.modelsDir).toBe('E:\\models')
    expect(third.migratedBackup()).toBeNull()
    expect('distro' in JSON.parse(readFileSync(f, 'utf8')).ownServer).toBe(false)
  })

  it('never replaces an earlier copy', async () => {
    const f = join(dir, 'k.json')
    writeFileSync(f, JSON.stringify(wslFile))
    writeFileSync(f + '.wsl.bak', 'the first copy')
    await new SettingsStore(f).load()
    expect(readFileSync(f + '.wsl.bak', 'utf8')).toBe('the first copy')
    expect(JSON.parse(readFileSync(f, 'utf8')).settingsVersion).toBe(2)
  })

  it('a file without settingsVersion is from the WSL days even without a distro', async () => {
    const f = join(dir, 'n.json')
    writeFileSync(f, JSON.stringify({ theme: 'light', ownServer: { comfyDir: 'D:\\Comfy' } }))
    const s = new SettingsStore(f)
    const got = await s.load()
    expect(s.migratedBackup()).toBe(f + '.wsl.bak')
    expect(got.ownServer.comfyDir).toBe('C:\\ai\\ComfyUI')
    expect(got.theme).toBe('light')
  })
})
