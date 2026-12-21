// Review fixes: no blocking stat of a folder that does not answer, WSL defaults found lazily and once, and a ComfyUI
// folder is a drive path or a UNC path with server and share, nothing else.
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, afterEach, describe, expect, it, vi } from 'vitest'
import type { ServerConfig, StudioSettings } from '@shared/types'
import type { ComfyClient, ServerHandle } from '../src/main/contracts'
import { comfyFolderProblem, isDirectory, isFullWindowsPath } from '../src/main/comfyFolder'
import { readLauncherServers } from '../src/main/integrations/launcher'
import { createModelsCheck } from '../src/main/modelsCheck'
import { createServerRegistry } from '../src/main/servers'
import { normalizeSettings } from '../src/main/settings'

// A drive that does not answer: stat never comes back.
const hang = vi.hoisted(() => ({ on: false }))
vi.mock('node:fs/promises', async (importOriginal) => {
  const real = await importOriginal<typeof import('node:fs/promises')>()
  return { ...real, stat: ((p: never, o?: never) => (hang.on ? new Promise(() => undefined) : real.stat(p, o))) as typeof real.stat }
})

const root = mkdtempSync(join(tmpdir(), 'studio-review-'))
afterAll(() => rmSync(root, { recursive: true, force: true }))
afterEach(() => {
  hang.on = false
  vi.useRealTimers()
})

describe('a folder that does not answer', () => {
  it('counts as "cannot be looked at" after the timeout, without blocking', async () => {
    mkdirSync(join(root, 'real'))
    expect(await isDirectory(join(root, 'real'))).toBe(true)
    hang.on = true
    expect(await isDirectory(join(root, 'real'), 30)).toBe(false)
  })

  it('does not hold up Settings: setComfyFolder answers "not there" and saves nothing', async () => {
    mkdirSync(join(root, 'C', 'models'), { recursive: true })
    let s = normalizeSettings({ clientId: 'cid-12345' }, { defaultLibraryDir: 'L' })
    const reg = createServerRegistry({
      appData: 'A',
      settings: { get: () => structuredClone(s), set: (p: Partial<StudioSettings>) => ((s = normalizeSettings({ ...s, ...p }, { defaultLibraryDir: 'L' })), structuredClone(s)) },
      readLauncher: () => [{ id: 'launcher:x', name: 'x', url: 'http://127.0.0.1:8188', source: 'launcher', enabled: true }],
      makeClient: () => ({}) as ComfyClient
    })
    vi.useFakeTimers()
    hang.on = true
    const pending = reg.setComfyFolder('launcher:x', join(root, 'C'))
    await vi.advanceTimersByTimeAsync(3000)
    expect(await pending).toMatchObject({ saved: false, problem: 'That folder does not exist.' })
    expect(s.comfyFolders).toBeUndefined()
  })

  it('does not hold up the Models check: the folder just cannot be opened', async () => {
    const h = {
      config: { id: 'w', name: 'w', url: 'http://127.0.0.1:8188', source: 'launcher', enabled: true, comfyRoot: join(root, 'C') } as ServerConfig,
      client: {} as ComfyClient
    } as ServerHandle
    const mc = createModelsCheck({ handles: () => [h], recipes: { list: () => [] } as never, isOnline: () => false })
    vi.useFakeTimers()
    hang.on = true
    const pending = mc.run()
    await vi.advanceTimersByTimeAsync(3000)
    const [r] = (await pending).servers
    expect(r).toMatchObject({ canOpenFolder: false, modelsFolder: join(root, 'C', 'models') })
  })
})

describe('WSL defaults are found lazily, once', () => {
  const profile = (): ServerConfig => ({ id: 'launcher:x', name: 'x', url: 'http://127.0.0.1:8188', source: 'launcher', enabled: true })
  function make(needs: { v: boolean }, now: { t: number }) {
    const asked: number[] = []
    const seen: unknown[] = []
    let arrived = 0
    const reg = createServerRegistry({
      appData: 'A',
      settings: { get: () => normalizeSettings({ clientId: 'cid-12345' }, { defaultLibraryDir: 'L' }), set: () => ({}) as StudioSettings },
      readLauncher: (_a, d) => (seen.push(d), [profile()]),
      makeClient: () => ({}) as ComfyClient,
      needsWsl: () => needs.v,
      detectWsl: async () => (asked.push(1), { distro: 'D', user: 'u' }),
      onWsl: () => void arrived++,
      now: () => now.t
    })
    return { reg, asked, seen, arrived: () => arrived }
  }

  it('does not start wsl.exe while no profile needs the defaults', async () => {
    const needs = { v: false }
    const now = { t: 0 }
    const m = make(needs, now)
    m.reg.list()
    now.t += 60_000
    m.reg.list()
    await Promise.resolve()
    expect(m.asked).toEqual([])
  })

  it('asks once, when a profile that needs them is added later, and the next read has them', async () => {
    const needs = { v: false }
    const now = { t: 0 }
    const m = make(needs, now)
    m.reg.list()
    needs.v = true // the user adds a profile with an empty distro
    now.t += 10_000
    m.reg.list()
    await new Promise((r) => setTimeout(r, 0))
    expect(m.asked).toHaveLength(1)
    expect(m.arrived()).toBe(1)
    m.reg.list()
    expect(m.seen.at(-1)).toEqual({ distro: 'D', user: 'u' })
    // later re-reads (every 5 s) do not ask again
    for (let i = 0; i < 4; i++) {
      now.t += 10_000
      m.reg.list()
    }
    await new Promise((r) => setTimeout(r, 0))
    expect(m.asked).toHaveLength(1)
  })

  it('does not ask again after the answer was nothing', async () => {
    const asked: number[] = []
    const now = { t: 0 }
    const reg = createServerRegistry({
      appData: 'A',
      settings: { get: () => normalizeSettings({ clientId: 'cid-12345' }, { defaultLibraryDir: 'L' }), set: () => ({}) as StudioSettings },
      readLauncher: () => [profile()],
      makeClient: () => ({}) as ComfyClient,
      needsWsl: () => true,
      detectWsl: async () => (asked.push(1), {}),
      now: () => now.t
    })
    reg.list()
    await new Promise((r) => setTimeout(r, 0))
    now.t += 10_000
    reg.list()
    await new Promise((r) => setTimeout(r, 0))
    expect(asked).toHaveLength(1)
  })
})

describe('a ComfyUI folder is a drive path or a UNC path with server and share', () => {
  const good = ['C:\\ai\\ComfyUI', 'c:/ai/ComfyUI', 'C:\\', '\\\\server\\share', '\\\\server\\share\\ComfyUI', '//server/share/x']
  const bad = ['\\ai\\ComfyUI', '/ai/ComfyUI', '\\\\', '\\\\server', '\\\\server\\', 'C:ai', 'C:', 'ComfyUI', '', '\\\\?\\']
  it('has one rule', () => {
    for (const p of good) expect(isFullWindowsPath(p), p).toBe(true)
    for (const p of bad) expect(isFullWindowsPath(p), p).toBe(false)
  })
  it('is the rule of the Settings field: a rooted path without a drive is refused before the disk is looked at', async () => {
    const dir = vi.fn(async () => true)
    for (const p of ['\\ai\\ComfyUI', '/ai/ComfyUI', '\\\\']) expect(await comfyFolderProblem(p, dir), p).toMatch(/whole path/)
    expect(dir).not.toHaveBeenCalled()
  })
  it('is the rule of the launcher reader too', () => {
    const appData = mkdtempSync(join(root, 'ad-'))
    mkdirSync(join(appData, 'RulZ ComfyUI Launcher'))
    const dirs = [...good, ...bad.filter((b) => b)]
    writeFileSync(
      join(appData, 'RulZ ComfyUI Launcher', 'config.json'),
      JSON.stringify({ profiles: dirs.map((d, i) => ({ name: `p${i}`, backend: 'windows', comfy_dir: d, port: 8000 + i })) })
    )
    const got = readLauncherServers(appData).map((s) => s.comfyRoot !== undefined)
    expect(got).toEqual(dirs.map((d) => isFullWindowsPath(d)))
  })
})
