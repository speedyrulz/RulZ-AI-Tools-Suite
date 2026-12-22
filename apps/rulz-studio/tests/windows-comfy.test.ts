// A server's ComfyUI folder can be a Windows folder: launcher profiles, the Settings override, where a model file
// lies, sizes, headers, LoRA lookups in Model Library and the local LoRA list, with no WSL involved.
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { afterAll, describe, expect, it } from 'vitest'
import type { ServerConfig, StudioSettings } from '@shared/types'
import type { ComfyClient, ServerHandle } from '../src/main/contracts'
import { cleanFolder, comfyFolderProblem } from '../src/main/comfyFolder'
import { createLoraCatalog } from '../src/main/integrations/loras'
import { launcherNeedsWsl, readLauncherServers } from '../src/main/integrations/launcher'
import { readModelLibraryTriggers } from '../src/main/integrations/modelLibrary'
import { createFileSize, modelFilePath, modelsDirOf, rootKeyOf } from '../src/main/integrations/wslFiles'
import { createLocalLoras } from '../src/main/localLoras'
import { createServerRegistry, detectWslIfNeeded } from '../src/main/servers'
import { normalizeSettings } from '../src/main/settings'
import { workflowsFolderOf } from '../src/main/workflows/forms'
import { headerOf, writeSafetensors } from './safetensors-helper'

const root = mkdtempSync(join(tmpdir(), 'studio-wincomfy-'))
afterAll(() => rmSync(root, { recursive: true, force: true }))

// ---- a fake ComfyUI folder on disk ----------------------------------------------------------------------------------
const comfy = join(root, 'ComfyUI')
mkdirSync(join(comfy, 'models', 'loras', 'sub'), { recursive: true })
mkdirSync(join(comfy, 'models', 'vae'), { recursive: true })
const LORA_KEYS = ['transformer.blocks.0.attn.to_k.lora_A.weight']
const loraHash = writeSafetensors(join(comfy, 'models', 'loras', 'sub', 'style.safetensors'), headerOf(LORA_KEYS, { ss_base_model: 'krea-2' }))
writeFileSync(join(comfy, 'models', 'vae', 'ae.safetensors'), Buffer.alloc(1234))

const win = (extra: Partial<ServerConfig> = {}): ServerConfig => ({
  id: 'launcher:Win', name: 'Win', url: 'http://127.0.0.1:8188', source: 'launcher', enabled: true, comfyRoot: comfy, ...extra
})
const handle = (config: ServerConfig, files: string[] = []): ServerHandle => ({
  config,
  client: { listModels: async () => files, viewMetadata: async () => null } as unknown as ComfyClient
})

// ---- launcher profiles --------------------------------------------------------------------------------------------------
describe('launcher profiles with backend "windows"', () => {
  const appData = mkdtempSync(join(root, 'ad-'))
  const write = (profiles: unknown[]): void => {
    mkdirSync(join(appData, 'RulZ ComfyUI Launcher'), { recursive: true })
    writeFileSync(join(appData, 'RulZ ComfyUI Launcher', 'config.json'), JSON.stringify({ profiles }))
  }

  it('take the Windows folder and carry no WSL fields, whatever distro and user the profile has', () => {
    write([
      { name: 'W', backend: 'windows', comfy_dir: 'C:\\ai\\ComfyUI\\', distro: 'Ubuntu-24.04', user: 'someone', port: 8188 },
      { name: 'Slash', backend: 'windows', comfy_dir: 'D:/models/ComfyUI', port: 8189 }
    ])
    const [a, b] = readLauncherServers(appData, { distro: 'Dflt', user: 'me' })
    expect(a).toEqual({ id: 'launcher:W', name: 'W (:8188)', url: 'http://127.0.0.1:8188', source: 'launcher', enabled: true, comfyRoot: 'C:\\ai\\ComfyUI' })
    expect(b.comfyRoot).toBe('D:\\models\\ComfyUI')
    expect(a).not.toHaveProperty('wslDistro')
    expect(a).not.toHaveProperty('wslComfyRoot')
  })

  it('have no folder when it is empty or not a full Windows path', () => {
    write([
      { name: 'Empty', backend: 'windows', comfy_dir: '', port: 8188 },
      { name: 'Missing', backend: 'windows', port: 8189 },
      { name: 'Relative', backend: 'windows', comfy_dir: 'ComfyUI', port: 8190 },
      { name: 'Linux', backend: 'windows', comfy_dir: '/home/x/ComfyUI', port: 8191 }
    ])
    for (const s of readLauncherServers(appData, { distro: 'D', user: 'u' })) {
      expect(s.comfyRoot).toBeUndefined()
      expect(s.wslComfyRoot).toBeUndefined()
    }
  })

  it('leave WSL profiles as they are; an unknown or missing backend is WSL, as in the launcher', () => {
    write([
      { name: 'None', comfy_dir: '/opt/a', distro: 'D', port: 8188 },
      { name: 'Wsl', backend: 'wsl', comfy_dir: '/opt/b', distro: 'D', port: 8189 },
      { name: 'Odd', backend: 'Windows', comfy_dir: '/opt/c', distro: 'D', port: 8190 },
      { name: 'Number', backend: 3, comfy_dir: '/opt/d', distro: 'D', port: 8191 }
    ])
    const servers = readLauncherServers(appData)
    expect(servers.map((s) => s.wslComfyRoot)).toEqual(['/opt/a', '/opt/b', '/opt/c', '/opt/d'])
    expect(servers.every((s) => s.wslDistro === 'D' && s.comfyRoot === undefined)).toBe(true)
  })

  it('need no WSL defaults unless a WSL profile leaves its distro or user empty', () => {
    write([{ name: 'W', backend: 'windows', comfy_dir: 'C:\\ai\\ComfyUI', port: 8188 }])
    expect(launcherNeedsWsl(appData)).toBe(false)
    write([{ name: 'Full', distro: 'D', user: 'u', comfy_dir: '~/ComfyUI', port: 8188 }])
    expect(launcherNeedsWsl(appData)).toBe(false)
    write([{ name: 'NoUser', distro: 'D', user: '', comfy_dir: '~/ComfyUI', port: 8188 }])
    expect(launcherNeedsWsl(appData)).toBe(true)
    write([{ name: 'W', backend: 'windows', comfy_dir: 'C:\\x', port: 8188 }, { name: 'NoDistro', comfy_dir: '~/ComfyUI', port: 8189 }])
    expect(launcherNeedsWsl(appData)).toBe(true)
    expect(launcherNeedsWsl(join(root, 'nowhere'))).toBe(false)
  })
})

describe('no wsl.exe without a WSL profile that needs it', () => {
  it('detectWslIfNeeded never runs wsl for a Windows-only PC, and does for a profile that needs the defaults', async () => {
    const calls: string[][] = []
    const run = async (args: string[]): Promise<string> => (calls.push(args), args[0] === '-l' ? 'Ubuntu-24.04\n' : 'someone\n')
    expect(await detectWslIfNeeded('A', run, () => false)).toEqual({})
    expect(calls).toEqual([])
    expect(await detectWslIfNeeded('A', run, () => true)).toEqual({ distro: 'Ubuntu-24.04', user: 'someone' })
    expect(calls).toHaveLength(2)
  })
})

// ---- the Settings override ------------------------------------------------------------------------------------------
describe('the ComfyUI folder set in Settings', () => {
  const stale: ServerConfig = { id: 'launcher:Old', name: 'Old', url: 'http://127.0.0.1:8188', source: 'launcher', enabled: true, wslDistro: 'Ubuntu-24.04', wslComfyRoot: '/home/jeff/ComfyUI' }
  function settingsStore(init: Partial<StudioSettings> = {}) {
    let s = normalizeSettings({ clientId: 'cid-12345', ...init }, { defaultLibraryDir: 'L' })
    return {
      get: () => structuredClone(s),
      set: (p: Partial<StudioSettings>) => ((s = normalizeSettings({ ...s, ...p, clientId: s.clientId }, { defaultLibraryDir: 'L' })), structuredClone(s))
    }
  }
  const make = (store = settingsStore(), servers: ServerConfig[] = [stale]) =>
    createServerRegistry({ appData: 'A', settings: store, readLauncher: () => servers.map((c) => ({ ...c })), makeClient: (u, c) => ({ baseUrl: u, clientId: c }) as ComfyClient })

  it('wins over the launcher profile: the server gets the Windows folder and loses the WSL fields', async () => {
    const store = settingsStore()
    const reg = make(store)
    expect(reg.list()[0]).toMatchObject({ wslComfyRoot: '/home/jeff/ComfyUI' })
    const r = await reg.setComfyFolder('launcher:Old', `${comfy}\\`)
    expect(r.saved).toBe(true)
    const c = reg.list()[0]
    expect(c.comfyRoot).toBe(comfy)
    expect(c).not.toHaveProperty('wslComfyRoot')
    expect(c).not.toHaveProperty('wslDistro')
    expect(reg.handles()[0].config.comfyRoot).toBe(comfy)
    expect(store.get().comfyFolders).toEqual({ 'launcher:Old': comfy })
    // and it can be taken away again
    expect((await reg.setComfyFolder('launcher:Old', null)).saved).toBe(true)
    expect(reg.list()[0]).toMatchObject({ wslComfyRoot: '/home/jeff/ComfyUI' })
    expect(store.get().comfyFolders).toBeUndefined()
  })

  it('is refused, and not saved, for a folder that is missing or has no models folder, with a plain reason', async () => {
    const reg = make()
    const nowhere = await reg.setComfyFolder('launcher:Old', join(root, 'does-not-exist'))
    expect(nowhere).toMatchObject({ saved: false, problem: 'That folder does not exist.' })
    const empty = join(root, 'empty-folder')
    mkdirSync(empty)
    expect((await reg.setComfyFolder('launcher:Old', empty)).problem).toMatch(/no models folder/)
    expect((await reg.setComfyFolder('launcher:Old', 'ComfyUI')).problem).toMatch(/whole path/)
    expect(reg.list()[0].comfyRoot).toBeUndefined()
  })

  it('works for a manual server on this PC, and not for another computer or a server not in the list', async () => {
    const store = settingsStore({ manualServers: [{ name: 'M', url: 'http://localhost:9000' }, { name: 'Far', url: 'http://10.0.0.5:8188' }] })
    const reg = make(store, [])
    expect((await reg.setComfyFolder('manual:http://localhost:9000', comfy)).saved).toBe(true)
    expect(reg.list().find((c) => c.id === 'manual:http://localhost:9000')?.comfyRoot).toBe(comfy)
    await expect(reg.setComfyFolder('manual:http://10.0.0.5:8188', comfy)).rejects.toThrow(/on this PC/)
    await expect(reg.setComfyFolder('launcher:nope', comfy)).rejects.toThrow(/not in the list/)
    // removing the server forgets its folder
    reg.removeManual('manual:http://localhost:9000')
    expect(store.get().comfyFolders).toBeUndefined()
  })

  it('settings written by 0.15.0 load unchanged, and a damaged folder list is dropped', () => {
    const old = { theme: 'dark', libraryDir: 'D:\\x', clientId: 'cid-12345', manualServers: [], disabledServerIds: [], ramMarginGiB: 12, defaultGpu: 'both' }
    const out = normalizeSettings(old, { defaultLibraryDir: 'L' })
    expect(out).not.toHaveProperty('comfyFolders')
    expect(normalizeSettings({ ...old, comfyFolders: 'junk' }, { defaultLibraryDir: 'L' })).not.toHaveProperty('comfyFolders')
    expect(normalizeSettings({ ...old, comfyFolders: { a: 'C:\\x', b: 5, '': 'D:\\y', c: '  ' } }, { defaultLibraryDir: 'L' }).comfyFolders).toEqual({ a: 'C:\\x' })
  })

  it('cleans a typed folder and judges it', async () => {
    expect(cleanFolder('  "C:\\ai\\ComfyUI\\" ')).toBe('C:\\ai\\ComfyUI')
    expect(cleanFolder('C:\\')).toBe('C:\\')
    expect(await comfyFolderProblem(comfy)).toBeUndefined()
  })
})

// ---- where a model file lies --------------------------------------------------------------------------------------------
describe('modelFilePath', () => {
  const unc = (d: string, p: string): string => `UNC:${d}:${p}`
  it('gives a Windows path for a Windows folder, subfolders included', () => {
    expect(modelFilePath({ comfyRoot: comfy }, 'loras', 'sub/style.safetensors')).toBe(join(comfy, 'models', 'loras', 'sub', 'style.safetensors'))
    expect(modelFilePath({ comfyRoot: comfy }, 'vae', 'a\\b.safetensors')).toBe(join(comfy, 'models', 'vae', 'a', 'b.safetensors'))
    expect(modelsDirOf({ comfyRoot: comfy })).toBe(join(comfy, 'models'))
    expect(modelsDirOf({ comfyRoot: comfy }, 'loras')).toBe(join(comfy, 'models', 'loras'))
  })
  it('gives the \\\\wsl.localhost path for a WSL folder, as before', () => {
    expect(modelFilePath({ wslDistro: 'D', wslComfyRoot: '/c/' }, 'loras', 'a/b.safetensors', unc)).toBe('UNC:D:/c/models/loras/a/b.safetensors')
    expect(modelFilePath({ wslDistro: 'D', wslComfyRoot: '/c' }, 'loras', 'a.safetensors')).toBe('\\\\wsl.localhost\\D\\c\\models\\loras\\a.safetensors')
    expect(modelsDirOf({ wslDistro: 'D', wslComfyRoot: '/c' }, 'loras', unc)).toBe('UNC:D:/c/models/loras')
  })
  it('is unknown for a server with neither, or half a WSL setup', () => {
    expect(modelFilePath({}, 'loras', 'a.safetensors')).toBeUndefined()
    expect(modelFilePath({ wslComfyRoot: '/c' }, 'loras', 'a.safetensors')).toBeUndefined()
    expect(modelsDirOf({ wslDistro: 'D' })).toBeUndefined()
  })
  it('refuses a name that climbs out, names a drive or a stream, or is empty', () => {
    for (const file of ['../x.safetensors', 'a/../../x', '..', 'C:\\x.safetensors', 'a.safetensors:stream', '/abs.safetensors', 'a//b.safetensors', '', 'a/.']) {
      expect(modelFilePath({ comfyRoot: comfy }, 'loras', file), file).toBeUndefined()
    }
    expect(modelFilePath({ comfyRoot: comfy }, '..', 'x.safetensors')).toBeUndefined()
    expect(modelFilePath({ comfyRoot: comfy }, 'loras/../..', 'x.safetensors')).toBeUndefined()
    expect(modelFilePath({ wslDistro: 'D', wslComfyRoot: '/c' }, 'loras', '../x', unc)).toBeUndefined()
  })
  it('keys one install once, however its folder is spelled', () => {
    expect(rootKeyOf({ comfyRoot: 'C:\\AI\\ComfyUI' })).toBe(rootKeyOf({ comfyRoot: 'c:/ai/comfyui/' }))
    expect(rootKeyOf({ comfyRoot: 'C:\\AI\\ComfyUI' })).not.toBe(rootKeyOf({ wslDistro: 'D', wslComfyRoot: '/c' }))
    expect(rootKeyOf({})).toBeUndefined()
  })
})

// ---- sizes -------------------------------------------------------------------------------------------------------------
describe('model file sizes on a Windows folder', () => {
  const size = createFileSize()
  it('reads the size of a file in a subfolder and a model of another folder', async () => {
    expect(await size(handle(win()), 'vae', 'ae.safetensors')).toBe(1234)
    expect(await size(handle(win()), 'loras', 'sub/style.safetensors')).toBeGreaterThan(8)
  })
  it('is unknown for a missing file, a climbing name, a missing drive or a folder, never a crash', async () => {
    expect(await size(handle(win()), 'vae', 'gone.safetensors')).toBeUndefined()
    expect(await size(handle(win()), 'vae', '../x')).toBeUndefined()
    expect(await size(handle(win()), 'loras', 'sub')).toBeUndefined()
    expect(await size(handle(win({ comfyRoot: 'Q:\\no\\such\\drive' })), 'vae', 'ae.safetensors')).toBeUndefined()
    expect(await size(handle({ ...win(), comfyRoot: undefined }), 'vae', 'ae.safetensors')).toBeUndefined()
  })
  it('turns a failing disk read into unknown', async () => {
    const failing = createFileSize({
      fileSize: async () => {
        throw new Error('EBUSY')
      }
    })
    expect(await failing(handle(win()), 'vae', 'ae.safetensors')).toBeUndefined()
  })
})

// ---- LoRAs: header, size, Model Library ---------------------------------------------------------------------------------
describe('LoRAs of a Windows folder', () => {
  it('reads the header and size from disk, so family and adapter are known', async () => {
    const catalog = createLoraCatalog({ appDataDir: mkdtempSync(join(root, 'cat-')) })
    const [info] = await catalog.list(handle(win(), ['sub/style.safetensors']))
    expect(info).toMatchObject({ file: 'sub/style.safetensors', headerHash: loraHash, family: 'krea2', adapter: 'lora' })
    expect(info.sizeBytes).toBeGreaterThan(8)
  })

  it('gives unknown (no header, no size) when the disk does not answer, and still lists the file', async () => {
    const catalog = createLoraCatalog({ appDataDir: mkdtempSync(join(root, 'cat-')) })
    const [info] = await catalog.list(handle(win({ comfyRoot: 'Q:\\no\\such\\drive' }), ['sub/style.safetensors']))
    expect(info.file).toBe('sub/style.safetensors')
    expect(info.headerHash).toBeUndefined()
    expect(info.sizeBytes).toBeUndefined()
  })

  it('finds trigger words in Model Library by side "win" and the Windows path, whatever its case or slashes', async () => {
    const index = join(root, 'ml.sqlite')
    const db = new DatabaseSync(index)
    db.exec('CREATE TABLE files (key TEXT PRIMARY KEY, side TEXT, path TEXT, sha256 TEXT, run TEXT)')
    db.exec('CREATE TABLE civitai (sha256 TEXT PRIMARY KEY, json TEXT, checked_at REAL)')
    // as Model Library's scan writes it: backslashes, the case the folder was added with
    const stored = join(comfy, 'models', 'loras', 'sub', 'style.safetensors').toUpperCase().replace(/\//g, '\\')
    db.prepare('INSERT INTO files VALUES (?, ?, ?, ?, ?)').run(`win:${stored}`, 'win', stored, 'c'.repeat(64), JSON.stringify({ trigger_word: 'wintrig, second' }))
    db.prepare('INSERT INTO files VALUES (?, ?, ?, ?, ?)').run('wsl:/x', 'wsl', `${stored}2`, 'd'.repeat(64), JSON.stringify({ trigger_word: 'wrong side' }))
    db.close()
    const want = ['wintrig', 'second']
    const file = join(comfy, 'models', 'loras', 'sub', 'style.safetensors')
    expect(readModelLibraryTriggers(index, { winPath: file })).toEqual(want)
    expect(readModelLibraryTriggers(index, { winPath: file.replace(/\\/g, '/') })).toEqual(want)
    expect(readModelLibraryTriggers(index, { winPath: join(comfy, 'models', 'loras', 'sub', 'other.safetensors') })).toEqual([])
    // the catalog asks for it
    const catalog = createLoraCatalog({ appDataDir: mkdtempSync(join(root, 'cat-')), modelLibraryIndexPath: index })
    const [info] = await catalog.list(handle(win(), ['sub/style.safetensors']))
    expect(info).toMatchObject({ triggers: want, triggerSource: 'model-library' })
  })

  it('asks Model Library about the WSL path only for a WSL server', async () => {
    const asked: unknown[] = []
    const catalog = createLoraCatalog({ appDataDir: mkdtempSync(join(root, 'cat-')), readModelLibrary: (q) => (asked.push(q), []) })
    await catalog.list(handle(win(), ['sub/style.safetensors']))
    await catalog.list(handle({ id: 'w', name: 'w', url: 'http://127.0.0.1:1', source: 'launcher', enabled: true, wslDistro: 'D', wslComfyRoot: '/c' }, ['a.safetensors']))
    expect(asked).toEqual([{ winPath: join(comfy, 'models', 'loras', 'sub', 'style.safetensors') }, { linuxPath: '/c/models/loras/a.safetensors' }])
  })
})

// ---- the local LoRA list ---------------------------------------------------------------------------------------------
describe('the local LoRA list with a Windows folder', () => {
  it('finds a LoRA by name and lists the folder as a stand-in server, with no WSL', async () => {
    const loras = createLocalLoras({ servers: () => [win(), win({ id: 'launcher:Again', url: 'http://127.0.0.1:8189' })] })
    expect(await loras.path('sub/style.safetensors')).toBe(join(comfy, 'models', 'loras', 'sub', 'style.safetensors'))
    expect(await loras.path('sub/none.safetensors')).toBeNull()
    // two servers of one folder are one place
    const folders = await loras.folders()
    expect(folders).toHaveLength(1)
    expect(await folders[0].client.listModels('loras')).toEqual(['sub/style.safetensors'])
    expect(folders[0].config.comfyRoot).toBe(comfy)
  })
  it('skips a rental and a server with no folder, and a folder that cannot be read is not listed', async () => {
    const loras = createLocalLoras({ servers: () => [win({ source: 'rental' }), win({ comfyRoot: undefined })] })
    expect(await loras.path('sub/style.safetensors')).toBeNull()
    expect(await loras.folders()).toEqual([])
    const gone = createLocalLoras({ servers: () => [win({ comfyRoot: join(root, 'unplugged') })] })
    expect(await gone.folders()).toEqual([])
  })
})

// ---- forms ----------------------------------------------------------------------------------------------------------------
describe('the workflows folder of a Windows server', () => {
  it('is one folder per install, whatever the address or the spelling, and not the one of a WSL install', () => {
    const at = (port: number, c: Partial<ServerConfig>): string => workflowsFolderOf({ url: `http://127.0.0.1:${port}`, ...c })
    expect(at(8188, { comfyRoot: 'C:\\ai\\ComfyUI' })).toBe(at(8189, { comfyRoot: 'c:/AI/comfyui/' }))
    expect(at(8188, { comfyRoot: 'C:\\ai\\ComfyUI' })).not.toBe(at(8188, { comfyRoot: 'D:\\ai\\ComfyUI' }))
    expect(at(8188, { comfyRoot: 'C:\\ai\\ComfyUI' })).not.toBe(at(8188, {}))
    // unchanged for the others
    expect(at(8188, {})).toBe(workflowsFolderOf({ url: 'http://127.0.0.1:8188' }))
  })
})
