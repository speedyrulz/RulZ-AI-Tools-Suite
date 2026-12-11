import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import type { ServerConfig } from '@shared/types'
import type { ServerHandle } from '../src/main/contracts'
import { readLauncherServers } from '../src/main/integrations/launcher'
import { createFileSize, fileSize, readSafetensorsHeader, toUncPath } from '../src/main/integrations/wslFiles'
import { writeSafetensors } from './safetensors-helper'

const root = mkdtempSync(join(tmpdir(), 'studio-int-'))
afterAll(() => rmSync(root, { recursive: true, force: true }))

describe('toUncPath', () => {
  it('builds a wsl.localhost path with backslashes', () => {
    expect(toUncPath('Ubuntu-24.04', '/home/user/ComfyUI/models/loras/a/b.safetensors')).toBe(
      '\\\\wsl.localhost\\Ubuntu-24.04\\home\\user\\ComfyUI\\models\\loras\\a\\b.safetensors'
    )
    expect(toUncPath('D', '/')).toBe('\\\\wsl.localhost\\D')
  })
})

describe('safetensors header', () => {
  it('reads metadata, tensor names and a hash of the header bytes', async () => {
    const p = join(root, 'ok.safetensors')
    const hash = writeSafetensors(p, {
      __metadata__: { 'modelspec.architecture': 'example-arch', n: 5 },
      'transformer.blocks.0.attn.lora_A.weight': { dtype: 'F16', shape: [1, 1], data_offsets: [0, 2] }
    })
    const h = await readSafetensorsHeader(p)
    expect(h.metadata).toEqual({ 'modelspec.architecture': 'example-arch', n: '5' })
    expect(h.keys).toEqual(['transformer.blocks.0.attn.lora_A.weight'])
    expect(h.headerHash).toBe(hash)
    expect(await fileSize(p)).toBeGreaterThan(8)
  })
  it('refuses a header over 64 MB, a short file and a non-JSON header', async () => {
    const big = join(root, 'big.safetensors')
    const len = Buffer.alloc(8)
    len.writeBigUInt64LE(BigInt(65 * 1024 * 1024), 0)
    writeFileSync(big, Buffer.concat([len, Buffer.alloc(32)]))
    await expect(readSafetensorsHeader(big)).rejects.toThrow(/refused/)
    const short = join(root, 'short.safetensors')
    writeFileSync(short, Buffer.alloc(3))
    await expect(readSafetensorsHeader(short)).rejects.toThrow()
    const bad = join(root, 'bad.safetensors')
    const l2 = Buffer.alloc(8)
    l2.writeBigUInt64LE(4n, 0)
    writeFileSync(bad, Buffer.concat([l2, Buffer.from('nope')]))
    await expect(readSafetensorsHeader(bad)).rejects.toThrow(/not JSON/)
    await expect(readSafetensorsHeader(join(root, 'missing.safetensors'))).rejects.toThrow()
  })
  it('gives undefined for a missing file or a folder', async () => {
    expect(await fileSize(join(root, 'missing'))).toBeUndefined()
    expect(await fileSize(root)).toBeUndefined()
  })
})

describe('createFileSize', () => {
  const handle = (cfg: Partial<ServerConfig>): ServerHandle =>
    ({ config: { id: 's', name: 's', url: 'http://x', source: 'manual', enabled: true, ...cfg }, client: {} }) as ServerHandle

  it('maps a model file to its UNC path and returns the size', async () => {
    mkdirSync(join(root, 'models', 'diffusion_models'), { recursive: true })
    writeFileSync(join(root, 'models', 'diffusion_models', 'example.safetensors'), Buffer.alloc(1234))
    const seen: string[] = []
    const fs = createFileSize({
      uncPath: (d, p) => {
        seen.push(`${d}:${p}`)
        return join(root, p.replace('/comfy/', ''))
      }
    })
    const server = handle({ wslComfyRoot: '/comfy/', wslDistro: 'Ubuntu-24.04' })
    expect(await fs(server, 'diffusion_models', 'example.safetensors')).toBe(1234)
    expect(seen).toEqual(['Ubuntu-24.04:/comfy/models/diffusion_models/example.safetensors'])
    expect(await fs(server, 'diffusion_models', 'missing.safetensors')).toBeUndefined()
  })
  it('gives undefined without a WSL root, and for a path that climbs out', async () => {
    const fs = createFileSize({ fileSize: async () => 5 })
    expect(await fs(handle({}), 'loras', 'a.safetensors')).toBeUndefined()
    expect(await fs(handle({ wslComfyRoot: '/c' }), 'loras', 'a.safetensors')).toBeUndefined()
    expect(await fs(handle({ wslComfyRoot: '/c', wslDistro: 'D' }), 'loras', '../x')).toBeUndefined()
    expect(await fs(handle({ wslComfyRoot: '/c', wslDistro: 'D' }), 'loras', 'a/b.safetensors')).toBe(5)
  })
  it('gives undefined when the lookup throws', async () => {
    const fs = createFileSize({ fileSize: async () => { throw new Error('boom') } })
    expect(await fs(handle({ wslComfyRoot: '/c', wslDistro: 'D' }), 'loras', 'a')).toBeUndefined()
  })
})

describe('readLauncherServers', () => {
  const appData = join(root, 'appdata')
  function writeConfig(profiles: unknown[]): void {
    mkdirSync(join(appData, 'RulZ ComfyUI Launcher'), { recursive: true })
    writeFileSync(join(appData, 'RulZ ComfyUI Launcher', 'config.json'), JSON.stringify({ version: 1, settings: {}, profiles }))
  }

  it('maps profiles to servers', () => {
    writeConfig([
      {
        id: 'a1', name: 'Test A', distro: 'Ubuntu-24.04', user: 'someone', comfy_dir: '~/ComfyUI', port: 8188, gpu_mode: 'select',
        gpus: [{ uuid: 'GPU-1', name: 'NVIDIA GeForce RTX 5060 Ti' }]
      },
      { id: 'b2', name: 'Test B', distro: 'Ubuntu-24.04', user: '', comfy_dir: '/opt/comfy/', port: '8189', gpu_mode: 'auto' },
      { id: 'c3', name: 'No distro', distro: '', comfy_dir: '~/ComfyUI', port: 8190 },
      { id: 'd4', name: 'Bad port', port: 0 },
      'junk'
    ])
    const s = readLauncherServers(appData)
    expect(s).toEqual([
      {
        id: 'launcher:Test A', name: 'Test A - RTX 5060 Ti (:8188)', url: 'http://127.0.0.1:8188', source: 'launcher', enabled: true,
        wslDistro: 'Ubuntu-24.04', wslComfyRoot: '/home/someone/ComfyUI'
      },
      {
        id: 'launcher:Test B', name: 'Test B (:8189)', url: 'http://127.0.0.1:8189', source: 'launcher', enabled: true,
        wslDistro: 'Ubuntu-24.04', wslComfyRoot: '/opt/comfy'
      },
      { id: 'launcher:No distro', name: 'No distro (:8190)', url: 'http://127.0.0.1:8190', source: 'launcher', enabled: true }
    ])
  })
  it('uses the defaults for a profile with no distro or user', () => {
    writeConfig([{ name: 'P', distro: '', user: '', comfy_dir: '~/ComfyUI', port: 8188 }])
    expect(readLauncherServers(appData, { distro: 'Dflt', user: 'me' })[0]).toMatchObject({ wslDistro: 'Dflt', wslComfyRoot: '/home/me/ComfyUI' })
  })
  it('keeps ids unique when two profiles share a name', () => {
    writeConfig([{ name: 'Same', port: 8188 }, { name: 'Same', port: 8189 }])
    expect(readLauncherServers(appData).map((s) => s.id)).toEqual(['launcher:Same', 'launcher:Same (2)'])
  })
  it('gives [] for a missing, unreadable or odd file', () => {
    expect(readLauncherServers(join(root, 'nothing-here'))).toEqual([])
    mkdirSync(join(root, 'bad', 'RulZ ComfyUI Launcher'), { recursive: true })
    writeFileSync(join(root, 'bad', 'RulZ ComfyUI Launcher', 'config.json'), '{not json')
    expect(readLauncherServers(join(root, 'bad'))).toEqual([])
    writeFileSync(join(root, 'bad', 'RulZ ComfyUI Launcher', 'config.json'), '[]')
    expect(readLauncherServers(join(root, 'bad'))).toEqual([])
  })
})
