import { mkdirSync, mkdtempSync, rmSync, statSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, describe, expect, it, vi } from 'vitest'
import type { ServerConfig } from '@shared/types'
import type { ComfyClient, LoraCatalog, RecipeService, ServerHandle } from '../src/main/contracts'
import { createLoraCatalog } from '../src/main/integrations/loras'
import { fileInfo } from '../src/main/integrations/wslFiles'
import { createModelService } from '../src/main/models'

const root = mkdtempSync(join(tmpdir(), 'studio-rescan-'))
afterAll(() => rmSync(root, { recursive: true, force: true }))

const config = (extra: Partial<ServerConfig> = {}): ServerConfig => ({ id: 's', name: 's', url: 'http://s', source: 'manual', enabled: true, ...extra })

describe('models.rescan', () => {
  it('reads the lists again and clears what each server said about its nodes', async () => {
    let files = ['old']
    const refresh = vi.fn()
    const h = { config: config(), client: { listModels: async () => files, refresh } as unknown as ComfyClient }
    const loraList = vi.fn(async () => files.map((file) => ({ file })))
    const svc = createModelService({
      handles: () => [h], recipes: {} as RecipeService, loras: { list: loraList } as unknown as LoraCatalog, isOnline: () => true, now: () => 0
    })
    expect(await svc.list('vae')).toEqual(['old'])
    await svc.loras()
    files = ['old', 'new']
    expect(await svc.list('vae')).toEqual(['old']) // still cached
    svc.rescan()
    expect(refresh).toHaveBeenCalledTimes(1)
    expect(await svc.list('vae')).toEqual(['old', 'new'])
    expect((await svc.loras()).map((l) => l.file)).toEqual(['old', 'new'])
  })

  it('does not put a read that was still running back as fresh', async () => {
    let release: (files: string[]) => void = () => undefined
    const list = vi.fn<() => Promise<string[]>>().mockImplementationOnce(() => new Promise((res) => (release = res)))
    list.mockImplementation(async () => ['new'])
    const h = { config: config(), client: { listModels: list, refresh: () => undefined } as unknown as ComfyClient }
    const svc = createModelService({ handles: () => [h], recipes: {} as RecipeService, loras: {} as never, isOnline: () => true, now: () => 0 })
    const before = svc.list('vae')
    svc.rescan()
    release(['old'])
    expect(await before).toEqual(['old'])
    expect(await svc.list('vae')).toEqual(['new'])
  })
})

describe('the date of a LoRA file', () => {
  it('is the later of modified and created time, and nothing for a missing file', async () => {
    const file = join(root, 'a.safetensors')
    writeFileSync(file, '12345')
    const later = new Date('2035-01-02T03:04:05Z')
    utimesSync(file, later, later)
    expect(await fileInfo(file)).toEqual({ size: 5, addedAt: later.getTime() })
    // a copy that kept an old modified time counts from when it was made here
    const old = new Date('2001-01-01T00:00:00Z')
    utimesSync(file, old, old)
    const s = statSync(file)
    expect((await fileInfo(file))?.addedAt).toBe(Math.round(Math.max(s.mtimeMs, s.birthtimeMs)))
    expect(await fileInfo(join(root, 'missing'))).toBeUndefined()
    expect(await fileInfo(root)).toBeUndefined()
  })

  it('is known only for files of a folder on this PC', async () => {
    const comfyRoot = join(root, 'comfy')
    mkdirSync(join(comfyRoot, 'models', 'loras'), { recursive: true })
    writeFileSync(join(comfyRoot, 'models', 'loras', 'x.safetensors'), 'x')
    const cat = createLoraCatalog({ appDataDir: join(root, 'data'), readModelLibrary: () => [] })
    const client = { listModels: async () => ['x.safetensors'], viewMetadata: async () => null } as unknown as ComfyClient
    const [here] = await cat.list({ config: config({ comfyRoot }), client } as ServerHandle)
    expect(here.addedAt).toBeGreaterThan(0)
    expect(here.sizeBytes).toBe(1)
    const [away] = await cat.list({ config: config(), client } as ServerHandle)
    expect(away).not.toHaveProperty('addedAt')
  })
})
