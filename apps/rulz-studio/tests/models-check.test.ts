// The Models check: which recipes are ready per server, which model files are missing, where to get them, how much
// that is, and the button that opens the models folder.
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import type { Recipe, RecipeCheck, ServerConfig } from '@shared/types'
import type { ComfyClient, RecipeService, ServerHandle } from '../src/main/contracts'
import { createModelsCheck, filePageUrl, reportFor } from '../src/main/modelsCheck'
import { parseManifest } from '../src/main/rental/manifest'
import { downloadText, readinessText, sortedRecipes, summaryText, totalText } from '../src/renderer/src/lib/modelsCheck'

const root = mkdtempSync(join(tmpdir(), 'studio-modelscheck-'))
afterAll(() => rmSync(root, { recursive: true, force: true }))

const REV = 'a'.repeat(40)
const manifest = parseManifest({
  schema: 1,
  pins: {
    comfyui: { repo: 'o/c', commit: 'b'.repeat(40) },
    packs: [],
    torch: { torch: '2.15.0', torchvision: '0.29.2', torchaudio: '2.11.1', indexUrl: 'https://download.pytorch.org/whl/cu132' },
    image: 'vastai/base-image:cuda-13.2.1-auto'
  },
  files: [
    { folder: 'diffusion_models', name: 'big.safetensors', repo: 'owner/Big-Model', path: 'split/big.safetensors', revision: REV, size: 8 * 1024 ** 3, sha256: 'c'.repeat(64), gated: true },
    { folder: 'vae', name: 'ae.safetensors', repo: 'owner/ae', path: 'ae.safetensors', revision: REV, size: 335_000_000, sha256: 'd'.repeat(64), gated: false }
  ]
})

const check = (over: Partial<RecipeCheck> = {}): RecipeCheck => ({ serverId: 's', ok: true, missingNodes: [], missingModels: [], badValues: [], ...over })
const recipe = (id: string, label: string) => ({ id, label })

describe('reportFor', () => {
  const rows = [
    { recipe: recipe('r1', 'Krea 2'), variantId: 'turbo', variantLabel: 'Turbo', variants: 2, check: check() },
    {
      recipe: recipe('r1', 'Krea 2'), variantId: 'base', variantLabel: 'Base', variants: 2,
      check: check({ ok: false, missingModels: [{ folder: 'diffusion_models', file: 'big.safetensors' }, { folder: 'vae', file: 'ae.safetensors' }] })
    },
    {
      recipe: recipe('r2', 'Flux'), variantId: 'v', variantLabel: 'V', variants: 1,
      check: check({ ok: false, missingNodes: ['NodeX'], missingModels: [{ folder: 'vae', file: 'ae.safetensors' }, { folder: 'text_encoders', file: 'mystery.safetensors' }] })
    },
    { recipe: recipe('r3', 'Odd'), variantId: 'v', variantLabel: 'V', variants: 1, problem: 'The recipe could not be built.' }
  ]

  it('groups every missing file once, with the recipes that need it', () => {
    const r = reportFor(rows, manifest)
    expect(r.missingFiles.map((f) => `${f.folder}/${f.file}`)).toEqual(['diffusion_models/big.safetensors', 'text_encoders/mystery.safetensors', 'vae/ae.safetensors'])
    expect(r.missingFiles.find((f) => f.file === 'ae.safetensors')?.recipes).toEqual(['Krea 2 (Base)', 'Flux'])
    expect(r.recipes.map((x) => [x.label, x.ok])).toEqual([['Krea 2 (Turbo)', true], ['Krea 2 (Base)', false], ['Flux', false], ['Odd', false]])
    expect(r.recipes[3].problem).toBe('The recipe could not be built.')
  })

  it('gives size, page and licence for a file the manifest knows, and says so for one it does not', () => {
    const r = reportFor(rows, manifest)
    const big = r.missingFiles.find((f) => f.file === 'big.safetensors')
    expect(big?.download).toEqual({
      repo: 'owner/Big-Model', path: 'split/big.safetensors', revision: REV, sizeBytes: 8 * 1024 ** 3, gated: true,
      url: `https://huggingface.co/owner/Big-Model/blob/${REV}/split/big.safetensors`
    })
    expect(filePageUrl({ repo: 'o/r', revision: REV, path: 'a b/c.safetensors' })).toBe(`https://huggingface.co/o/r/blob/${REV}/a%20b/c.safetensors`)
    expect(r.missingFiles.find((f) => f.file === 'mystery.safetensors')?.download).toBeUndefined()
  })

  it('totals only the size it knows, and counts the files it has no download for', () => {
    const r = reportFor(rows, manifest)
    expect(r.missingBytes).toBe(8 * 1024 ** 3 + 335_000_000)
    expect(r.unknownFiles).toBe(1)
    // without a manifest nothing is known
    const none = reportFor(rows, undefined)
    expect(none.missingBytes).toBe(0)
    expect(none.unknownFiles).toBe(3)
    expect(none.missingFiles.every((f) => !f.download)).toBe(true)
  })

  it('has no missing files for a server whose recipes are all ready', () => {
    const r = reportFor([rows[0]], manifest)
    expect(r).toMatchObject({ missingFiles: [], missingBytes: 0, unknownFiles: 0 })
  })
})

describe('the words of the Models section', () => {
  const report = (over = {}) => ({ serverId: 's', name: 'S', online: true, recipes: [], missingFiles: [], missingBytes: 0, unknownFiles: 0, canOpenFolder: false, ...over })
  it('says what is wrong with a recipe', () => {
    const base = { recipeId: 'r', variantId: 'v', label: 'L', ok: false, missingNodes: [], missingFiles: [], otherProblems: 0 }
    expect(readinessText({ ...base, ok: true })).toBe('Ready')
    expect(readinessText({ ...base, missingFiles: [{ folder: 'vae', file: 'a' }] })).toBe('Missing 1 model file')
    expect(readinessText({ ...base, missingFiles: [{ folder: 'vae', file: 'a' }, { folder: 'vae', file: 'b' }], missingNodes: ['X', 'Y'] })).toBe('Missing 2 model files, missing 2 nodes (X, Y)')
    expect(readinessText({ ...base, problem: 'boom' })).toBe('Could not be checked: boom')
  })
  it('puts what is not ready first and counts the ready ones', () => {
    const a = { recipeId: 'a', variantId: 'v', label: 'A', ok: true, missingNodes: [], missingFiles: [], otherProblems: 0 }
    const b = { ...a, recipeId: 'b', label: 'B', ok: false }
    expect(sortedRecipes([a, b]).map((r) => r.label)).toEqual(['B', 'A'])
    expect(summaryText(report({ recipes: [a, b] }))).toBe('1 of 2 ready')
    expect(summaryText(report({ online: false, error: 'This server is not answering, so it was not checked.' }))).toMatch(/not answering/)
  })
  it('describes a download, a gated one and an unknown one, and the total', () => {
    const files = reportFor(
      [{ recipe: recipe('r', 'R'), variantId: 'v', variantLabel: 'V', variants: 1, check: check({ ok: false, missingModels: [{ folder: 'diffusion_models', file: 'big.safetensors' }, { folder: 'vae', file: 'x.safetensors' }] }) }],
      manifest
    )
    expect(downloadText(files.missingFiles[0])).toBe('8.0 GiB. Hugging Face asks for a licence click before the download.')
    expect(downloadText(files.missingFiles[1])).toMatch(/no download/)
    expect(totalText(report(files))).toBe('8.0 GiB to download (1 file); 1 file with no known download, not counted')
    expect(totalText(report())).toBe('')
  })
})

// ---- the check itself -----------------------------------------------------------------------------------------------
function fakeRecipes(): RecipeService {
  const recipes = [
    { id: 'r1', version: 1, label: 'Krea 2', modelSlots: [{ slot: 'diffusion', folder: 'diffusion_models' }], variants: [{ id: 'turbo', label: 'Turbo', models: { diffusion: 'big.safetensors' } }] },
    { id: 'r2', version: 1, label: 'Broken', modelSlots: [], variants: [{ id: 'v', label: 'V', models: {} }] }
  ] as unknown as Recipe[]
  return {
    list: () => recipes,
    get: (id) => recipes.find((r) => r.id === id),
    build: (s) => {
      if (s.recipeId === 'r2') throw new Error('The recipe could not be built.')
      return { graph: { models: s.models } as never, sentPrompt: '', models: [], modelKey: '', inputs: [] }
    },
    check: (graph, _info, lists, serverId) => {
      const file = (graph as unknown as { models: Record<string, string> }).models.diffusion
      const have = (lists.diffusion_models ?? []).includes(file)
      return { serverId, ok: have, missingNodes: [], missingModels: have ? [] : [{ folder: 'diffusion_models', file }], badValues: [] }
    }
  }
}
function server(id: string, files: string[], extra: Partial<ServerConfig> = {}): ServerHandle & { asked: string[] } {
  const asked: string[] = []
  const client = {
    refresh: () => undefined,
    objectInfo: async () => ({}),
    listModels: async (folder: string) => (asked.push(folder), files)
  } as unknown as ComfyClient
  return Object.assign({ config: { id, name: id, url: 'http://127.0.0.1:8188', source: 'launcher', enabled: true, ...extra } as ServerConfig, client }, { asked })
}

describe('createModelsCheck', () => {
  it('checks every recipe of every online server once, reading each model list once, and leaves rentals out', async () => {
    const a = server('a', [], { comfyRoot: join(root, 'none') })
    const b = server('b', ['big.safetensors'])
    const off = server('off', [])
    const rental = server('rental:x', [], { source: 'rental' })
    const mc = createModelsCheck({ handles: () => [a, b, off, rental], recipes: fakeRecipes(), isOnline: (id) => id !== 'off', manifest: () => manifest, now: () => 42 })
    const r = await mc.run()
    expect(r.checkedAt).toBe(42)
    expect(r.servers.map((s) => s.serverId)).toEqual(['a', 'b', 'off'])
    const [ra, rb, roff] = r.servers
    expect(ra.recipes.map((x) => [x.label, x.ok])).toEqual([['Krea 2', false], ['Broken', false]])
    expect(ra.missingFiles.map((f) => f.file)).toEqual(['big.safetensors'])
    expect(ra.missingBytes).toBe(8 * 1024 ** 3)
    expect(rb.recipes.map((x) => x.ok)).toEqual([true, false])
    expect(rb.missingFiles).toEqual([])
    expect(roff).toMatchObject({ online: false, recipes: [] })
    expect(roff.error).toMatch(/not answering/)
    expect(a.asked).toEqual(['diffusion_models'])
  })

  it('runs without a readable file list: the files are missing and not known', async () => {
    const a = server('a', [])
    const mc = createModelsCheck({
      handles: () => [a],
      recipes: fakeRecipes(),
      isOnline: () => true,
      manifest: () => {
        throw new Error('unreadable')
      }
    })
    const [s] = (await mc.run()).servers
    expect(s.missingFiles[0].download).toBeUndefined()
    expect(s.unknownFiles).toBe(1)
  })

  it('reports a server that stops answering as not checked, not as missing models', async () => {
    const a = server('a', [])
    ;(a.client as unknown as { objectInfo: () => Promise<never> }).objectInfo = async () => {
      throw new Error('gone')
    }
    const mc = createModelsCheck({ handles: () => [a], recipes: fakeRecipes(), isOnline: () => true })
    const [s] = (await mc.run()).servers
    expect(s).toMatchObject({ online: false, recipes: [], missingFiles: [] })
    expect(s.error).toMatch(/stopped answering/)
  })

  it('offers the models folder of a server with a Windows folder, only while it exists', async () => {
    mkdirSync(join(root, 'W', 'models'), { recursive: true })
    const here = server('w', [], { comfyRoot: join(root, 'W') })
    const gone = server('g', [], { comfyRoot: join(root, 'unplugged') })
    const wsl = server('l', [], { wslDistro: 'D', wslComfyRoot: '/c' })
    const opened: string[] = []
    const mc = createModelsCheck({
      handles: () => [here, gone, wsl],
      recipes: fakeRecipes(),
      isOnline: () => true,
      openPath: async (p) => (opened.push(p), '')
    })
    const r = await mc.run()
    expect(r.servers.map((s) => [s.modelsFolder, s.canOpenFolder])).toEqual([[join(root, 'W', 'models'), true], [join(root, 'unplugged', 'models'), false], [undefined, false]])
    await mc.openFolder('w')
    expect(opened).toEqual([join(root, 'W', 'models')])
    await expect(mc.openFolder('g')).rejects.toThrow(/not there/)
    await expect(mc.openFolder('l')).rejects.toThrow(/does not know the ComfyUI folder/)
    await expect(mc.openFolder('rental:x')).rejects.toThrow(/not in the list/)
    expect(opened).toHaveLength(1)
  })

  it('says so when Explorer cannot open the folder', async () => {
    mkdirSync(join(root, 'W2', 'models'), { recursive: true })
    const mc = createModelsCheck({
      handles: () => [server('w', [], { comfyRoot: join(root, 'W2') })],
      recipes: fakeRecipes(),
      isOnline: () => true,
      openPath: async () => 'access denied'
    })
    await expect(mc.openFolder('w')).rejects.toThrow(/could not be opened: access denied/)
  })
})
