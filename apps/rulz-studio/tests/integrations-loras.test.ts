import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { afterAll, afterEach, beforeEach, describe, expect, it } from 'vitest'
import type { ServerConfig } from '@shared/types'
import { createComfyClient } from '../src/main/comfy/client'
import type { ServerHandle } from '../src/main/contracts'
import { fileSize, readSafetensorsHeader } from '../src/main/integrations/wslFiles'
import {
  adapterFromKeys,
  createLoraCatalog,
  familyFromKeys,
  familyFromText,
  triggersFromNotes,
  triggersFromTagFrequency
} from '../src/main/integrations/loras'
import { startFakeComfy, type FakeComfy } from './fake-comfy'
import { headerOf, writeSafetensors } from './safetensors-helper'

const root = mkdtempSync(join(tmpdir(), 'studio-lora-'))
afterAll(() => rmSync(root, { recursive: true, force: true }))

const UNC_PREFIX = '\\\\wsl.localhost\\TestDistro\\fake\\comfy\\models\\loras\\'
/** Maps the catalog's UNC path onto a temp folder. */
const local = (unc: string): string => {
  if (!unc.startsWith(UNC_PREFIX)) throw new Error(`unexpected path ${unc}`)
  return join(root, 'loras', unc.slice(UNC_PREFIX.length).replace(/\\/g, '/'))
}

const LORA_KEYS = ['transformer.blocks.0.attn.to_k.lora_A.weight']

interface Spec {
  keys?: string[]
  headerMeta?: Record<string, string>
  /** What /view_metadata answers (omit for 404). */
  notes?: Record<string, string>
}

describe('rules', () => {
  it('names the family from a base-model text', () => {
    const cases: [string, string | undefined][] = [
      ['krea-2', 'krea2'], ['Krea-2/lora', 'krea2'], ['krea2', 'krea2'],
      ['qwen-image-2.1', 'qwen-image-2.1'], ['qwen21', 'qwen-image-2.1'],
      ['minimax-h3-image', 'minimax-h3-image'], ['h3image', 'minimax-h3-image'], ['p-h3-image', 'p-h3-image'],
      ['minimax-h3', 'minimax-h3-video'], ['minimax_h3', 'minimax-h3-video'], ['h3video', 'minimax-h3-video'],
      ['flux2_klein_9b', 'flux2-klein'], ['Flux.2-klein-9b', 'flux2-klein'], ['flux2klein', 'flux2-klein'],
      ['moss-image', 'moss-image'], ['Z-Image', 'z-image'], ['zimage', 'z-image'],
      ['ideogram-4.6', 'ideogram-4.6'], ['bria-fibo2', 'bria-fibo2'], ['flux3', 'flux3'],
      ['stable-diffusion-xl-v1-base/lora', 'sdxl'], ['sdxl_base_v1-0', 'sdxl'],
      ['styles', undefined]
    ]
    for (const [text, want] of cases) expect(familyFromText(text), text).toBe(want)
  })
  it('names the family from layer names only where they tell families apart', () => {
    expect(familyFromKeys(['transformer.text_fusion.layerwise_blocks.0.attn.to_gate.lora_A.weight'])).toBe('krea2')
    expect(familyFromKeys(['diffusion_model.blocks.0.attn.gate.lora_A.weight'])).toBe('krea2')
    expect(familyFromKeys(['diffusion_model.audio_patch_proj.lora_A.weight'])).toBe('minimax-h3-video')
    expect(familyFromKeys(['transformer.transformer_blocks.0.attn.to_k.lora_A.weight'])).toBe('qwen-image-2.1')
    expect(familyFromKeys(['single_transformer_blocks.0.attn.to_out.lora_A.default.weight'])).toBe('flux2-klein')
    expect(familyFromKeys(['lora_unet_down_blocks_1_attentions_0_proj_in.alpha'])).toBe('sdxl')
    // Ideogram 4 / 4.6 (fused attention.qkv, attention.o, lower-case adaln_modulation) and MOSS Image (proj.*)
    expect(familyFromKeys(['diffusion_model.layers.3.attention.qkv.lora_A.weight', 'diffusion_model.layers.3.attention.o.lora_A.weight'])).toBe('ideogram-4.6')
    expect(familyFromKeys(['diffusion_model.layers.3.adaln_modulation.lora_down.weight'])).toBe('ideogram-4.6')
    expect(familyFromKeys(['lora_unet_layers_3_attention_o.lora_down.weight'])).toBe('ideogram-4.6')
    expect(familyFromKeys(['diffusion_model.layers.7.proj.ffn_up_gate.lora_A.weight'])).toBe('moss-image')
    expect(familyFromKeys(['diffusion_model.layers.7.proj.qkv.lora_A.weight'])).toBe('moss-image')
    expect(familyFromKeys(['diffusion_model.layers.7.proj.q.lora_A.weight', 'diffusion_model.layers.7.proj.o.lora_A.weight'])).toBe('moss-image')
    // Z-Image / Lumina layouts share "layers.N.attention.qkv" but name the output "out" and the modulation adaLN: not Ideogram
    expect(familyFromKeys(['diffusion_model.layers.3.attention.qkv.lora_A.weight', 'diffusion_model.layers.3.attention.out.lora_A.weight', 'diffusion_model.layers.3.adaLN_modulation.0.lora_A.weight'])).toBeUndefined()
    // Shared by the two H3 models: no guess.
    expect(familyFromKeys(['diffusion_model.blocks.0.attn.out_proj.lora_A.weight'])).toBeUndefined()
    expect(familyFromKeys([])).toBeUndefined()
  })
  it('names the adapter type', () => {
    expect(adapterFromKeys(['a.lora_A.weight'])).toBe('lora')
    expect(adapterFromKeys(['lora_unet_x.lora_down.weight'])).toBe('lora')
    expect(adapterFromKeys(['a.lokr_w1', 'a.alpha'])).toBe('lokr')
    expect(adapterFromKeys(['a.hada_w1_a'])).toBe('loha')
    expect(adapterFromKeys(['a.oft_blocks'])).toBe('oft')
    expect(adapterFromKeys(['a.boft_blocks'])).toBe('boft')
    expect(adapterFromKeys(['rz2_lokr.transformer.a.alpha', 'a.lokr_w1', 'a.lora_A.weight', 'b.oft_blocks'])).toBe('rulz-combined')
    expect(adapterFromKeys(['rz_x.lora_A.weight'])).toBe('rulz-combined')
    expect(adapterFromKeys(['a.weight'])).toBe('unknown')
    expect(adapterFromKeys([])).toBe('unknown')
  })
  it('takes a trigger tag only when it clearly leads', () => {
    const tf = (m: Record<string, number>): string => JSON.stringify({ ds: m })
    expect(triggersFromTagFrequency(tf({ ohwx: 40, woman: 22, smile: 10 }))).toEqual(['ohwx'])
    expect(triggersFromTagFrequency(tf({ ohwx: 40, woman: 37, smile: 10 }))).toEqual([])
    expect(triggersFromTagFrequency(tf({ a: 40, b: 40, c: 40, d: 40, e: 3 }))).toEqual([])
    expect(triggersFromTagFrequency(tf({ ohwx: 3, woman: 1 }))).toEqual([])
    expect(triggersFromTagFrequency('nope')).toEqual([])
    expect(triggersFromNotes({ 'modelspec.trigger_phrase': 'one, two', ss_output_name: 'my_lora_v3' })).toEqual(['one', 'two'])
    expect(triggersFromNotes({ ss_output_name: 'my_lora_v3' })).toEqual([])
  })
})

describe('catalog', () => {
  let fake: FakeComfy
  let appData: string
  let n = 0

  function files(specs: Record<string, Spec>): Promise<FakeComfy> {
    const metadata: Record<string, Record<string, string>> = {}
    for (const [file, s] of Object.entries(specs)) {
      if (s.notes) metadata[`loras/${file}`] = s.notes
      const p = join(root, 'loras', file)
      mkdirSync(dirname(p), { recursive: true })
      writeSafetensors(p, headerOf(s.keys ?? LORA_KEYS, s.headerMeta))
    }
    return startFakeComfy({ models: { loras: Object.keys(specs) }, metadata })
  }

  const handle = (cfg: Partial<ServerConfig> = { wslComfyRoot: '/fake/comfy', wslDistro: 'TestDistro' }): ServerHandle => ({
    config: { id: 's1', name: 's1', url: fake.url, source: 'manual', enabled: true, ...cfg },
    client: createComfyClient(fake.url)
  })

  const catalog = (extra: Partial<Parameters<typeof createLoraCatalog>[0]> = {}): ReturnType<typeof createLoraCatalog> =>
    createLoraCatalog({
      appDataDir: appData,
      readHeader: (p) => readSafetensorsHeader(local(p)),
      fileSizeOf: (p) => fileSize(local(p)),
      ...extra
    })

  beforeEach(() => {
    appData = join(root, `appdata-${n++}`)
    mkdirSync(appData, { recursive: true })
  })
  afterEach(async () => {
    await fake.stop()
  })

  it('works out family, source and adapter per file', async () => {
    fake = await files({
      'k.safetensors': { notes: { 'modelspec.architecture': 'krea-2' } },
      'qwen21/q.safetensors': { keys: ['transformer.img_in.lora_A.weight'] },
      'free/layers.safetensors': { keys: ['transformer.text_fusion.layerwise_blocks.0.x.lora_A.weight'] },
      'free/lokr.safetensors': { keys: ['diffusion_model.blocks.0.attn.out_proj.lokr_w1'], notes: { ss_base_model_version: 'Some Model v2' } },
      'free/mystery.safetensors': { keys: ['diffusion_model.blocks.0.attn.out_proj.lora_A.weight'] },
      'free/combined.safetensors': { keys: ['rz2_lokr.transformer.transformer_blocks.0.attn.to_k.alpha', 'x.oft_blocks'] },
      'free/headermeta.safetensors': { keys: LORA_KEYS, headerMeta: { 'modelspec.architecture': 'Flux.2-klein-9b' } }
    })
    const list = await catalog().list(handle())
    const by = Object.fromEntries(list.map((i) => [i.file, i]))
    expect(by['k.safetensors']).toMatchObject({ family: 'krea2', familySource: 'notes', adapter: 'lora' })
    expect(by['qwen21/q.safetensors']).toMatchObject({ family: 'qwen-image-2.1', familySource: 'folder' })
    expect(by['free/layers.safetensors']).toMatchObject({ family: 'krea2', familySource: 'layers' })
    expect(by['free/lokr.safetensors']).toMatchObject({ family: 'some-model-v2', familySource: 'notes', adapter: 'lokr' })
    expect(by['free/mystery.safetensors']).toMatchObject({ familySource: 'unknown', adapter: 'lora' })
    expect(by['free/mystery.safetensors'].family).toBeUndefined()
    expect(by['free/combined.safetensors'].adapter).toBe('rulz-combined')
    // The server had no notes for this one: the header's own metadata is used.
    expect(by['free/headermeta.safetensors']).toMatchObject({ family: 'flux2-klein', familySource: 'notes' })
    expect(by['k.safetensors'].headerHash).toMatch(/^[0-9a-f]{64}$/)
    expect(by['k.safetensors'].sizeBytes).toBeGreaterThan(8)
  })

  it('works from training notes and folder alone on a server without a WSL root', async () => {
    fake = await files({ 'h3video/v.safetensors': {}, 'n.safetensors': { notes: { 'modelspec.architecture': 'p-h3-image' } } })
    const list = await catalog().list(handle({}))
    const by = Object.fromEntries(list.map((i) => [i.file, i]))
    expect(by['h3video/v.safetensors']).toMatchObject({ family: 'minimax-h3-video', familySource: 'folder', adapter: 'unknown' })
    expect(by['n.safetensors']).toMatchObject({ family: 'p-h3-image', familySource: 'notes' })
    expect(by['n.safetensors'].headerHash).toBeUndefined()
    expect(by['n.safetensors'].sizeBytes).toBeUndefined()
  })

  it('picks trigger words: Studio, then Model Library, then training notes', async () => {
    fake = await files({
      'lib.safetensors': { notes: { 'modelspec.trigger_phrase': 'from notes' } },
      'notes.safetensors': { notes: { 'modelspec.trigger_phrase': 'from notes', ss_output_name: 'not_a_trigger' } },
      'tags.safetensors': { notes: { ss_tag_frequency: JSON.stringify({ d: { ohwx: 30, woman: 12 } }) } },
      'none.safetensors': { notes: { ss_output_name: 'not_a_trigger' } }
    })
    const cat = catalog({ readModelLibrary: (q) => (q.linuxPath === '/fake/comfy/models/loras/lib.safetensors' ? ['from library'] : []) })
    const by = Object.fromEntries((await cat.list(handle())).map((i) => [i.file, i]))
    expect(by['lib.safetensors']).toMatchObject({ triggers: ['from library'], triggerSource: 'model-library' })
    expect(by['notes.safetensors']).toMatchObject({ triggers: ['from notes'], triggerSource: 'notes' })
    expect(by['tags.safetensors']).toMatchObject({ triggers: ['ohwx'], triggerSource: 'notes' })
    expect(by['none.safetensors']).toMatchObject({ triggers: [], triggerSource: 'none' })

    const set = await cat.setTriggers('lib.safetensors', [' mine ', 'mine', 'two'])
    expect(set).toMatchObject({ triggers: ['mine', 'two'], triggerSource: 'studio' })
    expect(cat.get('lib.safetensors')).toMatchObject({ triggers: ['mine', 'two'], triggerSource: 'studio' })
    const again = (await cat.list(handle())).find((i) => i.file === 'lib.safetensors')
    expect(again).toMatchObject({ triggers: ['mine', 'two'], triggerSource: 'studio' })
    // Clearing goes back to the other sources.
    expect(await cat.setTriggers('lib.safetensors', [])).toMatchObject({ triggers: ['from library'], triggerSource: 'model-library' })
  })

  it('keeps Studio\'s list by header hash, so a renamed file keeps its words, and by file name without a hash', async () => {
    fake = await files({ 'a.safetensors': {} })
    const cat = catalog()
    const first = (await cat.list(handle()))[0]
    await cat.setTriggers('a.safetensors', ['kept'])
    const saved = JSON.parse(readFileSync(join(appData, 'triggers.json'), 'utf8')) as { byHash: Record<string, string[]>; byFile: Record<string, string[]> }
    expect(saved.byHash[first.headerHash as string]).toEqual(['kept'])
    expect(saved.byFile).toEqual({})
    expect(readdirSync(appData).filter((f) => f.endsWith('.tmp'))).toEqual([])

    // Same file content under another name, in a new catalog instance.
    await fake.stop()
    fake = await files({ 'renamed.safetensors': {} })
    const second = await catalog().list(handle())
    expect(second[0]).toMatchObject({ file: 'renamed.safetensors', triggers: ['kept'], triggerSource: 'studio' })

    // A server without a WSL root has no hash: words are kept by file name.
    const cat2 = catalog()
    await cat2.list(handle({}))
    await cat2.setTriggers('renamed.safetensors', ['by name'])
    expect(JSON.parse(readFileSync(join(appData, 'triggers.json'), 'utf8')).byFile).toEqual({ 'renamed.safetensors': ['by name'] })
    expect((await catalog().list(handle({})))[0].triggers).toEqual(['by name'])
  })

  it('serves the last list through get, and creates the file for a LoRA it has not listed', async () => {
    fake = await files({ 'a.safetensors': {} })
    const cat = catalog()
    expect(cat.get('a.safetensors')).toBeUndefined()
    await cat.list(handle())
    expect(cat.get('a.safetensors')?.file).toBe('a.safetensors')
    expect(await cat.setTriggers('never-listed.safetensors', ['x'])).toMatchObject({ file: 'never-listed.safetensors', triggers: ['x'], triggerSource: 'studio' })
    expect(existsSync(join(appData, 'triggers.json'))).toBe(true)
  })

  it('reads every file even when some headers or notes fail', async () => {
    fake = await files({ 'good.safetensors': {}, 'bad.safetensors': {} })
    const cat = catalog({ readHeader: async (p) => { if (p.endsWith('bad.safetensors')) throw new Error('unreadable'); return readSafetensorsHeader(local(p)) } })
    const list = await cat.list(handle())
    expect(list.map((i) => [i.file, i.adapter])).toEqual([['good.safetensors', 'lora'], ['bad.safetensors', 'unknown']])
  })
})
