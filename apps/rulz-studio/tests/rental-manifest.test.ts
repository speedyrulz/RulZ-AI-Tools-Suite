import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'
import { createRecipes } from '../src/main/recipes'
import {
  INSTALL_GB,
  ManifestError,
  checkPins,
  diskGbFor,
  fileUrl,
  filesFor,
  loadConstraints,
  loadManifest,
  parseManifest,
  recipeFileRefs,
  totals,
  type Manifest,
  type ManifestFile
} from '../src/main/rental/manifest'

const here = dirname(fileURLToPath(import.meta.url))
const RENTALS_DIR = join(here, '..', 'rentals')
const RECIPES_DIR = join(here, '..', 'recipes')

const manifest = loadManifest(RENTALS_DIR)
const clone = <T>(x: T): T => JSON.parse(JSON.stringify(x)) as T
const raw = (): Record<string, unknown> => JSON.parse(readFileSync(join(RENTALS_DIR, 'manifest.json'), 'utf8')) as Record<string, unknown>
const entry = (name: string): ManifestFile => {
  const f = manifest.files.find((x) => x.name === name)
  if (!f) throw new Error(`no manifest entry ${name}`)
  return f
}
/** The shipped manifest with one change to its first file, run through the strict parser. */
function withFile(change: (f: Record<string, unknown>) => void): () => Manifest {
  return () => {
    const m = raw() as { files: Record<string, unknown>[] }
    change(m.files[0])
    return parseManifest(m)
  }
}

describe('shipped manifest', () => {
  it('loads and holds the pins from gate E1', () => {
    expect(manifest.pins.comfyui).toEqual({ repo: 'speedyrulz/ComfyUI', commit: 'c39f2c1664df498d8ee0a45b708d8168b9424e74' })
    expect(manifest.pins.packs.map((p) => [p.name, p.repo, p.commit])).toEqual([
      ['ComfyUI-RulZnodes', 'speedyrulz/ComfyUI-RulZnodes', 'f7a675b37a7b8d8bc4e2095f2b3702f97db4efae'],
      ['was-node-suite-comfyui', 'WASasquatch/was-node-suite-comfyui', '9b3d8a791059796bc8d1f21b446e37f33e1d28bf'],
      ['ComfyUI-Inpaint-CropAndStitch', 'lquesada/ComfyUI-Inpaint-CropAndStitch', '6005efc02f7745649118edd89cdd084c2b9bd3ae']
    ])
    expect(manifest.pins.torch).toEqual({ torch: '2.15.0', torchvision: '0.29.2', torchaudio: '2.11.1', indexUrl: 'https://download.pytorch.org/whl/cu132' })
    expect(manifest.pins.image).toBe('vastai/base-image:cuda-13.2.1-auto')
  })

  it('has LF line endings on disk', () => {
    expect(readFileSync(join(RENTALS_DIR, 'manifest.json'), 'utf8')).not.toContain('\r')
    expect(readFileSync(join(RENTALS_DIR, 'constraints.txt'), 'utf8')).not.toContain('\r')
  })

  it('has an entry for every file of every variant of every shipped recipe', () => {
    const recipes = createRecipes(RECIPES_DIR).list()
    expect(recipes.length).toBeGreaterThan(20)
    for (const r of recipes) {
      const refs = recipeFileRefs(r)
      expect(refs.length, r.id).toBeGreaterThan(0)
      expect(filesFor(manifest, refs).missing, r.id).toEqual([])
    }
  })

  it('has no entry that no recipe uses', () => {
    const used = new Set<string>()
    for (const r of createRecipes(RECIPES_DIR).list()) for (const ref of recipeFileRefs(r)) used.add(`${ref.folder}/${ref.file}`)
    expect(manifest.files.map((f) => `${f.folder}/${f.name}`).filter((k) => !used.has(k))).toEqual([])
  })

  it('keeps the subfolders the recipes use', () => {
    expect(entry('krea2/krea2_turbo_int8_convrot.safetensors').folder).toBe('diffusion_models')
    expect(entry('h3video/pika_h3_flex_ref2va_v1_bf16.safetensors').folder).toBe('loras')
  })

  it('takes the two special files from the published copies, not from the local ones', () => {
    const h3 = entry('minimax_h3_ref2va_pruned_int8_convrot.safetensors')
    expect(h3).toMatchObject({
      repo: 'Comfy-Org/MiniMax-H3',
      path: 'diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors',
      revision: '4b53a35191437de05370da548e59aeabe2a5a09a',
      size: 20970379616,
      sha256: '9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779'
    })
    expect(h3.sha256).not.toBe('01debf18b7decc61e91ede623452f2a8ff09c4710debcf21bcffb60114f08b87') // the damaged local copy
    expect(entry('qwen_image_2.1_turbo_int8_convrot.safetensors')).toMatchObject({
      repo: 'Comfy-Org/Qwen-Image-2.1',
      path: 'diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors',
      revision: 'aacf31a6d48e707f352ecba714cee0680da3479b',
      size: 7256787829,
      sha256: '8144a0182964aa8403ad6dbc011db837304167d235161b9aabaa8532e967314c'
    })
  })

  it('takes Ideogram from the official gated repo and the Krea 2 text encoder from its one source', () => {
    expect(entry('ideogram_4.6_int8_convrot.safetensors')).toMatchObject({ repo: 'ideogram-ai/Ideogram-4.6-dev-Comfy', gated: true, size: 9588217306 })
    expect(entry('qwen3_vl_4b_instruct_nvfp4.safetensors').repo).toBe('InsecureErasure/Qwen3-VL-4B-Instruct-NVFP4')
  })

  it('prefers Comfy-Org repos and marks only Ideogram as gated', () => {
    const others = manifest.files.filter((f) => !f.repo.startsWith('Comfy-Org/')).map((f) => f.name).sort()
    expect(others).toEqual(['4x-UltraSharpV2.safetensors', 'ideogram_4.6_int8_convrot.safetensors', 'qwen3_vl_4b_instruct_nvfp4.safetensors'])
    expect(manifest.files.filter((f) => f.gated).map((f) => f.name)).toEqual(['ideogram_4.6_int8_convrot.safetensors'])
  })

  it('builds https huggingface.co addresses with the full revision', () => {
    for (const f of manifest.files) {
      const u = new URL(fileUrl(f))
      expect(u.protocol).toBe('https:')
      expect(u.hostname).toBe('huggingface.co')
      expect(u.pathname).toBe(`/${f.repo}/resolve/${f.revision}/${f.path}`)
      expect(f.revision).toMatch(/^[0-9a-f]{40}$/)
      expect(f.sha256).toMatch(/^[0-9a-f]{64}$/)
    }
  })

  it('totals about 125 GiB for all files', () => {
    const t = totals(manifest.files)
    expect(t.count).toBe(manifest.files.length)
    expect(t.bytes / 2 ** 30).toBeGreaterThan(124)
    expect(t.bytes / 2 ** 30).toBeLessThan(126)
    expect(t.gatedCount).toBe(1)
    expect(t.gatedBytes).toBe(9588217306)
  })
})

describe('constraints.txt', () => {
  const lines = loadConstraints(RENTALS_DIR).split('\n').filter(Boolean)

  it('holds only name==version lines', () => {
    expect(lines.length).toBeGreaterThan(200)
    for (const l of lines) expect(l, l).toMatch(/^[A-Za-z0-9._-]+==[A-Za-z0-9._+!-]+$/)
  })

  it('leaves out torch, torchvision and torchaudio (they come from the PyTorch index) and local or private packages', () => {
    const names = lines.map((l) => l.split('==')[0].toLowerCase())
    for (const n of ['torch', 'torchvision', 'torchaudio']) expect(names).not.toContain(n)
    expect(names.filter((n) => /rulz|local|private/.test(n))).toEqual([])
    expect(new Set(names).size).toBe(names.length)
  })

  it('keeps the pins that matter to the render path', () => {
    expect(lines).toContain('comfy-aimdo==0.6.2')
    expect(lines).toContain('comfy-kitchen==0.2.43')
  })
})

describe('parseManifest refusals', () => {
  it('accepts the shipped file unchanged', () => {
    expect(() => parseManifest(raw())).not.toThrow()
  })

  it('refuses a revision that is not 40 hex characters', () => {
    expect(withFile((f) => (f.revision = 'main'))).toThrow(/revision must be 40 hex/)
    expect(withFile((f) => (f.revision = 'a'.repeat(39)))).toThrow(/revision must be 40 hex/)
    expect(withFile((f) => (f.revision = 'A'.repeat(40)))).toThrow(/revision must be 40 hex/)
  })

  it('refuses a checksum that is not 64 lower-case hex characters', () => {
    expect(withFile((f) => (f.sha256 = 'a'.repeat(63)))).toThrow(/sha256 must be 64 hex/)
    expect(withFile((f) => (f.sha256 = 'g'.repeat(64)))).toThrow(/sha256 must be 64 hex/)
    expect(withFile((f) => (f.sha256 = 'A'.repeat(64)))).toThrow(/sha256 must be 64 hex/)
  })

  it('refuses names and paths with .., absolute paths, backslashes, empty parts and odd characters', () => {
    for (const bad of ['../x.safetensors', 'a/../x.safetensors', '/abs/x.safetensors', 'C:/x.safetensors', 'a\\b.safetensors', 'a//b.safetensors', 'a/./b.safetensors', '', '.hidden', 'a b.safetensors', "a'b.safetensors", 'a$b.safetensors', 'x/']) {
      expect(withFile((f) => (f.name = bad)), `name ${bad}`).toThrow(ManifestError)
      expect(withFile((f) => (f.path = bad)), `path ${bad}`).toThrow(ManifestError)
    }
  })

  it('refuses a folder the rental does not hold', () => {
    expect(withFile((f) => (f.folder = '../etc'))).toThrow(/folder/)
    expect(withFile((f) => (f.folder = 'custom_nodes'))).toThrow(/folder/)
  })

  it('refuses a repo that is not owner/name', () => {
    for (const bad of ['Comfy-Org', 'a/b/c', 'https://evil.example/x', 'a b/c', '../x']) {
      expect(withFile((f) => (f.repo = bad)), bad).toThrow(/repo must look like owner\/name/)
    }
  })

  it('refuses a file that brings its own address', () => {
    expect(withFile((f) => (f.url = 'https://evil.example/model.safetensors'))).toThrow(/unknown field url/)
  })

  it('refuses a size that is not a whole number above 0, and a gated flag that is not true or false', () => {
    for (const bad of [0, -1, 1.5, '12', null, Number.MAX_SAFE_INTEGER + 2]) expect(withFile((f) => (f.size = bad)), String(bad)).toThrow(/size/)
    expect(withFile((f) => (f.gated = 'yes'))).toThrow(/gated/)
    expect(withFile((f) => delete f.gated)).toThrow(/gated/)
  })

  it('refuses two entries with the same folder and name', () => {
    const m = raw() as { files: Record<string, unknown>[] }
    m.files.push(clone(m.files[0]))
    expect(() => parseManifest(m)).toThrow(/listed twice/)
  })

  it('allows the same name in two folders', () => {
    const m = raw() as { files: Record<string, unknown>[] }
    m.files.push({ ...clone(m.files[0]), folder: 'checkpoints' })
    expect(parseManifest(m).files).toHaveLength(manifest.files.length + 1)
  })

  it('refuses an unknown schema, an unknown top-level field, and an empty list', () => {
    expect(() => parseManifest({ ...raw(), schema: 2 })).toThrow(/schema/)
    expect(() => parseManifest({ ...raw(), extra: 1 })).toThrow(/unknown field extra/)
    expect(() => parseManifest({ ...raw(), files: [] })).toThrow(/files/)
    expect(() => parseManifest(null)).toThrow(ManifestError)
    expect(() => parseManifest([])).toThrow(ManifestError)
  })

  it('refuses bad pins', () => {
    const bad = (change: (pins: Record<string, unknown>) => void): (() => unknown) => {
      return () => {
        const m = raw() as { pins: Record<string, unknown> }
        change(m.pins)
        return parseManifest(m)
      }
    }
    expect(bad((p) => ((p.comfyui as Record<string, unknown>).commit = 'main'))).toThrow(/commit must be 40 hex/)
    expect(bad((p) => ((p.comfyui as Record<string, unknown>).repo = 'https://github.com/x/y'))).toThrow(/owner\/name/)
    expect(bad((p) => ((p.packs as Record<string, unknown>[])[1].name = (p.packs as Record<string, unknown>[])[0].name))).toThrow(/listed twice/)
    expect(bad((p) => ((p.packs as Record<string, unknown>[])[0].name = '../x'))).toThrow(/name/)
    expect(bad((p) => ((p.packs as Record<string, unknown>[])[0].requirements = 'yes'))).toThrow(/requirements/)
    expect(bad((p) => ((p.torch as Record<string, unknown>).indexUrl = 'http://download.pytorch.org/whl/cu132'))).toThrow(/indexUrl/)
    expect(bad((p) => ((p.torch as Record<string, unknown>).indexUrl = 'https://evil.example/whl/cu132'))).toThrow(/indexUrl/)
    expect(bad((p) => ((p.torch as Record<string, unknown>).torch = '2.15.0; rm -rf /'))).toThrow(/version/)
    expect(bad((p) => (p.image = 'vastai/base image'))).toThrow(/image/)
    expect(() => checkPins(undefined)).toThrow(ManifestError)
  })

  it('fileUrl builds the address from repo, revision and path only, always https on huggingface.co', () => {
    expect(fileUrl(entry('flux2-vae.safetensors'))).toMatch(/^https:\/\/huggingface\.co\/Comfy-Org\/.+\/resolve\/[0-9a-f]{40}\/.+/)
    expect(new URL(fileUrl({ repo: 'a/b', revision: 'a'.repeat(40), path: 'x y/z+1.safetensors' })).hostname).toBe('huggingface.co')
  })

  it('loadManifest says plainly when the file cannot be read', () => {
    expect(() => loadManifest(join(here, 'no-such-folder'))).toThrow(/could not be read/)
  })
})

describe('filesFor, totals and diskGbFor', () => {
  const krea = { folder: 'diffusion_models', file: 'krea2/krea2_turbo_int8_convrot.safetensors' }
  const vae = { folder: 'vae', file: 'qwen_image_vae.safetensors' }

  it('returns the entries in the order asked, once each, and lists what has no entry', () => {
    const r = filesFor(manifest, [vae, krea, vae, { folder: 'loras', file: 'my_own_lora.safetensors' }, { folder: 'vae', file: 'krea2/krea2_turbo_int8_convrot.safetensors' }])
    expect(r.files.map((f) => f.name)).toEqual(['qwen_image_vae.safetensors', 'krea2/krea2_turbo_int8_convrot.safetensors'])
    expect(r.missing).toEqual([
      { folder: 'loras', file: 'my_own_lora.safetensors' },
      { folder: 'vae', file: 'krea2/krea2_turbo_int8_convrot.safetensors' }
    ])
  })

  it('sums sizes and gated sizes', () => {
    const { files } = filesFor(manifest, [krea, vae, { folder: 'diffusion_models', file: 'ideogram_4.6_int8_convrot.safetensors' }])
    expect(totals(files)).toEqual({ count: 3, bytes: 13492686496 + 253806246 + 9588217306, gatedCount: 1, gatedBytes: 9588217306 })
    expect(totals([])).toEqual({ count: 0, bytes: 0, gatedCount: 0, gatedBytes: 0 })
  })

  it('sizes the disk: models + 10 GB + LoRAs, plus 20 %, at least 60, up to a multiple of 10', () => {
    expect(diskGbFor([], 0)).toBe(60)
    expect(diskGbFor([{ size: 20e9 }], 0)).toBe(60) // (20 + 10) * 1.2 = 36
    expect(diskGbFor([{ size: 100e9 }], 0)).toBe(140) // 132
    expect(diskGbFor([{ size: 100e9 }], 10e9)).toBe(150) // 144
    expect(diskGbFor([{ size: 41.6e9 }], 0)).toBe(70) // 61.9
    expect(diskGbFor([{ size: 40e9 }], 0)).toBe(60) // exactly 60
    expect(INSTALL_GB).toBe(10)
    const all = diskGbFor(manifest.files, 0)
    expect(all % 10).toBe(0)
    expect(all).toBe(180) // 134.1 GB of files
    const one = diskGbFor(filesFor(manifest, [krea, vae]).files, 2e9)
    expect(one).toBeGreaterThanOrEqual(60)
    expect(one % 10).toBe(0)
  })

  it('refuses a LoRA size that is not a number of bytes', () => {
    expect(() => diskGbFor([], -1)).toThrow(ManifestError)
    expect(() => diskGbFor([], Number.NaN)).toThrow(ManifestError)
  })
})

describe('recipeFileRefs', () => {
  it('reads the folder from the slot and can pick one variant', () => {
    const moss = createRecipes(RECIPES_DIR).get('moss-image-t2i')
    expect(moss).toBeDefined()
    const all = recipeFileRefs(moss!)
    expect(all.map((r) => r.file)).toContain('moss_image_sft_int8_convrot.safetensors')
    expect(all.map((r) => r.file)).toContain('moss_image_base_int8_convrot.safetensors')
    const sft = recipeFileRefs(moss!, 'sft')
    expect(sft).toEqual([
      { folder: 'diffusion_models', file: 'moss_image_sft_int8_convrot.safetensors' },
      { folder: 'text_encoders', file: 'qwen3.5_9b_w4a8_gptq.safetensors' },
      { folder: 'vae', file: 'flux2-vae_small.safetensors' }
    ])
  })
})
