import { describe, expect, it } from 'vitest'
import type { QuantInspect, QuantLayer } from '@shared/quant'
import {
  ALREADY_QUANTIZED_PROBLEM,
  analyzeSource,
  buildMqoRecipe,
  estimateBytes,
  exitMessage,
  LineSplitter,
  MEMORY_GUARD_NOTE,
  mqoErrorMessage,
  outputStem,
  parseBuildSummary,
  parseInspect,
  parseProbe,
  parseProgressLine,
  quickFailure
} from '../src/main/quant/logic'
import { isWinRunDir, manifestDigest, parseManifest } from '../src/main/quant/scripts'

const layer = (name: string, over: Partial<QuantLayer> = {}): QuantLayer => ({
  name,
  block: 'b0',
  kind: 'attn',
  shape: [64, 64],
  params: 4096,
  allowed: ['bf16', 'int8_convrot', 'nvfp4'],
  bytes: { bf16: 8192, int8_convrot: 4200, nvfp4: 2300 },
  dtype: 'bf16',
  protected: null,
  ...over
})

const insp = (over: Partial<QuantInspect> = {}): QuantInspect => ({
  layers: [
    layer('a'),
    layer('b', { allowed: ['bf16', 'int8_convrot'], bytes: { bf16: 8192, int8_convrot: 4200 } }),
    layer('c', { allowed: ['bf16'], bytes: { bf16: 100 }, protected: 'embedding' }),
    layer('d', { allowed: ['bf16'], bytes: { bf16: 100 } })
  ],
  total_params: 16384,
  total_bytes: 30000,
  tensor_count: 8,
  orig_dtype: 'bf16',
  arch: 'flux',
  non_quantizable_bytes: 1000,
  already_quantized: false,
  notes: [],
  ...over
})

const hash = (c: string): string => c.repeat(64)
const manifest = { commit: 'abcdef0123456789abcdef0123456789abcdef01', version: '0.1.0', files: { 'mqo/b.py': hash('b'), 'mqo/a.py': hash('a'), 'mqo/sub/c.py': hash('c') } }

describe('the engine manifest', () => {
  it('parses a valid manifest and refuses unsafe names and bad hashes', () => {
    expect(parseManifest(JSON.stringify(manifest)).commit).toBe(manifest.commit)
    expect(() => parseManifest('{')).toThrow(/not valid JSON/)
    expect(() => parseManifest(JSON.stringify({ ...manifest, files: { 'mqo/../x.py': hash('a') } }))).toThrow(/unsafe/)
    expect(() => parseManifest(JSON.stringify({ ...manifest, files: { 'mqo/a b.py': hash('a') } }))).toThrow(/unsafe/)
    expect(() => parseManifest(JSON.stringify({ ...manifest, files: { 'x/a.py': hash('a') } }))).toThrow(/unsafe/)
    expect(() => parseManifest(JSON.stringify({ ...manifest, files: { 'mqo/a.py': 'zz' } }))).toThrow(/bad hash/)
    expect(() => parseManifest(JSON.stringify({ ...manifest, commit: 'xyz' }))).toThrow(/commit/)
    expect(() => parseManifest(JSON.stringify({ ...manifest, files: {} }))).toThrow(/no files/)
  })

  it('digest does not depend on key order', () => {
    const swapped = { ...manifest, files: { 'mqo/sub/c.py': hash('c'), 'mqo/a.py': hash('a'), 'mqo/b.py': hash('b') } }
    expect(manifestDigest(manifest)).toBe(manifestDigest(swapped))
    expect(manifestDigest({ ...manifest, files: { ...manifest.files, 'mqo/a.py': hash('d') } })).not.toBe(manifestDigest(manifest))
  })
})

describe('run folders', () => {
  it('isWinRunDir compares Windows paths without case, after normalizing (fix round item 6)', () => {
    expect(isWinRunDir('C:\\Base\\quant\\q-1', 'C:\\Base\\quant')).toBe(true)
    expect(isWinRunDir('c:\\base\\QUANT\\q-1', 'C:\\Base\\quant')).toBe(true)
    expect(isWinRunDir('C:/Base/quant/q-1/', 'c:\\base\\quant\\')).toBe(true)
    expect(isWinRunDir('C:\\Base\\quant\\sub\\..\\q-1', 'C:\\BASE\\Quant')).toBe(true)
    expect(isWinRunDir('C:\\Base\\quant', 'C:\\Base\\quant')).toBe(false)
    expect(isWinRunDir('C:\\Base\\quant\\x\\q-1', 'C:\\Base\\quant')).toBe(false)
    expect(isWinRunDir('D:\\Base\\quant\\q-1', 'C:\\Base\\quant')).toBe(false)
    expect(isWinRunDir('C:\\Base\\quant\\not a job', 'C:\\Base\\quant')).toBe(false)
    expect(isWinRunDir('', 'C:\\Base\\quant')).toBe(false)
  })
})

describe('recipe, estimates and source check', () => {
  it('builds the mqo/1 reference recipe', () => {
    const r = buildMqoRecipe(insp(), 'sub/model.safetensors', hash('f'), 'nvfp4', 'out')
    expect(r).toEqual({
      schema: 'mqo/1',
      kind: 'recipe',
      model: { name: 'model.safetensors', sha256: hash('f') },
      mode: 'reference',
      default_format: 'bf16',
      layers: { a: 'nvfp4' },
      output_name: 'out.safetensors'
    })
    expect((buildMqoRecipe(insp(), 'm.safetensors', hash('f'), 'int8_convrot', 'out').layers as Record<string, string>)).toEqual({ a: 'int8_convrot', b: 'int8_convrot' })
  })

  it('estimates per format with bf16 for layers that do not allow it', () => {
    expect(estimateBytes(insp(), 'int8_convrot')).toBe(1000 + 4200 + 4200)
    expect(estimateBytes(insp(), 'nvfp4')).toBe(1000 + 2300 + 8192)
  })

  it('output stem uses the merge rule and drops .safetensors', () => {
    expect(outputStem('my model.safetensors')).toBe('my model')
    expect(outputStem('a/b:c')).toBe('a_b_c')
    expect(outputStem('')).toBe('merged')
    expect(outputStem('...hidden')).toBe('hidden')
  })

  it('a good source has no problems and lists kept layers with reasons', () => {
    const info = analyzeSource('x.safetensors', 5000, insp(), null, 10 ** 12)
    expect(info.problems).toEqual([])
    expect(info.quantizableLayers).toBe(2)
    expect(info.keptLayers).toEqual([
      { name: 'c', reason: 'embedding' },
      { name: 'd', reason: 'no format fits' }
    ])
    expect(info.estimates).toEqual({ int8_convrot: 9400, nvfp4: 11492 })
    expect(info.warnings).toEqual([])
  })

  it('blocks an inspect failure, an already quantized file, and a file with nothing to quantize', () => {
    expect(analyzeSource('x', null, null, 'mqo: bad header', null).problems).toEqual(['mqo: bad header'])
    expect(analyzeSource('x', null, null, 'mqo: bad header', null).estimates).toBeNull()
    expect(analyzeSource('x', 1, insp({ already_quantized: true }), null, null).problems).toEqual([ALREADY_QUANTIZED_PROBLEM])
    expect(analyzeSource('x', 1, insp({ layers: [layer('c', { allowed: ['bf16'] })] }), null, null).problems).toEqual(['This file has no layers that can be quantized.'])
  })

  it('warns about fp8 sources, low disk and passes notes through', () => {
    const w = analyzeSource('x', 1, insp({ orig_dtype: 'fp8_e4m3', notes: ['a note'] }), null, 1000).warnings
    expect(w).toHaveLength(3)
    expect(w[0]).toMatch(/fp8_e4m3/)
    expect(w[1]).toMatch(/free; the result needs about/)
    expect(w[2]).toBe('a note')
  })
})

describe('mqo output', () => {
  it('parses inspect JSON and drops metadata', () => {
    const raw = { ...insp(), metadata: { big: 'x' } }
    const out = parseInspect(`RULZ_X=1\n${JSON.stringify(raw, null, 2)}\n`)
    expect(out).not.toHaveProperty('metadata')
    expect(out.layers).toHaveLength(4)
    expect(out.layers[2].protected).toBe('embedding')
    expect(() => parseInspect('no json here')).toThrow(/no JSON/)
    // A quick nvfp4 build leaves the layers ComfyUI recognises SDXL by as they are stored.
    const all = ['bf16', 'int8_convrot', 'nvfp4']
    const sdxl = parseInspect(JSON.stringify({ layers: ['label_emb.0.0', 'middle_block.1.proj_in'].map((name) => ({ name, shape: [1280, 2816], allowed: all, bytes: { bf16: 8, int8_convrot: 4, nvfp4: 2 } })) }))
    expect(buildMqoRecipe(sdxl, 'x.safetensors', 'a'.repeat(64), 'nvfp4', 'out').layers).toEqual({ 'middle_block.1.proj_in': 'nvfp4' })
    expect(estimateBytes(sdxl, 'nvfp4')).toBe(10)
    expect(Object.keys(buildMqoRecipe(sdxl, 'x.safetensors', 'a'.repeat(64), 'int8_convrot', 'out').layers as object)).toHaveLength(2)
    expect(() => parseInspect('{"x":1}')).toThrow(/unexpected/)
  })

  it('parses the build summary', () => {
    expect(parseBuildSummary('{\n "out": "/o.safetensors", "bytes": 99, "layers": {"nvfp4": 3, "bf16": 1}\n}\n')).toEqual({ out: '/o.safetensors', bytes: 99, layers: { nvfp4: 3, bf16: 1 } })
    expect(parseBuildSummary('garbage')).toBeNull()
  })

  it('parses progress lines', () => {
    expect(parseProgressLine('[mqo] quantized 20/312 layers')).toEqual({ done: 20, total: 312 })
    expect(parseProgressLine('[mqo] something else')).toBeNull()
  })

  it('explains exit codes', () => {
    expect(exitMessage(2, 'x\nmqo: error: recipe does not match\n')).toBe('mqo: recipe does not match')
    const ram = exitMessage(86, 'a\nmqo: RAM guard stopped the run (exit 86): over limit\n')
    // Old: /^mqo stopped to protect WSL's memory\./ (WSL wording gone; still names the guard and keeps mqo's line).
    expect(ram).toMatch(/^The memory guard stopped the run before the machine ran out of memory\./)
    expect(ram).toContain('over limit')
    expect(exitMessage(130, '')).toBe('The run was interrupted.')
    const lines = Array.from({ length: 60 }, (_, i) => `line ${i}`).join('\n')
    const crash = exitMessage(1, lines)
    expect(crash).toMatch(/^mqo crashed \(exit code 1\)\. Last log lines:/)
    expect(crash).toContain('line 59')
    expect(crash).toContain('line 20')
    expect(crash).not.toContain('line 19\n')
    expect(exitMessage(null, '')).toBe('mqo did not finish.')
  })

  it('reads the checked error and quick failures', () => {
    expect(mqoErrorMessage('a\nmqo: error: one\nmqo: error: two\n')).toBe('two')
    expect(quickFailure(2, 'mqo: error: not a safetensors file')).toBe('not a safetensors file')
    expect(quickFailure(1, 'Traceback\n  boom')).toMatch(/exit code 1/)
    expect(quickFailure(null, 'Timed out after 180 s')).toBe('Timed out after 180 s')
  })

  it('splits a stream into lines including carriage returns and keeps the tail', () => {
    const s = new LineSplitter()
    expect(s.push('a\r\nb\npart')).toEqual(['a', 'b'])
    expect(s.push('ial\rnext\n')).toEqual(['partial', 'next'])
    expect(s.push('tail')).toEqual([])
    expect(s.flush()).toEqual(['tail'])
    expect(s.flush()).toEqual([])
  })
})

describe('probe parser', () => {
  const facts = { engineVersion: '0.1.0', engineCommit: 'abc', installed: true, installError: null }
  const full = 'RULZ_COMFYDIR=1\nRULZ_PYTHON=3.12.3\nRULZ_TORCH=2.8.0\nRULZ_SAFETENSORS=0.6.2\nRULZ_KITCHEN=0.2.1\nRULZ_LPIPS=0.1.4\nRULZ_NVIDIA=1\nRULZ_SYSTEMD=1\n'

  it('reads a healthy environment', () => {
    const p = parseProbe(full, facts)
    expect(p).toMatchObject({ ok: true, python: '3.12.3', torch: '2.8.0', cuda: true, comfyKitchen: '0.2.1', safetensors: '0.6.2', lpips: '0.1.4', systemdRun: true, engineVersion: '0.1.0', installed: true })
    expect(p.problems).toEqual([])
    // Old: no warning at all (systemd-run was there to cap WSL's memory). On Windows the note on the memory guard is always shown.
    expect(p.warnings).toEqual([MEMORY_GUARD_NOTE])
  })

  it('the Windows probe: facts from the app, psutil from Python', () => {
    const win = 'RULZ_PYTHON=3.12.3\nRULZ_TORCH=2.8.0\nRULZ_SAFETENSORS=0.6.2\nRULZ_PSUTIL=7.0.0\nRULZ_KITCHEN=\nRULZ_LPIPS=0.1.4\n'
    const p = parseProbe(win, { ...facts, comfyDir: true, gpus: ['NVIDIA GeForce RTX 5090'], freeDiskBytes: 5, freeRamBytes: 6 })
    expect(p).toMatchObject({ ok: true, cuda: true, psutil: '7.0.0', gpus: ['NVIDIA GeForce RTX 5090'], freeDiskBytes: 5, freeRamBytes: 6, systemdRun: false, problems: [] })
    expect(parseProbe(win, { ...facts, comfyDir: true, gpus: [] }).cuda).toBe(false)
    expect(parseProbe(win, { ...facts, comfyDir: true, gpus: null }).cuda).toBeNull()
    const noPsutil = parseProbe(win.replace('RULZ_PSUTIL=7.0.0', "RULZ_PSUTIL_ERR=No module named 'psutil'"), { ...facts, comfyDir: true, gpus: [] })
    expect(noPsutil.ok).toBe(false)
    expect(noPsutil.problems).toEqual(["Python has no working psutil, which ComfyUI needs: No module named 'psutil'."])
    const noFolder = parseProbe(win, { ...facts, comfyDir: false, gpus: [] })
    expect(noFolder.problems[0]).toMatch(/^The ComfyUI folder was not found/)
    expect(noFolder.problems[0]).not.toMatch(/WSL/)
  })

  it('warns about lpips and notes the memory guard but stays ok', () => {
    const p = parseProbe('RULZ_COMFYDIR=1\nRULZ_PYTHON=3.12.3\nRULZ_TORCH=2.8.0\nRULZ_SAFETENSORS=0.6.2\nRULZ_LPIPS=\nRULZ_NVIDIA=0\nRULZ_SYSTEMD=0\n', facts)
    expect(p.ok).toBe(true)
    expect(p.cuda).toBe(false)
    expect(p.lpips).toBeNull()
    expect(p.comfyKitchen).toBeNull()
    // Old: 2 warnings, lpips and "no systemd-run memory cap". Now: lpips and the memory guard note (no systemd on Windows).
    expect(p.warnings).toHaveLength(2)
    expect(p.warnings[0]).toMatch(/lpips/)
    expect(p.warnings[1]).toBe(MEMORY_GUARD_NOTE)
    expect(p.warnings.join(' ')).not.toMatch(/systemd|WSL/)
  })

  it('reports problems when python, torch or the folder are missing', () => {
    expect(parseProbe('RULZ_COMFYDIR=0\n', facts)).toMatchObject({ ok: false, python: null })
    const noTorch = parseProbe('RULZ_COMFYDIR=1\nRULZ_PYTHON=3.12.3\nRULZ_TORCH_ERR=No module named torch\nRULZ_SAFETENSORS=1\n', facts)
    expect(noTorch.ok).toBe(false)
    expect(noTorch.problems.join(' ')).toMatch(/No module named torch/)
    const failedInstall = parseProbe(full, { ...facts, installed: false, installError: 'checksums' })
    expect(failedInstall.ok).toBe(false)
    expect(failedInstall.problems[0]).toMatch(/checksums/)
  })
})
