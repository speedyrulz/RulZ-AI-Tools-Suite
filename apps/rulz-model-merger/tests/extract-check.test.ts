import { execFileSync } from 'node:child_process'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/types'
import { checkExtract, extractSize, ramNeeded, type ExtractSource } from '../src/main/extract/check'
import { buildExtractScript, buildFreeSpaceScript, buildListSourcesScript, parseExtractLine, parseFreeSpace, parseSummary, type ExtractSummary } from '../src/main/extract/scripts'
import { extractFileProblem } from '../src/main/extract/verify'
import { describeModelFile } from '../src/main/merge/inspect'
import type { SafetensorsHeader } from '../src/main/models/safetensors'

const GIB = 1024 ** 3

type Shapes = Record<string, [string, number[]]>

function header(tensors: Shapes, metadata: Record<string, string> = {}): SafetensorsHeader {
  const out: SafetensorsHeader = { tensors: {}, metadata, headerBytes: 100, fileBytes: 0, headerSha256: 'x' }
  const size: Record<string, number> = { F32: 4, BF16: 2, F16: 2, I8: 1, U8: 1, F8_E4M3: 1 }
  let at = 0
  for (const [k, [dtype, shape]] of Object.entries(tensors)) {
    const n = shape.reduce((x, y) => x * y, 1) * size[dtype]
    out.tensors[k] = { dtype, shape, offsets: [at, at + n] }
    at += n
  }
  out.fileBytes = 108 + at
  return out
}
const source = (name: string, h: SafetensorsHeader): ExtractSource => ({ info: describeModelFile(name, h), header: h })

const plain = (dtype = 'BF16'): SafetensorsHeader =>
  header({
    'blocks.0.proj.weight': [dtype, [100, 200]],
    'blocks.0.proj.bias': [dtype, [100]],
    'blocks.0.conv.weight': [dtype, [10, 4, 3, 3]],
    'blocks.0.norm.weight': [dtype, [50]]
  })
const ok = { kind: 'diffusion' as const, rank: 8, diskFreeBytes: 100 * GIB, ramFreeBytes: 60 * GIB }

describe('checkExtract', () => {
  it('passes two matching models and counts the layers', () => {
    const c = checkExtract({ ...ok, a: source('a', plain()), b: source('b', plain('F32')) })
    expect(c.problems).toEqual([])
    expect(c.warnings).toEqual([])
    expect(c.layers).toBe(2)
    // 8 x (100 + 200) and 8 x (10 + 36) fp16 values, plus 150 small values
    expect(c.estimatedBytes).toBeGreaterThanOrEqual(2 * 8 * 346 + 4 * 150)
    expect(c.estimatedBytes).toBeLessThan(2 * 8 * 346 + 4 * 150 + 4000)
    expect(c.ramNeededBytes).toBeGreaterThan(GIB)
  })

  it('lets two mixed files pack the same layer differently, and still finds a real shape difference', () => {
    const file = (dtype: string, width: number): SafetensorsHeader =>
      header({ 'x.weight': [dtype, [100, width]], 'x.comfy_quant': ['U8', [20]], 'y.weight': ['I8', [100, 200]], 'y.comfy_quant': ['U8', [30]], 'n.weight': ['BF16', [50]] })
    const problems = (width: number): string[] => checkExtract({ ...ok, a: source('a', file('I8', 200)), b: source('b', file('U8', width)) }).problems
    expect(problems(100)).toEqual([])
    expect(problems(70)).not.toEqual([])
  })

  it('asks for both models', () => {
    const c = checkExtract({ ...ok, a: null, b: null })
    expect(c.problems).toEqual(['Choose model A.', 'Choose model B.'])
    expect(c.layers).toBeNull()
    expect(c.estimatedBytes).toBeNull()
  })

  it('blocks the same file, a bad rank and a file that cannot be read', () => {
    const a = source('a', plain())
    expect(checkExtract({ ...ok, a, b: a }).problems.join()).toContain('same file')
    for (const rank of [0, 513, 1.5, NaN]) {
      expect(checkExtract({ ...ok, rank, a, b: source('b', plain()) }).problems.join()).toContain('from 1 to 512')
    }
    const broken = { info: describeModelFile('b', null, 'no such file'), header: null }
    expect(checkExtract({ ...ok, a, b: broken }).problems).toEqual(['Model B could not be read (no such file).'])
  })

  it('blocks another model type and other shapes', () => {
    const a = source('a', plain())
    const other = source('b', header({ 'x.weight': ['BF16', [4, 4]] }))
    expect(checkExtract({ ...ok, a, b: other }).problems.join()).toContain('different model types')
    const wide = plain()
    wide.tensors['blocks.0.proj.weight'].shape = [100, 201]
    expect(checkExtract({ ...ok, a, b: source('b', wide) }).problems.join()).toContain('different shape')
  })

  it('blocks when the disk or the memory is too small, and warns when memory is tight', () => {
    const s = { a: source('a', plain()), b: source('b', plain()) }
    expect(checkExtract({ ...ok, ...s, diskFreeBytes: 1000 }).problems.join()).toContain('is free. Free some space')
    const need = checkExtract({ ...ok, ...s }).ramNeededBytes as number
    expect(checkExtract({ ...ok, ...s, ramFreeBytes: need - 1 }).problems.join()).toContain('of memory')
    const tight = checkExtract({ ...ok, ...s, ramFreeBytes: need * 1.1 })
    expect(tight.problems).toEqual([])
    expect(tight.warnings.join()).toContain('of memory')
    expect(checkExtract({ ...ok, ...s, ramFreeBytes: null, diskFreeBytes: null }).problems).toEqual([])
  })

  it('warns about rounding of quantized files and about what a checkpoint leaves out', () => {
    const int8 = header({
      'blocks.0.proj.weight': ['I8', [100, 200]],
      'blocks.0.proj.weight_scale': ['F32', [100, 1]],
      'blocks.0.proj.comfy_quant': ['U8', [20]],
      'blocks.0.proj.bias': ['BF16', [100]],
      'blocks.0.conv.weight': ['BF16', [10, 4, 3, 3]],
      'blocks.0.norm.weight': ['BF16', [50]]
    })
    const one = checkExtract({ ...ok, a: source('a', plain()), b: source('b', int8) })
    expect(one.problems).toEqual([])
    expect(one.warnings[0]).toMatch(/^B is int8: the rounding/)
    expect(one.layers).toBe(2)
    expect(checkExtract({ ...ok, a: source('a', int8), b: source('b', int8) }).warnings[0]).toMatch(/^A and B are int8:/)
    const fp8 = checkExtract({ ...ok, a: source('a', plain('F8_E4M3')), b: source('b', int8) })
    expect(fp8.warnings[0]).toMatch(/^A is fp8 and B is int8:/)
    const ckpt = checkExtract({ ...ok, kind: 'checkpoint', a: source('a', plain()), b: source('b', plain()) })
    expect(ckpt.warnings.join()).toContain('text encoder and the VAE')
  })
})

describe('sizes', () => {
  it('counts packed low-bit layers at their real width', () => {
    const nvfp4 = header({ 'l.weight': ['U8', [64, 32]], 'l.weight_scale': ['U8', [64, 4]], 'l.weight_scale_2': ['F32', [1]] })
    const s = extractSize(nvfp4, nvfp4, 8)
    expect(s.layers).toBe(1)
    expect(s.largest).toBe(64 * 64)
    expect(extractSize(nvfp4, header({ 'l.weight': ['BF16', [64, 64]] }), 8).largest).toBe(64 * 64)
    const grouped = header({ 'l.weight': ['I8', [64, 24]], 'l.weight_s_rel': ['U8', [64, 4]], 'l.weight_s_channel': ['F32', [64, 1]] })
    expect(extractSize(grouped, grouped, 8)).toMatchObject({ layers: 1, largest: 64 * 64 })
  })

  it('adds memory for the plain layers of a quantized file only', () => {
    const size = { layers: 1, bytes: 0, largest: 0 }
    const n = (h: SafetensorsHeader): number => ramNeeded([{ info: describeModelFile('x', h), header: h }], size)
    const mixed = header({ 'a.weight': ['I8', [10, 10]], 'a.weight_scale': ['F32', [10, 1]], 'b.weight': ['BF16', [1000, 1000]] })
    expect(n(mixed) - n(plain())).toBe(4_000_000)
  })
})

describe('scripts', () => {
  const s = { ...DEFAULT_SETTINGS.ownServer, comfyDir: "~/Comfy UI's", python: 'venv/bin/python' }
  const o = { jobDir: "/h/it's/job", scriptPath: "/h/it's/job/extract_lora.py", jobPath: "/h/it's/job/job.json", memCapBytes: 6 * GIB + 1 }

  it('starts Python on the CPU with a memory limit, niced, under the printed pid', () => {
    const t = buildExtractScript(s, o)
    expect(t).not.toContain('\r')
    expect(t).toContain('export CUDA_VISIBLE_DEVICES=-1')
    expect(t).toContain('export PYTHONDONTWRITEBYTECODE=1')
    expect(t).toContain(`cd ~/'Comfy UI'\\''s'`)
    const cmd = `nice -n 10 "$RULZ_COMFY"/'venv/bin/python' '/h/it'\\''s/job/extract_lora.py' '/h/it'\\''s/job/job.json' "$RULZ_COMFY"`
    expect(t).toContain(`  exec systemd-run --user --scope -q -p MemoryMax=6145M -p MemorySwapMax=0 -- ${cmd}\n`)
    expect(t).toContain(`\nexec ${cmd}\n`)
    expect(t.indexOf('RULZ_PID')).toBeLessThan(t.indexOf('exec '))
    expect(t).not.toContain('timeout')
  })

  it('lists the folder of the chosen kind, quoted', () => {
    expect(buildListSourcesScript("/m/a'b/", 'checkpoint')).toContain(`cd '/m/a'\\''b/checkpoints'`)
    expect(buildListSourcesScript('/m', 'diffusion')).toContain("cd '/m/diffusion_models'")
  })

  it('takes the smaller free space', () => {
    expect(buildFreeSpaceScript('/m x', '~/.rulz/comfy')).toContain("RULZ_DF '/m x'\nRULZ_DF ~/'.rulz/comfy'")
    expect(parseFreeSpace('RULZ_AVAIL=500\r\nRULZ_AVAIL=40\r\n')).toBe(40)
    expect(parseFreeSpace('RULZ_AVAIL=\n')).toBeNull()
    expect(parseFreeSpace('')).toBeNull()
  })

  const hasBash = ((): boolean => {
    try {
      return execFileSync('bash', ['-c', 'echo yes'], { stdio: 'pipe' }).toString().includes('yes')
    } catch {
      return false
    }
  })()
  it.skipIf(!hasBash)('is valid bash', () => {
    const dir = mkdtempSync(join(tmpdir(), 'extract-sh-'))
    try {
      const all = [buildExtractScript(s, o), buildListSourcesScript("/m/a'b", 'diffusion'), buildFreeSpaceScript('/m', '~/x')]
      all.forEach((text, i) => {
        writeFileSync(join(dir, `${i}.sh`), text)
        execFileSync('bash', ['-n', `${i}.sh`], { cwd: dir, stdio: 'pipe' })
      })
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })
})

const summary = (over: Partial<ExtractSummary> = {}): ExtractSummary => ({
  bytes: 0,
  layers: 1,
  diffs: 1,
  unchanged: 3,
  unmatched: 0,
  unmatchedSample: [],
  kept: { overall: 0.9, min: 0.5, minLayer: 'l' },
  quantized: false,
  tables: 0,
  ...over
})

describe('output of the Python script', () => {
  it('reads every kind of line and ignores the rest', () => {
    expect(parseExtractLine('RULZ_PID=123')).toEqual({ type: 'pid', pid: 123 })
    expect(parseExtractLine('RULZ_START=99')).toEqual({ type: 'start', start: '99' })
    expect(parseExtractLine('RULZ_START=')).toBeNull()
    expect(parseExtractLine('RULZ_PROGRESS=3/20')).toEqual({ type: 'progress', done: 3, total: 20 })
    expect(parseExtractLine('RULZ_ERR=No.')).toEqual({ type: 'error', message: 'No.' })
    expect(parseExtractLine(`RULZ_RESULT=${JSON.stringify(summary())}`)).toEqual({ type: 'result', summary: summary() })
    expect(parseExtractLine('left over keys in diffusion model: RULZ_ERR=x')).toBeNull()
  })

  it('refuses a result that is not complete', () => {
    expect(parseSummary('{')).toBeNull()
    expect(parseSummary('null')).toBeNull()
    expect(parseSummary('{"bytes": 1}')).toBeNull()
    expect(parseSummary(JSON.stringify(summary({ layers: -1 })))).toBeNull()
    expect(parseSummary(JSON.stringify(summary({ kept: null })))).toBeNull()
    expect(parseSummary(JSON.stringify(summary({ kept: { overall: 2, min: 0, minLayer: 'l' } })))).toBeNull()
    expect(parseSummary(JSON.stringify(summary({ layers: 0, kept: null })))).toEqual(summary({ layers: 0, kept: null }))
  })
})

describe('extractFileProblem', () => {
  const file = (over: Record<string, [string, number[]] | null> = {}): SafetensorsHeader => {
    const t: Shapes = {
      'diffusion_model.l.lora_up.weight': ['F16', [20, 4]],
      'diffusion_model.l.lora_down.weight': ['F16', [4, 30]],
      'diffusion_model.l.alpha': ['F16', []],
      'diffusion_model.n.diff': ['F32', [20]]
    }
    for (const [k, v] of Object.entries(over)) {
      if (v) t[k] = v
      else delete t[k]
    }
    return header(t, { rulz_model_merger: 'rec' })
  }
  const problem = (h: SafetensorsHeader, s: Partial<ExtractSummary> = {}): string | null =>
    extractFileProblem(h, { rank: 4, summary: summary({ bytes: h.fileBytes, ...s }), record: 'rec' })

  it('accepts a complete file, conv layers too', () => {
    expect(problem(file())).toBeNull()
    const conv = file({ 'diffusion_model.l.lora_up.weight': ['F16', [20, 4, 1, 1]], 'diffusion_model.l.lora_down.weight': ['F16', [4, 30, 3, 3]] })
    expect(problem(conv)).toBeNull()
  })

  it.each([
    [{ 'diffusion_model.l.lora_down.weight': null }, 'incomplete'],
    [{ 'diffusion_model.l.alpha': null }, 'incomplete'],
    [{ 'diffusion_model.l.lora_up.weight': null }, 'incomplete'],
    [{ 'diffusion_model.l.lora_down.weight': ['F16', [3, 30]] }, 'wrong shape'],
    [{ 'diffusion_model.l.lora_up.weight': ['F16', [20, 5]], 'diffusion_model.l.lora_down.weight': ['F16', [5, 30]] }, 'wrong shape'],
    [{ 'diffusion_model.n.diff': null }, 'number of layers'],
    [{ 'diffusion_model.x.weight': ['F16', [2]] }, 'unexpected'],
    [{ 'other.diff': ['F16', [2]] }, 'unexpected']
  ] as Array<[Record<string, [string, number[]] | null>, string]>)('refuses %j', (over, text) => {
    expect(problem(file(over))).toContain(text)
  })

  it('refuses another size, a cut file and a missing record', () => {
    expect(problem(file(), { bytes: 5 })).toContain('size')
    const long = file()
    long.fileBytes += 10
    expect(problem(long)).toContain('cut short')
    const none = file()
    none.metadata = {}
    expect(problem(none)).toContain('record')
  })
})
