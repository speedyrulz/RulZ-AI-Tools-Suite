// Quantize your own models (0.79.0): names, sizes, job checks, progress parsing, tool arguments, and the service run
// against fake llama.cpp tools (small Node scripts). No real model and no GPU.
import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import {
  checkQuantizeJob,
  cleanBaseName,
  convertLineProgress,
  estimateQuantBytes,
  imatrixLineProgress,
  isLowBitSource,
  isSplitGguf,
  quantBaseName,
  quantizeLineProgress,
  sourceBpw,
  type QuantizeJob,
  type QuantizeProgress
} from '../src/shared/quantize'
import { buildImatrixArgs, buildQuantizeArgs, findHfConverter, findSiblingTool, QuantizeService, type QuantizeDeps } from '../src/main/models/quantize'
import type { ModelEntry } from '../src/shared/types'

const job = (over: Partial<QuantizeJob> = {}): QuantizeJob => ({
  source: { kind: 'gguf', modelId: 'm.gguf' },
  types: ['Q4_K_M'],
  imatrix: { kind: 'none' },
  outputTensorType: '',
  embeddingType: '',
  outFolder: '',
  baseName: '',
  threads: null,
  ...over
})

describe('names and sizes', () => {
  it('names outputs after the source without its precision tag or shard number', () => {
    expect(quantBaseName('C:\\models\\Llama-3-8B-Instruct-F16.gguf')).toBe('Llama-3-8B-Instruct')
    expect(quantBaseName('/m/Qwen3-30B-A3B-BF16-00001-of-00002.gguf')).toBe('Qwen3-30B-A3B')
    expect(quantBaseName('model.Q8_0.gguf')).toBe('model')
    expect(quantBaseName('Mistral-7B.gguf')).toBe('Mistral-7B')
    expect(cleanBaseName('..\\evil<name>. ')).toBe('evilname')
    expect(cleanBaseName('CON')).toBe('')
    expect(isSplitGguf('a-00001-of-00003.gguf')).toBe(true)
    expect(isSplitGguf('a.gguf')).toBe(false)
  })

  it('estimates sizes from the source precision', () => {
    expect(sourceBpw('BF16')).toBe(16)
    expect(sourceBpw('F32')).toBe(32)
    expect(sourceBpw('Q8_0')).toBe(8.5)
    expect(sourceBpw('Q4_K_M')).toBe(4.89)
    expect(sourceBpw(undefined)).toBeNull()
    expect(isLowBitSource('Q4_K_M')).toBe(true)
    expect(isLowBitSource('Q8_0')).toBe(false)
    expect(estimateQuantBytes(16e9, 16, 'Q8_0')).toBe(8.5e9)
    expect(estimateQuantBytes(16e9, null, 'Q8_0')).toBeNull()
  })
})

describe('job checks', () => {
  it('needs types, and a matrix for the smallest types', () => {
    expect(checkQuantizeJob(job())).toBeNull()
    expect(checkQuantizeJob(job({ types: [] }))).toMatch(/at least one/)
    expect(checkQuantizeJob(job({ types: ['Q4_K_M', 'Q4_K_M'] }))).toMatch(/twice/)
    expect(checkQuantizeJob(job({ types: ['Q9'] }))).toMatch(/Unknown/)
    expect(checkQuantizeJob(job({ types: ['IQ2_XS', 'IQ1_M'] }))).toMatch(/IQ2_XS, IQ1_M need an importance matrix/)
    expect(checkQuantizeJob(job({ types: ['IQ2_XS'], imatrix: { kind: 'file', path: 'x.gguf' } }))).toBeNull()
    expect(checkQuantizeJob(job({ imatrix: { kind: 'make', calibration: '', gpuLayers: null, chunks: null } }))).toMatch(/calibration/)
    expect(checkQuantizeJob(job({ source: { kind: 'hf', folder: ' ', convertType: 'bf16', keepConverted: true } }))).toMatch(/folder/)
    expect(checkQuantizeJob(job({ threads: 0 }))).toMatch(/Threads/)
    expect(checkQuantizeJob(job({ baseName: 'nul' }))).toMatch(/not usable/)
  })
})

describe('progress lines', () => {
  it('reads each tool\'s progress', () => {
    expect(quantizeLineProgress('[  73/ 291]              blk.7.ffn_up.weight - [ 4096, 14336,     1,     1], type =    f16, converting to q4_K')).toBeCloseTo(73 / 291)
    expect(quantizeLineProgress('llama_model_quantize_impl: model size')).toBeNull()
    expect(convertLineProgress('Writing:  45%|████▌     | 7.2G/16.0G [00:30<00:37]')).toBe(0.45)
    let r = imatrixLineProgress('compute_imatrix: computing over 40 chunks with batch_size 512', null)
    expect(r).toEqual({ total: 40, fraction: 0 })
    r = imatrixLineProgress('[1]6.1234,[2]5.9876,[10]5.5,', r.total)
    expect(r.fraction).toBe(0.25)
  })
})

describe('tool arguments', () => {
  it('builds llama-quantize and llama-imatrix command lines', () => {
    expect(
      buildQuantizeArgs({ input: 'in.gguf', output: 'out.gguf', type: 'Q4_K_M', imatrix: 'im.gguf', outputTensorType: 'q8_0', embeddingType: '', allowRequantize: true, keepSplit: true, threads: 8 })
    ).toEqual(['--imatrix', 'im.gguf', '--allow-requantize', '--output-tensor-type', 'q8_0', '--keep-split', 'in.gguf', 'out.gguf', 'Q4_K_M', '8'])
    expect(buildQuantizeArgs({ input: 'a', output: 'b', type: 'Q8_0', imatrix: null, outputTensorType: '', embeddingType: '', allowRequantize: false, keepSplit: false, threads: null })).toEqual(['a', 'b', 'Q8_0'])
    expect(buildImatrixArgs({ model: 'm', calibration: 'c.txt', output: 'o', gpuLayers: 0, chunks: 20, threads: null })).toEqual(['-m', 'm', '-f', 'c.txt', '-o', 'o', '-ngl', '0', '--chunks', '20'])
  })

  it('finds the tools next to llama-server and the converter above it', () => {
    const ext = process.platform === 'win32' ? '.exe' : ''
    const exe = join('/x', 'llama.cpp', 'build', 'bin', `llama-server${ext}`)
    const have = new Set([join('/x', 'llama.cpp', 'build', 'bin', `llama-quantize${ext}`), join('/x', 'llama.cpp', 'convert_hf_to_gguf.py')])
    expect(findSiblingTool(exe, 'llama-quantize', (p) => have.has(p))).toBe(join('/x', 'llama.cpp', 'build', 'bin', `llama-quantize${ext}`))
    expect(findSiblingTool(exe, 'llama-imatrix', (p) => have.has(p))).toBeNull()
    expect(findHfConverter(exe, (p) => have.has(p))).toBe(join('/x', 'llama.cpp', 'convert_hf_to_gguf.py'))
  })
})

describe('the quantize service', () => {
  let root: string
  let models: string
  let tools: string
  let events: QuantizeProgress[]
  let logs: string[]
  let written: number

  // Fake llama-quantize: prints progress, then writes the output (args: [...options] input output type).
  const FAKE_QUANTIZE = `
const a = process.argv.slice(2)
const i = a.findIndex((x) => x.endsWith('.gguf') && !a[a.indexOf(x) - 1]?.startsWith('--imatrix'))
const [input, output, type] = a.slice(i, i + 3)
if (process.env.FAIL_TYPE === type) { console.error('error: unsupported type ' + type); process.exit(3) }
for (let n = 1; n <= 3; n++) console.log('[ ' + n + '/ 3] blk.' + n + '.weight - converting to ' + type)
if (process.env.HANG) setTimeout(() => {}, 60000)
else require('fs').writeFileSync(output, 'GGUF ' + type + ' from ' + require('path').basename(input) + ' args ' + a.join(' '))
`
  const FAKE_IMATRIX = `
const a = process.argv.slice(2)
console.log('compute_imatrix: computing over 2 chunks with batch_size 512')
console.log('[1]5.1,[2]4.9,')
require('fs').writeFileSync(a[a.indexOf('-o') + 1], 'IMATRIX')
`

  const entry = (path: string, quantization = 'BF16', size = 1000): ModelEntry =>
    ({ id: path.split(/[\\/]/).pop()!, name: 'M', folder: '', path, files: [path], sizeBytes: size, info: { architecture: 'llama', quantization, hasChatTemplate: true }, modifiedAt: 0 }) as ModelEntry

  const service = (list: ModelEntry[], over: Partial<QuantizeDeps> = {}): QuantizeService =>
    new QuantizeService({
      resolveExe: async () => join(tools, 'llama-server'),
      findPython: async () => null,
      models: () => list,
      modelsDir: () => models,
      onProgress: (p) => events.push(p),
      onLog: (l) => logs.push(l),
      onWritten: () => written++,
      freeBytes: async () => null,
      findTool: (_exe, name) => (name === 'llama-quantize' ? join(tools, 'quantize.cjs') : name === 'llama-imatrix' ? join(tools, 'imatrix.cjs') : null),
      findConverter: () => null,
      spawnProcess: (cmd, args, cwd) => spawn(process.execPath, [cmd, ...args], { cwd, env: process.env, stdio: ['ignore', 'pipe', 'pipe'] }),
      ...over
    })

  const finished = async (): Promise<QuantizeProgress> => {
    for (let i = 0; i < 400; i++) {
      const last = events[events.length - 1]
      if (last && last.state !== 'running') return last
      await new Promise((r) => setTimeout(r, 25))
    }
    throw new Error('the job did not end')
  }

  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), 'rulz-quant-'))
    models = join(root, 'models')
    tools = join(root, 'tools')
    mkdirSync(models)
    mkdirSync(tools)
    writeFileSync(join(tools, 'quantize.cjs'), FAKE_QUANTIZE)
    writeFileSync(join(tools, 'imatrix.cjs'), FAKE_IMATRIX)
    writeFileSync(join(models, 'Llama-8B-BF16.gguf'), 'source')
    events = []
    logs = []
    written = 0
    delete process.env.FAIL_TYPE
    delete process.env.HANG
  })
  afterEach(() => {
    delete process.env.FAIL_TYPE
    delete process.env.HANG
    rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 })
  })

  it('makes each type next to the source and leaves no work folder', async () => {
    const svc = service([entry(join(models, 'Llama-8B-BF16.gguf'))])
    const r = await svc.start(job({ source: { kind: 'gguf', modelId: 'Llama-8B-BF16.gguf' }, types: ['Q8_0', 'Q4_K_M'], outputTensorType: 'q8_0' }))
    expect(r.ok).toBe(true)
    const end = await finished()
    expect(end).toMatchObject({ state: 'done', total: 2, index: 2 })
    expect(end.outputs.map((p) => p.split(/[\\/]/).pop())).toEqual(['Llama-8B-Q8_0.gguf', 'Llama-8B-Q4_K_M.gguf'])
    expect(readdirSync(models).sort()).toEqual(['Llama-8B-BF16.gguf', 'Llama-8B-Q4_K_M.gguf', 'Llama-8B-Q8_0.gguf'])
    expect(written).toBe(2)
    expect(events.some((e) => e.fraction !== null && e.fraction > 0 && e.fraction < 1)).toBe(true)
    expect(logs.some((l) => l.includes('--output-tensor-type q8_0'))).toBe(true)
    // BF16 is not requantizing.
    expect(logs.some((l) => l.includes('--allow-requantize'))).toBe(false)
  })

  it('makes an importance matrix first, uses it, and keeps it', async () => {
    writeFileSync(join(root, 'cal.txt'), 'text')
    const svc = service([entry(join(models, 'Llama-8B-BF16.gguf'))])
    await svc.start(job({ source: { kind: 'gguf', modelId: 'Llama-8B-BF16.gguf' }, types: ['IQ2_M'], imatrix: { kind: 'make', calibration: join(root, 'cal.txt'), gpuLayers: 0, chunks: null } }))
    const end = await finished()
    expect(end.state).toBe('done')
    expect(end.total).toBe(2)
    expect(readdirSync(models).sort()).toEqual(['Llama-8B-BF16.gguf', 'Llama-8B-IQ2_M.gguf', 'Llama-8B.imatrix.gguf'])
    expect(logs.some((l) => /--imatrix \S+Llama-8B\.imatrix\.gguf/.test(l))).toBe(true)
    expect(logs.some((l) => l.includes('-ngl 0'))).toBe(true)
  })

  it('refuses to replace a file, an unknown model, and a second job', async () => {
    writeFileSync(join(models, 'Llama-8B-Q4_K_M.gguf'), 'mine')
    const svc = service([entry(join(models, 'Llama-8B-BF16.gguf'))])
    expect(await svc.start(job({ source: { kind: 'gguf', modelId: 'Llama-8B-BF16.gguf' } }))).toMatchObject({ ok: false, error: expect.stringContaining('already exists') })
    expect(await svc.start(job({ source: { kind: 'gguf', modelId: 'nope.gguf' } }))).toMatchObject({ ok: false, error: expect.stringContaining('not in the library') })
    process.env.HANG = '1'
    expect((await svc.start(job({ source: { kind: 'gguf', modelId: 'Llama-8B-BF16.gguf' }, types: ['Q8_0'] }))).ok).toBe(true)
    expect(await svc.start(job({ source: { kind: 'gguf', modelId: 'Llama-8B-BF16.gguf' }, types: ['Q6_K'] }))).toMatchObject({ ok: false, error: expect.stringContaining('already running') })
    svc.stop()
    expect((await finished()).state).toBe('cancelled')
    expect(readdirSync(models).sort()).toEqual(['Llama-8B-BF16.gguf', 'Llama-8B-Q4_K_M.gguf'])
  })

  it('reports a failing type with the tool\'s message and keeps the files made before it', async () => {
    process.env.FAIL_TYPE = 'Q4_K_M'
    const svc = service([entry(join(models, 'Llama-8B-BF16.gguf'))])
    await svc.start(job({ source: { kind: 'gguf', modelId: 'Llama-8B-BF16.gguf' }, types: ['Q8_0', 'Q4_K_M'] }))
    const end = await finished()
    expect(end.state).toBe('failed')
    expect(end.error).toContain('unsupported type Q4_K_M')
    expect(readdirSync(models).sort()).toEqual(['Llama-8B-BF16.gguf', 'Llama-8B-Q8_0.gguf'])
  })

  it('allows requantizing a Q8_0 source and warns about a low-bit one', async () => {
    writeFileSync(join(models, 'X-Q8_0.gguf'), 's')
    writeFileSync(join(models, 'Y-Q4_K_M.gguf'), 's')
    const svc = service([entry(join(models, 'X-Q8_0.gguf'), 'Q8_0'), entry(join(models, 'Y-Q4_K_M.gguf'), 'Q4_K_M')])
    await svc.start(job({ source: { kind: 'gguf', modelId: 'X-Q8_0.gguf' }, types: ['Q4_K_S'] }))
    await finished()
    expect(logs.some((l) => l.includes('--allow-requantize'))).toBe(true)
    events = []
    await svc.start(job({ source: { kind: 'gguf', modelId: 'Y-Q4_K_M.gguf' }, types: ['Q3_K_M'] }))
    await finished()
    expect(logs.some((l) => l.startsWith('Note: M is already Q4_K_M'))).toBe(true)
  })

  it('checks free space and the tools before it starts', async () => {
    const list = [entry(join(models, 'Llama-8B-BF16.gguf'), 'BF16', 16e9)]
    expect(await service(list, { freeBytes: async () => 1e9 }).start(job({ source: { kind: 'gguf', modelId: 'Llama-8B-BF16.gguf' } }))).toMatchObject({ ok: false, error: expect.stringContaining('Not enough free space') })
    const none = service(list, { findTool: () => null })
    expect((await none.status()).error).toContain('llama-quantize')
    expect((await none.start(job({ source: { kind: 'gguf', modelId: 'Llama-8B-BF16.gguf' } }))).ok).toBe(false)
    const hf = await service(list).start(job({ source: { kind: 'hf', folder: root, convertType: 'bf16', keepConverted: false } }))
    expect(hf).toMatchObject({ ok: false, error: expect.stringContaining('convert_hf_to_gguf.py') })
    expect(existsSync(join(models, '.rulz-quantize'))).toBe(false)
  })
})
