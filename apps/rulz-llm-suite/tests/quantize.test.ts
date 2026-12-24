// Quantize your own models (0.79.0): names, sizes, job checks, progress parsing, tool arguments, and the service run
// against fake llama.cpp tools (small Node scripts). No real model and no GPU.
// The quality measurement is read from what the real llama-perplexity printed for a 260K-parameter model and two
// quantized copies of it (tests/fixtures/quality, captured from the tool itself; the failures are real runs too).
import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  baseFileBytes,
  baseLineProgress,
  checkMeasureChoice,
  compareLineProgress,
  formatKld,
  measureBaseBytes,
  parseKldOutput,
  perplexityFailure,
  qualityLine,
  sameFilePath,
  type QualityMeasurement
} from '../src/shared/quality'
import { buildPerplexityBaseArgs, buildPerplexityCompareArgs, measureQuality, readBaseHeader } from '../src/main/models/quality'
import { QualityStore } from '../src/main/models/qualityStore'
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
import { buildImatrixArgs, buildQuantizeArgs, findHfConverter, findSiblingTool, QuantizeService, type QuantizeDeps, type QuantizeEnded } from '../src/main/models/quantize'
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

const FIXTURES = join(__dirname, 'fixtures', 'quality')
const fixture = (name: string): string => readFileSync(join(FIXTURES, name), 'utf8')

/** A base file as llama-perplexity writes it: header, the tokens of every chunk, then the saved probabilities. */
function baseFile(chunks: number, vocab = 6, complete = true): Buffer {
  const head = Buffer.alloc(20)
  head.write('_logits_', 'latin1')
  head.writeInt32LE(512, 8)
  head.writeInt32LE(vocab, 12)
  head.writeInt32LE(chunks, 16)
  return Buffer.concat([head, Buffer.alloc((complete ? baseFileBytes(vocab, chunks) : 20 + chunks * 512 * 4) - 20)])
}

describe('quality measurement: the tool\'s arguments and output', () => {
  it('builds the two llama-perplexity command lines', () => {
    expect(buildPerplexityBaseArgs({ model: 'F16.gguf', text: 'wiki.test.raw', base: 'b.kld', chunks: 16, gpuLayers: null, threads: null })).toEqual([
      '-m', 'F16.gguf', '-f', 'wiki.test.raw', '--kl-divergence-base', 'b.kld', '--chunks', '16'
    ]) // prettier-ignore
    expect(buildPerplexityBaseArgs({ model: 'm', text: 't', base: 'b', chunks: 8, gpuLayers: 0, threads: 6 })).toEqual(['-m', 'm', '-f', 't', '--kl-divergence-base', 'b', '--chunks', '8', '-ngl', '0', '-t', '6'])
    // The tokens come from the base file: no text and no chunk count.
    expect(buildPerplexityCompareArgs({ model: 'Q4.gguf', base: 'b.kld', gpuLayers: null, threads: null })).toEqual(['-m', 'Q4.gguf', '--kl-divergence-base', 'b.kld', '--kl-divergence'])
    expect(buildPerplexityCompareArgs({ model: 'q', base: 'b', gpuLayers: 99, threads: 2 })).toEqual(['-m', 'q', '--kl-divergence-base', 'b', '--kl-divergence', '-ngl', '99', '-t', '2'])
  })

  it('reads the statistics the real tool printed', () => {
    const q4 = parseKldOutput(fixture('kld-Q4_K_M.txt'), 16)
    expect(q4).toEqual({
      ok: true,
      numbers: {
        meanKld: 0.062219,
        meanKldUncertainty: 0.001535,
        sameTopPercent: 82.377,
        sameTopUncertainty: 0.597,
        pplRatio: 1.047391,
        pplRatioUncertainty: 0.009945,
        kld999: 0.820961,
        maxKld: 2.582461,
        ppl: 102.77176,
        pplBase: 98.121721,
        meanDeltaP: -0.249,
        rmsDeltaP: 5.047,
        chunks: 16
      }
    })
    const q8 = parseKldOutput(fixture('kld-Q8_0.txt'), 16)
    expect(q8.ok && q8.numbers).toMatchObject({ meanKld: 0.001934, meanKldUncertainty: 0.000041, sameTopPercent: 96.593, pplRatio: 1.033987, kld999: 0.024094, chunks: 16 })
    // Windows line ends, and "±" / "Δ" broken into bytes by a pipe.
    const mangled = fixture('kld-Q4_K_M.txt').replace(/\r?\n/g, '\r\n').replace(/±/g, '\ufffd\ufffd').replace(/Δ/g, '\ufffd\ufffd')
    expect(parseKldOutput(mangled, 16)).toEqual(q4)
  })

  it('reports a run that gave up, in the tool\'s own words', () => {
    // The base file was cut short: the tool stops in the middle of the table and still exits with code 0.
    expect(parseKldOutput(fixture('kld-cut-base.txt'), 16)).toEqual({ ok: false, error: 'failed reading log-probs for chunk 7', cut: false })
    expect(parseKldOutput(fixture('kld-not-a-base-file.txt'), 16)).toMatchObject({ ok: false, error: expect.stringContaining('does not look like a file containing log-probabilities'), cut: false })
    expect(perplexityFailure(fixture('base-short-text.txt'))).toBe('you need at least 1024 tokens to evaluate perplexity with a context of 512; the data file you provided tokenizes to only 956 tokens')
    expect(perplexityFailure(fixture('base.txt'))).toBeNull()
    expect(perplexityFailure(fixture('kld-Q4_K_M.txt'))).toBeNull()
    // The same messages without the timestamp and level a build may leave out.
    expect(perplexityFailure('kl_divergence: failed to open base.kld')).toBe('failed to open base.kld')
    // Statistics after a vocabulary mismatch mean nothing, though the tool prints them.
    expect(parseKldOutput(`kl_divergence: inconsistent vocabulary (512 vs 32000)\n${fixture('kld-Q4_K_M.txt')}`, 16)).toEqual({ ok: false, error: 'inconsistent vocabulary (512 vs 32000)', cut: false })
    expect(parseKldOutput(fixture('kld-Q4_K_M.txt').replace(/0\.062219/, 'nan'), 16)).toMatchObject({ ok: false, cut: false })
    expect(parseKldOutput('', 16)).toMatchObject({ ok: false, cut: true })
  })

  it('takes the main numbers from the last table row when the end of the output is lost', () => {
    // A real run whose last lines never arrived (llama.cpp's log thread at exit): "Same top p" is missing.
    const lost = fixture('kld-lost-tail.txt')
    expect(lost).not.toContain('Same top p:')
    const r = parseKldOutput(lost, 16)
    expect(r.ok && r.numbers).toMatchObject({ meanKld: 0.062219, kld999: 0.820961, pplRatio: 1.047391, sameTopPercent: 82.377, sameTopUncertainty: 0.597, chunks: 16 })
    expect(r.ok && r.numbers.rmsDeltaP).toBeUndefined()
    // Everything after the table lost: all three from the row of chunk 16.
    const table = fixture('kld-Q4_K_M.txt').split('====== Perplexity statistics')[0]
    const fromRow = parseKldOutput(table, 16)
    expect(fromRow.ok && fromRow.numbers).toMatchObject({ meanKld: 0.06222, meanKldUncertainty: 0.00154, sameTopPercent: 82.377, chunks: 16 })
    expect(fromRow.ok && fromRow.numbers.pplRatio).toBeCloseTo(Math.exp(0.0463), 6)
    expect(fromRow.ok && fromRow.numbers.kld999).toBeUndefined()
    // The table itself cut: not the whole text, so no numbers, and worth one more run.
    const half = table.split(/\r?\n/).filter((l) => !/^\s*1[0-6]\s/.test(l)).join('\n')
    expect(parseKldOutput(half, 16)).toEqual({ ok: false, error: 'llama-perplexity ended after chunk 9 of 16 without printing its statistics.', cut: true })
  })

  it('reads the progress of both runs', () => {
    let r = baseLineProgress('0.00.506.570 I perplexity: calculating perplexity over 16 chunks, n_ctx=512, batch_size=2048, n_seq=4', null)
    expect(r).toEqual({ total: 16, fraction: 0 })
    r = baseLineProgress('[1]129.6655,[2]105.4731,[3]109.8622,[4]101.3683,', r.total)
    expect(r.fraction).toBe(0.25)
    r = compareLineProgress('0.00.013.524 I kl_divergence: computing over 16 chunks, n_ctx=512, batch_size=2048, n_seq=4', null)
    expect(r).toEqual({ total: 16, fraction: 0 })
    expect(compareLineProgress('   8     116.5067 ±    9.1958       0.06451 ±    0.01483       0.06011 ±    0.00188     4.409 ±  0.254 %    82.059 ±  0.850 %', 16).fraction).toBe(0.5)
    expect(compareLineProgress('99.9%   KLD:   0.820961', 16).fraction).toBeNull()
    expect(compareLineProgress('chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p', 16).fraction).toBeNull()
  })

  it('knows how large the temporary file gets', () => {
    // The file the real tool wrote for 16 chunks of a 512-token vocabulary was 4,243,348 bytes.
    expect(baseFileBytes(512, 16)).toBe(4243348)
    expect(measureBaseBytes(128256, 16)).toBe(20 + 16 * 512 * 4 + 16 * 255 * 128260 * 2)
    // No vocabulary size in the file: room for the largest common one.
    expect(measureBaseBytes(undefined, 16)).toBe(baseFileBytes(262144, 16))
    expect(measureBaseBytes(undefined, 32)).toBeGreaterThan(3.9 * 1024 ** 3)
  })

  it('checks the choice and writes the numbers plainly', () => {
    expect(checkMeasureChoice({ text: 'wiki.test.raw', chunks: 16, gpuLayers: null })).toBeNull()
    expect(checkMeasureChoice({ text: ' ', chunks: 16, gpuLayers: null })).toMatch(/text file/)
    expect(checkMeasureChoice({ text: 't', chunks: 5, gpuLayers: null })).toMatch(/8, 16, 32/)
    expect(checkMeasureChoice({ text: 't', chunks: 8, gpuLayers: -1 })).toMatch(/GPU layers/)
    expect(checkQuantizeJob(job({ measure: { text: '', chunks: 16, gpuLayers: null } }))).toMatch(/text file/)
    expect(checkQuantizeJob(job({ measure: { text: 't.txt', chunks: 16, gpuLayers: 0 } }))).toBeNull()
    expect(checkQuantizeJob(job({ measure: null }))).toBeNull()
    expect(sameFilePath('C:\\texts\\Wiki.txt', 'c:/texts/wiki.txt')).toBe(true)
    expect(sameFilePath('a.txt', 'b.txt')).toBe(false)
    expect(sameFilePath('', '')).toBe(false)
    expect(formatKld(0.062219)).toBe('0.062')
    expect(formatKld(0.001934)).toBe('0.00193')
    expect(formatKld(0.00000312)).toBe('3.1e-6')
    const q8 = parseKldOutput(fixture('kld-Q8_0.txt'), 16)
    if (!q8.ok) throw new Error(q8.error)
    expect(qualityLine({ path: 'x', sizeBytes: 1, mtimeMs: 1, numbers: q8.numbers, referenceName: 'stories260K-F32.gguf', textName: 'wiki.test.raw', measuredAt: 0 })).toBe(
      'KLD 0.00193 · same top token 96.6% · measured against stories260K-F32.gguf'
    )
  })
})

describe('quality measurement: the function', () => {
  let dir: string
  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), 'rulz-quality-'))
  })
  afterEach(() => rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }))

  const request = (candidates: string[]) => ({ reference: 'F32.gguf', candidates, text: 'wiki.test.raw', options: { chunks: 16, gpuLayers: 0, threads: null }, tempDir: dir })
  const kld = (): string[] => readdirSync(dir).filter((f) => f.endsWith('.kld'))
  /** Stands in for the tool: the first run writes the base file, the others print what the real tool printed. */
  const tool = (over: { base?: (path: string) => void; compare?: (model: string, call: number) => string } = {}) => {
    const calls: string[][] = []
    const seen: boolean[] = []
    const run = async (args: string[], progressOf: (line: string) => number | null): Promise<void> => {
      calls.push(args)
      const base = args[args.indexOf('--kl-divergence-base') + 1]
      if (!args.includes('--kl-divergence')) return (over.base ?? ((p) => writeFileSync(p, baseFile(16))))(base)
      seen.push(existsSync(base))
      const model = args[args.indexOf('-m') + 1]
      const text = over.compare ? over.compare(model, calls.length) : fixture(model.includes('Q8_0') ? 'kld-Q8_0.txt' : 'kld-Q4_K_M.txt')
      for (const line of text.split(/\r?\n/)) progressOf(line)
    }
    return { run, calls, seen }
  }

  it('runs the reference once, then each candidate, and deletes the base file', async () => {
    const t = tool()
    const steps: string[] = []
    const got: string[] = []
    const out = await measureQuality(request(['a-Q8_0.gguf', 'a-Q4_K_M.gguf']), { run: t.run, onStep: (s) => steps.push(s.kind === 'base' ? 'base' : `compare ${s.index} ${s.file}`), onResult: (f) => void got.push(f) })
    expect(t.calls.map((c) => c.slice(0, 2).join(' '))).toEqual(['-m F32.gguf', '-m a-Q8_0.gguf', '-m a-Q4_K_M.gguf'])
    expect(t.calls[0]).toEqual(['-m', 'F32.gguf', '-f', 'wiki.test.raw', '--kl-divergence-base', expect.stringMatching(/quality-base-[0-9a-f]{8}\.kld$/), '--chunks', '16', '-ngl', '0'])
    expect(t.calls[1][3]).toBe(t.calls[0][5])
    expect(steps).toEqual(['base', 'compare 0 a-Q8_0.gguf', 'compare 1 a-Q4_K_M.gguf'])
    // The base file was there while the candidates ran.
    expect(t.seen).toEqual([true, true])
    expect(out.failures).toEqual([])
    expect(out.results.map((r) => [r.file, r.numbers.meanKld, r.numbers.sameTopPercent])).toEqual([
      ['a-Q8_0.gguf', 0.001934, 96.593],
      ['a-Q4_K_M.gguf', 0.062219, 82.377]
    ])
    expect(got).toEqual(['a-Q8_0.gguf', 'a-Q4_K_M.gguf'])
    expect(kld()).toEqual([])
  })

  it('deletes the base file when the first run fails, and says why', async () => {
    // The real tool with a text of 956 tokens: 12 bytes written, two error lines, exit code 0.
    const short = tool({
      base: (p) => {
        writeFileSync(p, baseFile(16).subarray(0, 12))
      }
    })
    const run = async (args: string[], progressOf: (line: string) => number | null): Promise<void> => {
      await short.run(args, progressOf)
      for (const line of fixture('base-short-text.txt').split(/\r?\n/)) progressOf(line)
    }
    await expect(measureQuality(request(['a-Q8_0.gguf']), { run })).rejects.toThrow('The text file is too short to measure on: llama-perplexity needs at least 1,024 tokens and it has 956.')
    expect(short.calls).toHaveLength(1)
    expect(kld()).toEqual([])
    // The tool could not start at all, after leaving half a file.
    const dead = tool({
      base: (p) => {
        writeFileSync(p, baseFile(16, 6, false))
        throw new Error('llama-perplexity failed (exit code 1): unable to load model')
      }
    })
    await expect(measureQuality(request(['a-Q8_0.gguf']), { run: dead.run })).rejects.toThrow('unable to load model')
    expect(kld()).toEqual([])
    // Exit code 0, a file that stops early and nothing said: not taken for a finished run.
    const quiet = tool({ base: (p) => writeFileSync(p, baseFile(16, 6, false)) })
    await expect(measureQuality(request(['a-Q8_0.gguf']), { run: quiet.run })).rejects.toThrow(/ended without saving the source's probabilities/)
    expect(quiet.calls).toHaveLength(1)
    expect(kld()).toEqual([])
  })

  it('keeps the numbers of the other files when one candidate fails', async () => {
    const t = tool({
      compare: (model) => {
        if (model.includes('Q8_0')) throw new Error('llama-perplexity failed (exit code 1): unable to load model')
        return fixture('kld-Q4_K_M.txt')
      }
    })
    const out = await measureQuality(request(['a-Q8_0.gguf', 'a-Q4_K_M.gguf']), { run: t.run, stopped: () => false })
    expect(out.failures).toEqual([{ file: 'a-Q8_0.gguf', error: 'llama-perplexity failed (exit code 1): unable to load model' }])
    expect(out.results.map((r) => r.file)).toEqual(['a-Q4_K_M.gguf'])
    expect(kld()).toEqual([])
  })

  it('runs a candidate once more when the tool\'s output was cut, and only once', async () => {
    const half = fixture('kld-Q4_K_M.txt').split(/\r?\n/).slice(0, 18).join('\n')
    const once = tool({ compare: (_m, call) => (call === 2 ? half : fixture('kld-Q4_K_M.txt')) })
    const out = await measureQuality(request(['a-Q4_K_M.gguf']), { run: once.run })
    expect(once.calls).toHaveLength(3)
    expect(out.results[0].numbers.meanKld).toBe(0.062219)
    const always = tool({ compare: () => half })
    const bad = await measureQuality(request(['a-Q4_K_M.gguf']), { run: always.run })
    expect(always.calls).toHaveLength(3)
    expect(bad).toEqual({ results: [], failures: [{ file: 'a-Q4_K_M.gguf', error: expect.stringMatching(/ended after chunk \d+ of 16 without printing its statistics/) }] })
    // A failure the tool explained is not run again.
    const cut = tool({ compare: () => fixture('kld-cut-base.txt') })
    expect((await measureQuality(request(['a-Q4_K_M.gguf']), { run: cut.run })).failures[0].error).toBe('failed reading log-probs for chunk 7')
    expect(cut.calls).toHaveLength(2)
    expect(kld()).toEqual([])
  })

  it('stops at once when the job is stopped, and deletes the base file', async () => {
    let stopped = false
    const t = tool({
      compare: () => {
        stopped = true
        throw new Error('stopped')
      }
    })
    await expect(measureQuality(request(['a-Q8_0.gguf', 'a-Q4_K_M.gguf']), { run: t.run, stopped: () => stopped })).rejects.toThrow('stopped')
    expect(t.calls).toHaveLength(2)
    expect(kld()).toEqual([])
  })

  it('tells a finished base file from a cut one', async () => {
    const p = join(dir, 'b.kld')
    writeFileSync(p, baseFile(16))
    expect(await readBaseHeader(p)).toEqual({ ctx: 512, vocab: 6, chunks: 16, complete: true })
    writeFileSync(p, baseFile(16).subarray(0, 5000))
    expect(await readBaseHeader(p)).toEqual({ ctx: 512, vocab: 6, chunks: 16, complete: false })
    writeFileSync(p, 'not a base file at all, though long enough to hold a header')
    expect(await readBaseHeader(p)).toBeNull()
    expect(await readBaseHeader(join(dir, 'none.kld'))).toBeNull()
  })
})

describe('quality measurement: the saved numbers', () => {
  let dir: string
  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), 'rulz-quality-store-'))
  })
  afterEach(() => rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }))

  const measured = (path: string): QualityMeasurement => {
    const parsed = parseKldOutput(fixture('kld-Q4_K_M.txt'), 16)
    if (!parsed.ok) throw new Error(parsed.error)
    const s = statSync(path)
    return { path, sizeBytes: s.size, mtimeMs: s.mtimeMs, numbers: parsed.numbers, referenceName: 'Llama-8B-BF16.gguf', referenceQuantization: 'BF16', textName: 'wiki.test.raw', measuredAt: 1 }
  }

  it('finds a file\'s numbers again, also after a restart, and ignores them once the file changed', async () => {
    const file = join(dir, 'Llama-8B-Q4_K_M.gguf')
    const other = join(dir, 'Llama-8B-Q8_0.gguf')
    writeFileSync(file, 'GGUF quantized')
    writeFileSync(other, 'GGUF other')
    const json = join(dir, 'quality-measurements.json')
    const store = new QualityStore(json)
    expect(await store.get(file)).toBeNull()
    const m = measured(file)
    await store.save(m)
    expect(await store.get(file)).toEqual(m)
    expect(await store.get(other)).toBeNull()
    // Read back from disk by a new store.
    expect(await new QualityStore(json).get(file)).toEqual(m)
    // The same size, another modified time: a file replaced by one of equal length.
    const later = new Date(statSync(file).mtimeMs + 5000)
    utimesSync(file, later, later)
    expect(await store.get(file)).toBeNull()
    // Measured again, then its size changes.
    const again = measured(file)
    await store.save(again)
    expect(await new QualityStore(json).get(file)).toEqual(again)
    writeFileSync(file, 'GGUF quantized, but another file now')
    const same = new Date(again.mtimeMs)
    utimesSync(file, same, same)
    expect(statSync(file).size).not.toBe(again.sizeBytes)
    expect(await store.get(file)).toBeNull()
    // Gone.
    rmSync(file)
    expect(await store.get(file)).toBeNull()
  })

  it('drops entries that are not measurements and survives a broken file', async () => {
    const file = join(dir, 'a.gguf')
    writeFileSync(file, 'x')
    const json = join(dir, 'quality-measurements.json')
    const good = measured(file)
    writeFileSync(json, JSON.stringify({ version: 1, files: { a: good, b: { path: 'b', numbers: { meanKld: 'low' } }, c: 7 } }))
    const store = new QualityStore(json)
    expect(await store.get(file)).toEqual(good)
    expect(await store.get('b')).toBeNull()
    writeFileSync(json, '{ not json')
    const broken = new QualityStore(json)
    expect(await broken.get(file)).toBeNull()
    await broken.save(good)
    expect(await new QualityStore(json).get(file)).toEqual(good)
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
  // Fake llama-perplexity. Without --kl-divergence it writes a base file the way the real tool lays it out; with it,
  // it prints what the real tool printed for the Q8_0 or the Q4_K_M copy of the test model (PPL_FIXTURES).
  const FAKE_PERPLEXITY = `
const fs = require('fs'), path = require('path')
const a = process.argv.slice(2)
const opt = (k) => (a.includes(k) ? a[a.indexOf(k) + 1] : null)
const base = opt('--kl-divergence-base'), model = path.basename(opt('-m'))
const CTX = 512, VOCAB = 6
if (!a.includes('--kl-divergence')) {
  const chunks = Number(opt('--chunks'))
  console.error('0.00.018.942 I perplexity: saving all logits to ' + base)
  if (process.env.PPL_SHORT_TEXT) {
    fs.writeFileSync(base, Buffer.concat([Buffer.from('_logits_'), Buffer.alloc(4)]))
    console.error('0.00.015.152 E perplexity: you need at least 1024 tokens to evaluate perplexity with a context of 512')
    console.error('0.00.015.152 E perplexity: the data file you provided tokenizes to only 956 tokens')
    process.exit(0)
  }
  const head = Buffer.alloc(20)
  head.write('_logits_', 'latin1'); head.writeInt32LE(CTX, 8); head.writeInt32LE(VOCAB, 12); head.writeInt32LE(chunks, 16)
  const hang = process.env.PPL_HANG === 'base'
  fs.writeFileSync(base, Buffer.concat([head, Buffer.alloc(chunks * CTX * 4 + (hang ? 0 : chunks * 255 * 10 * 2))]))
  console.error('0.00.506.570 I perplexity: calculating perplexity over ' + chunks + ' chunks, n_ctx=512, batch_size=2048, n_seq=4')
  if (hang) setTimeout(() => {}, 60000)
  else {
    console.log(Array.from({ length: chunks }, (_, i) => '[' + (i + 1) + ']101.5092,').join(''))
    console.error('0.00.955.130 I Final estimate: PPL = 101.5092 +/- 5.66970')
  }
} else {
  if (!fs.existsSync(base)) { console.error('0.00.018.463 E kl_divergence: failed to open ' + base); process.exit(0) }
  if (process.env.PPL_FAIL_FILE && model.includes(process.env.PPL_FAIL_FILE)) { console.error('0.00.002.462 E llama_perplexity: unable to load model'); process.exit(1) }
  const text = fs.readFileSync(path.join(process.env.PPL_FIXTURES, model.includes('Q8_0') ? 'kld-Q8_0.txt' : 'kld-Q4_K_M.txt'), 'utf8')
  if (process.env.PPL_HANG === 'compare') { process.stdout.write(text.split('====== Perplexity')[0].split('\\n').slice(0, 16).join('\\n') + '\\n'); setTimeout(() => {}, 60000) }
  else process.stdout.write(text)
}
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
    writeFileSync(join(tools, 'perplexity.cjs'), FAKE_PERPLEXITY)
    writeFileSync(join(root, 'wiki.test.raw'), 'ordinary prose')
    process.env.PPL_FIXTURES = FIXTURES
    for (const k of ['PPL_SHORT_TEXT', 'PPL_HANG', 'PPL_FAIL_FILE']) delete process.env[k]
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
    for (const k of ['PPL_FIXTURES', 'PPL_SHORT_TEXT', 'PPL_HANG', 'PPL_FAIL_FILE']) delete process.env[k]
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

  describe('measuring quality afterwards', () => {
    const withPerplexity: Partial<QuantizeDeps> = {
      findTool: (_exe, name) => (name === 'llama-quantize' ? join(tools, 'quantize.cjs') : name === 'llama-imatrix' ? join(tools, 'imatrix.cjs') : name === 'llama-perplexity' ? join(tools, 'perplexity.cjs') : null)
    }
    const measuring = (over: Partial<QuantizeJob> = {}): QuantizeJob =>
      job({ source: { kind: 'gguf', modelId: 'Llama-8B-BF16.gguf' }, types: ['Q8_0', 'Q4_K_M'], measure: { text: join(root, 'wiki.test.raw'), chunks: 16, gpuLayers: 0 }, ...over })
    /** Where the fake tool said it writes the base file (the real tool logs the same line). */
    const basePath = (): string | undefined => logs.map((l) => l.match(/saving all logits to (.+\.kld)$/)?.[1]).find(Boolean)
    /** Every file under the test's folder that is a base file or sits in a work folder. */
    const leftovers = (): string[] => (readdirSync(root, { recursive: true }) as string[]).filter((f) => /\.kld$|\.rulz-quantize-/.test(f))
    /** Waits until a tool printed a line like this, so it is surely running. */
    const printed = async (line: RegExp): Promise<void> => {
      for (let i = 0; i < 400; i++) {
        if (logs.some((l) => line.test(l))) return
        await new Promise((r) => setTimeout(r, 25))
      }
      throw new Error(`no tool printed ${line}`)
    }

    it('is off when llama-perplexity is not there, and Quantize works as before', async () => {
      const svc = service([entry(join(models, 'Llama-8B-BF16.gguf'))])
      const status = await svc.status()
      expect(status).toMatchObject({ quantize: join(tools, 'quantize.cjs'), perplexity: null })
      // Not an error of Quantize: the dialog only greys the option out.
      expect(status.error).toBeUndefined()
      expect(await svc.start(measuring())).toEqual({ ok: false, error: expect.stringMatching(/llama-perplexity.* is not next to llama-server.*build the llama-perplexity target/) })
      expect(readdirSync(models)).toEqual(['Llama-8B-BF16.gguf'])
      expect((await svc.start(measuring({ measure: null }))).ok).toBe(true)
      const end = await finished()
      expect(end).toMatchObject({ state: 'done', total: 2, index: 2 })
      expect(end.measure).toBeUndefined()
      expect(logs.some((l) => l.includes('perplexity'))).toBe(false)
      expect((await service([], withPerplexity).status()).perplexity).toBe(join(tools, 'perplexity.cjs'))
    })

    it('runs the source once, then each new file, and keeps the numbers', async () => {
      const saved: QualityMeasurement[] = []
      const store = new QualityStore(join(root, 'quality-measurements.json'))
      const svc = service([entry(join(models, 'Llama-8B-BF16.gguf'))], {
        ...withPerplexity,
        saveQuality: async (m) => {
          saved.push(m)
          await store.save(m)
        }
      })
      expect((await svc.start(measuring({ threads: 3 }))).ok).toBe(true)
      const end = await finished()
      // Two types, the source, two comparisons.
      expect(end).toMatchObject({ state: 'done', total: 5, index: 5 })
      expect(end.outputs.map((p) => basename(p))).toEqual(['Llama-8B-Q8_0.gguf', 'Llama-8B-Q4_K_M.gguf'])
      const commands = logs.filter((l) => l.startsWith('$ ') && l.includes('perplexity.cjs')).map((l) => l.replace(/\S*quality-base-[0-9a-f]+\.kld/, 'BASE').replace(/\S+[\\/]/g, ''))
      expect(commands).toEqual([
        '$ perplexity.cjs -m Llama-8B-BF16.gguf -f wiki.test.raw --kl-divergence-base BASE --chunks 16 -ngl 0 -t 3',
        '$ perplexity.cjs -m Llama-8B-Q8_0.gguf --kl-divergence-base BASE --kl-divergence -ngl 0 -t 3',
        '$ perplexity.cjs -m Llama-8B-Q4_K_M.gguf --kl-divergence-base BASE --kl-divergence -ngl 0 -t 3'
      ])
      // The measurement comes after every file is written.
      const firstMeasure = logs.findIndex((l) => l.includes('perplexity.cjs'))
      expect(logs.findIndex((l) => l.includes('quantize.cjs') && l.includes('Q4_K_M'))).toBeLessThan(firstMeasure)
      expect(events.filter((e) => e.step === 'measureBase').every((e) => e.index === 2)).toBe(true)
      expect(events.some((e) => e.step === 'measureBase' && e.fraction === 1)).toBe(true)
      expect(events.filter((e) => e.step === 'measure' && e.state === 'running').map((e) => `${e.index} ${e.type}`)).toEqual(expect.arrayContaining(['3 Q8_0', '4 Q4_K_M']))
      expect(end.measure?.state).toBe('done')
      expect(end.measure?.error).toBeUndefined()
      expect(end.measure?.results.map((r) => [basename(r.path), r.numbers.meanKld, r.numbers.meanKldUncertainty, r.numbers.sameTopPercent, r.numbers.pplRatio, r.numbers.kld999])).toEqual([
        ['Llama-8B-Q8_0.gguf', 0.001934, 0.000041, 96.593, 1.033987, 0.024094],
        ['Llama-8B-Q4_K_M.gguf', 0.062219, 0.001535, 82.377, 1.047391, 0.820961]
      ])
      expect(end.measure?.results[0]).toMatchObject({ referenceName: 'Llama-8B-BF16.gguf', referenceQuantization: 'BF16', textName: 'wiki.test.raw', sizeBytes: statSync(join(models, 'Llama-8B-Q8_0.gguf')).size })
      // The base file was written into the hidden work folder and is gone with it.
      expect(basePath()).toMatch(/\.rulz-quantize-[0-9a-f]+[\\/]quality-base-[0-9a-f]+\.kld$/)
      expect(leftovers()).toEqual([])
      expect(readdirSync(models).sort()).toEqual(['Llama-8B-BF16.gguf', 'Llama-8B-Q4_K_M.gguf', 'Llama-8B-Q8_0.gguf'])
      // Saved per file, and found again for the files as they are.
      expect(saved).toEqual(end.measure?.results)
      expect((await new QualityStore(join(root, 'quality-measurements.json')).get(join(models, 'Llama-8B-Q4_K_M.gguf')))?.numbers.meanKld).toBe(0.062219)
      expect(await store.get(join(models, 'Llama-8B-BF16.gguf'))).toBeNull()
      // The dialog asks for the last job when it is opened again.
      expect(svc.active()).toBeNull()
      expect(svc.last()).toEqual(end)
    })

    it('reports a failed first run as a failed measurement of a finished job, and keeps the files', async () => {
      process.env.PPL_SHORT_TEXT = '1'
      const svc = service([entry(join(models, 'Llama-8B-BF16.gguf'))], withPerplexity)
      await svc.start(measuring())
      const end = await finished()
      expect(end.state).toBe('done')
      expect(end.error).toBeUndefined()
      expect(end.measure).toEqual({ state: 'failed', results: [], error: 'The text file is too short to measure on: llama-perplexity needs at least 1,024 tokens and it has 956.' })
      expect(end.outputs.map((p) => basename(p))).toEqual(['Llama-8B-Q8_0.gguf', 'Llama-8B-Q4_K_M.gguf'])
      expect(readFileSync(join(models, 'Llama-8B-Q8_0.gguf'), 'utf8')).toContain('GGUF Q8_0 from Llama-8B-BF16.gguf')
      expect(readFileSync(join(models, 'Llama-8B-Q4_K_M.gguf'), 'utf8')).toContain('GGUF Q4_K_M from Llama-8B-BF16.gguf')
      expect(basePath()).toBeDefined()
      expect(leftovers()).toEqual([])
      // No comparison was tried without a base file.
      expect(logs.filter((l) => l.startsWith('$ ') && l.includes('--kl-divergence ')).length).toBe(0)
    })

    it('measures the other files when one of them cannot be run', async () => {
      process.env.PPL_FAIL_FILE = 'Q8_0'
      const svc = service([entry(join(models, 'Llama-8B-BF16.gguf'))], withPerplexity)
      await svc.start(measuring())
      const end = await finished()
      expect(end.state).toBe('done')
      expect(end.measure?.state).toBe('failed')
      expect(end.measure?.error).toMatch(/^Llama-8B-Q8_0\.gguf: perplexity\.cjs failed \(exit code 1\): .*unable to load model/)
      expect(end.measure?.results.map((r) => basename(r.path))).toEqual(['Llama-8B-Q4_K_M.gguf'])
      expect(readdirSync(models).sort()).toEqual(['Llama-8B-BF16.gguf', 'Llama-8B-Q4_K_M.gguf', 'Llama-8B-Q8_0.gguf'])
      expect(leftovers()).toEqual([])
    })

    it('stopped while the source runs: the files stay, the base file goes', async () => {
      process.env.PPL_HANG = 'base'
      const svc = service([entry(join(models, 'Llama-8B-BF16.gguf'))], withPerplexity)
      await svc.start(measuring())
      await printed(/calculating perplexity over 16 chunks/)
      expect(events[events.length - 1]).toMatchObject({ state: 'running', step: 'measureBase', index: 2 })
      const base = basePath()!
      expect(existsSync(base)).toBe(true)
      svc.stop()
      const end = await finished()
      // Stopping the measurement does not undo the job: both files were complete before it began.
      expect(end.state).toBe('done')
      expect(end.measure).toEqual({ state: 'cancelled', results: [] })
      expect(existsSync(base)).toBe(false)
      expect(leftovers()).toEqual([])
      expect(readdirSync(models).sort()).toEqual(['Llama-8B-BF16.gguf', 'Llama-8B-Q4_K_M.gguf', 'Llama-8B-Q8_0.gguf'])
      expect(readFileSync(join(models, 'Llama-8B-Q4_K_M.gguf'), 'utf8')).toContain('GGUF Q4_K_M')
    })

    it('stopped while a file is compared: no numbers for it, nothing left behind', async () => {
      process.env.PPL_HANG = 'compare'
      const svc = service([entry(join(models, 'Llama-8B-BF16.gguf'))], withPerplexity)
      await svc.start(measuring())
      // The fourth row of the comparison table.
      await printed(/^\s*4\s+101\.0040/)
      expect(events[events.length - 1]).toMatchObject({ state: 'running', step: 'measure', type: 'Q8_0', index: 3 })
      const base = basePath()!
      expect(existsSync(base)).toBe(true)
      svc.stop()
      const end = await finished()
      expect(end.state).toBe('done')
      expect(end.measure).toEqual({ state: 'cancelled', results: [] })
      // Only the first comparison was started.
      expect(logs.filter((l) => l.startsWith('$ ') && l.includes('--kl-divergence ')).length).toBe(1)
      expect(existsSync(base)).toBe(false)
      expect(leftovers()).toEqual([])
      expect(readdirSync(models).sort()).toEqual(['Llama-8B-BF16.gguf', 'Llama-8B-Q4_K_M.gguf', 'Llama-8B-Q8_0.gguf'])
    })

    it('a stop before the files are done still cancels the job, and nothing is measured', async () => {
      process.env.HANG = '1'
      const svc = service([entry(join(models, 'Llama-8B-BF16.gguf'))], withPerplexity)
      await svc.start(measuring({ types: ['Q8_0'] }))
      await printed(/^\[ 3\/ 3\]/)
      svc.stop()
      const end = await finished()
      expect(end.state).toBe('cancelled')
      expect(end.measure).toEqual({ state: 'pending', results: [] })
      expect(logs.some((l) => l.includes('perplexity.cjs'))).toBe(false)
      expect(readdirSync(models)).toEqual(['Llama-8B-BF16.gguf'])
    })

    it('asks for room for the temporary file, before the run and again before measuring', async () => {
      const GB = 1024 ** 3
      // A 1000-byte source: the outputs need next to nothing beside the 512 MB margin.
      const known = { ...entry(join(models, 'Llama-8B-BF16.gguf')), info: { architecture: 'llama', quantization: 'BF16', hasChatTemplate: true, vocabSize: 128256 } } as ModelEntry
      // 16 chunks of a 128,256-token vocabulary are about 0.97 GB.
      expect(await service([known], { ...withPerplexity, freeBytes: async () => 1.2 * GB }).start(measuring())).toMatchObject({ ok: false, error: expect.stringContaining('Not enough free space') })
      expect((await service([known], { ...withPerplexity, freeBytes: async () => 1.2 * GB }).start(measuring({ measure: null }))).ok).toBe(true)
      await finished()
      rmSync(join(models, 'Llama-8B-Q8_0.gguf'))
      rmSync(join(models, 'Llama-8B-Q4_K_M.gguf'))
      events = []
      // No vocabulary size in the file: room for the largest common one (about 2 GB for 16 chunks).
      expect(await service([entry(join(models, 'Llama-8B-BF16.gguf'))], { ...withPerplexity, freeBytes: async () => 2.2 * GB }).start(measuring())).toMatchObject({ ok: false, error: expect.stringContaining('Not enough free space') })
      // Enough at the start, not any more when the files are written: the measurement fails, the job does not.
      let asked = 0
      const svc = service([known], { ...withPerplexity, freeBytes: async () => (asked++ === 0 ? 4 * GB : 0.5 * GB) })
      expect((await svc.start(measuring())).ok).toBe(true)
      const end = await finished()
      expect(end.state).toBe('done')
      expect(end.measure).toEqual({ state: 'failed', results: [], error: expect.stringMatching(/Not enough free space in .* for the temporary file: about 1\.0 GB needed, 0\.5 GB free\./) })
      expect(logs.some((l) => l.includes('perplexity.cjs'))).toBe(false)
      expect(readdirSync(models).sort()).toEqual(['Llama-8B-BF16.gguf', 'Llama-8B-Q4_K_M.gguf', 'Llama-8B-Q8_0.gguf'])
    })

    it('says so when the source is itself a small quant, and refuses a missing text', async () => {
      writeFileSync(join(models, 'Y-Q4_K_M.gguf'), 's')
      const svc = service([entry(join(models, 'Y-Q4_K_M.gguf'), 'Q4_K_M')], withPerplexity)
      expect(await svc.start(measuring({ source: { kind: 'gguf', modelId: 'Y-Q4_K_M.gguf' }, types: ['Q3_K_M'], measure: { text: join(root, 'none.txt'), chunks: 16, gpuLayers: null } }))).toEqual({
        ok: false,
        error: 'The text file to measure quality on does not exist.'
      })
      await svc.start(measuring({ source: { kind: 'gguf', modelId: 'Y-Q4_K_M.gguf' }, types: ['Q3_K_M'] }))
      const end = await finished()
      expect(end.measure?.state).toBe('done')
      expect(end.measure?.results[0]).toMatchObject({ referenceName: 'Y-Q4_K_M.gguf', referenceQuantization: 'Q4_K_M' })
      expect(logs).toContain('Note: the quality numbers compare each file with Y-Q4_K_M.gguf, which is itself Q4_K_M, not with the original model.')
    })
  })

  it('says once that it ended, after its clean-up: done, failed or stopped; and a throw there changes nothing', async () => {
    const told: QuantizeEnded[] = []
    const svc = service([entry(join(models, 'Llama-8B-BF16.gguf'))], {
      onEnded: (e) => {
        told.push(e)
        throw new Error('no notifications')
      }
    })
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const source = { kind: 'gguf' as const, modelId: 'Llama-8B-BF16.gguf' }
    const run = async (types: string[], baseName: string, stop = false): Promise<QuantizeEnded> => {
      const n = told.length
      events = []
      expect((await svc.start(job({ source, types, baseName }))).ok).toBe(true)
      if (stop) svc.stop()
      await finished()
      await vi.waitFor(() => expect(told).toHaveLength(n + 1))
      return told[n]
    }
    expect(await run(['Q8_0', 'Q4_K_M'], '')).toEqual({ name: 'Llama-8B', stopped: false, ok: true, made: 2, total: 2, measureFailed: false })
    process.env.FAIL_TYPE = 'Q4_K_M'
    expect(await run(['Q8_0', 'Q4_K_M'], 'two')).toMatchObject({ name: 'two', stopped: false, ok: false, made: 1, total: 2 })
    process.env.HANG = '1'
    expect(await run(['Q8_0'], 'three', true)).toMatchObject({ stopped: true, ok: false, made: 0 })
    expect(told).toHaveLength(3)
    warn.mockRestore()
  })
})
