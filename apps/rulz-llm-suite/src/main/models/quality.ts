// Measures how far smaller GGUF files are from a reference file, with llama.cpp's llama-perplexity (see
// src/shared/quality.ts). One function of (reference, candidates, text, options): Quantize calls it for the files it
// just made, and nothing in it depends on where the files came from.
import { randomBytes } from 'node:crypto'
import { promises as fs } from 'node:fs'
import { join } from 'node:path'
import { baseFileBytes, baseLineProgress, compareLineProgress, MEASURE_CTX, parseKldOutput, perplexityFailure, type ParsedQuality, type QualityNumbers } from '@shared/quality'

/** First run: the reference over the text, its token probabilities saved to `base`. */
export function buildPerplexityBaseArgs(o: { model: string; text: string; base: string; chunks: number; gpuLayers: number | null; threads: number | null }): string[] {
  const a = ['-m', o.model, '-f', o.text, '--kl-divergence-base', o.base, '--chunks', String(o.chunks)]
  if (o.gpuLayers !== null) a.push('-ngl', String(o.gpuLayers))
  if (o.threads) a.push('-t', String(o.threads))
  return a
}

/** Second run, once per candidate: the tokens and the reference's probabilities come from `base`, so no text is given. */
export function buildPerplexityCompareArgs(o: { model: string; base: string; gpuLayers: number | null; threads: number | null }): string[] {
  const a = ['-m', o.model, '--kl-divergence-base', o.base, '--kl-divergence']
  if (o.gpuLayers !== null) a.push('-ngl', String(o.gpuLayers))
  if (o.threads) a.push('-t', String(o.threads))
  return a
}

export interface BaseHeader {
  ctx: number
  vocab: number
  chunks: number
  /** The file is as long as its header says it must be. */
  complete: boolean
}

/**
 * The start of a base file: "_logits_", then the chunk size, the vocabulary size and the number of chunks as 32-bit
 * integers. null when the file is missing or is not a base file. The tool exits with code 0 for most failures, so this
 * is how a finished first run is told from one that gave up.
 */
export async function readBaseHeader(path: string): Promise<BaseHeader | null> {
  let fh: fs.FileHandle
  try {
    fh = await fs.open(path, 'r')
  } catch {
    return null
  }
  try {
    const buf = Buffer.alloc(20)
    const { bytesRead } = await fh.read(buf, 0, 20, 0)
    if (bytesRead < 20 || buf.toString('latin1', 0, 8) !== '_logits_') return null
    const ctx = buf.readInt32LE(8)
    const vocab = buf.readInt32LE(12)
    const chunks = buf.readInt32LE(16)
    if (ctx <= 0 || vocab <= 0 || chunks < 0) return null
    const { size } = await fh.stat()
    return { ctx, vocab, chunks, complete: chunks > 0 && size >= baseFileBytes(vocab, chunks, ctx) }
  } catch {
    return null
  } finally {
    await fh.close().catch(() => undefined)
  }
}

export interface MeasureRequest {
  /** The file the others are compared with: the full-precision model. */
  reference: string
  /** The files to measure, one run each. */
  candidates: string[]
  /** A plain text file. */
  text: string
  options: { chunks: number; gpuLayers: number | null; threads: number | null }
  /** Where the temporary base file is written. The file is deleted before measureQuality returns or throws. */
  tempDir: string
}

export type MeasureStep = { kind: 'base' } | { kind: 'compare'; index: number; file: string }

export interface MeasureHooks {
  /**
   * Runs llama-perplexity with these arguments and resolves when it exits with code 0. Every output line goes to
   * `progressOf`, whose answer is the share of the run done (or null). Rejects when the tool cannot start, exits with
   * another code, or the job was stopped.
   */
  run: (args: string[], progressOf: (line: string) => number | null) => Promise<void>
  /** Whether the job was stopped: a failure is then not counted against the file being measured. */
  stopped?: () => boolean
  onStep?: (step: MeasureStep) => void
  /** Called as soon as a file's numbers are known, so a later failure does not lose them. */
  onResult?: (file: string, numbers: QualityNumbers) => void | Promise<void>
}

export interface MeasureOutcome {
  results: { file: string; numbers: QualityNumbers }[]
  /** Candidates that could not be measured; the others still were. */
  failures: { file: string; error: string }[]
}

/** Why the first run left no usable base file. */
function baseProblem(output: string): string {
  const short = output.match(/you need at least (\d+) tokens/i)
  const has = output.match(/tokenizes to only (\d+) tokens/i)
  if (short) return `The text file is too short to measure on: llama-perplexity needs at least ${Number(short[1]).toLocaleString('en-US')} tokens${has ? ` and it has ${Number(has[1]).toLocaleString('en-US')}` : ''}.`
  const said = perplexityFailure(output)
  if (said) return `llama-perplexity did not save the source's probabilities: ${said}`
  return `llama-perplexity ended without saving the source's probabilities. The text file may be too short: it needs at least ${(2 * MEASURE_CTX).toLocaleString('en-US')} tokens (about 800 words).`
}

/**
 * Runs the reference once and every candidate against it. Throws when the first run fails or the job is stopped; a
 * candidate that fails is listed in `failures` and the next one is still measured. The base file is always deleted.
 */
export async function measureQuality(req: MeasureRequest, hooks: MeasureHooks): Promise<MeasureOutcome> {
  const base = join(req.tempDir, `quality-base-${randomBytes(4).toString('hex')}.kld`)
  const outcome: MeasureOutcome = { results: [], failures: [] }
  /** Runs the tool and returns what it printed. */
  const collect = async (args: string[], progress: typeof baseLineProgress, total: number | null): Promise<string> => {
    const lines: string[] = []
    await hooks.run(args, (line) => {
      if (lines.length < 20_000) lines.push(line)
      const r = progress(line, total)
      total = r.total
      return r.fraction
    })
    return lines.join('\n')
  }
  try {
    hooks.onStep?.({ kind: 'base' })
    const said = await collect(buildPerplexityBaseArgs({ model: req.reference, text: req.text, base, ...req.options }), baseLineProgress, null)
    const header = await readBaseHeader(base)
    if (!header?.complete) throw new Error(baseProblem(said))
    for (const [index, file] of req.candidates.entries()) {
      hooks.onStep?.({ kind: 'compare', index, file })
      try {
        let parsed: ParsedQuality = { ok: false, error: '', cut: true }
        // llama.cpp's log thread can lose the last lines when the tool exits; one more run then, not a failed file.
        for (let attempt = 0; attempt < 2 && !parsed.ok && parsed.cut; attempt++) {
          const out = await collect(buildPerplexityCompareArgs({ model: file, base, gpuLayers: req.options.gpuLayers, threads: req.options.threads }), compareLineProgress, header.chunks)
          parsed = parseKldOutput(out, header.chunks)
        }
        if (!parsed.ok) throw new Error(parsed.error)
        await hooks.onResult?.(file, parsed.numbers)
        outcome.results.push({ file, numbers: parsed.numbers })
      } catch (e) {
        if (hooks.stopped?.()) throw e
        outcome.failures.push({ file, error: (e as Error).message })
      }
    }
    return outcome
  } finally {
    // Tens of megabytes to gigabytes: never left behind. A killed tool can hold it open for a moment on Windows.
    await fs.rm(base, { force: true, maxRetries: 5, retryDelay: 200 }).catch(() => undefined)
  }
}
