// Measuring what a quantized file loses, with llama.cpp's llama-perplexity: the full-precision file is run once over a
// text and its token probabilities are saved (--kl-divergence-base), then each smaller file is run over the same tokens
// and compared with them (--kl-divergence). This file holds what main and the window share: the choice, the numbers,
// the size of the temporary file, and the reading of the tool's output. It knows nothing about Quantize, so files
// that were downloaded can be measured the same way later.

/** llama-perplexity's default chunk size in tokens (its --ctx-size); the app does not change it. */
export const MEASURE_CTX = 512
/** How much text to use, in chunks of MEASURE_CTX tokens. */
export const MEASURE_CHUNK_CHOICES = [8, 16, 32] as const
export const DEFAULT_MEASURE_CHUNKS = 16
/** The vocabulary assumed for the temporary file when the model does not state its own: the largest in common use. */
export const LARGEST_COMMON_VOCAB = 262_144
/** A common small vocabulary, for the general sentence about the temporary file. */
export const SMALL_COMMON_VOCAB = 32_000

export interface MeasureChoice {
  /** The plain text file the files are evaluated on. */
  text: string
  /** One of MEASURE_CHUNK_CHOICES. */
  chunks: number
  /** GPU layers for llama-perplexity (null = its default, 0 = CPU only). */
  gpuLayers: number | null
}

/** What llama-perplexity printed for one file compared with the reference. */
export interface QualityNumbers {
  /** Mean Kullback-Leibler divergence from the reference's token probabilities (0 = identical). */
  meanKld: number
  meanKldUncertainty: number | null
  /** How often both files give the same token the highest probability, in percent ("Same top p"). */
  sameTopPercent: number
  sameTopUncertainty: number | null
  /** Perplexity of this file divided by the reference's, on the same text. */
  pplRatio: number
  pplRatioUncertainty: number | null
  /** 99.9th percentile and maximum of the per-token KLD: how bad the worst tokens are. */
  kld999?: number
  maxKld?: number
  ppl?: number
  pplBase?: number
  /** Mean and root-mean-square change of the correct token's probability, in percent. */
  meanDeltaP?: number
  rmsDeltaP?: number
  /** Chunks evaluated (fewer than asked when the text is short). */
  chunks: number | null
}

/** One file's numbers with what they were measured against; kept by path, size and modified time. */
export interface QualityMeasurement {
  path: string
  sizeBytes: number
  mtimeMs: number
  numbers: QualityNumbers
  /** File name of the reference, e.g. "Llama-8B-BF16.gguf". */
  referenceName: string
  /** The reference's own quantization label, when known. */
  referenceQuantization?: string
  /** File name of the text. */
  textName: string
  measuredAt: number
}

export function checkMeasureChoice(m: MeasureChoice): string | null {
  if (!m.text.trim()) return 'Choose a text file to measure quality on.'
  if (!(MEASURE_CHUNK_CHOICES as readonly number[]).includes(m.chunks)) return `Measure quality on ${MEASURE_CHUNK_CHOICES.join(', ')} chunks.`
  if (m.gpuLayers !== null && (!Number.isInteger(m.gpuLayers) || m.gpuLayers < 0 || m.gpuLayers > 999)) return 'GPU layers for the quality measurement must be a whole number from 0 to 999.'
  return null
}

/**
 * Size of the file --kl-divergence-base writes (tools/perplexity/perplexity.cpp): a 20-byte header, the tokens of every
 * chunk, and for each scored token (the second half of a chunk, less one) a 16-bit value per vocabulary entry plus
 * two floats.
 */
export function baseFileBytes(vocab: number, chunks: number, ctx = MEASURE_CTX): number {
  const perToken = (2 * Math.floor((vocab + 1) / 2) + 4) * 2
  const scored = ctx - 1 - Math.floor(ctx / 2)
  return 20 + chunks * ctx * 4 + chunks * scored * perToken
}

/** The space to keep free for the temporary file: exact for a known vocabulary, else for the largest common one. */
export function measureBaseBytes(vocab: number | undefined, chunks: number): number {
  return baseFileBytes(vocab && vocab > 0 ? vocab : LARGEST_COMMON_VOCAB, chunks)
}

/** The same text file, however the two paths are written. */
export function sameFilePath(a: string, b: string): boolean {
  const norm = (p: string): string => p.trim().replace(/\\/g, '/').replace(/\/+$/, '').toLowerCase()
  return !!a.trim() && norm(a) === norm(b)
}

/** First step: "calculating perplexity over 16 chunks" sets the total, then "[12]5.1234," marks chunk 12 done. */
export function baseLineProgress(line: string, total: number | null): { total: number | null; fraction: number | null } {
  const t = line.match(/calculating perplexity over (\d+) chunks/i)
  if (t) return { total: Number(t[1]), fraction: 0 }
  if (!total) return { total, fraction: null }
  const all = [...line.matchAll(/\[(\d+)\]\s*[\d.]+/g)]
  if (!all.length) return { total, fraction: null }
  return { total, fraction: Math.min(1, Number(all[all.length - 1][1]) / total) }
}

/** Second step: "computing over 16 chunks" sets the total, then one table row per chunk. */
export function compareLineProgress(line: string, total: number | null): { total: number | null; fraction: number | null } {
  const t = line.match(/computing over (\d+) chunks/i)
  if (t) return { total: Number(t[1]), fraction: 0 }
  if (!total) return { total, fraction: null }
  const row = chunkRow(line)
  return { total, fraction: row ? Math.min(1, row.chunk / total) : null }
}

const NUMBER = /^[-+]?(?:\d|\.\d|nan\b|inf\b)/i

interface ChunkRow {
  chunk: number
  lnPplRatio: number
  lnPplRatioUncertainty: number
  kld: number
  kldUncertainty: number
  sameTop: number
  sameTopUncertainty: number
}

/**
 * One row of the per-chunk table: chunk, PPL, ln(PPL(Q)/PPL(base)), KL divergence, Δp RMS and same top p, each value
 * but the first with its uncertainty. The values are running means, so the last row holds the whole run.
 */
function chunkRow(line: string): ChunkRow | null {
  if (!/^\s*\d+\s+\S/.test(line) || !/%\s*$/.test(line)) return null
  const n = line.trim().split(/\s+/).filter((t) => NUMBER.test(t)).map(Number)
  if (n.length !== 11 || !Number.isInteger(n[0])) return null
  return { chunk: n[0], lnPplRatio: n[3], lnPplRatioUncertainty: n[4], kld: n[5], kldUncertainty: n[6], sameTop: n[9], sameTopUncertainty: n[10] }
}

/** Messages llama-perplexity logs before it gives up (most of them with exit code 0). */
const KNOWN_FAILURES =
  /(inconsistent vocabulary[^\r\n]*|does not look like a file containing log-probabilities|failed to open \S+[^\r\n]*|failed reading [^\r\n]*|failed to decode|you need at least \d+ tokens[^\r\n]*|tokenizes to only \d+ tokens|unable to load model|failed to create context|has been computed with[^\r\n]*)/i

/**
 * What the tool said went wrong, or null. Error lines carry the level letter "E" after the timestamp
 * ("0.00.162.944 E kl_divergence: failed reading log-probs for chunk 7"); a build that prints no such prefix is read
 * by the messages themselves.
 */
export function perplexityFailure(output: string): string | null {
  const found: string[] = []
  for (const line of output.split(/\r\n|\n|\r/)) {
    const e = line.match(/(?:^|\s)\d+\.\d{2}\.\d{3}\.\d{3} E\s+(.+)$/)
    const text = e ? e[1] : (line.match(KNOWN_FAILURES)?.[1] ?? null)
    if (!text) continue
    const clean = text.replace(/^\w+\s*:\s*/, '').trim()
    if (clean && !found.includes(clean)) found.push(clean)
  }
  return found.length ? found.slice(0, 3).join('; ').slice(0, 400) : null
}

export type ParsedQuality =
  | { ok: true; numbers: QualityNumbers }
  /** `cut`: the output simply ended early (llama.cpp's log can lose its last lines at exit), so a second run may work. */
  | { ok: false; error: string; cut: boolean }

/** After these two the tool goes on and prints statistics that mean nothing. */
const WRONG_BASE = /(inconsistent vocabulary[^\r\n]*|has been computed with[^\r\n]*)/i

/**
 * Reads the statistics llama-perplexity prints with --kl-divergence. `expectedChunks` is the number of chunks in the
 * base file. When the closing statistics are missing but the per-chunk table reached its last row, the three main
 * numbers are taken from that row (they are running means over all chunks so far).
 */
export function parseKldOutput(output: string, expectedChunks: number | null = null): ParsedQuality {
  const wrong = output.match(WRONG_BASE)
  if (wrong) return { ok: false, error: wrong[1].trim().slice(0, 400), cut: false }
  let announced: number | null = null
  let last: ChunkRow | null = null
  for (const line of output.split(/\r\n|\n|\r/)) {
    const t = line.match(/computing over (\d+) chunks/i)
    if (t) announced = Number(t[1])
    last = chunkRow(line) ?? last
  }
  const total = announced ?? expectedChunks
  // "±" and "Δ" are matched as any non-space run: a pipe read in pieces can split their bytes.
  const pair = (re: RegExp): [number, number | null] | null => {
    const m = output.match(re)
    if (!m) return null
    const unc = m[2] === undefined ? null : Number(m[2])
    return [Number(m[1]), unc !== null && Number.isFinite(unc) ? unc : null]
  }
  const one = (re: RegExp): number | undefined => {
    const m = output.match(re)
    const v = m ? Number(m[1]) : NaN
    return Number.isFinite(v) ? v : undefined
  }
  const whole = last !== null && total !== null && last.chunk >= total ? last : null
  const kld = pair(/Mean\s+KLD:\s*(\S+)\s+\S+\s+(\S+)/) ?? (whole ? [whole.kld, whole.kldUncertainty] : null)
  const top = pair(/Same top p:\s*(\S+)\s+\S+\s+(\S+)\s*%/) ?? (whole ? [whole.sameTop, whole.sameTopUncertainty] : null)
  const ratio =
    pair(/Mean PPL\(Q\)\/PPL\(base\)\s*:\s*(\S+)\s+\S+\s+(\S+)/) ??
    // exp of the mean log ratio, with the uncertainty carried over the same way the tool does it
    (whole ? [Math.exp(whole.lnPplRatio), Math.exp(whole.lnPplRatio) * whole.lnPplRatioUncertainty] : null)
  if (!kld || !top || !ratio) {
    // Only now: an error line of a run that still printed everything was not fatal.
    const failure = perplexityFailure(output)
    if (failure) return { ok: false, error: failure, cut: false }
    const where = last && total ? ` after chunk ${last.chunk} of ${total}` : ''
    return { ok: false, error: `llama-perplexity ended${where} without printing its statistics.`, cut: true }
  }
  if (![kld[0], top[0], ratio[0]].every(Number.isFinite)) return { ok: false, error: 'llama-perplexity printed no usable numbers (nan or inf); the file may not run correctly.', cut: false }
  const numbers: QualityNumbers = {
    meanKld: kld[0],
    meanKldUncertainty: kld[1],
    sameTopPercent: top[0],
    sameTopUncertainty: top[1],
    pplRatio: ratio[0],
    pplRatioUncertainty: ratio[1],
    chunks: last?.chunk ?? total
  }
  const extra: [keyof QualityNumbers, RegExp][] = [
    ['kld999', /99\.9%\s+KLD:\s*(\S+)/],
    ['maxKld', /Maximum\s+KLD:\s*(\S+)/],
    ['ppl', /Mean PPL\(Q\)\s*:\s*(\S+)/],
    ['pplBase', /Mean PPL\(base\)\s*:\s*(\S+)/],
    ['meanDeltaP', /Mean\s+\S{1,4}p:\s*(\S+)/],
    ['rmsDeltaP', /RMS\s+\S{1,4}p\s*:\s*(\S+)/]
  ]
  for (const [key, re] of extra) {
    const v = one(re)
    if (v !== undefined) (numbers[key] as number) = v
  }
  return { ok: true, numbers }
}

/** A KLD for reading: three decimals, more for very small values so they do not all read 0.000. */
export function formatKld(v: number): string {
  if (!Number.isFinite(v)) return '—'
  const a = Math.abs(v)
  return a >= 0.01 || a === 0 ? v.toFixed(3) : a >= 0.0001 ? v.toFixed(5) : v.toExponential(1)
}

/** A value with its uncertainty to the same number of decimals: "0.062 ± 0.002"; without one, the value alone. */
export function withUncertainty(value: number, uncertainty: number | null, decimals: number): string {
  if (!Number.isFinite(value)) return '—'
  return uncertainty === null ? value.toFixed(decimals) : `${value.toFixed(decimals)} ± ${uncertainty.toFixed(decimals)}`
}

/** Mean KLD with its uncertainty; the decimals follow the value, as in formatKld. */
export function formatKldWithUncertainty(n: QualityNumbers): string {
  const a = Math.abs(n.meanKld)
  if (a < 0.0001 && a !== 0) return n.meanKldUncertainty === null ? n.meanKld.toExponential(1) : `${n.meanKld.toExponential(1)} ± ${n.meanKldUncertainty.toExponential(1)}`
  return withUncertainty(n.meanKld, n.meanKldUncertainty, a >= 0.01 || a === 0 ? 3 : 5)
}

/** One line for a model's details: "KLD 0.012 · same top token 96.1% · measured against Llama-8B-BF16.gguf". */
export function qualityLine(m: QualityMeasurement): string {
  return `KLD ${formatKld(m.numbers.meanKld)} · same top token ${m.numbers.sameTopPercent.toFixed(1)}% · measured against ${m.referenceName}`
}
