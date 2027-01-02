// Quantize your own models (0.79.0). One job at a time, in steps: convert a Hugging Face folder to a GGUF
// (convert_hf_to_gguf.py, CPU), make an importance matrix (llama-imatrix, runs the model), then one llama-quantize run per
// type (CPU). Everything is written into a hidden folder beside the outputs (the library skips folders starting with ".")
// and moved into place at the end of each type, so a stopped or failed run never leaves half a model in the library.
// On request the new files are then measured against the source (llama-perplexity, runs the model; see quality.ts).
import { spawn, type ChildProcess } from 'node:child_process'
import { randomBytes } from 'node:crypto'
import { existsSync, promises as fs, rmSync, statSync } from 'node:fs'
import { StringDecoder } from 'node:string_decoder'
import { basename, dirname, join } from 'node:path'
import { isLlamaModel } from '@shared/basalt'
import { isLocalModel } from '@shared/cloud'
import { measureBaseBytes, type QualityMeasurement } from '@shared/quality'
import type { ModelEntry } from '@shared/types'
import {
  checkQuantizeJob,
  cleanBaseName,
  convertLineProgress,
  estimateQuantBytes,
  imatrixLineProgress,
  isLowBitSource,
  isSplitGguf,
  quantBaseName,
  quantFileName,
  quantizeLineProgress,
  sourceBpw,
  type QuantizeJob,
  type QuantizeProgress,
  type QuantizeStep,
  type QuantizeToolsStatus
} from '@shared/quantize'
import type { CheckoutLock } from '../engine/checkoutLock'
import { engineEnv, killTree } from '../engine/process'
import type { PythonCommand } from '../re/python'
import { measureQuality } from './quality'

const EXE = process.platform === 'win32' ? '.exe' : ''
const CONVERTER = 'convert_hf_to_gguf.py'
const MAX_LEVELS = 6
/** Windows briefly locks new files (antivirus, indexer); a rename that ends with one of these is tried again. */
const LOCKED = new Set(['EBUSY', 'EPERM', 'EACCES'])
const LOCK_WAIT_MS = 30_000
/** The hidden work folder of a job, and how long one must be untouched before it counts as left by a crash. */
const WORK_FOLDER = /^\.rulz-quantize-[0-9a-f]{8}$/
const STALE_WORK_MS = 24 * 60 * 60 * 1000

/** Whether anything at `path` (or, in a folder, below it) changed after `since`. Links are not followed. */
async function changedSince(path: string, since: number): Promise<boolean> {
  const s = await fs.lstat(path)
  if (s.mtimeMs > since) return true
  if (!s.isDirectory()) return false
  for (const name of await fs.readdir(path)) if (await changedSince(join(path, name), since)) return true
  return false
}

/** Deletes the work folders a crash left in `dir`. One that changed lately may belong to another running copy of the app and stays. */
async function removeStaleWork(dir: string, onLog: (line: string) => void): Promise<void> {
  for (const name of (await fs.readdir(dir).catch(() => [])).filter((n) => WORK_FOLDER.test(n))) {
    const path = join(dir, name)
    try {
      if (!(await fs.lstat(path)).isDirectory() || (await changedSince(path, Date.now() - STALE_WORK_MS))) continue
      await fs.rm(path, { recursive: true, force: true, maxRetries: 3, retryDelay: 100 })
      onLog(`Removed ${path}, left by a quantization that was cut off.`)
    } catch (e) {
      onLog(`Note: ${path} was left by a quantization that was cut off and could not be removed: ${(e as Error).message}`)
    }
  }
}

/** A tool next to llama-server (llama-quantize, llama-imatrix, llama-perplexity), or null. */
export function findSiblingTool(serverExe: string, name: string, exists: (p: string) => boolean = existsSync): string | null {
  const p = join(dirname(serverExe), `${name}${EXE}`)
  return exists(p) ? p : null
}

/** convert_hf_to_gguf.py in the llama.cpp checkout llama-server was built in (searched upwards), or null. */
export function findHfConverter(serverExe: string, exists: (p: string) => boolean = existsSync): string | null {
  let dir = dirname(serverExe)
  for (let level = 0; level <= MAX_LEVELS; level++) {
    const candidate = join(dir, CONVERTER)
    if (exists(candidate)) return candidate
    const up = dirname(dir)
    if (up === dir) break
    dir = up
  }
  return null
}

/** llama-quantize's arguments for one type. */
export function buildQuantizeArgs(o: {
  input: string
  output: string
  type: string
  imatrix: string | null
  outputTensorType: string
  embeddingType: string
  allowRequantize: boolean
  keepSplit: boolean
  threads: number | null
}): string[] {
  const a: string[] = []
  if (o.imatrix) a.push('--imatrix', o.imatrix)
  if (o.allowRequantize) a.push('--allow-requantize')
  if (o.outputTensorType) a.push('--output-tensor-type', o.outputTensorType)
  if (o.embeddingType) a.push('--token-embedding-type', o.embeddingType)
  if (o.keepSplit) a.push('--keep-split')
  a.push(o.input, o.output, o.type)
  if (o.threads) a.push(String(o.threads))
  return a
}

/** llama-imatrix's arguments. */
export function buildImatrixArgs(o: { model: string; calibration: string; output: string; gpuLayers: number | null; chunks: number | null; threads: number | null }): string[] {
  const a = ['-m', o.model, '-f', o.calibration, '-o', o.output]
  if (o.gpuLayers !== null) a.push('-ngl', String(o.gpuLayers))
  if (o.chunks) a.push('--chunks', String(o.chunks))
  if (o.threads) a.push('-t', String(o.threads))
  return a
}

export interface QuantizeEnded {
  /** The files' name before "-<TYPE>.gguf". */
  name: string
  /** The user stopped it, the quality measurement included. */
  stopped: boolean
  ok: boolean
  /** Types written, of those asked for. */
  made: number
  total: number
  measureFailed: boolean
}

export interface QuantizeDeps {
  /** The llama-server the engine uses; throws when there is none. */
  resolveExe: () => Promise<string>
  findPython: () => Promise<PythonCommand | null>
  models: () => ModelEntry[]
  modelsDir: () => string
  onProgress: (p: QuantizeProgress) => void
  onLog: (line: string) => void
  /** After each file is in place, so the library picks it up. */
  onWritten: () => void
  /** A job ended, however it ended. For notifications only. */
  onEnded?: (e: QuantizeEnded) => void
  checkoutLock?: CheckoutLock
  /** Free bytes on the drive of a folder (null = unknown); injectable for tests. */
  freeBytes?: (dir: string) => Promise<number | null>
  spawnProcess?: (command: string, args: string[], cwd: string) => ChildProcess
  /** Finds the tools; injectable for tests. */
  findTool?: (serverExe: string, name: string) => string | null
  findConverter?: (serverExe: string) => string | null
  /** How long a finished file that another program holds open is waited for; injectable for tests. */
  lockWaitMs?: number
  /** Keeps a file's quality numbers (the app's data folder); without it they only reach the dialog. */
  saveQuality?: (m: QualityMeasurement) => Promise<void>
}

async function statfsFree(dir: string): Promise<number | null> {
  try {
    const s = await fs.statfs(dir)
    return s.bavail * s.bsize
  } catch {
    return null
  }
}

/** Splits output into lines; progress bars end lines with \r. */
function lineSplitter(push: (line: string) => void): { feed: (c: Buffer | string) => void; flush: () => void } {
  let pending = ''
  // llama-perplexity prints "±" and "Δ": a character cut in two by the pipe is put together again.
  const utf8 = new StringDecoder('utf8')
  return {
    feed: (c) => {
      pending += typeof c === 'string' ? c : utf8.write(c)
      const parts = pending.split(/\r\n|\n|\r/)
      pending = parts.pop() ?? ''
      for (const l of parts) if (l.trim()) push(l)
    },
    flush: () => {
      pending += utf8.end()
      if (pending.trim()) push(pending)
      pending = ''
    }
  }
}

class Stopped extends Error {}

interface Plan {
  steps: { step: QuantizeStep; type?: string }[]
  input: string
  /** The folder the files go to. */
  outDir: string
  base: string
  keepSplit: boolean
  allowRequantize: boolean
  /** Bytes to keep free for the temporary file of the quality measurement (0 = none asked for). */
  measureBytes: number
  /** The source's own quantization label, for "measured against". */
  sourceQuantization?: string
}

export class QuantizeService {
  private progress: QuantizeProgress | null = null
  private proc: ChildProcess | null = null
  private stopped = false
  /** A start is still checking: a second one must not pass the same checks. */
  private starting = false
  private work: string | null = null
  /** The files of the model being moved into the library right now (one, or its shards). */
  private moving: { from: string; dest: string }[] = []

  constructor(private readonly deps: QuantizeDeps) {}

  active(): QuantizeProgress | null {
    return this.progress?.state === 'running' ? this.snapshot() : null
  }

  /** The last job of this run of the app, whatever its state. */
  last(): QuantizeProgress | null {
    return this.snapshot()
  }

  private snapshot(): QuantizeProgress | null {
    const p = this.progress
    return p ? { ...p, outputs: [...p.outputs], ...(p.measure ? { measure: { ...p.measure, results: [...p.measure.results] } } : {}) } : null
  }

  async status(): Promise<QuantizeToolsStatus> {
    let exe: string
    try {
      exe = await this.deps.resolveExe()
    } catch {
      return { quantize: null, imatrix: null, perplexity: null, converter: null, python: null, error: 'llama-server was not found, so the llama.cpp tools next to it cannot be located. Set the engine path in Settings.' }
    }
    const find = this.deps.findTool ?? findSiblingTool
    const quantize = find(exe, 'llama-quantize')
    const imatrix = find(exe, 'llama-imatrix')
    // Only the optional quality measurement needs it: missing, it is not an error of Quantize.
    const perplexity = find(exe, 'llama-perplexity')
    const converter = (this.deps.findConverter ?? findHfConverter)(exe)
    const py = await this.deps.findPython()
    const python = py ? [py.command, ...py.args].join(' ') : null
    const missing: string[] = []
    if (!quantize) missing.push(`llama-quantize${EXE} is not next to llama-server${EXE} (build the llama-quantize target too).`)
    return { quantize, imatrix, perplexity, converter, python, ...(missing.length ? { error: missing.join(' ') } : {}) }
  }

  stop(): void {
    if (this.progress?.state !== 'running') return
    this.stopped = true
    killTree(this.proc?.pid)
  }

  /** For app quit. */
  disposeSync(): void {
    this.stopped = true
    killTree(this.proc?.pid, true)
    // Quit between two shards: those already moved are taken out again, so no half model stays.
    if (this.moving.some((m) => existsSync(m.from))) {
      for (const m of this.moving.filter((m) => !existsSync(m.from))) {
        try {
          rmSync(m.dest, { force: true })
        } catch {
          // best effort, as for the work folder
        }
      }
    }
    this.removeWork()
  }

  private removeWork(): void {
    if (!this.work) return
    try {
      rmSync(this.work, { recursive: true, force: true, maxRetries: 3, retryDelay: 100 })
    } catch {
      // best effort; the folder is hidden from the library
    }
    this.work = null
  }

  async start(job: QuantizeJob): Promise<{ ok: true; jobId: string } | { ok: false; error: string }> {
    if (this.starting || this.progress?.state === 'running') return { ok: false, error: 'A quantization is already running.' }
    this.starting = true
    try {
      return await this.startNow(job)
    } finally {
      this.starting = false
    }
  }

  private async startNow(job: QuantizeJob): Promise<{ ok: true; jobId: string } | { ok: false; error: string }> {
    const bad = checkQuantizeJob(job)
    if (bad) return { ok: false, error: bad }
    const tools = await this.status()
    if (!tools.quantize) return { ok: false, error: tools.error ?? 'llama-quantize was not found.' }
    if (job.imatrix.kind === 'make' && !tools.imatrix) return { ok: false, error: `llama-imatrix${EXE} is not next to llama-server${EXE}; choose an importance matrix file instead.` }
    if (job.imatrix.kind === 'file' && !existsSync(job.imatrix.path)) return { ok: false, error: 'The importance matrix file does not exist.' }
    if (job.imatrix.kind === 'make' && !existsSync(job.imatrix.calibration)) return { ok: false, error: 'The calibration text file does not exist.' }
    if (job.measure && !tools.perplexity) return { ok: false, error: `llama-perplexity${EXE} is not next to llama-server${EXE} (build the llama-perplexity target too), so quality cannot be measured; turn Measure quality off.` }
    if (job.measure && !existsSync(job.measure.text)) return { ok: false, error: 'The text file to measure quality on does not exist.' }
    let py: PythonCommand | null = null
    if (job.source.kind === 'hf') {
      if (!tools.converter) return { ok: false, error: `${CONVERTER} was not found in the llama.cpp folder next to the llama-server the app uses.` }
      py = await this.deps.findPython()
      if (!py) return { ok: false, error: 'Python 3.8 or newer was not found (needed to convert a Hugging Face folder).' }
      if (!existsSync(join(job.source.folder, 'config.json'))) return { ok: false, error: 'The Hugging Face folder has no config.json.' }
    }
    const planned = await this.plan(job)
    if ('error' in planned) return { ok: false, error: planned.error }
    const jobId = `q-${Date.now().toString(36)}-${randomBytes(3).toString('hex')}`
    this.stopped = false
    this.progress = {
      jobId,
      state: 'running',
      step: planned.steps[0].step,
      type: planned.steps[0].type,
      index: 0,
      total: planned.steps.length,
      fraction: null,
      outputs: [],
      ...(job.measure ? { measure: { state: 'pending' as const, results: [] } } : {})
    }
    this.emit()
    void this.run(job, planned, tools, py).catch(() => undefined)
    return { ok: true, jobId }
  }

  /** Checks names and space, and lists the steps. */
  private async plan(job: QuantizeJob): Promise<Plan | { error: string }> {
    let input = ''
    let outDir: string
    let base: string
    let sourceBytes = 0
    let bits: number | null = null
    let allowRequantize = false
    let keepSplit = false
    let vocab: number | undefined
    let sourceQuantization: string | undefined
    if (job.source.kind === 'gguf') {
      const id = job.source.modelId
      const m = this.deps.models().find((x) => x.id === id && isLocalModel(x))
      if (!m) return { error: 'That model is not in the library.' }
      if (!isLlamaModel(m)) return { error: `${m.name} is a Basalt pack; only GGUF models can be quantized and measured.` }
      input = m.path
      sourceBytes = m.sizeBytes
      bits = sourceBpw(m.info?.quantization)
      vocab = m.info?.vocabSize
      sourceQuantization = m.info?.quantization
      allowRequantize = !!bits && bits < 16
      keepSplit = isSplitGguf(m.path)
      outDir = job.outFolder.trim() || dirname(m.path)
      base = cleanBaseName(job.baseName) || quantBaseName(m.path)
      if (isLowBitSource(m.info?.quantization)) this.deps.onLog(`Note: ${m.name} is already ${m.info?.quantization}; quantizing it again loses more than starting from F16 or BF16.`)
    } else {
      outDir = job.outFolder.trim() || this.deps.modelsDir()
      base = cleanBaseName(job.baseName) || cleanBaseName(basename(job.source.folder))
      sourceBytes = await folderBytes(job.source.folder, /\.(safetensors|bin)$/i)
      bits = 16
      sourceQuantization = job.source.convertType.toUpperCase()
    }
    if (!base) return { error: 'Give the files a name.' }
    if (!outDir || !existsSync(outDir) || !statSync(outDir).isDirectory()) return { error: 'The output folder does not exist.' }
    const shards = keepSplit ? new Set((await fs.readdir(outDir)).filter(isSplitGguf).map((n) => n.replace(/-\d{5}-of-\d{5}\.gguf$/i, '.gguf').toLowerCase())) : null
    const taken = job.types.map((t) => quantFileName(base, t)).filter((n) => existsSync(join(outDir, n)) || shards?.has(n.toLowerCase()))
    if (taken.length) return { error: `${taken.join(', ')} already exist${taken.length === 1 ? 's' : ''} in ${outDir}; choose another name.` }
    if (job.source.kind === 'hf' && job.source.keepConverted) {
      const conv = quantFileName(base, job.source.convertType.toUpperCase())
      if (existsSync(join(outDir, conv))) return { error: `${conv} already exists in ${outDir}; choose another name.` }
    }
    // Space: every output (the work folder is on the same drive, so moving a finished file out of it frees nothing), plus
    // the converted model, plus the temporary file of the quality measurement (written to the work folder too).
    const outputs = job.types.reduce((sum, t) => sum + (estimateQuantBytes(sourceBytes, bits, t) ?? 0), 0)
    const measureBytes = job.measure ? measureBaseBytes(vocab, job.measure.chunks) : 0
    const need = outputs + (job.source.kind === 'hf' ? sourceBytes : 0) + measureBytes + 512 * 1024 * 1024
    await removeStaleWork(outDir, this.deps.onLog)
    const free = await (this.deps.freeBytes ?? statfsFree)(outDir)
    if (free !== null && free < need) return { error: `Not enough free space in ${outDir}: about ${gb(need)} needed, ${gb(free)} free.` }
    const steps: Plan['steps'] = []
    if (job.source.kind === 'hf') steps.push({ step: 'convert' })
    if (job.imatrix.kind === 'make') steps.push({ step: 'imatrix' })
    for (const t of job.types) steps.push({ step: 'quantize', type: t })
    if (job.measure) {
      steps.push({ step: 'measureBase' })
      for (const t of job.types) steps.push({ step: 'measure', type: t })
    }
    return { steps, input, outDir, base, keepSplit, allowRequantize, measureBytes, sourceQuantization }
  }

  private emit(patch: Partial<QuantizeProgress> = {}): void {
    if (!this.progress) return
    this.progress = { ...this.progress, ...patch }
    this.deps.onProgress(this.snapshot()!)
  }

  private async run(job: QuantizeJob, plan: Plan, tools: QuantizeToolsStatus, py: PythonCommand | null): Promise<void> {
    let unlock: (() => void) | null = null
    /** The first file of each type, for the quality measurement. */
    const made: { type: string; path: string }[] = []
    try {
      this.work = join(plan.outDir, `.rulz-quantize-${randomBytes(4).toString('hex')}`)
      await fs.mkdir(this.work, { recursive: true })
      let input = plan.input
      let imatrix = job.imatrix.kind === 'file' ? job.imatrix.path : null
      let index = 0
      /** Moves the converted full-precision GGUF, kept on request, next to the outputs. */
      const keepConverted = async (): Promise<void> => {
        const moved = await this.moveOut(this.work!, plan.outDir, basename(input))
        this.progress!.outputs.push(...moved)
        if (moved.length) input = moved[0]
        this.deps.onWritten()
      }
      for (const s of plan.steps) {
        // The measurement comes after everything Quantize itself promised is in place.
        if (s.step === 'measureBase' || s.step === 'measure') break
        if (this.stopped) throw new Stopped()
        this.emit({ step: s.step, type: s.type, index, fraction: 0 })
        if (s.step === 'convert' && job.source.kind === 'hf') {
          const got = this.deps.checkoutLock?.take('quantize') ?? null
          if (typeof got === 'string') throw new Error(got)
          unlock = got
          const out = join(this.work, quantFileName(plan.base, job.source.convertType.toUpperCase()))
          const args = [...py!.args, tools.converter!, job.source.folder, '--outfile', out, '--outtype', job.source.convertType]
          await this.exec(py!.command, args, dirname(tools.converter!), convertLineProgress, { PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8' })
          unlock?.()
          unlock = null
          if (!existsSync(out)) throw new Error('The converter ended without writing the GGUF.')
          input = out
          // Kept from here on, whatever happens to the types. Should it not move now, it is tried again at the end.
          if (job.source.keepConverted) await keepConverted().catch((e) => this.deps.onLog(`Note: ${basename(out)} could not be moved yet: ${(e as Error).message || 'stopped'}`))
        } else if (s.step === 'imatrix' && job.imatrix.kind === 'make') {
          const out = join(this.work, `${plan.base}.imatrix.gguf`)
          let total: number | null = null
          const args = buildImatrixArgs({ model: input, calibration: job.imatrix.calibration, output: out, gpuLayers: job.imatrix.gpuLayers, chunks: job.imatrix.chunks, threads: job.threads })
          await this.exec(tools.imatrix!, args, dirname(tools.imatrix!), (line) => {
            const r = imatrixLineProgress(line, total)
            total = r.total
            return r.fraction
          })
          const written = existsSync(out) ? out : existsSync(out.replace(/\.gguf$/, '')) ? out.replace(/\.gguf$/, '') : null
          if (!written) throw new Error('llama-imatrix ended without writing the importance matrix.')
          imatrix = written
          // Kept next to the outputs at once: it can take hours to make, and a later type may fail or be stopped.
          const kept = join(plan.outDir, basename(written))
          if (!existsSync(kept)) {
            try {
              await this.rename(written, kept)
              imatrix = kept
              this.progress!.outputs.push(kept)
            } catch (e) {
              this.deps.onLog(`Note: the importance matrix ${basename(written)} could not be kept: ${(e as Error).message || 'stopped'}`)
            }
          }
        } else if (s.step === 'quantize' && s.type) {
          const name = quantFileName(plan.base, s.type)
          const out = join(this.work, name)
          const args = buildQuantizeArgs({
            input,
            output: out,
            type: s.type,
            imatrix,
            outputTensorType: job.outputTensorType,
            embeddingType: job.embeddingType,
            allowRequantize: plan.allowRequantize,
            keepSplit: plan.keepSplit,
            threads: job.threads
          })
          await this.exec(tools.quantize!, args, dirname(tools.quantize!), quantizeLineProgress)
          const moved = await this.moveOut(this.work, plan.outDir, name)
          if (!moved.length) throw new Error(`llama-quantize ended without writing ${name}.`)
          this.progress!.outputs.push(...moved)
          made.push({ type: s.type, path: moved[0] })
          this.deps.onWritten()
        }
        index++
        this.emit({ index, fraction: 1 })
      }
      if (job.source.kind === 'hf' && job.source.keepConverted && dirname(input) === this.work) await keepConverted()
      if (job.measure) await this.measure(job, plan, tools, input, made, index)
      this.emit({ state: 'done', index: plan.steps.length, fraction: null })
    } catch (e) {
      const stopped = e instanceof Stopped || this.stopped
      this.emit({ state: stopped ? 'cancelled' : 'failed', ...(stopped ? {} : { error: (e as Error).message }) })
    } finally {
      unlock?.()
      this.proc = null
      this.removeWork()
      try {
        this.deps.onEnded?.({ name: plan.base, stopped: this.stopped, ok: this.progress?.state === 'done', made: made.length, total: job.types.length, measureFailed: this.progress?.measure?.state === 'failed' })
      } catch (e) {
        console.warn(`After quantizing: ${(e as Error).message}`)
      }
    }
  }

  /**
   * The optional last part: the source is run over the text once, then each new file is compared with it. Never
   * throws and never touches the files already written: however it ends, the job itself is done, and what went wrong
   * is reported as the measurement's own state.
   */
  private async measure(job: QuantizeJob, plan: Plan, tools: QuantizeToolsStatus, reference: string, made: { type: string; path: string }[], firstIndex: number): Promise<void> {
    const choice = job.measure!
    const report = (patch: Partial<NonNullable<QuantizeProgress['measure']>>): void => {
      this.progress!.measure = { ...this.progress!.measure!, ...patch }
    }
    try {
      if (this.stopped) throw new Stopped()
      // Asked again now: the sizes before the run were estimates, and something else may have filled the drive since.
      const free = await (this.deps.freeBytes ?? statfsFree)(plan.outDir)
      if (free !== null && free < plan.measureBytes) throw new Error(`Not enough free space in ${plan.outDir} for the temporary file: about ${gb(plan.measureBytes)} needed, ${gb(free)} free.`)
      report({ state: 'running' })
      if (isLowBitSource(plan.sourceQuantization)) this.deps.onLog(`Note: the quality numbers compare each file with ${basename(reference)}, which is itself ${plan.sourceQuantization}, not with the original model.`)
      const outcome = await measureQuality(
        { reference, candidates: made.map((m) => m.path), text: choice.text, options: { chunks: choice.chunks, gpuLayers: choice.gpuLayers, threads: job.threads }, tempDir: this.work! },
        {
          run: async (args, progressOf) => {
            if (this.stopped) throw new Stopped()
            await this.exec(tools.perplexity!, args, dirname(tools.perplexity!), progressOf)
          },
          stopped: () => this.stopped,
          onStep: (s) =>
            s.kind === 'base'
              ? this.emit({ step: 'measureBase', type: undefined, index: firstIndex, fraction: 0 })
              : this.emit({ step: 'measure', type: made[s.index].type, index: firstIndex + 1 + s.index, fraction: 0 }),
          onResult: async (file, numbers) => {
            const s = await fs.stat(file)
            const m: QualityMeasurement = {
              path: file,
              sizeBytes: s.size,
              mtimeMs: s.mtimeMs,
              numbers,
              referenceName: basename(reference),
              ...(plan.sourceQuantization ? { referenceQuantization: plan.sourceQuantization } : {}),
              textName: basename(choice.text),
              measuredAt: Date.now()
            }
            // Saved first: the model's details read the saved copy when the dialog's numbers arrive. The dialog has
            // the numbers either way.
            await this.deps.saveQuality?.(m).catch((e) => this.deps.onLog(`Note: the quality numbers of ${basename(file)} could not be saved: ${(e as Error).message}`))
            report({ results: [...this.progress!.measure!.results, m] })
            this.emit()
          }
        }
      )
      if (outcome.failures.length) report({ state: 'failed', error: outcome.failures.map((f) => `${basename(f.file)}: ${f.error}`).join(' ') })
      else report({ state: 'done' })
    } catch (e) {
      if (e instanceof Stopped || this.stopped) report({ state: 'cancelled' })
      else report({ state: 'failed', error: (e as Error).message })
    }
  }

  /** Renames a finished file, waiting while another program holds it open; refuses to replace a file, also one that appears while waiting. */
  private async rename(from: string, to: string): Promise<void> {
    const end = Date.now() + (this.deps.lockWaitMs ?? LOCK_WAIT_MS)
    for (let wait = 100; ; wait = Math.min(wait * 2, 2000)) {
      if (existsSync(to)) throw new Error(`${basename(to)} appeared in ${dirname(to)} while quantizing; it was not replaced.`)
      try {
        return await fs.rename(from, to)
      } catch (e) {
        if (!LOCKED.has((e as NodeJS.ErrnoException).code ?? '')) throw e
        if (this.stopped) throw new Stopped()
        if (Date.now() >= end) {
          throw new Error(`${basename(to)} was finished but could not be moved into ${dirname(to)}: another program (often antivirus) holds it open, or the folder is not writable. Close that program or choose another folder, then start again. (${(e as Error).message})`)
        }
        await new Promise((r) => setTimeout(r, wait))
      }
    }
  }

  /**
   * Moves `name` (or its shards) from the work folder into place; refuses to replace a file. Returns the new paths.
   * All or nothing: when one shard cannot be moved, those already moved are taken out again.
   */
  private async moveOut(from: string, to: string, name: string): Promise<string[]> {
    const stem = name.replace(/\.gguf$/i, '')
    const files = (await fs.readdir(from)).filter((f) => f === name || (f.startsWith(`${stem}-`) && /-\d{5}-of-\d{5}\.gguf$/i.test(f)))
    const out: string[] = []
    this.moving = files.sort().map((f) => ({ from: join(from, f), dest: join(to, f) }))
    try {
      for (const { from: made, dest } of this.moving) {
        await this.rename(made, dest)
        out.push(dest)
      }
    } catch (e) {
      // recursive: only then are locked files tried again.
      for (const f of out) await fs.rm(f, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }).catch((err) => this.deps.onLog(`Note: ${f} is part of an incomplete model and could not be removed: ${(err as Error).message}`))
      throw e
    } finally {
      this.moving = []
    }
    return out
  }

  private exec(cmd: string, args: string[], cwd: string, progressOf: (line: string) => number | null, extraEnv: NodeJS.ProcessEnv = {}): Promise<void> {
    this.deps.onLog(`$ ${cmd} ${args.join(' ')}`)
    return new Promise((resolve, reject) => {
      let proc: ChildProcess
      try {
        proc = this.deps.spawnProcess
          ? this.deps.spawnProcess(cmd, args, cwd)
          : spawn(cmd, args, { cwd, env: { ...engineEnv(), ...extraEnv }, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] })
      } catch (e) {
        return reject(new Error(`Could not start ${basename(cmd)}: ${(e as Error).message}`))
      }
      this.proc = proc
      const tail: string[] = []
      let lastEmit = 0
      const push = (line: string): void => {
        tail.push(line)
        if (tail.length > 8) tail.shift()
        this.deps.onLog(line)
        const f = progressOf(line)
        const now = Date.now()
        if (f !== null && (now - lastEmit > 250 || f >= 1)) {
          lastEmit = now
          this.emit({ fraction: f })
        }
      }
      const out = lineSplitter(push)
      const err = lineSplitter(push)
      proc.stdout?.on('data', out.feed)
      proc.stderr?.on('data', err.feed)
      proc.once('error', (e) => reject(new Error(`Could not start ${basename(cmd)}: ${e.message}`)))
      proc.once('close', (code) => {
        out.flush()
        err.flush()
        if (this.stopped) return reject(new Stopped())
        if (code === 0) return resolve()
        const last = tail.filter((l) => /error|failed|exception|not supported|unknown/i.test(l)).pop() ?? tail[tail.length - 1] ?? ''
        reject(new Error(`${basename(cmd)} failed (exit code ${code})${last ? `: ${last.trim().slice(0, 300)}` : '.'}`))
      })
    })
  }
}

function gb(n: number): string {
  return `${(n / 1024 ** 3).toFixed(1)} GB`
}

async function folderBytes(dir: string, match: RegExp): Promise<number> {
  try {
    let total = 0
    for (const f of await fs.readdir(dir)) if (match.test(f)) total += (await fs.stat(join(dir, f))).size
    return total
  } catch {
    return 0
  }
}
