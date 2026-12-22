// "Extract a LoRA": what model B changed from model A, saved as a LoRA. One extract at a time, computed on the CPU by
// extract_lora.py on Windows (ComfyUI's Python, its own process inside a job object); a running ComfyUI server is not
// used or touched.
//
// Files: the script and its job file are written into a private folder `<baseDir>\lora-merge\<jobId>\`, where the LoRA
// is saved too. The finished file and its `.recipe.json` sidecar are moved without overwriting into
// `<models>\loras\extracted\`. The service only ever deletes its own named files in that folder, then the empty folder.
import { EventEmitter } from 'node:events'
import { mkdir, unlink, writeFile } from 'node:fs/promises'
import { win32 } from 'node:path'
import {
  EXTRACT_SUBFOLDER,
  type ExtractCheck,
  type ExtractInspectRequest,
  type ExtractJob,
  type ExtractRecipe,
  type ExtractRecord
} from '@shared/extract'
import type { MergeSourceKind } from '@shared/merge'
import type { OwnServerSettings } from '@shared/types'
import { resolveStagingDir } from '../loras/files'
import { BusyError } from '../queue/busy'
import { sanitizeOutputName } from '../merge/graph'
import { describeModelFile } from '../merge/inspect'
import { MoveUnfinishedError, moveNoOverwrite, resolveModelsDir, sidecarKeptNote, sourcePath } from '../merge/modelFiles'
import { readSafetensorsHeader, type SafetensorsHeader } from '../models/safetensors'
import { ranOutOfMemory, runChild, stopChild, type ChildContext, type ChildSpec, type Proc } from '../proc/childRun'
import { baseDirOf } from '../server/launch'
import { Leftovers, withNote } from '../win/leftovers'
import { namePartProblem } from '../win/paths'
import { rmdirWithRetry } from '../win/retry'
import { freeMemoryBytes, freeSpaceBytes } from '../win/system'
import { checkExtract, isExtractRank, RANK_PROBLEM, type ExtractSource } from './check'
import pythonScript from './extract_lora.py?raw'
import { listModelNames } from './list'
import { buildExtractSpec, minKnown, parseExtractLine, type ExtractSummary } from './scripts'
import { extractFileProblem } from './verify'

const GIB = 1024 ** 3

export interface ExtractServiceDeps {
  settings: () => OwnServerSettings
  appVersion: string
  /** The folder with winhost.py and ctrlc.py (engine/win), which start and stop the script. */
  helpersDir: string
  /** How long each step of stopping the process waits before the next one: Ctrl+C, closing its job, taskkill (default 5 s). */
  killMs?: number
  /** How long app quit waits for an extract that is being stopped or moved into loras/ (default 60 s). */
  disposeWaitMs?: number
  /** Minimum milliseconds between progress events (default 200). */
  progressMs?: number
  /** True while another heavy job (Compare models) runs: an extract does not start then. */
  otherRunning?: () => boolean
  /** True while a merge of fine-tunes runs. */
  combineRunning?: () => boolean
  /** Test hooks. */
  readHeader?: (path: string) => Promise<SafetensorsHeader>
  newId?: () => string
  now?: () => number
  /** Makes the folder for the job files (default: <baseDir>\\lora-merge). */
  stagingDir?: (baseDir: string) => Promise<string>
  /** Free bytes of the drive holding a folder. */
  freeSpace?: (dir: string) => Promise<number | null>
  /** Free memory in bytes. */
  freeMemory?: () => number | null
  moveFile?: typeof moveNoOverwrite
  /** Starts the program (default: through the process host). */
  start?: ChildContext['start']
  writeText?: (path: string, text: string) => Promise<void>
  unlinkFile?: (path: string) => Promise<void>
  removeDir?: (path: string) => Promise<void>
  makeDir?: (path: string) => Promise<void>
  /** Where notes about leftover files go (default: the console). */
  log?: (text: string) => void
}

interface Active {
  job: ExtractJob
  s: OwnServerSettings
  modelsAbs: string
  jobDir: string
  proc: Proc | null
  cancelled: boolean
  /** Settles when the run has cleaned up. */
  finished: Promise<void>
}

interface Prepared {
  check: ExtractCheck
  modelsAbs: string
  headers: { a: SafetensorsHeader | null; b: SafetensorsHeader | null }
}

/** The process did not answer the stop signals (or was never named), so it is not known whether it ended. */
class StopUnconfirmedError extends Error {
  constructor() {
    super('The extract was cancelled, but Windows did not confirm that its process ended. It may go on using the processor and memory for a while; nothing will be saved.')
  }
}

export class ExtractService extends EventEmitter {
  private readonly jobs_: ExtractJob[] = []
  private active: Active | null = null
  private busy = false
  /** Set when the app quits: a start still on its way does not begin an extract. */
  private disposed = false

  constructor(private readonly d: ExtractServiceDeps) {
    super()
  }

  private now(): number {
    return (this.d.now ?? Date.now)()
  }

  /** An extract is starting or running. */
  get isBusy(): boolean {
    return this.busy
  }

  jobs(): ExtractJob[] {
    return this.jobs_.map((j) => ({ ...j })).sort((x, y) => y.createdAt - x.createdAt)
  }

  async models(kind: MergeSourceKind): Promise<string[]> {
    if (kind !== 'checkpoint' && kind !== 'diffusion') throw new Error('Choose checkpoints or diffusion models.')
    const modelsAbs = await resolveModelsDir(this.d.settings())
    return listModelNames(modelsAbs, kind)
  }

  /** The smaller free space of the models folder and the folder the job writes to first. */
  private async diskFree(modelsAbs: string, s: OwnServerSettings): Promise<number | null> {
    const free = this.d.freeSpace ?? freeSpaceBytes
    return minKnown(await Promise.all([free(modelsAbs), free(baseDirOf(s))]))
  }

  private memoryFree(): number | null {
    const n = (this.d.freeMemory ?? freeMemoryBytes)()
    return typeof n === 'number' && Number.isFinite(n) && n > 0 ? n : null
  }

  private async prepare(req: ExtractInspectRequest, s: OwnServerSettings): Promise<Prepared> {
    if (req?.kind !== 'checkpoint' && req?.kind !== 'diffusion') throw new Error('Choose checkpoints or diffusion models.')
    const modelsAbs = await resolveModelsDir(s)
    const source = async (name: unknown): Promise<ExtractSource | null> => {
      if (typeof name !== 'string' || !name.trim()) return null
      try {
        const header = await (this.d.readHeader ?? readSafetensorsHeader)(sourcePath(modelsAbs, req.kind, name))
        return { info: describeModelFile(name, header), header }
      } catch (e) {
        return { info: describeModelFile(name, null, (e as Error).message), header: null }
      }
    }
    const [a, b, diskFreeBytes] = await Promise.all([source(req.a), source(req.b), this.diskFree(modelsAbs, s)])
    const check = checkExtract({ kind: req.kind, rank: req.rank, a, b, ramFreeBytes: this.memoryFree(), diskFreeBytes })
    return { check, modelsAbs, headers: { a: a?.header ?? null, b: b?.header ?? null } }
  }

  async inspect(req: ExtractInspectRequest): Promise<ExtractCheck> {
    return (await this.prepare(req, this.d.settings())).check
  }

  async start(raw: ExtractRecipe): Promise<ExtractJob> {
    if (this.disposed) throw new Error('The app is closing.')
    if (this.busy) throw new BusyError('An extract is already running.')
    if (this.d.otherRunning?.()) throw new BusyError('A comparison is running. Wait for it or cancel it.')
    if (this.d.combineRunning?.()) throw new BusyError('A merge of fine-tunes is running. Wait for it or cancel it.')
    this.busy = true
    try {
      if (!isExtractRank(raw?.rank)) throw new Error(RANK_PROBLEM)
      const name = typeof raw.outputName === 'string' ? raw.outputName.trim() : ''
      if (!name) throw new Error('Give the LoRA a name.')
      // sanitizeOutputName falls back to "merged" for an empty result; a name with no letter or digit is refused instead.
      if (!/[A-Za-z0-9]/.test(name)) throw new Error('The name has no usable letters or digits.')
      const s = this.d.settings()
      const { check, modelsAbs, headers } = await this.prepare(raw, s)
      if (check.problems.length) throw new Error(check.problems.join(' '))
      const recipe: ExtractRecipe = { kind: raw.kind, a: raw.a, b: raw.b, rank: raw.rank, outputName: sanitizeOutputName(name) }
      // A name such as "con" is a device on Windows, whatever comes after it.
      const nameProblem = namePartProblem(`${recipe.outputName}.safetensors`)
      if (nameProblem) throw new Error(`The name "${recipe.outputName}" cannot be used as a file name on Windows: ${nameProblem}.`)
      const staging = await (this.d.stagingDir ?? resolveStagingDir)(s.baseDir)
      if (this.disposed) throw new Error('The app is closing.')
      const id = (this.d.newId ?? (() => `extract-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`))()
      const job: ExtractJob = { id, recipe, status: 'running', createdAt: this.now(), finishedAt: null, progress: null, error: null, output: null }
      const a: Active = { job, s, modelsAbs, jobDir: win32.join(staging, id), proc: null, cancelled: false, finished: Promise.resolve() }
      this.active = a
      this.jobs_.push(job)
      this.emitJob(job)
      // The limit leaves room over the estimate (mapped files count while they are in use), but never more than is free.
      const need = check.ramNeededBytes ?? 8 * GIB
      const memCapBytes = Math.max(need, Math.min(Math.max(need * 1.5, need + 4 * GIB), check.ramFreeBytes ?? Infinity))
      a.finished = this.run(a, memCapBytes, { a: headers.a?.headerSha256 ?? null, b: headers.b?.headerSha256 ?? null }).finally(() => {
        if (this.active === a) this.active = null
        this.busy = false
      })
      return { ...job }
    } catch (e) {
      // Not started: the busy flag is only kept while a job runs (released by run()).
      if (!this.active) this.busy = false
      throw e
    }
  }

  private emitJob(job: ExtractJob): void {
    this.emit('job', { ...job })
  }

  private end(job: ExtractJob, status: 'done' | 'error' | 'cancelled', error: string | null): void {
    job.status = status
    job.error = error
    job.progress = null
    job.finishedAt = this.now()
    this.emitJob(job)
  }

  private async run(a: Active, memCapBytes: number, sourceHeaderSha256: ExtractRecord['sourceHeaderSha256']): Promise<void> {
    const { job, s, jobDir } = a
    const { recipe } = job
    const write = this.d.writeText ?? ((p: string, t: string) => writeFile(p, t, 'utf8'))
    const scriptPath = win32.join(jobDir, 'extract_lora.py')
    const jobPath = win32.join(jobDir, 'job.json')
    const outPath = win32.join(jobDir, `${recipe.outputName}.safetensors`)
    const helpers = [scriptPath, jobPath]
    const results = [`${outPath}.partial`, outPath, `${outPath}.recipe.json`]
    // Only a folder this job made itself is ever written to or cleaned.
    let ownsDir = false
    // Only a file or folder that is already gone is silent; anything else that stays is logged and named in the job's message.
    const left = new Leftovers(this.d.log)
    /** Removes these files and then the folder (unless `keepFolder`); returns one sentence naming what could not go, or null. */
    const remove = async (paths: string[], keepFolder = false): Promise<string | null> => {
      if (!ownsDir) return null
      for (const p of paths) await left.attempt(p, () => (this.d.unlinkFile ?? unlink)(p))
      // A file that stays keeps its folder from going: the file is named, not the folder as well.
      if (!keepFolder && !left.any) await left.attempt(jobDir, () => (this.d.removeDir ?? ((p: string) => rmdirWithRetry(p)))(jobDir))
      return left.sentence()
    }
    // Set when the move into loras/ failed: the finished LoRA then stays in the job's folder.
    let keepResult = false
    try {
      await (this.d.makeDir ?? (async (p: string) => void (await mkdir(p))))(jobDir)
      ownsDir = true
      const record: ExtractRecord = {
        app: 'RulZ Model Merger',
        appVersion: this.d.appVersion,
        kind: 'extract',
        jobId: job.id,
        createdAt: new Date(job.createdAt).toISOString(),
        recipe,
        sourceHeaderSha256
      }
      const recordText = JSON.stringify(record)
      const jobFile = {
        kind: recipe.kind,
        a: sourcePath(a.modelsAbs, recipe.kind, recipe.a),
        b: sourcePath(a.modelsAbs, recipe.kind, recipe.b),
        rank: recipe.rank,
        out: outPath,
        metadata: { rulz_model_merger: recordText }
      }
      // A Windows checkout bundles the script with CRLF; it is written with LF as the repository has it.
      await write(scriptPath, pythonScript.replace(/\r\n/g, '\n'))
      await write(jobPath, `${JSON.stringify(jobFile, null, 2)}\n`)

      const summary = a.cancelled ? null : await this.compute(a, buildExtractSpec(s, { jobDir, scriptPath, jobPath, memCapBytes }))
      if (a.cancelled || !summary) {
        this.end(job, 'cancelled', await remove([...helpers, ...results]))
        return
      }

      job.status = 'saving'
      job.progress = null
      this.emitJob(job)
      const header = await (this.d.readHeader ?? readSafetensorsHeader)(outPath)
      const bad = extractFileProblem(header, { rank: recipe.rank, summary, record: recordText })
      if (bad) throw new Error(`The saved LoRA is not complete: ${bad}. It was not kept. Try again.`)
      await write(`${outPath}.recipe.json`, `${JSON.stringify(record, null, 2)}\n`)
      const lorasDir = win32.join(a.modelsAbs, 'loras')
      let moved: Awaited<ReturnType<typeof moveNoOverwrite>>
      try {
        moved = await (this.d.moveFile ?? moveNoOverwrite)(outPath, win32.join(lorasDir, EXTRACT_SUBFOLDER))
      } catch (e) {
        keepResult = true
        if (e instanceof MoveUnfinishedError) throw e
        throw new Error(`${(e as Error).message} The extracted LoRA was kept at ${outPath}.`)
      }
      // The finished file is in its place; the job's scripts and folder go (a recipe file that stayed behind keeps the folder).
      const leftNote = await remove(helpers)
      // The name ComfyUI lists the LoRA by: below the loras folder, with "/" separators.
      const rel = win32.relative(lorasDir, moved.path)
      const name = rel && !rel.startsWith('..') && !win32.isAbsolute(rel) ? rel.split('\\').join('/') : `${EXTRACT_SUBFOLDER}/${win32.basename(moved.path)}`
      job.output = {
        wslPath: moved.path,
        loraName: name,
        sizeBytes: summary.bytes,
        layers: summary.layers,
        diffs: summary.diffs,
        unchanged: summary.unchanged,
        unmatched: summary.unmatched,
        unmatchedSample: summary.unmatchedSample,
        kept: summary.kept,
        quantized: summary.quantized,
        verify: { ok: true, message: [verifyMessage(summary), moved.sourceKept, moved.leftover, sidecarKeptNote(moved), leftNote].filter(Boolean).join(' ') },
        sidecarPath: moved.sidecar
      }
      this.end(job, 'done', null)
    } catch (e) {
      if (e instanceof StopUnconfirmedError) {
        // The process may still be running and holding these files: nothing is deleted.
        this.end(job, 'error', withNote(e.message, ownsDir ? `The job files were kept in ${jobDir} because the process may still be running. Delete that folder by hand once it has ended.` : null))
        return
      }
      // After a failed move the finished LoRA stays in the job's folder, so the folder stays too.
      const note = await remove(keepResult ? helpers : [...helpers, ...results], keepResult)
      if (a.cancelled) this.end(job, 'cancelled', note)
      else this.end(job, 'error', withNote((e as Error).message || 'The extract failed.', note))
    }
  }

  private ctx(): ChildContext {
    return { helpersDir: this.d.helpersDir, killMs: this.d.killMs ?? 5000, start: this.d.start }
  }

  /** Runs the Python process to its end. Resolves with its result, or null when it was cancelled. */
  private async compute(a: Active, spec: ChildSpec): Promise<ExtractSummary | null> {
    const { job } = a
    let error: string | null = null
    let result: { summary: ExtractSummary | null } | null = null
    let lastEmit = 0
    const onOut = (line: string): void => {
      const l = parseExtractLine(line)
      if (l?.type === 'error') error = l.message
      else if (l?.type === 'result') result = l
      else if (l?.type === 'progress' && !a.cancelled) {
        job.progress = { done: l.done, total: l.total }
        const t = this.now()
        if (l.done === 0 || l.done >= l.total || t - lastEmit >= (this.d.progressMs ?? 200)) {
          lastEmit = t
          this.emitJob(job)
        }
      }
    }
    const { code, lost, lastErrLine } = await runChild(a, this.ctx(), spec, onOut)
    if (lost) throw new StopUnconfirmedError()
    if (a.cancelled) return null
    if (error) throw new Error(error)
    const summary = (result as { summary: ExtractSummary | null } | null)?.summary
    if (code === 0 && summary) return summary
    // The memory limit of the job (or Windows itself) ended it: an exit code of the system, or Python's own last words.
    if (ranOutOfMemory(code, lastErrLine)) throw new Error('The extract was stopped because it ran out of memory. Close other programs or use a lower rank.')
    if (code === 0) throw new Error('The extract ended without a result. Nothing was saved.')
    throw new Error(`The extract stopped unexpectedly${code === null ? '' : ` (code ${code})`}${lastErrLine ? `: ${lastErrLine.slice(0, 300)}` : '.'}`)
  }

  /** Ctrl+C to this job's process, then closing its job and taskkill when it is still there; then stop waiting for it. */
  private stop(a: Active): Promise<void> {
    return stopChild(a, this.ctx())
  }

  async cancel(id: string): Promise<ExtractJob> {
    const a = this.active
    if (!a || a.job.id !== id) {
      const j = this.jobs_.find((x) => x.id === id)
      if (!j) throw new Error('That extract is not known.')
      return { ...j }
    }
    if (a.job.status === 'saving') throw new Error('The LoRA is being saved and can no longer be cancelled.')
    a.cancelled = true
    void this.stop(a)
    await a.finished
    return { ...a.job }
  }

  /** For app quit: no new extract starts; a running one is cancelled and its files removed. One that is being saved
   *  finishes. Never holds the quit for longer than disposeWaitMs. */
  async dispose(): Promise<void> {
    this.disposed = true
    const a = this.active
    if (!a) return
    const ended = a.job.status === 'saving' ? a.finished : this.cancel(a.job.id).then(() => undefined, () => a.finished)
    let timer: ReturnType<typeof setTimeout> | undefined
    await Promise.race([
      ended,
      new Promise<void>((r) => {
        timer = setTimeout(r, this.d.disposeWaitMs ?? 60_000)
        timer.unref?.()
      })
    ])
    clearTimeout(timer)
  }
}

function verifyMessage(s: ExtractSummary): string {
  const n = (count: number, one: string, many: string): string => `${count} ${count === 1 ? one : many}`
  const parts = [`Read back and complete: ${n(s.layers, 'layer', 'layers')} and ${n(s.diffs, 'small weight', 'small weights')}.`]
  if (s.tables > 0) parts.push(`${n(s.tables, 'fixed table differs', 'fixed tables differ')} between A and B; a LoRA cannot change those.`)
  return parts.join(' ')
}
