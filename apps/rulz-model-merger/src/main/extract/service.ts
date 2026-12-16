// "Extract a LoRA": what model B changed from model A, saved as a LoRA. One extract at a time, computed on the CPU by
// extract_lora.py in WSL (ComfyUI's Python, its own process); a running ComfyUI server is not used or touched.
//
// Files: the script and its job file are written into a private folder `<baseDir>/lora-merge/<jobId>/` inside WSL, where
// the LoRA is saved too. The finished file and its `.recipe.json` sidecar are moved without overwriting into
// `<models>/loras/extracted/`. The service only ever deletes its own named files in that folder, then the empty folder.
import { EventEmitter } from 'node:events'
import { mkdir, rmdir, unlink, writeFile } from 'node:fs/promises'
import { StringDecoder } from 'node:string_decoder'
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
import { sanitizeOutputName } from '../merge/graph'
import { describeModelFile } from '../merge/inspect'
import { freeMemoryBytes, MoveUnfinishedError, moveNoOverwrite, resolveModelsDir, sourcePath, toUncPath } from '../merge/wslFiles'
import { readSafetensorsHeader, type SafetensorsHeader } from '../models/safetensors'
import { LineSplitter } from '../quant/logic'
import { buildQuantStopScript, parseListModels } from '../quant/scripts'
import type { WslRunner } from '../server/wsl'
import { checkExtract, isExtractRank, RANK_PROBLEM, type ExtractSource } from './check'
import pythonScript from './extract_lora.py?raw'
import { buildExtractScript, buildFreeSpaceScript, buildListSourcesScript, parseExtractLine, parseFreeSpace, type ExtractSummary } from './scripts'
import { extractFileProblem } from './verify'

const GIB = 1024 ** 3

export interface ExtractServiceDeps {
  wsl: WslRunner
  settings: () => OwnServerSettings
  appVersion: string
  /** How long after SIGINT a still running process is killed (default 5 s). */
  killMs?: number
  /** How long app quit waits for an extract that is being stopped or moved into loras/ (default 60 s). */
  disposeWaitMs?: number
  /** Minimum milliseconds between progress events (default 200). */
  progressMs?: number
  /** Test hooks. */
  readHeader?: (uncPath: string) => Promise<SafetensorsHeader>
  newId?: () => string
  now?: () => number
  toUnc?: (distro: string, absWslPath: string) => string
  writeText?: (uncPath: string, text: string) => Promise<void>
  unlinkFile?: (uncPath: string) => Promise<void>
  removeDir?: (uncPath: string) => Promise<void>
  makeDir?: (uncPath: string) => Promise<void>
}

/** The running Python process. A signal goes only to this pid with this start time. */
interface Proc {
  pid: number | null
  start: string | null
  exited: boolean
  stopping: boolean
  /** Ends the wait when the process cannot be reached any more. */
  giveUp: () => void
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
    super('The extract was cancelled, but WSL did not confirm that its process ended. It may go on using the processor and memory for a while; nothing will be saved.')
  }
}

const quietly = async (fn: () => Promise<void>): Promise<void> => {
  try {
    await fn()
  } catch {
    // Already gone: nothing else to do for a file of this job.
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

  private unc(distro: string, p: string): string {
    return (this.d.toUnc ?? toUncPath)(distro, p)
  }

  jobs(): ExtractJob[] {
    return this.jobs_.map((j) => ({ ...j })).sort((x, y) => y.createdAt - x.createdAt)
  }

  async models(kind: MergeSourceKind): Promise<string[]> {
    if (kind !== 'checkpoint' && kind !== 'diffusion') throw new Error('Choose checkpoints or diffusion models.')
    const s = this.d.settings()
    const modelsAbs = await resolveModelsDir(this.d.wsl, s.distro, s)
    const r = await this.d.wsl.run(s.distro, buildListSourcesScript(modelsAbs, kind), { timeoutMs: 30000 })
    if (r.code !== 0) throw new Error(`Could not list the models folder: ${r.stderr.trim() || 'WSL did not answer'}`)
    return parseListModels(r.stdout)
  }

  private async prepare(req: ExtractInspectRequest, s: OwnServerSettings): Promise<Prepared> {
    if (req?.kind !== 'checkpoint' && req?.kind !== 'diffusion') throw new Error('Choose checkpoints or diffusion models.')
    const modelsAbs = await resolveModelsDir(this.d.wsl, s.distro, s)
    const source = async (name: unknown): Promise<ExtractSource | null> => {
      if (typeof name !== 'string' || !name.trim()) return null
      try {
        const header = await (this.d.readHeader ?? readSafetensorsHeader)(this.unc(s.distro, sourcePath(modelsAbs, req.kind, name)))
        return { info: describeModelFile(name, header), header }
      } catch (e) {
        return { info: describeModelFile(name, null, (e as Error).message), header: null }
      }
    }
    const [a, b, ramFreeBytes, space] = await Promise.all([
      source(req.a),
      source(req.b),
      freeMemoryBytes(this.d.wsl, s.distro),
      this.d.wsl.run(s.distro, buildFreeSpaceScript(modelsAbs, s.baseDir), { timeoutMs: 15000 })
    ])
    const check = checkExtract({ kind: req.kind, rank: req.rank, a, b, ramFreeBytes, diskFreeBytes: parseFreeSpace(space.stdout) })
    return { check, modelsAbs, headers: { a: a?.header ?? null, b: b?.header ?? null } }
  }

  async inspect(req: ExtractInspectRequest): Promise<ExtractCheck> {
    return (await this.prepare(req, this.d.settings())).check
  }

  async start(raw: ExtractRecipe): Promise<ExtractJob> {
    if (this.disposed) throw new Error('The app is closing.')
    if (this.busy) throw new Error('An extract is already running.')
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
      const staging = await resolveStagingDir(this.d.wsl, s.distro, s.baseDir)
      if (this.disposed) throw new Error('The app is closing.')
      const id = (this.d.newId ?? (() => `extract-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`))()
      const job: ExtractJob = { id, recipe, status: 'running', createdAt: this.now(), finishedAt: null, progress: null, error: null, output: null }
      const a: Active = { job, s, modelsAbs, jobDir: `${staging}/${id}`, proc: null, cancelled: false, finished: Promise.resolve() }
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
    const scriptPath = `${jobDir}/extract_lora.py`
    const jobPath = `${jobDir}/job.json`
    const outPath = `${jobDir}/${recipe.outputName}.safetensors`
    const helpers = [scriptPath, jobPath]
    const results = [`${outPath}.partial`, outPath, `${outPath}.recipe.json`]
    // Only a folder this job made itself is ever written to or cleaned.
    let ownsDir = false
    const remove = async (paths: string[]): Promise<void> => {
      if (!ownsDir) return
      for (const p of paths) await quietly(() => (this.d.unlinkFile ?? unlink)(this.unc(s.distro, p)))
      await quietly(() => (this.d.removeDir ?? rmdir)(this.unc(s.distro, jobDir)))
    }
    // Set when the move into loras/ failed: the finished LoRA then stays in the job's folder.
    let keepResult = false
    try {
      await (this.d.makeDir ?? (async (p: string) => void (await mkdir(p))))(this.unc(s.distro, jobDir))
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
      // A Windows checkout bundles the script with CRLF.
      await write(this.unc(s.distro, scriptPath), pythonScript.replace(/\r\n/g, '\n'))
      await write(this.unc(s.distro, jobPath), `${JSON.stringify(jobFile, null, 2)}\n`)

      const summary = a.cancelled ? null : await this.compute(a, buildExtractScript(s, { jobDir, scriptPath, jobPath, memCapBytes }))
      if (a.cancelled || !summary) {
        await remove([...helpers, ...results])
        this.end(job, 'cancelled', null)
        return
      }

      job.status = 'saving'
      job.progress = null
      this.emitJob(job)
      const header = await (this.d.readHeader ?? readSafetensorsHeader)(this.unc(s.distro, outPath))
      const bad = extractFileProblem(header, { rank: recipe.rank, summary, record: recordText })
      if (bad) throw new Error(`The saved LoRA is not complete: ${bad}. It was not kept. Try again.`)
      await write(this.unc(s.distro, `${outPath}.recipe.json`), `${JSON.stringify(record, null, 2)}\n`)
      const lorasDir = `${a.modelsAbs.replace(/\/+$/, '')}/loras`
      let moved: Awaited<ReturnType<typeof moveNoOverwrite>>
      try {
        moved = await moveNoOverwrite(this.d.wsl, s.distro, outPath, `${lorasDir}/${EXTRACT_SUBFOLDER}`)
      } catch (e) {
        keepResult = true
        if (e instanceof MoveUnfinishedError) throw e
        throw new Error(`${(e as Error).message} The extracted LoRA was kept at ${outPath}.`)
      }
      await remove(helpers)
      const name = moved.path.startsWith(`${lorasDir}/`) ? moved.path.slice(lorasDir.length + 1) : `${EXTRACT_SUBFOLDER}/${moved.path.split('/').pop()}`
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
        verify: { ok: true, message: verifyMessage(summary) },
        sidecarPath: moved.sidecar
      }
      this.end(job, 'done', null)
    } catch (e) {
      await remove(keepResult ? helpers : [...helpers, ...results])
      if (a.cancelled && !(e instanceof StopUnconfirmedError)) this.end(job, 'cancelled', null)
      else this.end(job, 'error', (e as Error).message || 'The extract failed.')
    }
  }

  /** Runs the Python process to its end. Resolves with its result, or null when it was cancelled. */
  private async compute(a: Active, script: string): Promise<ExtractSummary | null> {
    const { job } = a
    let error: string | null = null
    let result: { summary: ExtractSummary | null } | null = null
    let lastErrLine = ''
    let lastEmit = 0
    let lost = false
    const code = await new Promise<number | null>((resolve, reject) => {
      const child = this.d.wsl.spawn(a.s.distro, script)
      const proc: Proc = { pid: null, start: null, exited: false, stopping: false, giveUp: () => undefined }
      a.proc = proc
      const onOut = (line: string): void => {
        const l = parseExtractLine(line)
        if (l?.type === 'pid') proc.pid = l.pid
        else if (l?.type === 'start') {
          proc.start = l.start
          // Cancelled before the process could be named.
          if (a.cancelled) void this.stop(a)
        } else if (l?.type === 'error') error = l.message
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
      const onErr = (line: string): void => {
        if (line.trim()) lastErrLine = line.trim()
      }
      const streams = [
        { from: child.stdout, dec: new StringDecoder('utf8'), split: new LineSplitter(), handle: onOut },
        { from: child.stderr, dec: new StringDecoder('utf8'), split: new LineSplitter(), handle: onErr }
      ]
      for (const st of streams) {
        st.from?.on('data', (c: Buffer | string) => {
          for (const l of st.split.push(typeof c === 'string' ? c : st.dec.write(c))) st.handle(l.replace(/\0/g, ''))
        })
      }
      const finish = (exit: number | null): void => {
        if (proc.exited) return
        for (const st of streams) for (const l of [...st.split.push(st.dec.end()), ...st.split.flush()]) st.handle(l.replace(/\0/g, ''))
        proc.exited = true
        a.proc = null
        resolve(exit)
      }
      proc.giveUp = () => {
        lost = true
        child.kill()
        finish(null)
      }
      child.on('error', (e) => {
        proc.exited = true
        a.proc = null
        reject(new Error(`WSL could not be started: ${e.message}`))
      })
      child.on('close', finish)
    })
    if (lost) throw new StopUnconfirmedError()
    if (a.cancelled) return null
    if (error) throw new Error(error)
    const summary = (result as { summary: ExtractSummary | null } | null)?.summary
    if (code === 0 && summary) return summary
    // Killed by the memory limit: wsl.exe reports the signal itself (9, measured), a shell in between 128 + 9.
    if (code === 9 || code === 137) throw new Error('The extract was stopped because it ran out of memory. Close other programs or use a lower rank.')
    if (code === 0) throw new Error('The extract ended without a result. Nothing was saved.')
    throw new Error(`The extract stopped unexpectedly${code === null ? '' : ` (code ${code})`}${lastErrLine ? `: ${lastErrLine.slice(0, 300)}` : '.'}`)
  }

  /** SIGINT to this job's process, SIGKILL when it is still there after killMs; then stop waiting for it. */
  private async stop(a: Active): Promise<void> {
    const p = a.proc
    if (!p || p.exited || p.stopping) return
    // Not named yet: the start line calls this again. Without one, stop waiting after a while.
    const named = p.pid !== null && p.start !== null
    const wait = (): Promise<void> => new Promise((r) => setTimeout(r, this.d.killMs ?? 5000))
    if (!named) {
      await wait()
      if (!p.exited && !p.stopping) p.giveUp()
      return
    }
    p.stopping = true
    for (const signal of ['INT', 'KILL'] as const) {
      await this.d.wsl.run(a.s.distro, buildQuantStopScript(p.pid as number, signal, p.start as string), { timeoutMs: 15000 }).catch(() => undefined)
      if (p.exited) return
      await wait()
      if (p.exited) return
    }
    p.giveUp()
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
