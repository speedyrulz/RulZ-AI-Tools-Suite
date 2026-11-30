// Quantize: runs the bundled Model Quantization Optimizer (mqo) in WSL with the ComfyUI venv, on the CPU only.
// One run at a time. A run builds in its own folder `~/.rulz-model-merger/quant/<jobId>/` and moves the result into
// `<models>/diffusion_models/quantized/` with `mv -n` (never overwrites). The service only ever deletes its own run's
// `<stem>.safetensors.partial` and built `<stem>.safetensors`; it never touches the models folder except for the move.
// It never talks to a ComfyUI server.
import { EventEmitter } from 'node:events'
import { readFileSync } from 'node:fs'
import { writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import type { OwnServerSettings } from '@shared/types'
import type { QuantInspect, QuantJob, QuantLogEvent, QuantProbe, QuantRecord, QuantSourceInfo, QuickQuantRecipe } from '@shared/quant'
import { moveNoOverwrite, resolveModelsDir, sourcePath, toUncPath } from '../merge/wslFiles'
import { toWslPath, type WslRunner } from '../server/wsl'
import {
  analyzeSource,
  buildMqoRecipe,
  exitMessage,
  isQuickFormat,
  LineSplitter,
  outputStem,
  parseBuildSummary,
  parseInspect,
  parseProbe,
  parseProgressLine,
  quickFailure
} from './logic'
import {
  buildCleanupScript,
  buildHashScript,
  buildInstallScript,
  buildListModelsScript,
  buildMqoScript,
  buildProbeScript,
  buildQuantStopScript,
  buildRunDirScript,
  buildStatScript,

  parseHash,
  parseInstall,
  parseListModels,
  parseManifest,
  parseRunDir,
  parseStat,
  type EngineManifest
} from './scripts'

export const LOG_MAX_LINES = 2000
const LOGS_KEPT = 20

export interface QuantServiceDeps {
  wsl: WslRunner
  settings: () => OwnServerSettings
  appVersion: string
  /** Windows folder that holds `mqo/` and `MQO_VERSION.json`. */
  engineDir: () => string
  /** Test hooks. */
  readManifest?: (engineDir: string) => string
  newId?: () => string
  now?: () => number
  toUnc?: (distro: string, absWslPath: string) => string
  writeText?: (uncPath: string, text: string) => Promise<void>
  /** Milliseconds between SIGINT and SIGKILL. Default 10000. */
  killMs?: number
  /** Milliseconds between batched log events. Default 250. */
  logMs?: number
  /** Minimum milliseconds between progress events. Default 200. */
  progressMs?: number
}

interface Proc {
  pid: number | null
  start: string | null
  killTimer: ReturnType<typeof setTimeout> | null
  exited: boolean
}

interface Active {
  job: QuantJob
  s: OwnServerSettings
  modelsAbs: string
  stem: string
  insp: QuantInspect
  proc: Proc | null
  cancelled: boolean
  /** Set once the move into the models folder has begun (a cancel then no longer applies). */
  moving: boolean
  logLines: string[]
  pending: string[]
  logTimer: ReturnType<typeof setTimeout> | null
  lastProgressAt: number
  finished: Promise<void>
}

class Cancelled extends Error {
  constructor() {
    super('The run was cancelled.')
  }
}

export class QuantService extends EventEmitter {
  private readonly jobs_: QuantJob[] = []
  private readonly logs = new Map<string, string[]>()
  private active: Active | null = null
  private busy = false
  /** Set by dispose(): a start whose checks are still running gives up instead of launching a build. */
  private disposed = false

  constructor(private readonly d: QuantServiceDeps) {
    super()
  }

  private now(): number {
    return (this.d.now ?? Date.now)()
  }

  private unc(distro: string, p: string): string {
    return (this.d.toUnc ?? toUncPath)(distro, p)
  }

  private writeText(distro: string, absWslPath: string, text: string): Promise<void> {
    const unc = this.unc(distro, absWslPath)
    return (this.d.writeText ?? ((p, t) => writeFile(p, t, 'utf8')))(unc, text)
  }

  jobs(): QuantJob[] {
    return this.jobs_.map((j) => ({ ...j })).sort((a, b) => b.createdAt - a.createdAt)
  }

  log(jobId: string): string {
    const lines = this.logs.get(jobId)
    if (!lines) throw new Error('That run is not known.')
    return lines.length ? `${lines.join('\n')}\n` : ''
  }

  // ---- engine ----

  private manifest(): EngineManifest {
    const dir = this.d.engineDir()
    let text: string
    try {
      text = (this.d.readManifest ?? ((e) => readFileSync(join(e, 'MQO_VERSION.json'), 'utf8')))(dir)
    } catch {
      throw new Error('The bundled engine is missing from this app (engine/MQO_VERSION.json).')
    }
    return parseManifest(text)
  }

  private installing: Promise<{ dir: string; manifest: EngineManifest }> | null = null

  /** Installs the bundled engine in WSL when it is missing or differs; returns the absolute install folder. Calls that
   *  overlap (the page probes and inspects at once) share one install, so two copies never replace each other. */
  private ensureInstalled(): Promise<{ dir: string; manifest: EngineManifest }> {
    if (!this.installing) {
      this.installing = this.installOnce().finally(() => {
        this.installing = null
      })
    }
    return this.installing
  }

  private async installOnce(): Promise<{ dir: string; manifest: EngineManifest }> {
    const manifest = this.manifest()
    const s = this.d.settings()
    const src = toWslPath(join(this.d.engineDir(), 'mqo'))
    const r = await this.d.wsl.run(s.distro, buildInstallScript(manifest, src), { timeoutMs: 180000 })
    const parsed = parseInstall(r.stdout)
    if ('error' in parsed) throw new Error(parsed.error)
    if (r.code !== 0) throw new Error(`The engine install failed: ${r.stderr.trim() || 'WSL did not answer'}`)
    return { dir: parsed.dir, manifest }
  }

  async probe(): Promise<QuantProbe> {
    const s = this.d.settings()
    let manifest: EngineManifest | null = null
    let installed = false
    let installError: string | null = null
    try {
      const r = await this.ensureInstalled()
      manifest = r.manifest
      installed = true
    } catch (e) {
      installError = (e as Error).message
      try {
        manifest = this.manifest()
      } catch {
        manifest = null
      }
    }
    const r = await this.d.wsl.run(s.distro, buildProbeScript(s), { timeoutMs: 150000 })
    return parseProbe(r.stdout, {
      engineVersion: manifest?.version ?? null,
      engineCommit: manifest?.commit ?? null,
      installed,
      installError
    })
  }

  // ---- files ----

  async list(): Promise<string[]> {
    const s = this.d.settings()
    const modelsAbs = await resolveModelsDir(this.d.wsl, s.distro, s)
    const r = await this.d.wsl.run(s.distro, buildListModelsScript(modelsAbs), { timeoutMs: 30000 })
    if (r.code !== 0) throw new Error(`Could not list the diffusion models folder: ${r.stderr.trim() || 'WSL did not answer'}`)
    return parseListModels(r.stdout)
  }

  async inspect(name: string): Promise<QuantSourceInfo> {
    return (await this.inspectFull(name, this.d.settings())).info
  }

  private async inspectFull(
    name: string,
    s: OwnServerSettings
  ): Promise<{ info: QuantSourceInfo; insp: QuantInspect | null; modelsAbs: string; file: string }> {
    const modelsAbs = await resolveModelsDir(this.d.wsl, s.distro, s)
    const file = sourcePath(modelsAbs, 'diffusion', name)
    const rel = file.slice(`${modelsAbs.replace(/\/+$/, '')}/diffusion_models/`.length)
    const stat = parseStat((await this.d.wsl.run(s.distro, buildStatScript(file, modelsAbs), { timeoutMs: 20000 })).stdout)
    if (stat.sizeBytes === null) {
      return { info: analyzeSource(rel, null, null, 'The file was not found in the diffusion models folder.', stat.freeBytes), insp: null, modelsAbs, file }
    }
    let installDir: string
    try {
      installDir = (await this.ensureInstalled()).dir
    } catch (e) {
      return { info: analyzeSource(rel, stat.sizeBytes, null, `The engine could not be installed in WSL: ${(e as Error).message}`, stat.freeBytes), insp: null, modelsAbs, file }
    }
    const script = buildMqoScript(s, { cwd: installDir, installDir, args: ['inspect', file, '--json'], identity: false })
    const r = await this.d.wsl.run(s.distro, script, { timeoutMs: 180000 })
    let insp: QuantInspect | null = null
    let error: string | null = null
    if (r.code === 0) {
      try {
        insp = parseInspect(r.stdout)
      } catch (e) {
        error = (e as Error).message
      }
    } else {
      error = quickFailure(r.code, r.stderr, r.stdout)
    }
    return { info: analyzeSource(rel, stat.sizeBytes, insp, error, stat.freeBytes), insp, modelsAbs, file }
  }

  // ---- run ----

  async start(recipe: QuickQuantRecipe): Promise<QuantJob> {
    if (this.busy) throw new Error('A quantize run is already going. Wait for it or cancel it first.')
    this.busy = true
    let a: Active
    try {
      if (!recipe || typeof recipe !== 'object') throw new Error('No recipe was given.')
      if (!isQuickFormat(recipe.format)) throw new Error('Choose int8_convrot or nvfp4.')
      const stem = outputStem(String(recipe.outputName ?? ''))
      const s = structuredClone(this.d.settings())
      const checked = await this.inspectFull(String(recipe.source ?? ''), s)
      if (checked.info.problems.length || !checked.insp) throw new Error(checked.info.problems.join(' ') || 'The source file cannot be quantized.')
      const id = (this.d.newId ?? (() => `q-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`))()
      const rd = await this.d.wsl.run(s.distro, buildRunDirScript(id), { timeoutMs: 15000 })
      const runDir = parseRunDir(rd.stdout)
      if (!runDir) throw new Error(`The run folder was not made: ${/RULZ_ERR=([^\r\n]*)/.exec(rd.stdout)?.[1] ?? (rd.stderr.trim() || 'WSL did not answer')}`)
      const job: QuantJob = {
        id,
        kind: 'quick',
        recipe: { source: checked.info.name, format: recipe.format, outputName: stem },
        status: 'running',
        stage: 'install',
        createdAt: this.now(),
        finishedAt: null,
        progress: null,
        error: null,
        output: null,
        runDir
      }
      a = {
        job,
        s,
        modelsAbs: checked.modelsAbs,
        stem,
        insp: checked.insp,
        proc: null,
        cancelled: false,
        moving: false,
        logLines: [],
        pending: [],
        logTimer: null,
        lastProgressAt: 0,
        finished: Promise.resolve()
      }
      // The app began to quit while the checks above ran: start nothing that would outlive it.
      if (this.disposed) throw new Error('The app is closing.')
    } catch (e) {
      this.busy = false
      throw e
    }
    this.active = a
    this.jobs_.push(a.job)
    this.logs.set(a.job.id, a.logLines)
    while (this.logs.size > LOGS_KEPT) {
      const oldest = this.logs.keys().next().value
      if (oldest === undefined || oldest === a.job.id) break
      this.logs.delete(oldest)
    }
    this.emitJob(a)
    a.finished = this.execute(a).finally(() => {
      this.active = null
      this.busy = false
    })
    return { ...a.job }
  }

  cancel(jobId: string): QuantJob {
    const a = this.active
    if (!a || a.job.id !== jobId || a.job.status !== 'running') {
      const known = this.jobs_.find((j) => j.id === jobId)
      if (!known) throw new Error('That run is not known.')
      return { ...known }
    }
    // Once the finished file is being moved into the models folder the run completes; there is nothing left to stop.
    if (!a.moving) {
      a.cancelled = true
      void this.terminate(a)
    }
    return { ...a.job }
  }

  /** Cancels the running quantize (if any) and waits until it has cleaned up. */
  async dispose(): Promise<void> {
    this.disposed = true
    const a = this.active
    if (!a) return
    if (!a.moving) {
      a.cancelled = true
      await this.terminate(a)
    }
    await a.finished.catch(() => undefined)
  }

  private async terminate(a: Active): Promise<void> {
    const p = a.proc
    if (!p || p.exited || p.pid === null || p.start === null) return
    if (p.killTimer) return
    try {
      await this.d.wsl.run(a.s.distro, buildQuantStopScript(p.pid, 'INT', p.start), { timeoutMs: 15000 })
    } catch {
      // The process may be gone already.
    }
    if (p.exited || p.killTimer) return
    const pid = p.pid
    const start = p.start
    p.killTimer = setTimeout(() => {
      if (p.exited) return
      void this.d.wsl.run(a.s.distro, buildQuantStopScript(pid, 'KILL', start), { timeoutMs: 15000 }).catch(() => undefined)
    }, this.d.killMs ?? 10000)
  }

  private emitJob(a: Active): void {
    this.emit('job', { ...a.job, progress: a.job.progress ? { ...a.job.progress } : null })
  }

  private setStage(a: Active, stage: QuantJob['stage']): void {
    a.job.stage = stage
    this.emitJob(a)
  }

  private addLog(a: Active, line: string): void {
    a.logLines.push(line)
    if (a.logLines.length > LOG_MAX_LINES) a.logLines.splice(0, a.logLines.length - LOG_MAX_LINES)
    a.pending.push(line)
    if (!a.logTimer) a.logTimer = setTimeout(() => this.flushLog(a), this.d.logMs ?? 250)
  }

  private flushLog(a: Active): void {
    if (a.logTimer) clearTimeout(a.logTimer)
    a.logTimer = null
    if (a.pending.length === 0) return
    // Every batch ends with a line break, so the renderer can append batches as they come.
    const text = `${a.pending.join('\n')}\n`
    a.pending = []
    const ev: QuantLogEvent = { jobId: a.job.id, text }
    this.emit('log', ev)
  }

  private onProgress(a: Active, done: number, total: number): void {
    const t = this.now()
    a.job.progress = { done, total: a.job.progress?.total || total }
    if (done >= a.job.progress.total || t - a.lastProgressAt >= (this.d.progressMs ?? 200)) {
      a.lastProgressAt = t
      this.emitJob(a)
    }
  }

  /** Spawns a script, keeps its pid + start time (for cancel), logs every line and returns what it printed. */
  private runTracked(
    a: Active,
    script: string,
    onLine: (line: string, stream: 'out' | 'err') => void
  ): Promise<{ code: number | null; stdout: string; stderr: string }> {
    return new Promise((resolve) => {
      const proc: Proc = { pid: null, start: null, killTimer: null, exited: false }
      a.proc = proc
      let stdout = ''
      let stderr = ''
      let done = false
      const finish = (code: number | null): void => {
        if (done) return
        done = true
        proc.exited = true
        if (proc.killTimer) clearTimeout(proc.killTimer)
        for (const l of outS.flush()) handle(l, 'out')
        for (const l of errS.flush()) handle(l, 'err')
        if (a.proc === proc) a.proc = null
        resolve({ code, stdout, stderr })
      }
      const outS = new LineSplitter()
      const errS = new LineSplitter()
      const handle = (line: string, stream: 'out' | 'err'): void => {
        if (stream === 'out') {
          const pid = /^RULZ_PID=(\d+)$/.exec(line)
          if (pid) {
            proc.pid = Number(pid[1])
            if (a.cancelled) void this.terminate(a)
            return
          }
          const st = /^RULZ_START=(\d*)$/.exec(line)
          if (st) {
            proc.start = st[1] || null
            if (a.cancelled) void this.terminate(a)
            return
          }
          stdout += `${line}\n`
        } else stderr += `${line}\n`
        this.addLog(a, line)
        onLine(line, stream)
      }
      let child: ReturnType<WslRunner['spawn']>
      try {
        child = this.d.wsl.spawn(a.s.distro, script)
      } catch (e) {
        stderr = (e as Error).message
        this.addLog(a, stderr)
        finish(null)
        return
      }
      child.stdout?.on('data', (c: Buffer | string) => {
        for (const l of outS.push(c.toString())) handle(l.replace(/\0/g, ''), 'out')
      })
      child.stderr?.on('data', (c: Buffer | string) => {
        for (const l of errS.push(c.toString())) handle(l.replace(/\0/g, ''), 'err')
      })
      child.on('error', (e) => {
        stderr += `${e.message}\n`
        finish(null)
      })
      child.on('close', (code) => finish(code))
    })
  }

  private async execute(a: Active): Promise<void> {
    const { job, s } = a
    const ensureNotCancelled = (): void => {
      if (a.cancelled) throw new Cancelled()
    }
    let failedInMove = false
    try {
      // install
      const { dir: installDir, manifest } = await this.ensureInstalled()
      ensureNotCancelled()

      // hash
      this.setStage(a, 'hash')
      const source = sourcePath(a.modelsAbs, 'diffusion', job.recipe.source)
      const h = await this.runTracked(a, buildHashScript(source), () => undefined)
      ensureNotCancelled()
      const sha = parseHash(h.stdout)
      if (h.code !== 0 || !sha) throw new Error(`The source file could not be read for its checksum: ${h.stderr.trim() || `exit code ${h.code}`}`)

      // recipe
      const mqoRecipe = buildMqoRecipe(a.insp, job.recipe.source, sha, job.recipe.format, a.stem)
      const recipePath = `${job.runDir}/recipe.json`
      await this.writeText(s.distro, recipePath, `${JSON.stringify(mqoRecipe, null, 2)}\n`)
      const total = Object.keys(mqoRecipe.layers as Record<string, string>).length
      if (total === 0) throw new Error('No layer of this file accepts that format.')

      // build
      this.setStage(a, 'build')
      job.progress = { done: 0, total }
      this.emitJob(a)
      const builtPath = `${job.runDir}/${a.stem}.safetensors`
      const script = buildMqoScript(s, {
        cwd: job.runDir as string,
        installDir: `${installDir}`,
        args: ['build', recipePath, '--model', source, '--out', builtPath],
        identity: true
      })
      const b = await this.runTracked(a, script, (line, stream) => {
        if (stream !== 'err') return
        const p = parseProgressLine(line)
        if (p) this.onProgress(a, p.done, total)
      })
      ensureNotCancelled()
      if (b.code !== 0) throw new Error(exitMessage(b.code, `${b.stderr}${b.stdout}`))
      job.progress = { done: total, total }
      this.emitJob(a)
      const summary = parseBuildSummary(b.stdout)

      // sidecar
      const record: QuantRecord = {
        app: 'RulZ Model Merger',
        appVersion: this.d.appVersion,
        kind: 'quick-quantize',
        createdAt: new Date(this.now()).toISOString(),
        recipe: job.recipe,
        engineCommit: manifest.commit,
        sourceSha256: sha,
        mqoRecipe
      }
      await this.writeText(s.distro, `${builtPath}.recipe.json`, `${JSON.stringify(record, null, 2)}\n`)

      // move
      ensureNotCancelled()
      a.moving = true
      this.setStage(a, 'move')
      failedInMove = true
      const diffusionDir = `${a.modelsAbs.replace(/\/+$/, '')}/diffusion_models`
      const moved = await moveNoOverwrite(this.d.wsl, s.distro, builtPath, `${diffusionDir}/quantized`)
      failedInMove = false
      let sizeBytes = summary?.bytes ?? 0
      if (!sizeBytes) sizeBytes = parseStat((await this.d.wsl.run(s.distro, buildStatScript(moved.path, a.modelsAbs), { timeoutMs: 20000 })).stdout).sizeBytes ?? 0
      job.output = {
        wslPath: moved.path,
        modelName: moved.path.startsWith(`${diffusionDir}/`) ? moved.path.slice(diffusionDir.length + 1) : `quantized/${moved.path.split('/').pop()}`,
        sizeBytes,
        layers: summary?.layers ?? {},
        sidecarPath: moved.sidecar
      }
      job.status = 'done'
    } catch (e) {
      if (e instanceof Cancelled) {
        job.status = 'cancelled'
        job.error = null
      } else {
        job.status = 'error'
        job.error = (e as Error).message
        if (failedInMove) job.error += ` The built file was kept in ${job.runDir}.`
      }
    }
    // Cleanup: only this run's own partial and built files (the built file stays when it could not be moved).
    if (job.status !== 'done') {
      try {
        const r = await this.d.wsl.run(s.distro, buildCleanupScript(job.runDir as string, a.stem, !failedInMove), { timeoutMs: 60000 })
        if (r.code !== 0) this.addLog(a, `Could not remove the partial files: ${r.stderr.trim() || `exit code ${r.code}`}`)
      } catch (e) {
        this.addLog(a, `Could not remove the partial files: ${(e as Error).message}`)
      }
    }
    job.finishedAt = this.now()
    this.flushLog(a)
    try {
      await this.writeText(s.distro, `${job.runDir}/run.log`, `${a.logLines.join('\n')}\n`)
    } catch {
      // The log file is a convenience.
    }
    this.emitJob(a)
  }
}
