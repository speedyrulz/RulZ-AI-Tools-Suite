// Quantize: runs the bundled Model Quantization Optimizer (mqo) in WSL with the ComfyUI venv, on the CPU only.
// One run at a time. A run builds in its own folder `~/.rulz-model-merger/quant/<jobId>/` and moves the result into
// `<models>/diffusion_models/quantized/` with `mv -n` (never overwrites). The service only ever deletes its own run's
// `<stem>.safetensors.partial` and built `<stem>.safetensors`; it never touches the models folder except for the move.
// It never talks to a ComfyUI server.
import { EventEmitter } from 'node:events'
import { readFileSync } from 'node:fs'
import { readFile, stat, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import type { GridTemplateInfo } from '@shared/grid'
import type { GpuInfo, OwnServerSettings } from '@shared/types'
import type {
  QuantFormat,
  QuantInspect,
  QuantJob,
  QuantLogEvent,
  QuantMeasureCheck,
  QuantMeasureIssue,
  QuantMeasureJob,
  QuantMeasureRequest,
  QuantMix,
  QuantMixBuildRequest,
  QuantOptimizerSettings,
  QuantProbe,
  QuantRecord,
  QuantReport,
  QuantReportMeta,
  QuantSourceInfo,
  QuickQuantRecipe
} from '@shared/quant'
import type { MixAssignment, MixEstimate } from '@shared/quantOptimizer'
import * as realOptimizer from '@shared/quantOptimizer'
import { buildMeasureWorkflow, inspectTemplate } from '../grid/template'
import { moveNoOverwrite, resolveModelsDir, sourcePath, toUncPath } from '../merge/wslFiles'
import { shellQuote, toWslPath, type WslRunner } from '../server/wsl'
import {
  baseName,
  buildCaptureSizeScript,
  buildCheckEnvScript,
  buildDeleteCapturesScript,
  buildFindFilesScript,
  buildJobJson,
  buildMeasureScript,
  deviceIssues,
  flattenLoaderNames,
  measureJobName,
  measureRuns,
  measureWarnings,
  measureWorkflowProblem,
  nameClashes,
  parseCaptureSize,
  parseCheckEnv,
  parseFoundFiles,
  parseMeasureLine,
  safeModelName,
  validateMeasureRequest,
  workflowFiles,
  type WorkflowFile
} from './measure'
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
  buildResolveComfyScript,
  buildRunDirScript,
  buildStatScript,
  isRunDir,
  parseComfyRoot,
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
  /** The report store (Q2/Q3); calls that need it fail with a plain message when it is missing. */
  reports?: QuantReportsApi
  /** The optimizer (defaults to src/shared/quantOptimizer). */
  optimizer?: QuantOptimizerApi
  /** NVIDIA cards (nvidia-smi on Windows); default listGpus. */
  listGpus?: () => Promise<GpuInfo[]>
  /** Compute capability per GPU index; missing = unknown. */
  computeCaps?: () => Promise<Record<number, number>>
  /** Index of the GPU the app's own ComfyUI server is starting or running on, or null. */
  ownServerGpu?: () => number | null
  /** Reads a Windows file as text; throws a plain Error when it is too large or unreadable. */
  readFileText?: (path: string, maxBytes: number) => Promise<string>
  /** Windows file dialogs (null = cancelled). */
  pickOpen?: (what: 'workflow' | 'report') => Promise<string | null>
  pickSave?: (defaultName: string) => Promise<string | null>
  /** Writes a Windows file (utf8). */
  writeLocal?: (path: string, text: string) => Promise<void>
  /** Reads a WSL file as text (the finished report). Default: through the UNC path, then `cat` in WSL. */
  readText?: (uncPath: string) => Promise<string>
}

/** What the service needs from src/main/quant/reports.ts. */
export interface QuantReportsApi {
  list(): Promise<QuantReportMeta[]>
  get(id: string): Promise<{ meta: QuantReportMeta; report: QuantReport; mixes: QuantMix[] }>
  add(text: string, opts: { origin: 'measured' | 'imported'; source: string | null; measureJobId: string | null }): Promise<QuantReportMeta>
  setSource(id: string, source: string | null): Promise<QuantReportMeta>
  saveMixes(id: string, mixes: QuantMix[]): Promise<QuantMix[]>
  remove(id: string): Promise<void>
}

export interface QuantOptimizerApi {
  computeAssignments(report: QuantReport, settings: QuantOptimizerSettings): MixAssignment
  computeEstimates(report: QuantReport, assignments: Record<string, QuantFormat>): MixEstimate
  makeRecipe(report: QuantReport, reportSha256: string, settings: QuantOptimizerSettings, assignment: MixAssignment, outputStem: string): Record<string, unknown>
}

const WORKFLOW_MAX_BYTES = 5 * 1024 * 1024
const REPORT_MAX_BYTES = 64 * 1024 * 1024
const ENV_CACHE_MS = 60000

type AnyJob = QuantJob | QuantMeasureJob

interface Proc {
  pid: number | null
  start: string | null
  killTimer: ReturnType<typeof setTimeout> | null
  exited: boolean
}

/** What a measurement needs after its start checks. */
interface MeasurePrep {
  modelsAbs: string
  modelPath: string
  modelNode: string
  workflow: Record<string, unknown>
  extraFiles: Array<{ comfy_folder: string; name: string; source: string }>
  systemdRun: boolean
}

interface Active {
  job: AnyJob
  s: OwnServerSettings
  modelsAbs: string
  stem: string
  /** null for a measurement. */
  insp: QuantInspect | null
  /** A saved mix: its mqo recipe and the checksum the source file must have. */
  mixPlan: { recipe: Record<string, unknown>; modelSha256: string } | null
  /** A measurement: the settings of its script. */
  measure: { req: QuantMeasureRequest; systemdRun: boolean; installDir: string } | null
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
  private readonly jobs_: AnyJob[] = []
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
    return this.jobs_
      .filter((j): j is QuantJob => j.kind !== 'measure')
      .map((j) => ({ ...j }))
      .sort((a, b) => b.createdAt - a.createdAt)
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

  /** Everything a quantize or mix build needs is checked before this: registers the run and starts it. */
  private launch(a: Active, exec: (a: Active) => Promise<void>): void {
    this.active = a
    this.jobs_.push(a.job)
    this.logs.set(a.job.id, a.logLines)
    while (this.logs.size > LOGS_KEPT) {
      const oldest = this.logs.keys().next().value
      if (oldest === undefined || oldest === a.job.id) break
      this.logs.delete(oldest)
    }
    this.emitJob(a)
    a.finished = exec(a).finally(() => {
      this.active = null
      this.busy = false
    })
  }

  private newActive(job: AnyJob, s: OwnServerSettings, modelsAbs: string, stem: string, insp: QuantInspect | null): Active {
    return {
      job,
      s,
      modelsAbs,
      stem,
      insp,
      mixPlan: null,
      measure: null,
      proc: null,
      cancelled: false,
      moving: false,
      logLines: [],
      pending: [],
      logTimer: null,
      lastProgressAt: 0,
      finished: Promise.resolve()
    }
  }

  private newJobId(): string {
    return (this.d.newId ?? (() => `q-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`))()
  }

  private async makeRunDir(s: OwnServerSettings, id: string): Promise<string> {
    const rd = await this.d.wsl.run(s.distro, buildRunDirScript(id), { timeoutMs: 15000 })
    const runDir = parseRunDir(rd.stdout)
    if (!runDir) throw new Error(`The run folder was not made: ${/RULZ_ERR=([^\r\n]*)/.exec(rd.stdout)?.[1] ?? (rd.stderr.trim() || 'WSL did not answer')}`)
    return runDir
  }

  async start(recipe: QuickQuantRecipe): Promise<QuantJob> {
    if (this.busy) throw new Error('A quantize or measuring run is already going. Wait for it or cancel it first.')
    this.busy = true
    let a: Active
    try {
      if (!recipe || typeof recipe !== 'object') throw new Error('No recipe was given.')
      if (!isQuickFormat(recipe.format)) throw new Error('Choose int8_convrot or nvfp4.')
      const stem = outputStem(String(recipe.outputName ?? ''))
      const s = structuredClone(this.d.settings())
      const checked = await this.inspectFull(String(recipe.source ?? ''), s)
      if (checked.info.problems.length || !checked.insp) throw new Error(checked.info.problems.join(' ') || 'The source file cannot be quantized.')
      const id = this.newJobId()
      const runDir = await this.makeRunDir(s, id)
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
      a = this.newActive(job, s, checked.modelsAbs, stem, checked.insp)
      // The app began to quit while the checks above ran: start nothing that would outlive it.
      if (this.disposed) throw new Error('The app is closing.')
    } catch (e) {
      this.busy = false
      throw e
    }
    this.launch(a, (x) => this.execute(x))
    return { ...(a.job as QuantJob) }
  }

  /** Builds a saved mix of a report into a model file. The recipe is made here from the saved mix, never taken from the page. */
  async buildMix(req: QuantMixBuildRequest): Promise<QuantJob> {
    if (this.busy) throw new Error('A quantize or measuring run is already going. Wait for it or cancel it first.')
    this.busy = true
    let a: Active
    try {
      if (!req || typeof req !== 'object') throw new Error('No mix was given.')
      const { meta, report, mixes } = await this.storedReport(String(req.reportId ?? ''))
      const mix = mixes.find((m) => m.id === req.mixId)
      if (!mix) throw new Error('That mix is not known.')
      if (!meta.source) throw new Error('Pick the model file this report was measured on first.')
      const stem = outputStem(String(req.outputName ?? ''))
      const opt = this.optimizer()
      const assignment = opt.computeAssignments(report, mix.settings)
      const estimate = opt.computeEstimates(report, assignment.assignments)
      const mqoRecipe = opt.makeRecipe(report, meta.reportSha256, mix.settings, assignment, stem)
      const layers = (mqoRecipe.layers ?? {}) as Record<string, string>
      if (Object.keys(layers).length === 0) throw new Error('This mix leaves every layer as stored, so there is nothing to build.')
      const s = structuredClone(this.d.settings())
      const checked = await this.inspectFull(meta.source, s)
      if (checked.info.problems.length || !checked.insp) throw new Error(checked.info.problems.join(' ') || 'The source file cannot be quantized.')
      const id = this.newJobId()
      const runDir = await this.makeRunDir(s, id)
      const job: QuantJob = {
        id,
        kind: 'mix',
        mix: { reportId: meta.id, mixId: mix.id, mixName: mix.name, estimate: { bytes: estimate.bytes, stepMs: estimate.stepMs, sumRelMse: estimate.sumRelMse } },
        recipe: { source: checked.info.name, format: 'mix', outputName: stem },
        status: 'running',
        stage: 'install',
        createdAt: this.now(),
        finishedAt: null,
        progress: null,
        error: null,
        output: null,
        runDir
      }
      a = this.newActive(job, s, checked.modelsAbs, stem, checked.insp)
      a.mixPlan = { recipe: mqoRecipe, modelSha256: meta.modelSha256.toLowerCase() }
      if (this.disposed) throw new Error('The app is closing.')
    } catch (e) {
      this.busy = false
      throw e
    }
    this.launch(a, (x) => this.execute(x))
    return { ...(a.job as QuantJob) }
  }

  // ---- measuring: workflow and check ----

  private reportStore(): QuantReportsApi {
    if (!this.d.reports) throw new Error('The report store is not available.')
    return this.d.reports
  }

  private optimizer(): QuantOptimizerApi {
    return this.d.optimizer ?? realOptimizer
  }

  private async readLocal(path: string, maxBytes: number): Promise<string> {
    if (this.d.readFileText) return this.d.readFileText(path, maxBytes)
    const st = await stat(path)
    if (!st.isFile()) throw new Error('That is not a file.')
    if (st.size > maxBytes) throw new Error(`The file is larger than ${Math.round(maxBytes / 1024 / 1024)} MB.`)
    const text = await readFile(path, 'utf8')
    return text.charCodeAt(0) === 0xfeff ? text.slice(1) : text
  }

  /** Reads a calibration workflow like the Sweep page reads a template. */
  async loadWorkflow(path?: string): Promise<GridTemplateInfo | null> {
    const p = path ?? (this.d.pickOpen ? await this.d.pickOpen('workflow') : null)
    if (!p) return null
    const failed = (error: string): GridTemplateInfo => ({
      path: p,
      name: baseName(p),
      error,
      warnings: [],
      modelLoader: null,
      promptInput: null,
      seedInputs: [],
      imageOutputs: [],
      defaultPrompt: null
    })
    let json: unknown
    try {
      const text = await this.readLocal(p, WORKFLOW_MAX_BYTES)
      try {
        json = JSON.parse(text)
      } catch {
        return failed('The file is not valid JSON.')
      }
    } catch (e) {
      return failed((e as Error).message)
    }
    const info = inspectTemplate(json, p)
    if (!info.error) {
      const problem = measureWorkflowProblem(info)
      if (problem) info.error = problem
    }
    info.warnings = measureWarnings(info.warnings)
    return info
  }

  private envCache: { key: string; at: number; value: { systemdRun: boolean; lpips: string | null } } | null = null

  private async envFacts(s: OwnServerSettings): Promise<{ systemdRun: boolean; lpips: string | null }> {
    const key = `${s.distro}|${s.comfyDir}|${s.python}`
    if (this.envCache && this.envCache.key === key && this.now() - this.envCache.at < ENV_CACHE_MS) return this.envCache.value
    let value = { systemdRun: false, lpips: null as string | null }
    try {
      const r = await this.d.wsl.run(s.distro, buildCheckEnvScript(s), { timeoutMs: 30000 })
      value = parseCheckEnv(r.stdout)
    } catch {
      // WSL did not answer: treat the tools as missing.
    }
    this.envCache = { key, at: this.now(), value }
    return value
  }

  /** The checks of quant:checkMeasure; `prep` is set when nothing blocks. */
  private async checkInternal(req: QuantMeasureRequest, ignoreBusy: boolean): Promise<{ check: QuantMeasureCheck; prep: MeasurePrep | null }> {
    const issues: QuantMeasureIssue[] = []
    const add = (level: QuantMeasureIssue['level'], code: string, message: string): void => {
      issues.push({ level, code, message })
    }
    const problems = validateMeasureRequest(req)
    for (const m of problems) add('block', 'invalid-request', m)
    const valid = req && typeof req === 'object'
    const runs = valid && Array.isArray(req.prompts) && Array.isArray(req.seeds) ? measureRuns(req) : 0
    const extraFiles: QuantMeasureCheck['extraFiles'] = []
    let workflowWarnings: string[] = []
    if (!ignoreBusy && this.busy) add('block', 'busy', 'A quantize or measuring run is already going. Wait for it or cancel it first.')
    if (!valid) return { check: { issues, extraFiles, workflowWarnings, runs }, prep: null }

    const s = structuredClone(this.d.settings())
    // source
    let modelsAbs: string | null = null
    let modelPath: string | null = null
    if (typeof req.source === 'string' && req.source.trim() !== '') {
      try {
        const checked = await this.inspectFull(req.source, s)
        modelsAbs = checked.modelsAbs
        modelPath = checked.file
        for (const m of checked.info.problems) add('block', 'source', m)
        for (const m of checked.info.warnings) add('info', 'source-warning', m)
      } catch (e) {
        add('block', 'source', (e as Error).message)
      }
    }
    if (!modelsAbs) {
      try {
        modelsAbs = await resolveModelsDir(this.d.wsl, s.distro, s)
      } catch {
        modelsAbs = null
      }
    }

    // workflow and the files it loads
    let workflow: Record<string, unknown> | null = null
    let modelNode: string | null = null
    const resolved: Array<{ comfy_folder: string; name: string; source: string }> = []
    if (typeof req.workflowPath === 'string' && req.workflowPath.trim() !== '') {
      try {
        const text = await this.readLocal(req.workflowPath, WORKFLOW_MAX_BYTES)
        let json: unknown
        try {
          json = JSON.parse(text)
        } catch {
          throw new Error('The workflow file is not valid JSON.')
        }
        const info = inspectTemplate(json, req.workflowPath)
        const problem = measureWorkflowProblem(info)
        if (problem) throw new Error(problem)
        workflowWarnings = measureWarnings(info.warnings)
        const loaderId = (info.modelLoader as { id: string }).id
        const firstPrompt = Array.isArray(req.prompts) && typeof req.prompts[0] === 'string' && req.prompts[0].trim() ? req.prompts[0].trim() : info.defaultPrompt || 'a photo'
        const pruned = buildMeasureWorkflow(json as Record<string, unknown>, info, firstPrompt)
        const found = workflowFiles(pruned as never, loaderId)
        for (const name of found.unknown) {
          add('info', 'unknown-loader', `The workflow uses ${name}, which this app does not know. The model files it loads are not checked or copied.`)
        }
        const badName = found.files.find((f) => !safeModelName(f.name))
        const clashes = nameClashes(found.files)
        if (badName) add('block', 'file-name', `The workflow names a model file ("${badName.name}") that is not inside the models folder.`)
        else if (clashes.length) add('block', 'name-clash', `The workflow loads two different files named ${clashes.join(', ')}. Give them different names.`)
        else {
          const locations = found.files.length && modelsAbs ? parseFoundFiles((await this.d.wsl.run(s.distro, buildFindFilesScript(modelsAbs, found.files.map((f) => f.candidates)), { timeoutMs: 30000 })).stdout) : new Map<number, string>()
          found.files.forEach((f: WorkflowFile, i) => {
            const at = locations.get(i)
            extraFiles.push({ comfyFolder: f.comfyFolder, name: f.name, found: !!at })
            if (at) resolved.push({ comfy_folder: f.comfyFolder, name: baseName(f.name), source: at })
            else add('block', 'file-missing', `The workflow loads ${f.name} (${f.comfyFolder}), which was not found in the models folder.`)
          })
          workflow = flattenLoaderNames(pruned, found.files)
          modelNode = loaderId
        }
      } catch (e) {
        add('block', 'workflow', (e as Error).message)
      }
    }

    // device, memory, tools
    let gpus: GpuInfo[] = []
    let caps: Record<number, number> = {}
    if (req.device?.kind === 'gpu') {
      try {
        gpus = await (this.d.listGpus ?? (async () => []))()
      } catch {
        gpus = []
      }
      try {
        caps = (await this.d.computeCaps?.()) ?? {}
      } catch {
        caps = {}
      }
    }
    const env = await this.envFacts(s)
    for (const i of deviceIssues(req, { gpus, computeCaps: caps, ownServerGpu: this.d.ownServerGpu?.() ?? null, systemdRun: env.systemdRun, lpips: env.lpips })) {
      issues.push(i)
    }

    const blocked = issues.some((i) => i.level === 'block')
    const prep: MeasurePrep | null =
      blocked || !modelsAbs || !modelPath || !workflow || !modelNode
        ? null
        : { modelsAbs, modelPath, modelNode, workflow, extraFiles: resolved, systemdRun: env.systemdRun }
    return { check: { issues, extraFiles, workflowWarnings, runs }, prep }
  }

  async checkMeasure(req: QuantMeasureRequest): Promise<QuantMeasureCheck> {
    return (await this.checkInternal(req, false)).check
  }

  async startMeasure(req: QuantMeasureRequest): Promise<QuantMeasureJob> {
    if (this.busy) throw new Error('A quantize or measuring run is already going. Wait for it or cancel it first.')
    this.busy = true
    let a: Active
    try {
      const { check, prep } = await this.checkInternal(req, true)
      const blocks = check.issues.filter((i) => i.level === 'block')
      if (blocks.length) throw new Error(blocks.map((i) => i.message).join(' '))
      const confirmed = Array.isArray(req.confirmed) ? req.confirmed : []
      const unconfirmed = check.issues.filter((i) => i.level === 'confirm' && !confirmed.includes(i.code))
      if (unconfirmed.length) throw new Error(`Confirm first: ${unconfirmed.map((i) => i.message).join(' ')}`)
      if (!prep) throw new Error('The measurement cannot start.')
      const s = structuredClone(this.d.settings())
      const id = this.newJobId()
      const runDir = await this.makeRunDir(s, id)
      const rc = await this.d.wsl.run(s.distro, buildResolveComfyScript(s), { timeoutMs: 15000 })
      const comfyRoot = parseComfyRoot(rc.stdout)
      if (!comfyRoot) throw new Error('The ComfyUI folder was not found in WSL.')
      const jobJson = buildJobJson(
        req,
        { name: measureJobName(req.source), modelPath: prep.modelPath, modelNode: prep.modelNode, extraFiles: prep.extraFiles, runDir, comfyRoot },
        s.loadCustomNodes
      )
      await this.writeText(s.distro, `${runDir}/workflow.json`, `${JSON.stringify(prep.workflow, null, 2)}\n`)
      await this.writeText(s.distro, `${runDir}/job.json`, `${JSON.stringify(jobJson, null, 2)}\n`)
      const job: QuantMeasureJob = {
        id,
        kind: 'measure',
        request: structuredClone(req),
        status: 'running',
        stage: 'install',
        createdAt: this.now(),
        finishedAt: null,
        progress: null,
        error: null,
        runDir,
        captureBytes: null,
        reportId: null
      }
      a = this.newActive(job, s, prep.modelsAbs, '', null)
      a.measure = { req: job.request, systemdRun: prep.systemdRun, installDir: '' }
      if (this.disposed) throw new Error('The app is closing.')
    } catch (e) {
      this.busy = false
      throw e
    }
    this.launch(a, (x) => this.executeMeasure(x))
    return { ...(a.job as QuantMeasureJob) }
  }

  measureJobs(): QuantMeasureJob[] {
    return this.jobs_
      .filter((j): j is QuantMeasureJob => j.kind === 'measure')
      .map((j) => ({ ...j }))
      .sort((a, b) => b.createdAt - a.createdAt)
  }

  /** Deletes the calibration captures of a finished measurement of this session; report.json, job.json and logs stay. */
  async deleteCaptures(jobId: string): Promise<QuantMeasureJob> {
    const job = this.jobs_.find((j): j is QuantMeasureJob => j.kind === 'measure' && j.id === jobId)
    if (!job) throw new Error('That measurement is not known.')
    if (job.status === 'running') throw new Error('The measurement is still running.')
    if (!job.runDir || !isRunDir(job.runDir)) throw new Error('This measurement has no run folder of this app.')
    const s = this.d.settings()
    const r = await this.d.wsl.run(s.distro, buildDeleteCapturesScript(job.runDir), { timeoutMs: 300000 })
    const err = /RULZ_ERR=([^\r\n]*)/.exec(r.stdout)
    if (err) throw new Error(err[1])
    if (r.code !== 0 || !/RULZ_DELETED=1/.test(r.stdout)) throw new Error(`The captures were not deleted: ${r.stderr.trim() || 'WSL did not answer'}`)
    job.captureBytes = 0
    this.emit('measureJob', { ...job })
    return { ...job }
  }

  // ---- reports and mixes ----

  reports(): Promise<QuantReportMeta[]> {
    return this.reportStore().list()
  }

  report(id: string): Promise<{ meta: QuantReportMeta; report: QuantReport; mixes: QuantMix[] }> {
    return this.storedReport(id)
  }

  /** A stored report, checked and normalised by the optimizer's own rules (layer names, allowed formats, numbers), so
   *  an imported report never reaches the optimizer, a recipe or a build in a shape the engine cannot use. */
  private async storedReport(id: string): Promise<{ meta: QuantReportMeta; report: QuantReport; mixes: QuantMix[] }> {
    const got = await this.reportStore().get(id)
    return { ...got, report: realOptimizer.normalizeReport(got.report) }
  }

  /** Throws the optimizer's plain message when report.json text is not a usable report. */
  private checkReportText(text: string): void {
    let raw: unknown
    try {
      raw = JSON.parse(text)
    } catch {
      throw new Error('This file is not valid JSON.')
    }
    realOptimizer.normalizeReport(raw)
  }

  saveMixes(id: string, mixes: QuantMix[]): Promise<QuantMix[]> {
    return this.reportStore().saveMixes(id, mixes)
  }

  async deleteReport(id: string): Promise<void> {
    await this.reportStore().remove(id)
    this.emit('reportsChanged')
  }

  async importReport(path?: string): Promise<QuantReportMeta | null> {
    const p = path ?? (this.d.pickOpen ? await this.d.pickOpen('report') : null)
    if (!p) return null
    const text = await this.readLocal(p, REPORT_MAX_BYTES)
    this.checkReportText(text)
    const meta = await this.reportStore().add(text, { origin: 'imported', source: null, measureJobId: null })
    this.emit('reportsChanged')
    return meta
  }

  /** Sets a report's source file after checking the file exists in diffusion_models and its sha256 equals the report's. */
  async setReportSource(reportId: string, source: string): Promise<QuantReportMeta> {
    const store = this.reportStore()
    const { meta } = await store.get(reportId)
    const s = structuredClone(this.d.settings())
    const modelsAbs = await resolveModelsDir(this.d.wsl, s.distro, s)
    const file = sourcePath(modelsAbs, 'diffusion', String(source ?? ''))
    const rel = file.slice(`${modelsAbs.replace(/\/+$/, '')}/diffusion_models/`.length)
    const st = parseStat((await this.d.wsl.run(s.distro, buildStatScript(file, modelsAbs), { timeoutMs: 20000 })).stdout)
    if (st.sizeBytes === null) throw new Error('The file was not found in the diffusion models folder.')
    const h = await this.d.wsl.run(s.distro, buildHashScript(file), { timeoutMs: 3600000 })
    const sha = parseHash(h.stdout)
    if (h.code !== 0 || !sha) throw new Error(`The file could not be read for its checksum: ${h.stderr.trim() || `exit code ${h.code}`}`)
    if (sha.toLowerCase() !== meta.modelSha256.toLowerCase()) {
      throw new Error('That file is not the one this report was measured on: its checksum differs.')
    }
    const next = await store.setSource(reportId, rel)
    this.emit('reportsChanged')
    return next
  }

  /** Writes a mix's mqo recipe through a save dialog; returns the path, or null if cancelled. */
  async exportRecipe(reportId: string, mixId: string): Promise<string | null> {
    const { meta, report, mixes } = await this.storedReport(reportId)
    const mix = mixes.find((m) => m.id === mixId)
    if (!mix) throw new Error('That mix is not known.')
    let stem = ''
    try {
      stem = outputStem(`${meta.modelName.replace(/\.safetensors$/i, '')}_${mix.name}`)
    } catch {
      stem = ''
    }
    if (!stem) stem = 'mix'
    const opt = this.optimizer()
    const recipe = opt.makeRecipe(report, meta.reportSha256, mix.settings, opt.computeAssignments(report, mix.settings), stem)
    const target = this.d.pickSave ? await this.d.pickSave(`${stem}.recipe.json`) : null
    if (!target) return null
    await (this.d.writeLocal ?? ((p, t) => writeFile(p, t, 'utf8')))(target, `${JSON.stringify(recipe, null, 2)}\n`)
    return target
  }

  // ---- cancel / dispose ----

  private cancelJob(jobId: string): AnyJob {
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

  cancel(jobId: string): QuantJob {
    const known = this.jobs_.find((j) => j.id === jobId)
    if (known && known.kind === 'measure') throw new Error('That run is a measurement; cancel it with cancelMeasure.')
    return this.cancelJob(jobId) as QuantJob
  }

  cancelMeasure(jobId: string): QuantMeasureJob {
    const known = this.jobs_.find((j) => j.id === jobId)
    if (known && known.kind !== 'measure') throw new Error('That run is not a measurement.')
    return this.cancelJob(jobId) as QuantMeasureJob
  }

  /** Cancels the running quantize or measurement (if any) and waits until it has cleaned up. */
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
    const copy = { ...a.job, progress: a.job.progress ? { ...a.job.progress } : null }
    this.emit(a.job.kind === 'measure' ? 'measureJob' : 'job', copy)
  }

  private setStage(a: Active, stage: string): void {
    ;(a.job as { stage: string }).stage = stage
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
    const job = a.job as QuantJob
    const { s } = a
    const insp = a.insp as QuantInspect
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
      if (a.mixPlan && sha.toLowerCase() !== a.mixPlan.modelSha256) {
        throw new Error('The source file is not the one this report was measured on: its checksum differs. Pick the right file for the report.')
      }

      // recipe
      let mqoRecipe: Record<string, unknown>
      if (a.mixPlan) mqoRecipe = a.mixPlan.recipe
      else {
        if (!isQuickFormat(job.recipe.format)) throw new Error('Choose int8_convrot or nvfp4.')
        mqoRecipe = buildMqoRecipe(insp, job.recipe.source, sha, job.recipe.format, a.stem)
      }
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
        kind: a.mixPlan ? 'mix-quantize' : 'quick-quantize',
        ...(a.mixPlan && job.mix ? { mix: job.mix } : {}),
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

  /** The finished report as text: through the UNC path, else `cat` in WSL. */
  private async readReport(a: Active, runDir: string): Promise<string> {
    const path = `${runDir}/report.json`
    const unc = this.unc(a.s.distro, path)
    try {
      const text = this.d.readText ? await this.d.readText(unc) : await readFile(unc, 'utf8')
      return text.charCodeAt(0) === 0xfeff ? text.slice(1) : text
    } catch {
      const r = await this.d.wsl.run(a.s.distro, `cat -- ${shellQuote(path)}\n`, { timeoutMs: 60000 })
      if (r.code !== 0) throw new Error(`report.json could not be read: ${r.stderr.trim() || `exit code ${r.code}`}`)
      return r.stdout
    }
  }

  private async executeMeasure(a: Active): Promise<void> {
    const job = a.job as QuantMeasureJob
    const m = a.measure as NonNullable<Active['measure']>
    const { s } = a
    const runDir = job.runDir as string
    const ensureNotCancelled = (): void => {
      if (a.cancelled) throw new Cancelled()
    }
    try {
      const { dir: installDir } = await this.ensureInstalled()
      m.installDir = installDir
      ensureNotCancelled()

      this.setStage(a, 'prepare')
      const script = buildMeasureScript(s, {
        cwd: runDir,
        installDir,
        device: m.req.device,
        memCapGb: m.req.memCapGb,
        systemdRun: m.systemdRun,
        args: ['run', 'job.json']
      })
      const r = await this.runTracked(a, script, (line) => {
        const p = parseMeasureLine(line)
        if (!p) return
        if (job.stage !== p.stage) {
          job.progress = null
          this.setStage(a, p.stage)
        }
        this.onProgress(a, p.done, p.total)
      })
      ensureNotCancelled()
      if (r.code !== 0) throw new Error(exitMessage(r.code, `${r.stderr}${r.stdout}`))

      // The engine is done: from here the run only stores its report, so a cancel no longer applies (as for a move).
      a.moving = true

      let text: string
      try {
        text = await this.readReport(a, runDir)
      } catch (e) {
        throw new Error(`The measurement finished but its report could not be read: ${(e as Error).message} It is in ${runDir}/report.json.`)
      }
      try {
        const meta = await this.reportStore().add(text, { origin: 'measured', source: m.req.source, measureJobId: job.id })
        job.reportId = meta.id
        this.emit('reportsChanged')
      } catch (e) {
        throw new Error(`The measurement finished but its report could not be stored: ${(e as Error).message} It is in ${runDir}/report.json.`)
      }
      job.status = 'done'
    } catch (e) {
      if (e instanceof Cancelled) {
        job.status = 'cancelled'
        job.error = null
      } else {
        job.status = 'error'
        job.error = (e as Error).message
      }
    }
    job.finishedAt = this.now()
    try {
      const r = await this.d.wsl.run(s.distro, buildCaptureSizeScript(runDir), { timeoutMs: 120000 })
      job.captureBytes = parseCaptureSize(r.stdout)
    } catch {
      job.captureBytes = null
    }
    this.flushLog(a)
    try {
      await this.writeText(s.distro, `${runDir}/run.log`, `${a.logLines.join('\n')}\n`)
    } catch {
      // The log file is a convenience.
    }
    this.emitJob(a)
  }
}
