// One adapter per kind of queued job: the service's own methods behind the queue's small interface. Nothing here repeats a
// service's rules: the precheck uses the service's inspect, and the service's start still checks everything itself.
import { createHash } from 'node:crypto'
import { EventEmitter } from 'node:events'
import { readFile } from 'node:fs/promises'
import { win32 } from 'node:path'
import { combineMemoryProblem, type CombineRecipe } from '@shared/combine'
import type { ExtractRecipe } from '@shared/extract'
import { GRID_MEMORY_CODE, type GridRequest } from '@shared/grid'
import type { LoraMergeRecipe } from '@shared/loraMerge'
import type { MergeRecipe } from '@shared/merge'
import type { QuantMixBuildRequest, QuickQuantRecipe } from '@shared/quant'
import type { QueueKind, QueueTarget } from '@shared/queue'
import type { CombineService } from '../combine/service'
import { memoryProblem } from '../extract/check'
import type { ExtractService } from '../extract/service'
import type { GridService } from '../grid/service'
import type { LoraMergeService } from '../loras/service'
import { resolveModelsDir } from '../merge/modelFiles'
import type { OwnServerSettings } from '@shared/types'
import { RAM_WARN_SHARE } from '../merge/inspect'
import type { MergeRunner } from '../merge/runner'
import type { QuantService } from '../quant/service'
import { expandHome } from '../win/paths'
import { freeSpaceBytes } from '../win/system'
import type { JobView, PrecheckResult, QueueAdapter } from './service'
import {
  stableStringify,
  validateCombineRecipe,
  validateExtractRecipe,
  validateGridRequest,
  validateLoraMergeRecipe,
  validateMergeRecipe,
  validateMixBuildRequest,
  validateQuickQuantRecipe,
  withoutBom
} from './validate'

export interface AdapterServices {
  merge: MergeRunner
  lora: LoraMergeService
  extract: ExtractService
  combine: CombineService
  quant: QuantService
  grids: GridService
  settings: () => OwnServerSettings
  /** The own server's absolute base folder (null when it never ran). */
  ownRecord: () => { baseDir: string } | null
  readFile?: (path: string) => Promise<string>
  /** Test hook: free bytes on the drive of a Windows folder. */
  freeSpace?: (dir: string) => Promise<number | null>
}

const GIB = 1024 ** 3
const gib = (n: number): string => (n / GIB).toFixed(1)
const sha256 = (text: string): string => createHash('sha256').update(text).digest('hex')
const NONE: PrecheckResult = { problems: [], memory: null }

function subscribe<J extends { id: string; status: string; error: string | null }>(
  svc: EventEmitter,
  map: (job: J) => JobView = (j) => ({ id: j.id, status: j.status, error: j.error })
): (listener: (job: JobView) => void) => () => void {
  return (listener) => {
    const fn = (job: J): void => listener(map(job))
    svc.on('job', fn)
    return () => {
      svc.off('job', fn)
    }
  }
}

const view = (j: { id: string; status: string; error: string | null }): JobView => ({ id: j.id, status: j.status, error: j.error })

/** The smaller free space of the models folder and the staging folder (a result is written in one and moved to the other). */
async function freeBytesOfTwo(st: OwnServerSettings, freeSpace: (dir: string) => Promise<number | null>): Promise<number | null> {
  try {
    const modelsAbs = await resolveModelsDir(st)
    const sizes = await Promise.all([freeSpace(modelsAbs), freeSpace(win32.join(expandHome(st.baseDir.trim()), 'lora-merge'))])
    const known = sizes.filter((n): n is number => n !== null)
    return known.length ? Math.min(...known) : null
  } catch {
    return null
  }
}

export function buildAdapters(s: AdapterServices): Record<QueueKind, QueueAdapter> {
  const read = s.readFile ?? ((p: string) => readFile(p, 'utf8'))

  const readWorkflow = async (path: string): Promise<string> => {
    try {
      return await read(path)
    } catch (e) {
      const gone = (e as NodeJS.ErrnoException).code === 'ENOENT'
      throw new Error(gone ? `The workflow file is not there any more: ${path}` : `The workflow file could not be read: ${(e as Error).message}`)
    }
  }

  const merge: QueueAdapter = {
    kind: 'merge',
    needsTarget: true,
    usesLocalFiles: (t: QueueTarget | null) => t?.mode === 'own',
    changedText: 'The merge changed since this job was added. Add it again.',
    validate: validateMergeRecipe,
    title: (r) => `${(r as MergeRecipe).mode === 'bake' ? 'Bake' : 'Merge'}: ${(r as MergeRecipe).outputName}`,
    stamp: async () => null,
    async precheck(r): Promise<PrecheckResult> {
      const recipe = r as MergeRecipe
      const check = await s.merge.inspect({
        kind: recipe.kind,
        mode: recipe.mode,
        a: recipe.a,
        b: recipe.b,
        c: recipe.c,
        loras: (recipe.loras ?? []).map((l) => l.name)
      })
      const problems = [...check.problems]
      // Disk: the output is about as large as the largest source. Unknown numbers never block.
      const rec = s.ownRecord()
      const sizes = [check.a, check.b, check.c].map((i) => i?.sizeBytes ?? null).filter((n): n is number => n !== null)
      if (rec && sizes.length) {
        const need = Math.max(...sizes)
        const free = await (s.freeSpace ?? freeSpaceBytes)(win32.join(rec.baseDir, 'output')).catch(() => null)
        if (free !== null && need > free) {
          problems.push(`The output folder has only ${gib(free)} GiB free and the merge needs about ${gib(need)} GiB (the size of the largest source).`)
        }
      }
      // Memory is only a warning on the page (the Merge button starts anyway), so here it is waited for, then started.
      let memory: PrecheckResult['memory'] = null
      if (check.ramNeededBytes !== null && check.ramFreeBytes !== null && check.ramNeededBytes > check.ramFreeBytes * RAM_WARN_SHARE) {
        memory = {
          hard: false,
          message: `The merge may need about ${gib(check.ramNeededBytes)} GiB of memory and only ${gib(check.ramFreeBytes)} GiB is free. It may run slowly or fail.`
        }
      }
      return { problems, memory }
    },
    start: (r) => s.merge.start(r as MergeRecipe).then(view),
    find: (id) => {
      const j = s.merge.jobs().find((x) => x.id === id)
      return j ? view(j) : null
    },
    cancel: async (id) => {
      await s.merge.cancel(id)
    },
    onJob: subscribe(s.merge)
  }

  const loraMerge: QueueAdapter = {
    kind: 'loraMerge',
    needsTarget: false,
    usesLocalFiles: () => true,
    changedText: 'The LoRA merge changed since this job was added. Add it again.',
    validate: validateLoraMergeRecipe,
    title: (r) => `LoRA merge: ${(r as LoraMergeRecipe).outputName}`,
    stamp: async () => null,
    async precheck(r): Promise<PrecheckResult> {
      const recipe = r as LoraMergeRecipe
      const check = await s.lora.inspect({
        names: recipe.inputs.map((i) => i.name),
        weights: recipe.inputs.map((i) => i.weight),
        ...(recipe.inputs.some((i) => i.blocks) ? { blocks: recipe.inputs.map((i) => i.blocks ?? null) } : {}),
        mode: recipe.mode,
        rank: recipe.rank,
        dtype: recipe.dtype
      })
      const problems = [...check.problems]
      // Disk, like the extract: the estimate against the smaller free space of the staging and the models folder.
      if (check.estimatedBytes !== null) {
        const st = s.settings()
        const free = await freeBytesOfTwo(st, s.freeSpace ?? freeSpaceBytes)
        if (free !== null && check.estimatedBytes > free) {
          problems.push(`There is only ${gib(free)} GiB free where the LoRA is saved and the merge needs about ${gib(check.estimatedBytes)} GiB.`)
        }
      }
      return { problems, memory: null }
    },
    start: (r) => s.lora.start(r as LoraMergeRecipe).then(view),
    find: (id) => {
      const j = s.lora.jobs().find((x) => x.id === id)
      return j ? view(j) : null
    },
    cancel: async (id) => {
      await s.lora.cancel(id)
    },
    onJob: subscribe(s.lora)
  }

  const extract: QueueAdapter = {
    kind: 'extract',
    needsTarget: false,
    usesLocalFiles: () => true,
    changedText: 'The extract changed since this job was added. Add it again.',
    validate: validateExtractRecipe,
    title: (r) => `Extract LoRA: ${(r as ExtractRecipe).outputName}`,
    stamp: async () => null,
    async precheck(r): Promise<PrecheckResult> {
      const recipe = r as ExtractRecipe
      const check = await s.extract.inspect({ kind: recipe.kind, a: recipe.a, b: recipe.b, rank: recipe.rank })
      // On the page too, too little memory blocks the extract. Here it is first given time to free up, so the sentence is
      // taken out of the problems (it is built by the same function) and handed over as the memory problem.
      let memory: PrecheckResult['memory'] = null
      let problems = check.problems
      if (check.ramNeededBytes !== null && check.ramFreeBytes !== null && check.ramNeededBytes > check.ramFreeBytes) {
        const text = memoryProblem(check.ramNeededBytes, check.ramFreeBytes)
        problems = problems.filter((p) => p !== text)
        memory = { hard: true, message: text }
      }
      return { problems: [...problems], memory }
    },
    start: (r) => s.extract.start(r as ExtractRecipe).then(view),
    find: (id) => {
      const j = s.extract.jobs().find((x) => x.id === id)
      return j ? view(j) : null
    },
    cancel: async (id) => {
      await s.extract.cancel(id)
    },
    onJob: subscribe(s.extract)
  }

  const combine: QueueAdapter = {
    kind: 'combine',
    needsTarget: false,
    usesLocalFiles: () => true,
    changedText: 'The merge of fine-tunes changed since this job was added. Add it again.',
    validate: validateCombineRecipe,
    title: (r) => `Combine: ${(r as CombineRecipe).outputName}`,
    stamp: async () => null,
    async precheck(r): Promise<PrecheckResult> {
      const { outputName: _, ...req } = r as CombineRecipe
      const check = await s.combine.inspect(req)
      // Like the extract: the memory sentence is waited for before it fails the job.
      let memory: PrecheckResult['memory'] = null
      let problems = check.problems
      if (check.ramNeededBytes !== null && check.ramFreeBytes !== null && check.ramNeededBytes > check.ramFreeBytes) {
        const text = combineMemoryProblem(check.ramNeededBytes, check.ramFreeBytes)
        problems = problems.filter((p) => p !== text)
        memory = { hard: true, message: text }
      }
      return { problems: [...problems], memory }
    },
    start: (r) => s.combine.start(r as CombineRecipe).then(view),
    find: (id) => {
      const j = s.combine.jobs().find((x) => x.id === id)
      return j ? view(j) : null
    },
    cancel: async (id) => {
      await s.combine.cancel(id)
    },
    onJob: subscribe(s.combine)
  }

  const quantize: QueueAdapter = {
    kind: 'quantize',
    needsTarget: false,
    usesLocalFiles: () => true,
    changedText: 'The quantize run changed since this job was added. Add it again.',
    validate: validateQuickQuantRecipe,
    title: (r) => `Quantize: ${(r as QuickQuantRecipe).outputName}`,
    stamp: async () => null,
    async precheck(r): Promise<PrecheckResult> {
      const info = await s.quant.inspect((r as QuickQuantRecipe).source)
      return { problems: [...info.problems], memory: null }
    },
    start: (r) => s.quant.start(r as QuickQuantRecipe).then(view),
    find: (id) => {
      const j = s.quant.jobs().find((x) => x.id === id)
      return j ? view(j) : null
    },
    cancel: async (id) => {
      s.quant.cancel(id)
    },
    onJob: subscribe(s.quant)
  }

  /** A mix build is stamped with what it is built from: the saved mix, its report and the report's source file. */
  async function mixStamp(req: QuantMixBuildRequest): Promise<string> {
    const { meta, mixes } = await s.quant.report(req.reportId)
    const mix = mixes.find((m) => m.id === req.mixId)
    if (!mix) throw new Error('That mix is not saved any more.')
    return sha256(stableStringify({ settings: mix.settings, report: meta.reportSha256, source: meta.source }))
  }

  const quantMix: QueueAdapter = {
    kind: 'quantMix',
    needsTarget: false,
    usesLocalFiles: () => true,
    changedText: 'The saved mix or its report changed since this job was added. Add it again.',
    validate: validateMixBuildRequest,
    title: (r) => `Build mix: ${(r as QuantMixBuildRequest).outputName}`,
    stamp: (r) => mixStamp(r as QuantMixBuildRequest),
    async precheck(r): Promise<PrecheckResult> {
      const { meta } = await s.quant.report((r as QuantMixBuildRequest).reportId)
      if (!meta.source) return { problems: ['Pick the model file this report was measured on first.'], memory: null }
      const info = await s.quant.inspect(meta.source)
      return { problems: [...info.problems], memory: null }
    },
    start: (r) => s.quant.buildMix(r as QuantMixBuildRequest).then(view),
    find: (id) => {
      const j = s.quant.jobs().find((x) => x.id === id)
      return j ? view(j) : null
    },
    cancel: async (id) => {
      s.quant.cancel(id)
    },
    onJob: subscribe(s.quant)
  }

  const gridView = (j: { id: string; status: string; error: string | null; cells: Array<{ status: string }> }): JobView => ({
    id: j.id,
    status: j.status,
    error: j.error,
    failedCells: j.cells.filter((c) => c.status === 'error').length
  })

  const grid: QueueAdapter = {
    kind: 'grid',
    needsTarget: true,
    usesLocalFiles: () => false,
    changedText: 'The workflow file changed since this job was added. Add it again.',
    validate: validateGridRequest,
    title: (r) => `Sweep: ${(r as GridRequest).recipe.outputName || (r as GridRequest).recipe.a}`,
    // The sweep's workflow file as the service reads it (a leading byte order mark is dropped).
    stamp: async (r) => sha256(withoutBom(await readWorkflow((r as GridRequest).templatePath))),
    // A sweep has no inspect: its own start reads the file and checks it fits. On two cards a second server holds the models
    // too: like a merge, that memory is waited for and then the sweep is started anyway (with a note).
    async precheck(r): Promise<PrecheckResult> {
      const req = r as GridRequest
      const message = req.twoGpus ? await s.grids.twoGpuMemory(req) : null
      return message === null ? NONE : { problems: [], memory: { hard: false, message } }
    },
    start: (r) => {
      const req = r as GridRequest
      const two = req.twoGpus
      // The memory was waited for above, so that warning does not hold the job. Every other new warning does.
      return s.grids.start(two ? { ...req, twoGpus: { ...two, confirmed: [...two.confirmed, GRID_MEMORY_CODE] } } : req).then(gridView)
    },
    cancelStart: () => s.grids.cancelStart(),
    find: async (id) => {
      const j = await s.grids.getJob(id)
      return j ? gridView(j) : null
    },
    cancel: async (id) => {
      await s.grids.cancel(id)
    },
    onJob: subscribe(s.grids, gridView)
  }

  return { merge, loraMerge, extract, combine, quantize, quantMix, grid }
}
