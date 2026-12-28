// The LoRA test service: checks and expands a test, queues its cells on the scheduler, follows them, and files the
// grid picture the page draws. Tests and prompt sets are kept in the app data folder.
import { randomUUID } from 'node:crypto'
import { existsSync } from 'node:fs'
import type { LoraEntry } from '@shared/loraFiles'
import { reasonCounts } from '@shared/testExtend'
import type { Job, JobSettings, JobState, LibraryItem, PromptSet, Recipe, TestRun, TestSpec, TestStatus } from '@shared/types'
import type { BuiltJob, TestService, TestServiceDeps } from '../contracts'
import { makeId } from '../scheduler/ids'
import { expandTest, validateSpec, type ExpandedTest } from './expand'
import { groupCheckpoints } from './groups'
import { planReuse, type OldCell, type ReusePlan } from './reuse'
import { createTestStore } from './store'

const MAX_GRID_BYTES = 256 * 1024 * 1024
const MAX_GRID_SIDE = 32768
const PNG_SIG = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
const IHDR = [0x49, 0x48, 0x44, 0x52]
const IEND = [0x49, 0x45, 0x4e, 0x44]
const TERMINAL: ReadonlySet<string> = new Set(['done', 'failed', 'cancelled', 'gone'])

const HELD_MESSAGE = 'The scores for this test are still being made, so its grid picture cannot be saved yet.'

function msg(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

/** What index.ts passes in addition to the contract's deps. */
export interface TestServiceOptions extends TestServiceDeps {
  /** Called with the grid item once it is in the library, so the Gallery shows it (like the scheduler's cells). */
  onLibraryAdded?: (items: LibraryItem[]) => void
}

/** The service, plus what index.ts calls when the library changes behind its back (a picture trashed or added, a rebuild). */
export type TestServiceImpl = TestService & {
  /** Forget what was read from the library for these tests (all of them without a list) and emit again. `jobIds`: the
   *  jobs of the pictures that changed, so the tests that reuse one of them are forgotten too. */
  libraryChanged(testIds?: string[], jobIds?: string[]): void
  /** The jobs whose pictures a test shows, its own and the reused ones; from its grid picture once it was removed. */
  jobIdsOf(testId: string): string[]
}

/** True when `png` ends with an IEND chunk (length 0, type IEND, 4 CRC bytes). */
function endsWithIend(png: Uint8Array): boolean {
  const n = png.length
  if (n < 12) return false
  return IEND.every((b, i) => png[n - 8 + i] === b) && png[n - 12] === 0 && png[n - 11] === 0 && png[n - 10] === 0 && png[n - 9] === 0
}

export function createTestService(deps: TestServiceOptions): TestServiceImpl {
  const now = deps.now ?? Date.now
  const random = deps.random ?? Math.random
  const store = createTestStore(deps.appDataDir)
  const usedIds = new Set<string>(store.tests().map((t) => t.id))
  /** The LoRA list last seen: build() looks LoRA files up in it, and a changed LoRA file takes its trigger words from it. */
  let lastLoras: LoraEntry[] = []
  let lastSig: string | undefined
  /** What was read from the library per test (its cell pictures by job id), kept until the library changes for that test. */
  const libMaps = new Map<string, Map<string, LibraryItem>>()
  /** The last status of each test: a test with a grid and no live job is not computed again until it is forgotten. */
  const last = new Map<string, TestStatus>()

  const loraInfo = (file: string): LoraEntry | undefined => lastLoras.find((l) => l.file === file)
  const triggersFor = (file: string): string[] | undefined => loraInfo(file)?.triggers

  function recipeOf(spec: TestSpec): Recipe {
    const id = spec?.base?.recipeId
    const recipe = typeof id === 'string' ? deps.recipes.get(id) : undefined
    if (!recipe) throw new Error(`Unknown recipe "${String(id)}".`)
    return recipe
  }

  function validated(spec: TestSpec): Recipe {
    const recipe = recipeOf(spec)
    const problem = validateSpec(spec, recipe)
    if (problem) throw new Error(problem)
    return recipe
  }

  // ------------------------------------------------------------------ status

  /** The pictures of a test's cells in the library, by job id (oldest first, so the first output of a job is the one kept). */
  function libMapOf(run: TestRun): Map<string, LibraryItem> {
    let lib = libMaps.get(run.id)
    if (!lib) {
      lib = new Map()
      // a reused picture carries the id of the test that made it, so it is asked for by its job
      const page = deps.library.query({ testId: run.id, kind: 'image', sort: 'oldest', limit: 5000 }, { jobIds: run.cells.map((c) => c.jobId) })
      for (const it of page.items) if (!lib.has(it.jobId)) lib.set(it.jobId, it)
      libMaps.set(run.id, lib)
    }
    return lib
  }

  function forget(testId: string): void {
    libMaps.delete(testId)
    last.delete(testId)
  }

  /** Keeps the record and the library agreeing about the grid: a grid in the library that the record does not know is
   *  adopted, and a recorded grid that was trashed is forgotten (so the test can get a new one). */
  function reconcileGrid(run: TestRun): TestRun {
    let next: TestRun | undefined
    if (run.gridItemId) {
      if (!deps.library.get(run.gridItemId)) {
        next = { ...run }
        delete next.gridItemId
      }
    } else {
      const g = deps.library.get(`${run.id}-1`)
      if (g && g.kind === 'grid') next = { ...run, gridItemId: g.id }
    }
    if (!next) return run
    try {
      store.update(next)
    } catch {
      // the next pass tries again
    }
    return next
  }

  function statusOf(run: TestRun, jobs: Map<string, Job>): TestStatus {
    const cells: TestStatus['cells'] = run.cells.map((c) => {
      const j = jobs.get(c.jobId)
      if (j) {
        const first = j.resultIds[0]
        // the job still names its picture, but the picture may have been trashed since
        if (first && !deps.library.hasItem(first)) return { state: 'gone' as const }
        return { state: j.state, itemId: first, error: j.error }
      }
      const item = libMapOf(run).get(c.jobId)
      return item ? { state: 'done' as const, itemId: item.id } : { state: 'gone' as const }
    })
    const allEnded = cells.every((c) => TERMINAL.has(c.state))
    // the grid also waits while the likeness scores it will show are being made (holdGrid is asked only when it has none)
    const needsGrid = allEnded && cells.some((c) => c.state === 'done') && !run.gridItemId && !deps.holdGrid?.(run.id)
    return { run, cells, needsGrid }
  }

  const hasLiveJob = (run: TestRun, jobs: Map<string, Job>): boolean =>
    run.cells.some((c) => {
      const j = jobs.get(c.jobId)
      return !!j && !TERMINAL.has(j.state)
    })

  /** Every test, newest first. `fresh` reads everything again; otherwise a test with a grid and no live job is taken
   *  as it was (it can only change when its pictures change, and then libraryChanged() forgets it). */
  function computeAll(fresh: boolean): TestStatus[] {
    if (fresh) {
      libMaps.clear()
      last.clear()
    }
    const jobs = new Map(deps.scheduler.list().map((j) => [j.id, j]))
    const out: TestStatus[] = []
    const seen = new Set<string>()
    for (const stored of [...store.tests()].reverse()) {
      seen.add(stored.id)
      const prev = last.get(stored.id)
      if (stored.gridItemId && prev && prev.run === stored && !hasLiveJob(stored, jobs)) {
        out.push(prev)
        continue
      }
      const run = reconcileGrid(stored)
      const st = statusOf(run, jobs)
      last.set(run.id, st)
      out.push(st)
    }
    for (const id of [...last.keys()]) if (!seen.has(id)) forget(id)
    return out
  }

  const signature = (all: TestStatus[]): string =>
    JSON.stringify(all.map((s) => [s.run.id, s.run.gridItemId ?? '', s.needsGrid, s.cells.map((c) => [c.state, c.itemId ?? '', c.error ?? ''])]))

  function emit(force = false, fresh = false): TestStatus[] {
    const all = computeAll(fresh)
    const sig = signature(all)
    if (force || sig !== lastSig) {
      lastSig = sig
      deps.onTests(all)
    }
    return all
  }

  /** The LoRA list of the test's server (or the first online one) is read before the test is built, so the checks see real files. */
  async function readLoras(spec: TestSpec, fresh = false): Promise<boolean> {
    try {
      const gpu = spec.gpu === 'both' ? undefined : spec.gpu
      const list = await (fresh ? deps.loras(gpu, true) : deps.loras(gpu))
      // no server online gives an empty list: what was seen before says more about the files
      if (list.length === 0 && lastLoras.length > 0) return false
      lastLoras = list
      return true
    } catch {
      // keep the list seen before
      return false
    }
  }

  /** The ids of the test's jobs that are still unfinished: those its cells name, and any job that carries its id
   *  (a test kept after a failed run has no cells, but its queued pictures can still be cancelled). Never a job of
   *  another test, whose picture this one reuses. */
  function unfinishedJobs(run: TestRun): string[] {
    const all = deps.scheduler.list()
    const jobs = new Map(all.map((j) => [j.id, j]))
    const out = new Set<string>()
    for (const c of run.cells) {
      const j = jobs.get(c.jobId)
      if (j && (j.testId ?? run.id) === run.id && !TERMINAL.has(j.state as JobState)) out.add(j.id)
    }
    for (const j of all) if (j.testId === run.id && !TERMINAL.has(j.state as JobState)) out.add(j.id)
    return [...out]
  }

  async function cancelJobs(ids: string[]): Promise<void> {
    if (ids.length > 0) await deps.scheduler.cancel(ids)
  }

  // ------------------------------------------------------------------ prompt sets

  function cleanSet(set: Omit<PromptSet, 'id'> & { id?: string }): { name: string; prompts: string[] } {
    if (!set || typeof set !== 'object') throw new Error('The prompt set is missing.')
    const name = typeof set.name === 'string' ? set.name.trim() : ''
    if (name.length < 1 || name.length > 80) throw new Error('The prompt set name must be 1 to 80 characters.')
    if (!Array.isArray(set.prompts) || set.prompts.length < 1 || set.prompts.length > 50) {
      throw new Error('A prompt set needs 1 to 50 prompts.')
    }
    for (const p of set.prompts) {
      if (typeof p !== 'string' || p.trim() === '' || p.length > 4000) throw new Error('Each prompt must be 1 to 4000 characters.')
    }
    return { name, prompts: [...set.prompts] }
  }

  const currentSets = (): PromptSet[] => store.sets().map((s) => ({ ...s, prompts: [...s.prompts] }))

  function announce(item: LibraryItem): void {
    try {
      deps.onLibraryAdded?.([item])
    } catch {
      // the page may be closing
    }
  }

  // ------------------------------------------------------------------ starting a test

  /** A cell's job as the scheduler would send it. */
  function buildCell(settings: JobSettings, jobId: string): BuiltJob {
    try {
      return deps.recipes.build(settings, jobId, loraInfo)
    } catch (e) {
      throw new Error(`The test cannot be built: ${msg(e)}`)
    }
  }

  /** What the cells of a test were to render, by cell; empty when its record does not expand to the same cells now. */
  function oldSettings(run: TestRun): Map<string, JobSettings> {
    const out = new Map<string, JobSettings>()
    try {
      const recipe = deps.recipes.get(run.spec.base.recipeId)
      if (!recipe) return out
      const { cols, rows, cells } = expandTest(run.spec, recipe, undefined, triggersFor)
      if (cols.length !== run.cols.length || rows.length !== run.rows.length) return out
      for (const c of cells) out.set(`${c.col}/${c.row}`, c.settings)
    } catch {
      // a variant that is gone: it is only used to say why a picture is not reused
    }
    return out
  }

  /** `fresh`: the LoRA list is read past its cache, so a file replaced a moment ago is seen. */
  async function planExtend(testId: string, spec: TestSpec, fresh = false): Promise<{ expanded: ExpandedTest; reuse: ReusePlan }> {
    const recipe = validated(spec)
    const datesCurrent = await readLoras(spec, fresh)
    // looked up after the wait: the test may have been removed meanwhile
    const run = store.tests().find((t) => t.id === testId)
    if (!run) throw new Error('The test to extend is not in the list any more.')
    const jobs = new Map(deps.scheduler.list().map((j) => [j.id, j]))
    libMaps.delete(testId)
    const { cells } = statusOf(run, jobs)
    if (cells.some((c) => !TERMINAL.has(c.state))) throw new Error('The test to extend is still being made. Wait until it is finished, or cancel it.')
    const expanded = expandTest(spec, recipe, undefined, triggersFor)
    const settings = oldSettings(run)
    const old = cells.map((c, i): OldCell => {
      const { jobId, col, row } = run.cells[i]
      const filed = (c.state === 'done' && c.itemId && deps.library.get(c.itemId)) || undefined
      // deleted outside the app: the library lists it until it looks at the folder again
      const item = filed && existsSync(filed.file) ? filed : undefined
      return { jobId, state: c.state, item, settings: filed?.settings ?? jobs.get(jobId)?.settings ?? settings.get(`${col}/${row}`) }
    })
    const reuse = planReuse({ recipe, wanted: expanded.cells.map((c) => c.settings), old, build: buildCell, lora: loraInfo, datesCurrent })
    return { expanded, reuse }
  }

  /** Saves the test and queues its pictures, except for the cells that `reused` names a finished job for. */
  async function start(spec: TestSpec, expanded: ExpandedTest, reused: (string | undefined)[]): Promise<TestStatus> {
    /** The cells to render: the scheduler numbers its jobs by their place here. */
    const queue = expanded.cells.flatMap((_c, i) => (reused[i] ? [] : [i]))
    const cellsWith = (queued: ReadonlyMap<number, string>): TestRun['cells'] =>
      expanded.cells.flatMap(({ col, row }, i) => {
        const jobId = reused[i] ?? queued.get(i)
        return jobId ? [{ col, row, jobId }] : []
      })
    const t = now()
    for (const j of deps.scheduler.list()) usedIds.add(j.id)
    const id = makeId(t, random, usedIds)
    const name = spec.name.trim()
    const stub: TestRun = {
      id,
      createdAt: t,
      spec: { ...structuredClone(spec), name },
      cols: expanded.cols,
      rows: expanded.rows,
      cells: []
    }
    // The test is saved before any picture is queued, so no queued picture is ever without its test.
    store.add(stub) // a failed write stops here: nothing is queued
    const forgetStub = (): void => {
      try {
        store.remove(id)
      } catch {
        // the empty record stays; it has no pictures and can be removed from the list
      }
    }
    /** A run that failed after pictures may have been queued: they are cancelled and the stub removed. When they
     *  cannot be cancelled the record stays (with the cells known, if they can be written), so the Test page can
     *  still cancel or remove the test. */
    const abort = async (why: string, cancel: () => Promise<void>, known: TestRun['cells']): Promise<never> => {
      try {
        await cancel()
      } catch (ce) {
        if (known.length > 0) {
          try {
            store.update({ ...stub, cells: known })
          } catch {
            // the empty record stays; its jobs are found by the test id
          }
        }
        try {
          emit(true)
        } catch {
          // the page may be closing
        }
        throw new Error(`${why} Its pictures could not be cancelled (${msg(ce)}), so the test was kept: cancel or remove it from the Test page.`)
      }
      forgetStub()
      throw new Error(why)
    }
    let submitted: { batchId: string; jobIds: string[] } | undefined
    try {
      // the scheduler takes no empty list: a test of reused pictures alone queues nothing
      if (queue.length > 0) {
        submitted = deps.scheduler.submitJobs({
          jobs: queue.map((i) => ({ settings: expanded.cells[i].settings })),
          gpu: spec.gpu,
          testId: id,
          tags: ['test', `test: ${name}`]
        })
      }
    } catch (e) {
      // submitJobs may have queued some or all pictures before it failed: find them by the test id
      const queued = deps.scheduler.list().filter((j) => j.testId === id && queue[j.index] !== undefined)
      const known = cellsWith(new Map(queued.map((j) => [queue[j.index], j.id])))
      return abort(`The pictures could not be queued (${msg(e)}).`, () => cancelJobs(unfinishedJobs(stub)), known)
    }
    const run: TestRun = { ...stub, cells: cellsWith(new Map(submitted?.jobIds.map((jobId, n) => [queue[n], jobId]))) }
    try {
      store.update(run)
    } catch (e) {
      if (!submitted) {
        forgetStub()
        throw new Error(`The test could not be saved (${msg(e)}).`)
      }
      const { batchId } = submitted
      return abort(`The test could not be saved, so its pictures were cancelled (${msg(e)}).`, () => deps.scheduler.cancelBatch(batchId), run.cells)
    }
    const all = emit(true)
    return all.find((s) => s.run.id === id) as TestStatus
  }

  // ------------------------------------------------------------------ the service

  return {
    preview(spec) {
      const recipe = validated(spec)
      const expanded = expandTest(spec, recipe, undefined, triggersFor)
      return { cells: expanded.cells.length, cols: expanded.cols, rows: expanded.rows }
    },

    async run(spec) {
      const recipe = validated(spec)
      // the LoRA files and their trigger words come from the server's own list
      await readLoras(spec)
      const expanded = expandTest(spec, recipe, undefined, triggersFor)
      // every picture must build now, so a bad cell stops the test before anything is queued
      for (const cell of expanded.cells) buildCell(cell.settings, 'probe-id')
      return start(spec, expanded, [])
    },

    async previewExtend(testId, spec) {
      const { expanded, reuse } = await planExtend(testId, spec)
      const render = reuse.reasons.length
      return {
        cells: expanded.cells.length,
        cols: expanded.cols,
        rows: expanded.rows,
        reused: expanded.cells.length - render,
        render,
        why: reasonCounts(reuse.reasons),
        unknownDates: reuse.unknownDates
      }
    },

    async extend(testId, spec, expectRender) {
      const { expanded, reuse } = await planExtend(testId, spec, true)
      const render = reuse.reasons.length
      if (render > expectRender) {
        throw new Error(`Nothing was started: this test would now render ${render} ${render === 1 ? 'picture' : 'pictures'}, not ${expectRender}. Look at the new count, then run it again.`)
      }
      return start(spec, expanded, reuse.jobIds)
    },

    list: () => computeAll(true),

    async saveGrid(testId, png) {
      const run = store.tests().find((t) => t.id === testId)
      if (!run) throw new Error('That test is not in the list.')
      if (run.gridItemId && deps.library.get(run.gridItemId)) throw new Error('This test already has a grid picture.')
      // A grid that was saved but never recorded (the record's write failed, or Studio stopped in between) is taken over.
      const saved = deps.library.get(`${testId}-1`)
      if (saved && saved.kind === 'grid') {
        store.update({ ...run, gridItemId: saved.id })
        announce(saved)
        forget(testId)
        emit(true)
        return saved.id
      }
      if (deps.holdGrid?.(testId)) throw new Error(HELD_MESSAGE)
      if (!(png instanceof Uint8Array)) throw new Error('The grid picture must be PNG bytes.')
      if (png.length < 24 || PNG_SIG.some((b, i) => png[i] !== b)) throw new Error('The grid picture is not a PNG.')
      if (png.length > MAX_GRID_BYTES) throw new Error('The grid picture is larger than 256 MiB.')
      if (IHDR.some((b, i) => png[12 + i] !== b) || !endsWithIend(png)) throw new Error('The grid picture is not a complete PNG.')
      const dv = new DataView(png.buffer, png.byteOffset, png.byteLength)
      const width = dv.getUint32(16)
      const height = dv.getUint32(20)
      if (width < 1 || height < 1 || width > MAX_GRID_SIDE || height > MAX_GRID_SIDE) {
        throw new Error(`The grid picture must be 1 to ${MAX_GRID_SIDE} pixels on each side.`)
      }
      libMaps.delete(testId)
      const status = statusOf(run, new Map(deps.scheduler.list().map((j) => [j.id, j])))
      const doneId = status.cells.find((c) => c.state === 'done' && c.itemId)?.itemId
      const doneItem = doneId ? deps.library.get(doneId) : null
      if (!doneItem) throw new Error('The test has no finished picture to take the server from.')
      if (status.cells.some((c) => !TERMINAL.has(c.state))) throw new Error('The test is still running.')
      // asked again: the scores may have been asked for while the checks above ran
      if (deps.holdGrid?.(testId)) throw new Error(HELD_MESSAGE)
      const forGrid: TestRun = { ...run }
      delete forGrid.gridItemId
      const item = await deps.library.addGrid({ run: forGrid, png, width, height, server: doneItem.server })
      announce(item)
      forget(testId)
      store.update({ ...run, gridItemId: item.id })
      emit(true)
      return item.id
    },

    async cancel(testId) {
      const run = store.tests().find((t) => t.id === testId)
      if (!run) return
      await cancelJobs(unfinishedJobs(run))
      emit()
    },

    remove(testId) {
      const run = store.tests().find((t) => t.id === testId)
      if (!run) return
      const forgetIt = (): void => {
        if (store.remove(testId)) {
          forget(testId)
          emit()
        }
      }
      // unfinished pictures are cancelled first, so no job keeps running for a test nobody can see
      const open = unfinishedJobs(run)
      if (open.length === 0) {
        forgetIt()
        return
      }
      // the answer is a promise (the IPC call waits for it), though the contract calls it void
      return cancelJobs(open).then(forgetIt)
    },

    async checkpointGroups(serverId) {
      const list = await deps.loras(serverId)
      lastLoras = list
      return groupCheckpoints(list.map((l) => l.file))
    },

    promptSets: currentSets,

    savePromptSet(set) {
      const clean = cleanSet(set)
      const sets = store.sets()
      const i = set.id ? sets.findIndex((s) => s.id === set.id) : -1
      const next = sets.map((s) => ({ ...s }))
      if (i >= 0) next[i] = { id: sets[i].id, ...clean }
      else next.push({ id: randomUUID(), ...clean })
      store.setSets(next)
      return currentSets()
    },

    removePromptSet(id) {
      store.setSets(store.sets().filter((s) => s.id !== id))
      return currentSets()
    },

    refresh() {
      emit()
    },

    jobIdsOf(testId) {
      const run = store.tests().find((t) => t.id === testId) ?? deps.library.get(`${testId}-1`)?.test
      const cells: unknown = run?.cells
      return Array.isArray(cells) ? cells.map((c: { jobId?: unknown } | null) => c?.jobId).filter((j): j is string => typeof j === 'string') : []
    },

    libraryChanged(testIds, jobIds = []) {
      if (testIds) {
        for (const id of testIds) forget(id)
        const changed = new Set(jobIds)
        if (changed.size > 0) for (const t of store.tests()) if (t.cells.some((c) => changed.has(c.jobId))) forget(t.id)
      } else {
        libMaps.clear()
        last.clear()
      }
      emit()
    }
  }
}
