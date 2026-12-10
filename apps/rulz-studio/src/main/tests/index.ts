// The LoRA test service: checks and expands a test, queues its cells on the scheduler, follows them, and files the
// grid picture the page draws. Tests and prompt sets are kept in the app data folder.
import { randomUUID } from 'node:crypto'
import type { Job, JobState, LibraryItem, LoraInfo, PromptSet, Recipe, TestRun, TestSpec, TestStatus } from '@shared/types'
import type { TestService, TestServiceDeps } from '../contracts'
import { makeId } from '../scheduler/ids'
import { expandTest, validateSpec } from './expand'
import { groupCheckpoints } from './groups'
import { createTestStore } from './store'

const MAX_GRID_BYTES = 256 * 1024 * 1024
const MAX_GRID_SIDE = 32768
const PNG_SIG = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
const TERMINAL: ReadonlySet<string> = new Set(['done', 'failed', 'cancelled', 'gone'])

function msg(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

export function createTestService(deps: TestServiceDeps): TestService {
  const now = deps.now ?? Date.now
  const random = deps.random ?? Math.random
  const store = createTestStore(deps.appDataDir)
  const usedIds = new Set<string>(store.tests().map((t) => t.id))
  /** The LoRA list last seen: build() looks LoRA files up in it. */
  let lastLoras: LoraInfo[] = []
  let lastSig: string | undefined

  const loraInfo = (file: string): LoraInfo | undefined => lastLoras.find((l) => l.file === file)

  function recipeOf(spec: TestSpec): Recipe {
    const id = spec?.base?.recipeId
    const recipe = typeof id === 'string' ? deps.recipes.get(id) : undefined
    if (!recipe) throw new Error(`Unknown recipe "${String(id)}".`)
    return recipe
  }

  function checked(spec: TestSpec): { recipe: Recipe; expanded: ReturnType<typeof expandTest> } {
    const recipe = recipeOf(spec)
    const problem = validateSpec(spec, recipe)
    if (problem) throw new Error(problem)
    return { recipe, expanded: expandTest(spec, recipe) }
  }

  // ------------------------------------------------------------------ status

  function statusOf(run: TestRun, jobs: Map<string, Job>, inLibrary: () => Map<string, LibraryItem>): TestStatus {
    const cells: TestStatus['cells'] = run.cells.map((c) => {
      const j = jobs.get(c.jobId)
      if (j) return { state: j.state, itemId: j.resultIds[0], error: j.error }
      const item = inLibrary().get(c.jobId)
      return item ? { state: 'done' as const, itemId: item.id } : { state: 'gone' as const }
    })
    const allEnded = cells.every((c) => TERMINAL.has(c.state))
    const needsGrid = allEnded && cells.some((c) => c.state === 'done') && !run.gridItemId
    return { run, cells, needsGrid }
  }

  function computeAll(): TestStatus[] {
    const jobs = new Map(deps.scheduler.list().map((j) => [j.id, j]))
    const out: TestStatus[] = []
    for (const run of [...store.tests()].reverse()) {
      let lib: Map<string, LibraryItem> | undefined
      const inLibrary = (): Map<string, LibraryItem> => {
        if (!lib) {
          lib = new Map()
          // oldest first, so the first output of a job is the one kept
          const page = deps.library.query({ testId: run.id, kind: 'image', sort: 'oldest', limit: 5000 })
          for (const it of page.items) if (!lib.has(it.jobId)) lib.set(it.jobId, it)
        }
        return lib
      }
      out.push(statusOf(run, jobs, inLibrary))
    }
    return out
  }

  const signature = (all: TestStatus[]): string =>
    JSON.stringify(all.map((s) => [s.run.id, s.run.gridItemId ?? '', s.needsGrid, s.cells.map((c) => [c.state, c.itemId ?? '', c.error ?? ''])]))

  function emit(force = false): TestStatus[] {
    const all = computeAll()
    const sig = signature(all)
    if (force || sig !== lastSig) {
      lastSig = sig
      deps.onTests(all)
    }
    return all
  }

  function refreshLoras(): void {
    void deps
      .loras()
      .then((l) => {
        lastLoras = l
      })
      .catch(() => undefined)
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

  // ------------------------------------------------------------------ the service

  return {
    preview(spec) {
      const { expanded } = checked(spec)
      return { cells: expanded.cells.length, cols: expanded.cols, rows: expanded.rows }
    },

    run(spec) {
      const { expanded } = checked(spec)
      // every picture must build now, so a bad cell stops the test before anything is queued
      for (const cell of expanded.cells) {
        try {
          deps.recipes.build(cell.settings, 'probe-id', loraInfo)
        } catch (e) {
          throw new Error(`The test cannot be built: ${msg(e)}`)
        }
      }
      refreshLoras()
      const t = now()
      for (const j of deps.scheduler.list()) usedIds.add(j.id)
      const id = makeId(t, random, usedIds)
      const name = spec.name.trim()
      const { jobIds } = deps.scheduler.submitJobs({
        jobs: expanded.cells.map((c) => ({ settings: c.settings })),
        gpu: spec.gpu,
        testId: id,
        tags: ['test', `test: ${name}`]
      })
      const run: TestRun = {
        id,
        createdAt: t,
        spec: { ...structuredClone(spec), name },
        cols: expanded.cols,
        rows: expanded.rows,
        cells: expanded.cells.map((c, i) => ({ col: c.col, row: c.row, jobId: jobIds[i] }))
      }
      store.add(run)
      const all = emit(true)
      return all.find((s) => s.run.id === id) as TestStatus
    },

    list: () => computeAll(),

    async saveGrid(testId, png) {
      const run = store.tests().find((t) => t.id === testId)
      if (!run) throw new Error('That test is not in the list.')
      if (run.gridItemId) throw new Error('This test already has a grid picture.')
      if (!(png instanceof Uint8Array)) throw new Error('The grid picture must be PNG bytes.')
      if (png.length < 24 || PNG_SIG.some((b, i) => png[i] !== b)) throw new Error('The grid picture is not a PNG.')
      if (png.length > MAX_GRID_BYTES) throw new Error('The grid picture is larger than 256 MiB.')
      const dv = new DataView(png.buffer, png.byteOffset, png.byteLength)
      const width = dv.getUint32(16)
      const height = dv.getUint32(20)
      if (width < 1 || height < 1 || width > MAX_GRID_SIDE || height > MAX_GRID_SIDE) {
        throw new Error(`The grid picture must be 1 to ${MAX_GRID_SIDE} pixels on each side.`)
      }
      const status = computeAll().find((s) => s.run.id === testId)
      const doneId = status?.cells.find((c) => c.state === 'done' && c.itemId)?.itemId
      const doneItem = doneId ? deps.library.get(doneId) : null
      if (!doneItem) throw new Error('The test has no finished picture to take the server from.')
      const item = await deps.library.addGrid({ run, png, width, height, server: doneItem.server })
      store.update({ ...run, gridItemId: item.id })
      emit(true)
      return item.id
    },

    async cancel(testId) {
      const run = store.tests().find((t) => t.id === testId)
      if (!run) return
      const jobs = new Map(deps.scheduler.list().map((j) => [j.id, j]))
      for (const c of run.cells) {
        const j = jobs.get(c.jobId)
        if (j && !TERMINAL.has(j.state as JobState)) await deps.scheduler.cancel(j.id)
      }
      emit()
    },

    remove(testId) {
      if (store.remove(testId)) emit()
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
    }
  }
}
