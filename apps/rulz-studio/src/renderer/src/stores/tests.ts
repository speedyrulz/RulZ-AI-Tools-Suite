import type { LikenessResult } from '@shared/likeness'
import type { CheckpointGroup, GpuChoice, JobSettings, LibraryItem, PromptSet, TestSpec, TestStatus } from '@shared/types'
import { create } from 'zustand'
import { api } from '../lib/api'
import { planFromItem } from '../lib/create'
import { renderGridPng } from '../lib/gridDraw'
import { errorMessage, guard, notifyError, notifyInfo } from '../lib/notify'
import { joinPrompt } from '@shared/looks'
import { firstPrompt } from '../lib/wildcards'
import {
  DEFAULT_STRENGTHS,
  availableAxisKinds,
  newAxisDraft,
  toggleFile,
  type AxisDraft,
  type TestMode
} from '../lib/test-spec'
import { useApp } from './app'
import { useCatalog } from './catalog'
import { useCreate } from './create'
import { useGallery } from './gallery'
import { usePresets } from './presets'
import { selectOnlineIds, useServers } from './servers'

interface TestsState {
  /** Newest first. */
  tests: TestStatus[]
  promptSets: PromptSet[]
  loaded: boolean

  /** The settings every picture of the test starts from; null until taken. */
  base: JobSettings | null
  baseSource: string
  mode: TestMode
  strengthSlot: number
  strengthValues: number[]
  ckptSlot: number
  ckptFiles: string[]
  ckptNone: boolean
  ckptGroupStem: string
  groups: CheckpointGroup[]
  groupsLoading: boolean
  x: AxisDraft | null
  y: AxisDraft | null
  promptSetId: string
  seeds: number[]
  /** null = the default card. */
  card: GpuChoice | null
  /** null = the default name. */
  name: string | null
  running: boolean
  /** The test the page scrolls to and highlights (Open in Test page). */
  focusTestId: string | null
  /** Why a test's grid picture could not be drawn or saved, by test id; cleared when it works (Draw grid again). */
  gridErrors: Record<string, string>
  /** Tests whose grid is being drawn right now (the Draw grid again button waits for it). */
  gridDrawing: Record<string, true>

  load: () => Promise<void>
  setTests: (tests: TestStatus[]) => void
  takeFromCreate: (silent?: boolean) => boolean
  setBase: (settings: JobSettings, source: string) => void
  /** Gallery's "Test these settings". */
  openWithItem: (item: LibraryItem) => void
  setMode: (mode: TestMode) => void
  setStrengthSlot: (slot: number) => void
  setStrengthValues: (values: number[]) => void
  setCkptSlot: (slot: number) => void
  setCkptFiles: (files: string[]) => void
  setCkptNone: (v: boolean) => void
  pickGroup: (stem: string) => void
  toggleCkptFile: (file: string) => void
  loadGroups: (serverId?: string) => Promise<void>
  setX: (x: AxisDraft | null) => void
  setY: (y: AxisDraft | null) => void
  setPromptSetId: (id: string) => void
  setSeeds: (seeds: number[]) => void
  setCard: (card: GpuChoice | null) => void
  setName: (name: string | null) => void
  /** With a person id, the pictures are scored against that person when they are done. */
  run: (spec: TestSpec, scorePersonId?: string) => Promise<boolean>
  cancel: (testId: string) => Promise<void>
  remove: (testId: string) => Promise<void>
  savePromptSet: (set: Omit<PromptSet, 'id'> & { id?: string }) => Promise<boolean>
  removePromptSet: (id: string) => Promise<void>
  focusTest: (testId: string | null) => void
  /** Tries the grid picture of a test again after it failed. */
  redrawGrid: (testId: string) => Promise<void>
  /** Opens the Test page on a test (from the Gallery). */
  showInTestPage: (testId: string) => void
}

// ---------------------------------------------------------------------------------------------
// Grid pictures: drawn once per test, whichever page is open
// ---------------------------------------------------------------------------------------------
type GridRenderer = typeof renderGridPng
let groupsTicket = 0
let gridRenderer: GridRenderer = renderGridPng
/** Tests whose grid is being drawn, was saved, or failed this session. A failed one is not retried until Studio
 *  restarts or Draw grid again is pressed (redrawGrid clears the flag). */
const gridHandled = new Set<string>()
/** The grid picture saved this session, by test id: when the test later needs a grid again (the picture was trashed),
 *  it is drawn once more. */
const gridSaved = new Map<string, string>()
/** Tests with a drawing in flight: a second one never starts beside it. */
const gridDrawing = new Set<string>()
/** Per test: how many times its list entry said "no grid needed" while it has no grid (scoring holds the grid back). A
 *  drawing that started before such a hold is out of date, whatever needsGrid says when it is done. */
const gridHolds = new Map<string, number>()

function setDrawing(id: string, on: boolean): void {
  if (on) gridDrawing.add(id)
  else gridDrawing.delete(id)
  useTests.setState((s) => {
    if (on === (id in s.gridDrawing)) return s
    const next = { ...s.gridDrawing }
    if (on) next[id] = true
    else delete next[id]
    return { gridDrawing: next }
  })
}

function setGridError(id: string, error: string | null): void {
  useTests.setState((s) => {
    if (error === null && !(id in s.gridErrors)) return s
    const gridErrors = { ...s.gridErrors }
    if (error === null) delete gridErrors[id]
    else gridErrors[id] = error
    return { gridErrors }
  })
}

// One grid is drawn at a time: a big one is a canvas of hundreds of MB, and several at once (several unsaved tests
// after a restart) would stall the renderer. A test waits in the queue with its drawing flag set.
const gridQueue: Array<() => Promise<void>> = []
let gridBusy = false
/** Bumped by resetTestsModule: a drawing from before the reset must not release the queue of the one after it. */
let gridEpoch = 0

function pumpGrids(): void {
  if (gridBusy) return
  const job = gridQueue.shift()
  if (!job) return
  gridBusy = true
  const epoch = gridEpoch
  void job()
    .catch(() => undefined)
    .finally(() => {
      if (epoch !== gridEpoch) return
      gridBusy = false
      pumpGrids()
    })
}

function ensureGrid(status: TestStatus): Promise<void> {
  const id = status.run.id
  if (gridHandled.has(id) || gridDrawing.has(id)) return Promise.resolve()
  gridHandled.add(id)
  setDrawing(id, true)
  setGridError(id, null)
  return new Promise<void>((resolve) => {
    gridQueue.push(() => drawGrid(status).finally(resolve))
    pumpGrids()
  })
}

async function drawGrid(queued: TestStatus): Promise<void> {
  const id = queued.run.id
  const holds = gridHolds.get(id) ?? 0
  let discarded = false
  // true when scoring began (or began and ended) since this drawing started: it must not be saved
  const superseded = (): boolean => {
    const cur = useTests.getState().tests.find((t) => t.run.id === id)
    return !cur?.needsGrid || (gridHolds.get(id) ?? 0) !== holds
  }
  // the list may have changed while this waited: the test can be gone, or already have its grid
  const status = useTests.getState().tests.find((t) => t.run.id === id)
  if (!status?.needsGrid) {
    // nothing was drawn or saved here: if the test needs a grid again later (its picture trashed), it is drawn then
    gridHandled.delete(id)
    setDrawing(id, false)
    return
  }
  // a hold while this waited in the queue took the mark away; a failure must not be tried again by itself
  gridHandled.add(id)
  try {
    const recipe = useCatalog.getState().recipes.find((r) => r.id === status.run.spec.base.recipeId)
    // The scores of the test, as they are right now: asked just before drawing, so a result that arrived while this
    // waited in the queue is used. A call that fails draws the grid without scores.
    let scores: LikenessResult | undefined
    try {
      const rec = await api().likeness.get(id)
      if (rec?.result && (rec.phase === 'done' || rec.phase === 'failed')) scores = rec.result
    } catch {
      scores = undefined
    }
    const png = await gridRenderer(status, {
      recipeLabel: recipe?.label ?? status.run.spec.base.recipeId,
      mediaUrl: (itemId) => api().library.mediaUrl(itemId),
      ...(scores ? { scores } : {})
    })
    if (superseded()) {
      discarded = true
      return
    }
    gridSaved.set(id, (await (scores ? api().tests.saveGrid(id, png, scores.at) : api().tests.saveGrid(id, png))) || `${id}-1`)
  } catch (e) {
    if (superseded()) {
      // scoring began while this drew: the grid is drawn again when the test needs one
      discarded = true
      return
    }
    // nothing is saved: the test stays without a grid and offers Draw grid again
    setGridError(id, errorMessage(e))
    notifyError(new Error(`The grid picture of "${status.run.spec.name}" could not be saved: ${errorMessage(e)}`))
  } finally {
    setDrawing(id, false)
    if (discarded) {
      gridHandled.delete(id)
      const cur = useTests.getState().tests.find((t) => t.run.id === id)
      if (cur?.needsGrid && !cur.run.gridItemId) void ensureGrid(cur)
    }
  }
}

/** For tests: replace the canvas drawing, or forget what was drawn. */
export function setGridRenderer(fn: GridRenderer | null): void {
  gridRenderer = fn ?? renderGridPng
}
export function resetTestsModule(): void {
  gridHandled.clear()
  gridSaved.clear()
  gridDrawing.clear()
  gridHolds.clear()
  gridQueue.length = 0
  gridBusy = false
  gridEpoch++
  useTests.setState({ gridDrawing: {} })
  gridRenderer = renderGridPng
}

export const useTests = create<TestsState>()((set, get) => ({
  tests: [],
  promptSets: [],
  loaded: false,
  base: null,
  baseSource: '',
  mode: 'strength',
  strengthSlot: 0,
  strengthValues: [...DEFAULT_STRENGTHS],
  ckptSlot: 0,
  ckptFiles: [],
  ckptNone: false,
  ckptGroupStem: '',
  groups: [],
  groupsLoading: false,
  x: null,
  y: null,
  promptSetId: '',
  seeds: [],
  card: null,
  name: null,
  running: false,
  focusTestId: null,
  gridErrors: {},
  gridDrawing: {},

  load: async () => {
    const [tests, promptSets] = await Promise.all([guard(() => api().tests.list()), guard(() => api().promptSets.list())])
    set((s) => ({ promptSets: promptSets ?? s.promptSets, loaded: true }))
    if (tests) get().setTests(tests)
  },

  setTests: (tests) => {
    // an error stays only while its test still waits for a grid
    const waiting = new Set(tests.filter((t) => t.needsGrid).map((t) => t.run.id))
    set((s) => {
      const kept = Object.entries(s.gridErrors).filter(([id]) => waiting.has(id))
      return { tests, gridErrors: kept.length === Object.keys(s.gridErrors).length ? s.gridErrors : Object.fromEntries(kept) }
    })
    for (const t of tests) {
      if (!t.needsGrid) {
        // a hold (scoring) or a gone grid: the next needsGrid period draws again, once
        if (!t.run.gridItemId) {
          gridHandled.delete(t.run.id)
          if (gridDrawing.has(t.run.id)) gridHolds.set(t.run.id, (gridHolds.get(t.run.id) ?? 0) + 1)
        }
        continue
      }
      // a grid saved earlier is gone from the test (its picture was trashed): it gets drawn again, once
      if (!t.run.gridItemId && gridSaved.has(t.run.id) && !gridDrawing.has(t.run.id)) {
        gridSaved.delete(t.run.id)
        gridHandled.delete(t.run.id)
      }
      void ensureGrid(t)
    }
  },

  takeFromCreate: (silent = false) => {
    const create = useCreate.getState()
    const settings = create.buildSettings()
    if (!settings) {
      if (!silent) notifyError(new Error('The Create page has no settings yet. Open it once, then try again.'))
      return false
    }
    // The Test page never gets raw braces as if they were text: it takes the joined prompt, and with wildcards on and a
    // group in it, picture 1's picks (one pick: a test does not make a batch of its own).
    const raw = String(settings.values.prompt ?? '')
    const input = {
      prompt: raw,
      before: create.before,
      after: create.after,
      wildcards: create.wildcards,
      pickMode: create.pickMode,
      lists: usePresets.getState().lists,
      seed: create.seed
    }
    let prompt: string
    try {
      const first = firstPrompt(input)
      prompt = first.prompt
      if (first.picked && !silent) notifyInfo('The test uses one pick of your wildcards, the first picture\'s. The prompt on the Test page is that text.')
    } catch (e) {
      // a pattern that cannot be read: nothing is taken, unless the take is quiet (then the joined text is)
      if (!silent) {
        notifyError(e)
        return false
      }
      prompt = joinPrompt(create.before, raw, create.after)
    }
    if (prompt !== raw) settings.values.prompt = prompt
    get().setBase(structuredClone(settings), 'the Create page')
    return true
  },

  setBase: (settings, source) => {
    const recipe = useCatalog.getState().recipes.find((r) => r.id === settings.recipeId)
    const kinds = availableAxisKinds(settings, recipe)
    const first = kinds.includes('loraStrength') ? 'loraStrength' : kinds[0]
    const seed = Number(settings.values.seed ?? 0)
    set({
      base: settings,
      baseSource: source,
      strengthSlot: 0,
      strengthValues: [...DEFAULT_STRENGTHS],
      ckptSlot: 0,
      ckptFiles: [],
      ckptNone: false,
      ckptGroupStem: '',
      x: first ? newAxisDraft(first, settings, recipe) : null,
      y: null,
      seeds: [Number.isFinite(seed) ? seed : 0],
      name: null
    })
  },

  openWithItem: (item) => {
    // The Test page knows recipes only.
    if (item.settings.workflow) {
      notifyError(new Error('A picture made by a workflow cannot be tested here. Open it on the Workflows page.'))
      return
    }
    const online = selectOnlineIds(useServers.getState())
    get().setBase(planFromItem(item, online).settings, item.kind === 'grid' ? 'a test grid' : 'a picture in the Gallery')
    useGallery.getState().closeDetail()
    useApp.getState().setPage('test')
  },

  setMode: (mode) => set({ mode }),
  setStrengthSlot: (strengthSlot) => set({ strengthSlot }),
  setStrengthValues: (strengthValues) => set({ strengthValues }),
  setCkptSlot: (ckptSlot) => set({ ckptSlot }),
  setCkptFiles: (ckptFiles) => set({ ckptFiles }),
  setCkptNone: (ckptNone) => set({ ckptNone }),

  pickGroup: (stem) => {
    const group = get().groups.find((g) => g.stem === stem)
    set({ ckptGroupStem: stem, ckptFiles: group ? group.files.map((f) => f.file) : [] })
  },

  toggleCkptFile: (file) => {
    const s = get()
    const group = s.groups.find((g) => g.stem === s.ckptGroupStem)
    set({ ckptFiles: toggleFile(s.ckptFiles, file, group ? group.files.map((f) => f.file) : []) })
  },

  loadGroups: async (serverId) => {
    const ticket = ++groupsTicket
    set({ groupsLoading: true })
    const groups = await guard(() => api().tests.checkpointGroups(serverId))
    // A newer request (another card) owns the list and `groupsLoading`.
    if (ticket !== groupsTicket) return
    set((s) => {
      if (!groups) return { groupsLoading: false }
      // an empty list (no server online for a moment) says nothing about which files exist: the picks stay
      if (groups.length === 0) return { groups, groupsLoading: false }
      // Files and a group the new list no longer has must not stay selected.
      const known = new Set(groups.flatMap((g) => g.files.map((f) => f.file)))
      const stem = groups.some((g) => g.stem === s.ckptGroupStem) ? s.ckptGroupStem : ''
      return { groups, groupsLoading: false, ckptGroupStem: stem, ckptFiles: s.ckptFiles.filter((f) => known.has(f)) }
    })
  },

  setX: (x) => set({ x }),
  setY: (y) => set({ y }),
  setPromptSetId: (promptSetId) => set({ promptSetId }),
  setSeeds: (seeds) => set({ seeds }),
  setCard: (card) => set({ card }),
  setName: (name) => set({ name }),

  run: async (spec, scorePersonId) => {
    if (get().running) return false
    set({ running: true })
    try {
      const status = await (scorePersonId ? api().tests.run(spec, scorePersonId) : api().tests.run(spec))
      set((s) => ({ tests: [status, ...s.tests.filter((t) => t.run.id !== status.run.id)], focusTestId: status.run.id }))
      notifyInfo(`Started "${spec.name}": ${status.cells.length} pictures. They are in the Queue.`)
      return true
    } catch (e) {
      notifyError(e)
      return false
    } finally {
      set({ running: false })
    }
  },

  cancel: async (testId) => {
    await guard(() => api().tests.cancel(testId))
  },

  remove: async (testId) => {
    const ok = await guard(async () => {
      await api().tests.remove(testId)
      return true
    })
    if (ok) set((s) => ({ tests: s.tests.filter((t) => t.run.id !== testId) }))
  },

  savePromptSet: async (input) => {
    const list = await guard(() => api().promptSets.save(input))
    if (!list) return false
    set({ promptSets: list })
    return true
  },

  removePromptSet: async (id) => {
    const list = await guard(() => api().promptSets.remove(id))
    if (!list) return
    set((s) => ({ promptSets: list, promptSetId: s.promptSetId === id ? '' : s.promptSetId }))
  },

  redrawGrid: async (testId) => {
    const status = get().tests.find((t) => t.run.id === testId)
    if (!status?.needsGrid || gridDrawing.has(testId)) return
    gridHandled.delete(testId)
    await ensureGrid(status)
  },

  focusTest: (focusTestId) => set({ focusTestId }),
  showInTestPage: (testId) => {
    useGallery.getState().closeDetail()
    set({ focusTestId: testId })
    useApp.getState().setPage('test')
  }
}))
