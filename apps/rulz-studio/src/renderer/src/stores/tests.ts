import type { LikenessResult } from '@shared/likeness'
import type { WindowItem } from '@shared/ipc'
import type { CheckpointGroup, GpuChoice, JobSettings, PromptSet, RecipeSummary, TestSpec, TestStatus } from '@shared/types'
import { create } from 'zustand'
import { api } from '../lib/api'
import { clampStrength, choicesFor, findVariant, hasParam, onlineServerIds, planFromItem, visibleParams } from '../lib/create'
import { isRentalId, rentalAlive } from '../lib/rental'
import { renderGridPng } from '../lib/gridDraw'
import { errorMessage, guard, notifyError, notifyInfo } from '../lib/notify'
import { joinPrompt } from '@shared/looks'
import { firstPrompt } from '../lib/wildcards'
import {
  DEFAULT_STRENGTHS,
  TEST_PROMPTS_ID,
  againName,
  extendedName,
  availableAxisKinds,
  draftFromAxis,
  effectiveCard,
  modeForSpec,
  samePrompts,
  newAxisDraft,
  testProgress,
  toggleFile,
  type AxisDraft,
  type TestMode
} from '../lib/test-spec'
import { useApp } from './app'
import { useCatalog } from './catalog'
import { useCreate } from './create'
import { useGallery } from './gallery'
import { usePresets } from './presets'
import { useRental } from './rental'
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
  /** The prompts of the test that was set up again; null = the list has no such choice. */
  testPrompts: string[] | null
  /** The old test whose finished pictures the next test takes over; null = every picture is rendered. */
  extending: { testId: string; name: string } | null
  /** Counts up when the numbers the page shows for the extended test turned out to be old. */
  previewAgain: number
  /** What Set up again could not bring back, one sentence each. */
  setupNotes: string[]
  /** LoRA files taken out of the choices because the server no longer has them. */
  missingFiles: string[]
  /** The next list of training runs picks the one that holds the chosen files (after Set up again). */
  pickStem: boolean
  /** The page is to scroll to the form. */
  formRequest: boolean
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
  /** Puts an old test back into the form, as copies, and opens the Test page on it. With `extend`, the next run takes
   *  over its finished pictures. */
  setUpAgain: (status: TestStatus, extend?: boolean) => Promise<void>
  /** Extend and Fill the gaps: the finished test in the form, its pictures kept. Nothing is started. */
  extend: (testId: string) => Promise<void>
  /** The form stays; it makes a normal test again. */
  stopExtending: () => void
  dismissSetupNotes: () => void
  formShown: () => void
  setBase: (settings: JobSettings, source: string) => void
  /** Gallery's "Test these settings". */
  openWithItem: (item: WindowItem) => void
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
  /** Runs the form as an extension of `testId`, which must still be the extended test. `render`: the number of new
   *  pictures the page showed. */
  runExtended: (testId: string, spec: TestSpec, render: number, scorePersonId?: string) => Promise<boolean>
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

/** The form as a new base leaves it. */
function freshForm(settings: JobSettings) {
  const recipe = useCatalog.getState().recipes.find((r) => r.id === settings.recipeId)
  const kinds = availableAxisKinds(settings, recipe)
  const first = kinds.includes('loraStrength') ? 'loraStrength' : kinds[0]
  const seed = Number(settings.values.seed ?? 0)
  return {
    base: settings,
    strengthSlot: 0,
    strengthValues: [...DEFAULT_STRENGTHS],
    ckptSlot: 0,
    ckptFiles: [] as string[],
    ckptNone: false,
    ckptGroupStem: '',
    x: first ? newAxisDraft(first, settings, recipe) : null,
    y: null as AxisDraft | null,
    seeds: [Number.isFinite(seed) ? seed : 0],
    name: null as string | null,
    testPrompts: null,
    setupNotes: [] as string[],
    missingFiles: [] as string[],
    pickStem: false
  }
}

/** A test that left the list cannot be extended any more. */
function stillThere(extending: TestsState['extending'], tests: TestStatus[]): TestsState['extending'] {
  return extending && tests.some((t) => t.run.id === extending.testId) ? extending : null
}

/** The LoRA files the server has; an empty list means not known. */
async function serverLoras(serverId: string | undefined): Promise<string[]> {
  try {
    return (await api().models.loras(serverId)).map((l) => l.file)
  } catch {
    return []
  }
}

const ASK_RENTAL = 'This test ran on a rental. A rental costs money while it runs, so the default card is chosen: choose the rental yourself if you want it.'

/** The card a test ran on, when it can be chosen again, and what to say when it cannot. A rental costs money: it is
 *  chosen only when the test ran on it and it is still there. */
function cardAgain(gpu: GpuChoice): { card: GpuChoice | null; note?: string } {
  if (gpu === 'both') return { card: gpu }
  const { servers, statuses } = useServers.getState()
  if (isRentalId(gpu)) {
    const { state, loaded } = useRental.getState()
    if (!loaded || rentalAlive(state?.rental, gpu)) return { card: gpu }
    return { card: null, note: 'The rental this test ran on is gone. The default card is chosen instead: a rental costs money, so none is picked for you.' }
  }
  const server = servers.find((s) => s.id === gpu)
  if (!server || !server.enabled) return { card: null, note: 'The card this test ran on is not in the server list any more. The default card is chosen instead.' }
  if (!onlineServerIds(servers, statuses).includes(gpu)) return { card: gpu, note: `The card this test ran on (${server.name}) is offline. The default card is used until it is back.` }
  return { card: gpu }
}

/** The chosen own card does not answer: another card's lists then say nothing about the files of this one. */
function chosenCardOffline(card: GpuChoice | null): boolean {
  if (!card || card === 'both' || isRentalId(card)) return false
  const { servers, statuses } = useServers.getState()
  return !onlineServerIds(servers, statuses).includes(card)
}

/** Model files of the base settings that a folder list no longer has. An empty or failed list means not known; a rental
 *  downloads what it needs. */
async function missingModels(base: JobSettings, recipe: RecipeSummary, serverId: string | undefined): Promise<string[]> {
  if (serverId && isRentalId(serverId)) return []
  const found = await Promise.all(
    recipe.modelSlots.map(async ({ slot, folder }) => {
      const file = base.models[slot]
      if (!file) return null
      const list = await api().models.list(folder, serverId).catch((): string[] => [])
      return list.length > 0 && !list.includes(file) ? file : null
    })
  )
  return [...new Set(found.filter((f): f is string => f !== null))]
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
  testPrompts: null,
  extending: null,
  previewAgain: 0,
  setupNotes: [],
  missingFiles: [],
  pickStem: false,
  formRequest: false,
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
      return { tests, extending: stillThere(s.extending, tests), gridErrors: kept.length === Object.keys(s.gridErrors).length ? s.gridErrors : Object.fromEntries(kept) }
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
    // the prompts of an old test go with its base; a saved set stays chosen
    set((s) => ({ ...freshForm(settings), extending: null, baseSource: source, promptSetId: s.promptSetId === TEST_PROMPTS_ID ? '' : s.promptSetId }))
  },

  setUpAgain: async (status, extend = false) => {
    const spec = structuredClone(status.run.spec)
    const recipe = useCatalog.getState().recipes.find((r) => r.id === spec.base.recipeId)
    const mode = modeForSpec(spec)
    const form = freshForm(spec.base)
    const notes: string[] = []
    const variant = recipe?.variants.find((v) => v.id === spec.base.variantId)
    if (!recipe) notes.push(`The recipe ${spec.base.recipeId} is not installed any more, so this test cannot run.`)
    else if (!variant) notes.push(`The model variant ${spec.base.variantId} is not in the recipe any more. Take the settings from Create to choose another.`)

    if (mode === 'strength' && spec.x.kind === 'loraStrength') {
      form.strengthSlot = spec.x.loraIndex
      form.strengthValues = [...spec.x.values]
    } else if (mode === 'checkpoints' && spec.x.kind === 'loraFile') {
      form.ckptSlot = spec.x.loraIndex
      form.ckptNone = spec.x.files[0] === ''
      form.ckptFiles = spec.x.files.filter((f) => f !== '')
      form.pickStem = true
    } else {
      form.x = draftFromAxis(spec.x, spec.base, recipe)
      form.y = spec.y ? draftFromAxis(spec.y, spec.base, recipe) : null
    }
    // values the page could not show (and so not untick) are taken out, and named
    for (const d of mode === 'xy' ? [form.x, form.y] : []) {
      if (!d || !recipe) continue
      if (d.kind === 'variant') {
        const gone = d.choices.filter((id) => !recipe.variants.some((v) => v.id === id))
        d.choices = d.choices.filter((id) => !gone.includes(id))
        if (gone.length > 0) notes.push(`Model variants that are not in the recipe any more were taken out: ${gone.join(', ')}.`)
      }
      if (d.kind === 'sampler') {
        const param = hasParam(visibleParams(recipe, findVariant(recipe, spec.base.variantId)), 'sampler')
        const known = param ? choicesFor(param) : []
        const gone = known.length > 0 ? d.choices.filter((c) => !known.includes(c)) : []
        d.choices = d.choices.filter((c) => !gone.includes(c))
        if (gone.length > 0) notes.push(`Samplers that are not known any more were taken out: ${gone.join(', ')}.`)
      }
    }
    const strengths = [spec.x, spec.y].flatMap((a) => (a?.kind === 'loraStrength' ? a.values : []))
    if (strengths.some((v) => clampStrength(v) !== v)) notes.push('Some strengths of this test cannot be held on this page. They are rounded to two decimals or moved to the nearest limit.')

    const prompts = spec.prompts ?? []
    const saved = prompts.length > 0 ? get().promptSets.find((p) => samePrompts(p.prompts, prompts)) : undefined
    // extending is also how a test's failed pictures are made again: like a retry it never starts from a rental
    const card = extend && isRentalId(spec.gpu) ? { card: null, note: ASK_RENTAL } : cardAgain(spec.gpu)
    if (card.note) notes.push(card.note)

    useGallery.getState().closeDetail()
    set({
      ...form,
      baseSource: `the test "${spec.name}"`,
      mode,
      promptSetId: saved?.id ?? (prompts.length > 0 ? TEST_PROMPTS_ID : ''),
      testPrompts: prompts.length > 0 ? prompts : null,
      seeds: [...spec.seeds],
      card: card.card,
      name: (extend ? extendedName : againName)(spec.name, get().tests.map((t) => t.run.spec.name)),
      extending: extend ? { testId: status.run.id, name: spec.name } : null,
      setupNotes: notes,
      formRequest: true
    })
    useApp.getState().setPage('test')

    // its files stay chosen while the test's own card is offline
    if (chosenCardOffline(card.card)) {
      if (mode === 'checkpoints') await get().loadGroups(card.card ?? undefined)
      return
    }
    // which files are still there is asked from the card the test would run on now
    const { servers, statuses } = useServers.getState()
    const gpu = effectiveCard(card.card, servers, statuses, useRental.getState().state?.rental ?? null)
    const serverId = gpu === 'both' ? undefined : gpu
    const [loraFiles, models] = await Promise.all([serverLoras(serverId), recipe ? missingModels(spec.base, recipe, serverId) : []])
    const known = new Set(loraFiles)
    // another base was taken meanwhile: this check is about a form that is gone
    if (get().base !== spec.base) return
    if (models.length > 0) set((s) => ({ setupNotes: [...s.setupNotes, `Model files that are not on the server any more: ${models.join(', ')}.`] }))
    if (known.size > 0) {
      set((s) => {
        const gone = new Set<string>()
        const there = (f: string): boolean => {
          if (f === '' || known.has(f)) return true
          gone.add(f)
          return false
        }
        const draft = (d: AxisDraft | null): AxisDraft | null => (mode === 'xy' && d?.kind === 'loraFile' ? { ...d, files: d.files.filter(there) } : d)
        const ckptFiles = s.ckptFiles.filter(there)
        const x = draft(s.x)
        const y = draft(s.y)
        // a LoRA that a file axis swaps out in every column is not used, so it is not reported
        const swapped = new Set([spec.x, spec.y].flatMap((a) => (a?.kind === 'loraFile' ? [a.loraIndex] : [])))
        const lost = spec.base.loras.filter((l, i) => !swapped.has(i) && !known.has(l.file)).map((l) => l.file)
        return {
          ckptFiles,
          x,
          y,
          missingFiles: [...new Set([...s.missingFiles, ...gone])],
          setupNotes: lost.length > 0 ? [...s.setupNotes, `LoRA files of the base settings that are not on the server any more: ${lost.join(', ')}.`] : s.setupNotes
        }
      })
    }
    if (mode === 'checkpoints') await get().loadGroups(serverId)
  },

  extend: async (testId) => {
    const status = get().tests.find((t) => t.run.id === testId)
    if (!status) return
    if (testProgress(status).active > 0) {
      get().showInTestPage(testId)
      notifyInfo('This test is still being made. Extend it or fill its gaps when it is finished.')
      return
    }
    await get().setUpAgain(status, true)
  },
  stopExtending: () => set({ extending: null }),

  dismissSetupNotes: () => set({ setupNotes: [], missingFiles: [] }),
  formShown: () => set({ formRequest: false }),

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
    set({ ckptGroupStem: stem, ckptFiles: group ? group.files.map((f) => f.file) : [], pickStem: false })
  },

  toggleCkptFile: (file) => {
    const s = get()
    const group = s.groups.find((g) => g.stem === s.ckptGroupStem)
    set({ ckptFiles: toggleFile(s.ckptFiles, file, group ? group.files.map((f) => f.file) : []) })
  },

  loadGroups: async (serverId) => {
    const ticket = ++groupsTicket
    set({ groupsLoading: true })
    const [groups, loras] = await Promise.all([guard(() => api().tests.checkpointGroups(serverId)), serverLoras(serverId)])
    // A newer request (another card) owns the list and `groupsLoading`.
    if (ticket !== groupsTicket) return
    set((s) => {
      if (!groups) return { groupsLoading: false }
      // an empty list (no server online for a moment) says nothing about which files exist: the picks stay
      if (groups.length === 0) return { groups, groupsLoading: false }
      // Files and a group the server no longer has must not stay selected. A file picked by hand need not be in a group.
      const known = loras.length > 0 ? new Set([...loras, ...groups.flatMap((g) => g.files.map((f) => f.file))]) : null
      const gone = known && !chosenCardOffline(s.card) ? s.ckptFiles.filter((f) => !known.has(f)) : []
      const ckptFiles = s.ckptFiles.filter((f) => !gone.includes(f))
      let stem = groups.some((g) => g.stem === s.ckptGroupStem) ? s.ckptGroupStem : ''
      if (s.pickStem && ckptFiles.length > 0) stem = groups.find((g) => ckptFiles.every((f) => g.files.some((x) => x.file === f)))?.stem ?? ''
      return { groups, groupsLoading: false, ckptGroupStem: stem, ckptFiles, pickStem: false, missingFiles: [...new Set([...s.missingFiles, ...gone])] }
    })
  },

  setX: (x) => set({ x }),
  setY: (y) => set({ y }),
  setPromptSetId: (promptSetId) => set({ promptSetId }),
  setSeeds: (seeds) => set({ seeds }),
  // what the last card did not have says nothing about this one
  setCard: (card) => set({ card, missingFiles: [] }),
  // the default name may be the old test's own, so an extension goes back to a name of its own
  setName: (name) => set((s) => ({ name: name ?? (s.extending ? extendedName(s.extending.name, s.tests.map((t) => t.run.spec.name)) : null) })),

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

  runExtended: async (testId, spec, render, scorePersonId) => {
    if (get().running || get().extending?.testId !== testId) return false
    set({ running: true })
    try {
      const status = await (scorePersonId ? api().tests.extend(testId, spec, render, scorePersonId) : api().tests.extend(testId, spec, render))
      set((s) => ({ tests: [status, ...s.tests.filter((t) => t.run.id !== status.run.id)], focusTestId: status.run.id, extending: s.extending?.testId === testId ? null : s.extending }))
      const n = testProgress(status).active
      notifyInfo(
        n === 0
          ? `Made "${spec.name}" from ${status.cells.length} finished pictures. Nothing had to be rendered.`
          : `Started "${spec.name}": ${n} new ${n === 1 ? 'picture' : 'pictures'}, ${status.cells.length - n} reused. The new ones are in the Queue.`
      )
      return true
    } catch (e) {
      // it may have been refused because the count changed: the page asks for the numbers of now
      set((s) => ({ previewAgain: s.previewAgain + 1 }))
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
    if (ok) {
      set((s) => {
        const tests = s.tests.filter((t) => t.run.id !== testId)
        return { tests, extending: stillThere(s.extending, tests) }
      })
    }
  },

  savePromptSet: async (input) => {
    const list = await guard(() => api().promptSets.save(input))
    if (!list) return false
    set({ promptSets: list })
    return true
  },

  removePromptSet: async (id) => {
    const removed = get().promptSets.find((p) => p.id === id)
    const list = await guard(() => api().promptSets.remove(id))
    if (!list) return
    set((s) => {
      // the set chosen by Set up again is removed: the test's own copy of the same prompts takes its place
      const same = !!removed && !!s.testPrompts && samePrompts(removed.prompts, s.testPrompts)
      return { promptSets: list, promptSetId: s.promptSetId === id ? (same ? TEST_PROMPTS_ID : '') : s.promptSetId }
    })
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
