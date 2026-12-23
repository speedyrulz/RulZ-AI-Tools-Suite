import { create } from 'zustand'
import { toast } from 'sonner'
import type { GridJob, GridRequest, GridRowKind, GridTemplateInfo } from '@shared/grid'
import { GRID_ASK_CELLS, GRID_MAX_PROMPTS, GRID_MAX_VALUES, gridRowCount } from '@shared/grid'
import { call, errText, invoke } from '../lib/api'
import {
  AXIS_DEFAULT,
  EMPTY_Y_FORM,
  NO_AXIS_KEY,
  activeBlockInputs,
  addModel,
  addSeed,
  blockKeysProblem,
  buildBlockState,
  buildGridRequest,
  capImages,
  clampSteps,
  dropGridImages,
  estimateSweep,
  formFromRequest,
  formatValues,
  generateValues,
  gridBlockReason,
  gridQueueReason,
  IMAGE_FETCH_LIMIT,
  Limiter,
  changedImageKeys,
  dropGridFailures,
  imageKey,
  mergeGridList,
  missingImages,
  modelFileValues,
  moveModel,
  pruneImages,
  randomSeed,
  randomSeeds,
  recalledTemplatePath,
  rememberTemplatePath,
  removeGrid,
  removeModel,
  removeSeed,
  resolveAxisOption,
  resolveAxisOptionY,
  setSeedAt,
  upsertGrid,
  valuesPatchForAxis,
  valuesPatchForRange,
  valuesPatchForText,
  type SweepEstimate,
  type ValuesForm
} from '../lib/grid'
import { mergePageWillChange } from '../lib/history'
import { useApp } from './app'
import { useMerge } from './merge'
import { useQueue } from './queue'

interface GridStore {
  template: GridTemplateInfo | null
  loadingTemplate: boolean
  /** 'ratio', 'multiplier', 'lora:<i>' or 'modelFile'; resolved against the recipe when used. */
  axisKey: string
  /** Model file sweeps: the chosen files (relative to diffusion_models), one per column. */
  models: string[]
  /** Files the picker offers (read from disk), null before the first read. */
  availableModels: string[] | null
  loadingModels: boolean
  modelsLoadError: string | null
  from: number
  to: number
  steps: number
  valuesText: string
  /** Block ratio as the first setting: the blocks that take the value. */
  blockKeys: string[]
  /** The second setting (down): 'none', 'ratio', 'multiplier', 'blockRatio' or 'lora:<i>'; resolved against the recipe when
   *  used, and off while the first setting is Model file. */
  axisYKey: string
  fromY: number
  toY: number
  stepsY: number
  valuesTextY: string
  blockKeysY: string[]
  /** A sweep waiting for the user's yes because it is big (more than GRID_ASK_CELLS images). */
  pendingStart: { req: GridRequest; cells: number; estimate: SweepEstimate | null; /** The yes is for "Add to queue", not for starting now. */ queue?: boolean } | null
  /** What the rows are. Seed rows use the first prompt only. */
  rowKind: GridRowKind
  prompts: string[]
  seed: number
  /** Seed rows: 1..GRID_MAX_SEEDS distinct seeds. */
  seeds: number[]
  grids: GridJob[]
  selectedId: string | null
  /** data: URLs of cell images, by "<gridId>/<file>". */
  images: Record<string, string>
  /** Images that could not be fetched, by the same keys. They are not asked for again until Retry images or until the cell changes. */
  failedImages: Record<string, true>
  starting: boolean
  chooseTemplate: () => Promise<void>
  reloadRemembered: () => Promise<void>
  setAxisKey: (key: string) => void
  /** Sets the range and refills the value list from it, unless the user typed their own values (those are kept). */
  setRange: (patch: Partial<{ from: number; to: number; steps: number }>) => void
  /** Replaces the value list with the one the range makes (also replaces values the user typed). */
  fillFromRange: () => void
  setValuesText: (text: string) => void
  /** The blocks of Block ratio, for the first setting ('x') or the second one ('y'). */
  setBlockKeys: (side: 'x' | 'y', keys: string[]) => void
  /** The second setting; an unknown key, or 'none', switches it off. */
  setAxisKeyY: (key: string) => void
  setRangeY: (patch: Partial<{ from: number; to: number; steps: number }>) => void
  fillFromRangeY: () => void
  setValuesTextY: (text: string) => void
  /** Chooses the files of a Model file sweep (at most GRID_MAX_VALUES, no duplicates) and switches the setting to
   *  "Model file". */
  setModelFiles: (names: string[]) => void
  addModelFile: (name: string) => void
  removeModelFile: (i: number) => void
  moveModelFile: (i: number, dir: -1 | 1) => void
  /** Reads the diffusion-model files from disk for the picker. */
  loadAvailableModels: () => Promise<void>
  setPrompt: (i: number, text: string) => void
  addPrompt: () => void
  removePrompt: (i: number) => void
  setSeed: (seed: number) => void
  rollSeed: () => void
  setRowKind: (kind: GridRowKind) => void
  setSeedAt: (i: number, seed: number) => void
  addSeedRow: () => void
  removeSeedRow: (i: number) => void
  /** Gives every seed row a new random seed (all different). */
  rollSeeds: () => void
  /** Fills the Sweep form from a finished grid's request (Reopen): the recipe goes to the Merge store, the rest to this
   *  store, and the workflow is loaded again from its path. Resolves true when the workflow loaded without error; on
   *  failure a toast says so, the workflow is cleared and the rest stays filled. */
  loadRequest: (req: GridRequest) => Promise<boolean>
  select: (id: string) => void
  loadList: () => Promise<void>
  /** Asks for a cell image. `wanted` says whether the screen still shows it: an image that is still waiting for a turn when it
   *  returns false is dropped (not fetched, not marked as failed) and is asked for again when its page is shown again. */
  ensureImage: (gridId: string, file: string, wanted?: () => boolean) => Promise<void>
  /** Fetches the image now (even if another fetch is running); resolves true when it is cached afterwards. */
  fetchImageNow: (gridId: string, file: string) => Promise<boolean>
  /** Forgets the failed images of a grid and fetches the missing ones again (only the ones in `files`, when given). */
  retryImages: (gridId: string, files?: string[]) => void
  /** Starts the sweep the form describes. A sweep of more than GRID_ASK_CELLS images is not started: it waits in
   *  pendingStart for confirmStart (so Re-run from History asks too). */
  start: () => Promise<void>
  /** The user said yes to the sweep in pendingStart. */
  confirmStart: () => Promise<void>
  /** Puts the sweep the form describes in the queue. A sweep of more than GRID_ASK_CELLS images asks first, like Start. */
  addToQueue: () => Promise<void>
  /** The user said no: nothing starts. */
  cancelStart: () => void
  /** Resolves true when the main process answered (the sweep is cancelling), false when it refused. */
  cancel: (id: string) => Promise<boolean>
  remove: (id: string) => Promise<void>
  init: () => () => void
}

/** Images being fetched now or waiting for a turn, so a cell does not ask twice. */
const fetching = new Set<string>()
const fetchLimiter = new Limiter(IMAGE_FETCH_LIMIT)
/** Whether the screen still wants an image that is queued (by key); an image asked for without one is always wanted. */
const imageWanted = new Map<string, () => boolean>()
let templateSeq = 0

/** Grids whose images are kept besides the selected one; the rest are dropped (each image is a full PNG as base64). */
const MAX_CACHED_GRIDS = 3
/** Grid ids, most recently used (an image was added for it) first. */
const recentGrids: string[] = []

/** Image keys in use, one list per screen or export. The pages fetch every image they miss again, so dropping one that is
 *  shown would load it over and over. */
const inUse = new Set<ReadonlySet<string>>()

function imageInUse(key: string): boolean {
  for (const keys of inUse) if (keys.has(key)) return true
  return false
}

/** Keeps these images (by cache key) in the cache until the returned function is called. */
export function protectImages(keys: Iterable<string>): () => void {
  const mine: ReadonlySet<string> = new Set(keys)
  inUse.add(mine)
  return () => {
    if (!inUse.delete(mine)) return
    // Not at once: a page that redraws lets go of its list just before it hands in the new one.
    queueMicrotask(() => {
      const images = useGrid.getState().images
      const next = capImages(images, imageInUse)
      if (next !== images) useGrid.setState({ images: next })
    })
  }
}

/** Marks a grid as just used (shown, selected or its cached images read), without dropping anything yet. */
function touchGrid(gridId: string): void {
  const at = recentGrids.indexOf(gridId)
  if (at === 0) return
  if (at > 0) recentGrids.splice(at, 1)
  recentGrids.unshift(gridId)
  recentGrids.length = Math.min(recentGrids.length, MAX_CACHED_GRIDS)
}

/** The cache with one more image; the grid it belongs to becomes the most recently used. The images of grids beyond the
 *  newest MAX_CACHED_GRIDS (the selected grid excepted) are dropped, then the oldest ones over the size cap; never an image
 *  in use. */
function addImage(images: Record<string, string>, selectedId: string | null, gridId: string, key: string, url: string): Record<string, string> {
  touchGrid(gridId)
  const keep = new Set(recentGrids)
  if (selectedId) keep.add(selectedId)
  const next: Record<string, string> = {}
  for (const [k, v] of Object.entries(images)) if (keep.has(k.slice(0, k.indexOf('/'))) || imageInUse(k)) next[k] = v
  next[key] = url
  return capImages(next, (k) => k === key || imageInUse(k))
}

export const useGrid = create<GridStore>((set, get) => ({
  template: null,
  loadingTemplate: false,
  axisKey: 'ratio',
  models: [],
  availableModels: null,
  loadingModels: false,
  modelsLoadError: null,
  from: AXIS_DEFAULT.ratio.from,
  to: AXIS_DEFAULT.ratio.to,
  steps: 5,
  valuesText: formatValues(generateValues(AXIS_DEFAULT.ratio.from, AXIS_DEFAULT.ratio.to, 5)),
  blockKeys: [],
  axisYKey: NO_AXIS_KEY,
  fromY: EMPTY_Y_FORM.from,
  toY: EMPTY_Y_FORM.to,
  stepsY: EMPTY_Y_FORM.steps,
  valuesTextY: EMPTY_Y_FORM.valuesText,
  blockKeysY: [],
  pendingStart: null,
  rowKind: 'prompts',
  prompts: [''],
  seed: randomSeed(),
  seeds: randomSeeds(2),
  grids: [],
  selectedId: null,
  images: {},
  failedImages: {},
  starting: false,

  chooseTemplate: async () => {
    const seq = ++templateSeq
    set({ loadingTemplate: true })
    try {
      const info = await invoke('grid:loadTemplate')
      if (seq !== templateSeq) return
      if (info) applyTemplate(info)
    } catch (e) {
      if (seq === templateSeq) toast.error(errText(e))
    } finally {
      if (seq === templateSeq) set({ loadingTemplate: false })
    }
  },

  reloadRemembered: async () => {
    const path = recalledTemplatePath()
    // Never while another workflow is loading (Reopen, Re-run, Choose workflow): that one is the user's choice.
    if (!path || get().template || get().loadingTemplate) return
    const seq = ++templateSeq
    set({ loadingTemplate: true })
    try {
      const info = await invoke('grid:loadTemplate', path)
      if (seq !== templateSeq) return
      if (info) applyTemplate(info)
      else rememberTemplatePath(null)
    } catch {
      // The file may be gone; the user simply chooses again.
    } finally {
      if (seq === templateSeq) set({ loadingTemplate: false })
    }
  },

  setAxisKey: (axisKey) => {
    const opt = resolveAxisOption(useMerge.getState().recipe, axisKey)
    if (!opt) return
    // Values the user typed stay; the range boxes show the new setting's defaults.
    set(valuesPatchForAxis(xForm(get()), opt))
  },

  setRange: (patch) => {
    // The list is rewritten only while it is still the one the app wrote; the user's own values are kept.
    set(valuesPatchForRange(xForm(get()), patch))
  },

  fillFromRange: () => {
    const { from, to, steps } = get()
    set({ valuesText: formatValues(generateValues(from, to, steps)) })
  },

  setValuesText: (valuesText) => set(valuesPatchForText(valuesText)),

  setBlockKeys: (side, keys) => set(side === 'x' ? { blockKeys: keys } : { blockKeysY: keys }),

  setAxisKeyY: (key) => {
    const opt = resolveAxisOptionY(useMerge.getState().recipe, key, get().axisKey)
    if (!opt) {
      // Off (or a setting this merge does not have). The range stays for the next time.
      if (get().axisYKey !== NO_AXIS_KEY) set({ axisYKey: NO_AXIS_KEY })
      return
    }
    const patch = valuesPatchForAxis(yForm(get()), opt)
    set({ axisYKey: opt.key, ...(patch.from !== undefined ? { fromY: patch.from } : {}), ...(patch.to !== undefined ? { toY: patch.to } : {}), ...(patch.valuesText !== undefined ? { valuesTextY: patch.valuesText } : {}) })
  },

  setRangeY: (patch) => {
    const p = valuesPatchForRange(yForm(get()), patch)
    set({ fromY: p.from, toY: p.to, stepsY: p.steps, ...(p.valuesText !== undefined ? { valuesTextY: p.valuesText } : {}) })
  },

  fillFromRangeY: () => {
    const { fromY, toY, stepsY } = get()
    set({ valuesTextY: formatValues(generateValues(fromY, toY, stepsY)) })
  },

  setValuesTextY: (text) => {
    const p = valuesPatchForText(text)
    set({ valuesTextY: p.valuesText, ...(p.steps !== undefined ? { stepsY: p.steps } : {}) })
  },

  setModelFiles: (names) => {
    const models: string[] = []
    for (const n of names) if (typeof n === 'string' && n && !models.includes(n) && models.length < GRID_MAX_VALUES) models.push(n)
    set({ axisKey: 'modelFile', models, valuesText: formatValues(modelFileValues(models)), ...(models.length >= 2 ? { steps: clampSteps(models.length) } : {}) })
  },
  addModelFile: (name) => get().setModelFiles(addModel(get().models, name)),
  removeModelFile: (i) => get().setModelFiles(removeModel(get().models, i)),
  moveModelFile: (i, dir) => get().setModelFiles(moveModel(get().models, i, dir)),
  loadAvailableModels: async () => {
    if (get().loadingModels) return
    set({ loadingModels: true, modelsLoadError: null })
    try {
      const list = await invoke('grid:listModelFiles')
      set({ availableModels: list })
    } catch (e) {
      set({ modelsLoadError: errText(e) })
    } finally {
      set({ loadingModels: false })
    }
  },

  setPrompt: (i, text) => set({ prompts: get().prompts.map((p, j) => (j === i ? text : p)) }),
  addPrompt: () => {
    const p = get().prompts
    if (p.length < GRID_MAX_PROMPTS) set({ prompts: [...p, ''] })
  },
  removePrompt: (i) => {
    const p = get().prompts
    if (p.length > 1) set({ prompts: p.filter((_, j) => j !== i) })
  },
  setSeed: (seed) => set({ seed }),
  rollSeed: () => set({ seed: randomSeed() }),

  setRowKind: (rowKind) => {
    if (rowKind === get().rowKind) return
    set({ rowKind })
    if (get().seeds.length === 0) set({ seeds: randomSeeds(2) })
  },
  setSeedAt: (i, seed) => set({ seeds: setSeedAt(get().seeds, i, seed) }),
  addSeedRow: () => set({ seeds: addSeed(get().seeds) }),
  removeSeedRow: (i) => set({ seeds: removeSeed(get().seeds, i) }),
  rollSeeds: () => set({ seeds: randomSeeds(Math.max(1, get().seeds.length)) }),

  loadRequest: async (req) => {
    const f = formFromRequest(req)
    // As "Use this value" does: the recipe goes to the Merge page, which keeps its own output name.
    const current = useMerge.getState().recipe
    // A Model file sweep has no merge of its own: the Merge page is left alone.
    if (req.axis.kind !== 'modelFile') {
      if (mergePageWillChange(current, req.recipe)) toast.info("The Merge page now holds this grid's merge.")
      useMerge.getState().replaceRecipe({ ...req.recipe, outputName: current.outputName })
    }
    set({
      ...(f.models ? { models: f.models } : {}),
      axisKey: f.axisKey,
      from: f.from,
      to: f.to,
      steps: f.steps,
      valuesText: f.valuesText,
      ...(f.blockKeys ? { blockKeys: f.blockKeys } : {}),
      // The second setting is always set: a one-setting sweep clears the one an earlier form had.
      axisYKey: f.axisYKey,
      fromY: f.fromY,
      toY: f.toY,
      stepsY: f.stepsY,
      valuesTextY: f.valuesTextY,
      blockKeysY: f.blockKeysY,
      pendingStart: null,
      rowKind: f.rowKind,
      prompts: f.prompts,
      seed: f.seed,
      ...(f.seeds ? { seeds: f.seeds } : {})
    })
    const seq = ++templateSeq
    set({ loadingTemplate: true })
    try {
      const info = await invoke('grid:loadTemplate', req.templatePath)
      if (seq !== templateSeq) return false
      if (!info) throw new Error('The file was not found.')
      set({ template: info })
      if (info.error) {
        toast.error(`The workflow ${info.name} has a problem: ${info.error}`)
        return false
      }
      rememberTemplatePath(info.path)
      return true
    } catch (e) {
      if (seq !== templateSeq) return false
      set({ template: null })
      toast.error(`The workflow of this grid could not be loaded (${req.templatePath}): ${errText(e)} Choose a workflow again.`)
      return false
    } finally {
      if (seq === templateSeq) set({ loadingTemplate: false })
    }
  },

  select: (selectedId) => {
    touchGrid(selectedId)
    set({ selectedId })
  },

  loadList: async () => {
    const list = await call('grid:list')
    if (!list) return
    // The list is the full state; events that arrived meanwhile replace single grids.
    const grids = mergeGridList(get().grids, list)
    set({ grids, images: pruneImages(get().images, grids), failedImages: pruneFailures(get().failedImages, grids) })
  },

  ensureImage: async (gridId, file, wanted) => {
    const key = imageKey(gridId, file)
    if (key in get().images) {
      touchGrid(gridId)
      return
    }
    if (fetching.has(key)) {
      // Already queued: the newest screen's answer decides whether it is still wanted.
      if (wanted) imageWanted.set(key, wanted)
      return
    }
    if (key in get().failedImages) return
    fetching.add(key)
    if (wanted) imageWanted.set(key, wanted)
    await fetchLimiter.acquire()
    try {
      // The grid may have been deleted, or the image cached, while this one waited for its turn.
      if (!get().grids.some((g) => g.id === gridId) || key in get().images) return
      // The page or grid on screen changed while it waited: nobody looks at it now. It is asked for again when shown again.
      if (imageWanted.get(key)?.() === false) return
      const url = await invoke('grid:image', gridId, file)
      if (get().grids.some((g) => g.id === gridId)) set({ images: addImage(get().images, get().selectedId, gridId, key, url) })
    } catch {
      // The cell shows its image as unavailable; it is not asked for again until Retry images (or the cell changes).
      if (get().grids.some((g) => g.id === gridId)) set({ failedImages: { ...get().failedImages, [key]: true } })
    } finally {
      fetching.delete(key)
      imageWanted.delete(key)
      fetchLimiter.release()
    }
  },

  fetchImageNow: async (gridId, file) => {
    const key = imageKey(gridId, file)
    if (key in get().images) {
      touchGrid(gridId)
      return true
    }
    if (!get().grids.some((g) => g.id === gridId)) return false
    // Exports ask for every missing image at once: they share the fetch limit with the cells.
    await fetchLimiter.acquire()
    try {
      // The image may have come in, or the grid been deleted, while this one waited for its turn.
      if (key in get().images) {
        touchGrid(gridId)
        return true
      }
      if (!get().grids.some((g) => g.id === gridId)) return false
      const url = await invoke('grid:image', gridId, file)
      // The grid may have been deleted while the image came in: it does not go back into the cache.
      if (!get().grids.some((g) => g.id === gridId)) return false
      const failed = { ...get().failedImages }
      delete failed[key]
      set({ images: addImage(get().images, get().selectedId, gridId, key, url), failedImages: failed })
      return true
    } catch {
      return false
    } finally {
      fetchLimiter.release()
    }
  },

  retryImages: (gridId, files) => {
    set({ failedImages: dropGridFailures(get().failedImages, gridId) })
    const job = get().grids.find((g) => g.id === gridId)
    if (!job) return
    const only = files ? new Set(files) : null
    for (const f of missingImages(job, get().images)) if (!only || only.has(f)) void get().ensureImage(gridId, f)
  },

  start: async () => {
    if (get().starting) return
    const s = get()
    const built = requestFromForm(s, true)
    if (!built) return
    const req = built
    const cells = req.axis.values.length * gridRowCount(req)
    if (cells > GRID_ASK_CELLS) {
      // A big sweep waits for a yes (this also covers Re-run from History).
      set({ pendingStart: { req, cells, estimate: estimateSweep(s.grids, cells) } })
      return
    }
    set({ pendingStart: null })
    await sendSweep(req)
  },

  addToQueue: async () => {
    if (useQueue.getState().adding) return
    const s = get()
    const req = requestFromForm(s, true)
    if (!req) return
    const cells = req.axis.values.length * gridRowCount(req)
    if (cells > GRID_ASK_CELLS) {
      set({ pendingStart: { req, cells, estimate: estimateSweep(s.grids, cells), queue: true } })
      return
    }
    set({ pendingStart: null })
    await useQueue.getState().add({ kind: 'grid', recipe: req })
  },

  confirmStart: async () => {
    const p = get().pendingStart
    if (!p) return
    if (p.queue) {
      // Same checks as the Add to queue button (a sweep that is running does not matter), then what the user said yes to is added.
      set({ pendingStart: null })
      const m = useMerge.getState()
      const why = gridQueueReason(buildBlockState(isConnected(), get(), m.recipe, m.check))
      if (why) {
        toast.error(`The sweep was not added: ${why}`)
        return
      }
      const now = requestFromForm(get(), false)
      if (!now || JSON.stringify(now) !== JSON.stringify(p.req)) {
        toast.error('The sweep was not added: the settings changed while you were asked. Press Add to queue again.')
        return
      }
      await useQueue.getState().add({ kind: 'grid', recipe: p.req })
      return
    }
    if (get().starting) return
    // The question was open for a while: the form, the Merge page or the connection may have changed. Apply the Start
    // button's own conditions again, and send only what the user said yes to.
    set({ pendingStart: null })
    const m = useMerge.getState()
    const reason = gridBlockReason(buildBlockState(isConnected(), get(), m.recipe, m.check))
    if (reason) {
      toast.error(`The sweep did not start: ${reason}`)
      return
    }
    const now = requestFromForm(get(), false)
    if (!now || JSON.stringify(now) !== JSON.stringify(p.req)) {
      toast.error('The sweep did not start: the settings changed while you were asked. Press Start sweep again.')
      return
    }
    await sendSweep(p.req)
  },

  cancelStart: () => set({ pendingStart: null }),

  cancel: async (id) => {
    const job = await call('grid:cancel', id)
    if (job) set({ grids: upsertGrid(get().grids, job) })
    return !!job
  },

  remove: async (id) => {
    try {
      await invoke('grid:delete', id)
    } catch (e) {
      toast.error(errText(e))
      return
    }
    const grids = removeGrid(get().grids, id)
    set({
      grids,
      images: dropGridImages(get().images, id),
      failedImages: dropGridFailures(get().failedImages, id),
      selectedId: get().selectedId === id ? null : get().selectedId
    })
  },

  init: () => {
    const off = window.rulz.on('grid:job', (job) => {
      const prev = get().grids.find((g) => g.id === job.id)
      const changed = changedImageKeys(prev, job)
      const failed = get().failedImages
      // A cell that changed may have an image now: its failed mark no longer applies.
      const cleared = changed.some((k) => k in failed)
      set({
        grids: upsertGrid(get().grids, job),
        ...(cleared ? { failedImages: Object.fromEntries(Object.keys(failed).filter((k) => !changed.includes(k)).map((k) => [k, true as const])) } : {})
      })
    })
    return off
  }
}))

/** The sweep the form describes, or null when it cannot be built. `report`: say why in a toast when a chosen block is not in the model. */
function requestFromForm(s: GridStore, report: boolean): GridRequest | null {
  const recipe = useMerge.getState().recipe
  const opt = resolveAxisOption(recipe, s.axisKey)
  if (!opt || !s.template) return null
  const optY = resolveAxisOptionY(recipe, s.axisYKey, opt.key)
  // Blocks the model does not have are never sent: the page says so and Start stays off; this guards other callers.
  const active = activeBlockInputs(useMerge.getState().check, recipe)
  for (const [o, keys] of [[opt, s.blockKeys], [optY, s.blockKeysY]] as const) {
    const problem = o?.axis.kind === 'blockRatio' ? blockKeysProblem(keys, active) : null
    if (problem) {
      if (report) toast.error(problem)
      return null
    }
  }
  return buildGridRequest({
    recipe,
    axis: opt,
    valuesText: s.valuesText,
    models: s.models,
    blockKeys: s.blockKeys,
    axisY: optY,
    valuesTextY: s.valuesTextY,
    blockKeysY: s.blockKeysY,
    rowKind: s.rowKind,
    prompts: s.prompts,
    seeds: s.seeds,
    seed: s.seed,
    templatePath: s.template.path
  })
}

/** The same rule as the Sweep page and History: ComfyUI is reachable and this app may queue on it. */
function isConnected(): boolean {
  const st = useApp.getState().status
  return !!st?.reachable && (st.own || st.sharedQueueAccepted)
}

/** What the first setting's values editor holds. */
function xForm(s: GridStore): ValuesForm {
  return { axisKey: s.axisKey, models: s.models, from: s.from, to: s.to, steps: s.steps, valuesText: s.valuesText }
}

/** What the second setting's values editor holds. */
function yForm(s: GridStore): ValuesForm {
  return { axisKey: s.axisYKey, models: [], from: s.fromY, to: s.toY, steps: s.stepsY, valuesText: s.valuesTextY }
}

/** Sends a built request to the main process; the shown grid becomes the new one. */
async function sendSweep(req: GridRequest): Promise<void> {
  useGrid.setState({ starting: true })
  try {
    const job = await invoke('grid:start', req)
    useGrid.setState({ grids: upsertGrid(useGrid.getState().grids, job), selectedId: job.id })
  } catch (e) {
    toast.error(errText(e))
  } finally {
    useGrid.setState({ starting: false })
  }
}

/** The failed marks of grids that still exist. */
function pruneFailures(failed: Record<string, true>, grids: GridJob[]): Record<string, true> {
  const ids = new Set(grids.map((g) => g.id))
  return Object.fromEntries(Object.keys(failed).filter((k) => ids.has(k.slice(0, k.indexOf('/')))).map((k) => [k, true as const]))
}

function applyTemplate(info: GridTemplateInfo): void {
  const st = useGrid.getState()
  const prompts = st.prompts.slice()
  // The template's own prompt fills an empty first row.
  if (!info.error && info.defaultPrompt && !(prompts[0] ?? '').trim()) prompts[0] = info.defaultPrompt
  useGrid.setState({ template: info, prompts })
  if (!info.error) rememberTemplatePath(info.path)
}
