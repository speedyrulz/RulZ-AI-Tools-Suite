import { create } from 'zustand'
import { toast } from 'sonner'
import type { GridJob, GridRequest, GridRowKind, GridTemplateInfo, GridTwoGpuCheck, GridTwoGpuState } from '@shared/grid'
import { GRID_ASK_CELLS, GRID_MAX_PROMPTS, GRID_MAX_VALUES, GRID_START_CANCELLED, GRID_UNKNOWN, gridRowCount, gridYCount, mergeOfSweep } from '@shared/grid'
import type { TestSetContent } from '@shared/testSets'
import type { ServerState } from '@shared/types'
import { call, errText, invoke } from '../lib/api'
import {
  AXIS_DEFAULT,
  EMPTY_Y_FORM,
  LORA_FILE_EXTRA_KEY,
  LORA_FILE_OPTION,
  NO_AXIS_KEY,
  activeBlockInputs,
  addModel,
  addSeed,
  blockKeysProblem,
  buildBlockState,
  buildGridRequest,
  capImages,
  checkRequestOf,
  clampSteps,
  dropGridImages,
  estimateSweep,
  followLoraFileKey,
  followRow,
  followStrengthKey,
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
  isLoraFileKey,
  loraFileGoneText,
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
  secondKeyFor,
  setSeedAt,
  twoGpuFormFromRequest,
  twoGpuKeyOfForm,
  upsertGrid,
  valuesPatchForAxis,
  valuesPatchForRange,
  valuesPatchForText,
  type SweepEstimate,
  type ValuesForm
} from '../lib/grid'
import { lostImageKeys } from '../lib/finish'
import { mergePageWillChange } from '../lib/history'
import { TWO_GPUS_KEY, TWO_REFERENCES_KEY, buildTwoGpus, keepTwoTicks, parallelImages, recallFlag, rememberFlag, setTick, twoGpuReason } from '../lib/twoGpu'
import { useApp } from './app'
import { useMerge } from './merge'
import { useQueue } from './queue'

interface GridStore {
  template: GridTemplateInfo | null
  loadingTemplate: boolean
  /** 'ratio', 'multiplier', 'lora:<i>', 'loraFile:<i>', 'loraFile:new', 'loraFile:gone:<name>' or 'modelFile'; resolved against the
   *  recipe when used. */
  axisKey: string
  /** What LoRA file goes back to when it is chosen again: the LoRA whose place the files took, or 'loraFile' for the default. */
  loraFileKey: string
  /** Model file sweeps: the chosen files (relative to diffusion_models), one per column. */
  models: string[]
  /** LoRA file sweeps: the chosen files (the server's own names), one per column. */
  loraFiles: string[]
  /** LoRA file sweeps with an extra slot: its strength. */
  loraFileStrength: number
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
  /** The second setting (down): 'none', 'ratio', 'multiplier', 'blockRatio', 'lora:<i>' or 'loraFiles'; resolved against the recipe when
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
  /** "Keep video clips": counts (and is shown) only with a workflow that makes video. */
  clips: boolean
  grids: GridJob[]
  selectedId: string | null
  /** data: URLs of cell images, by "<gridId>/<file>". */
  images: Record<string, string>
  /** Images that could not be fetched, by the same keys. They are not asked for again until Retry images or until the cell changes. */
  failedImages: Record<string, true>
  starting: boolean
  /** "Use both cards" is on (remembered across restarts). */
  twoGpus: boolean
  /** Also make Model A alone for every page, on the page's own card (remembered). */
  twoReferences: boolean
  /** The second card the user picked; null: the first other one. */
  twoSecond: number | null
  /** The last answer of grid:checkTwoGpus, and the key (check input) it was made for. */
  twoCheck: GridTwoGpuCheck | null
  twoCheckedKey: string | null
  /** The check itself failed (the answer is an error text); null otherwise. */
  twoCheckError: string | null
  twoChecking: boolean
  /** The ticks of the confirm issues (see issueKey in lib/twoGpu). */
  twoTicks: string[]
  /** What the second server does for a sweep (also one the queue started), or null. */
  twoState: GridTwoGpuState | null
  /** The second server's own state, or null before it is known. */
  server2State: ServerState | null
  /** The second server has run since the window opened: its log can still be read after it stopped. */
  server2Seen: boolean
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
  /** Chooses the files of a LoRA file sweep, by the same rules, and switches the setting to "LoRA file" when it is another one. */
  setLoraFiles: (names: string[]) => void
  setLoraFileStrength: (strength: number) => void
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
  setClips: (on: boolean) => void
  /** Fills the Sweep form from a finished grid's request (Reopen): the recipe goes to the Merge store, the rest to this
   *  store, and the workflow is loaded again from its path. Resolves true when the workflow loaded without error; on
   *  failure a toast says so, the workflow is cleared and the rest stays filled. */
  loadRequest: (req: GridRequest) => Promise<boolean>
  /** Load of a test set: writes only the rows into the form (the setting, its values and the merge stay) and loads the
   *  workflow as loadRequest does. `templatePath` null: the file is gone, so the workflow is cleared. Resolves true when
   *  the workflow loaded without error. */
  loadTestRows: (rows: Pick<TestSetContent, 'rowKind' | 'prompts' | 'seed' | 'seeds'>, templatePath: string | null) => Promise<boolean>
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
  setTwoGpus: (on: boolean) => void
  setTwoReferences: (on: boolean) => void
  setTwoSecond: (index: number | null) => void
  /** Ticks or unticks the confirm issue with this code of the last check. */
  toggleTwoTick: (code: string, on: boolean, message?: string) => void
  /** Makes the old check old and asks again after a short wait (the form or the server changed). */
  scheduleTwoCheck: (stale?: boolean) => void
  /** Asks grid:checkTwoGpus now; resolves when the newest answer is in. Starts nothing. */
  checkTwoNow: () => Promise<void>
  /** Stops a sweep on two cards that is checking or starting (grid:cancelStart). */
  cancelTwoGpuStart: () => Promise<boolean>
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
  loraFileKey: LORA_FILE_OPTION.key,
  models: [],
  loraFiles: [],
  loraFileStrength: 1,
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
  clips: true,
  grids: [],
  selectedId: null,
  images: {},
  failedImages: {},
  starting: false,
  twoGpus: recallFlag(TWO_GPUS_KEY, false),
  twoReferences: recallFlag(TWO_REFERENCES_KEY, true),
  twoSecond: null,
  twoCheck: null,
  twoCheckedKey: null,
  twoCheckError: null,
  twoChecking: false,
  twoTicks: [],
  twoState: null,
  server2State: null,
  server2Seen: false,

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

  setAxisKey: (key) => {
    // LoRA file chosen again goes back to the slot it had, never quietly to an extra one.
    const last = isLoraFileKey(get().axisKey) ? get().axisKey : get().loraFileKey
    const opt = resolveAxisOption(useMerge.getState().recipe, key === LORA_FILE_OPTION.key ? last : key)
    if (!opt) return
    // Values the user typed stay; the range boxes show the new setting's defaults.
    set({ ...valuesPatchForAxis(xForm(get(), opt.key), opt), ...withFirstSetting(get(), opt.key) })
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
    // Only its name changed (the files took the place of the LoRA whose strength it is): the values stay.
    if (get().axisYKey !== opt.key && resolveAxisOptionY(useMerge.getState().recipe, get().axisYKey, get().axisKey)?.key === opt.key) {
      set({ axisYKey: opt.key })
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
    const models = columnFiles(names)
    set({ ...withFirstSetting(get(), 'modelFile'), axisKey: 'modelFile', models, ...fileColumns(models) })
  },
  addModelFile: (name) => get().setModelFiles(addModel(get().models, name)),
  removeModelFile: (i) => get().setModelFiles(removeModel(get().models, i)),
  moveModelFile: (i, dir) => get().setModelFiles(moveModel(get().models, i, dir)),
  setLoraFiles: (names) => {
    const loraFiles = columnFiles(names)
    const key = get().axisKey
    const axisKey = isLoraFileKey(key) ? key : (resolveAxisOption(useMerge.getState().recipe, get().loraFileKey)?.key ?? key)
    set({ ...withFirstSetting(get(), axisKey), axisKey, loraFiles, ...fileColumns(loraFiles) })
  },
  setLoraFileStrength: (loraFileStrength) => set({ loraFileStrength }),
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
  setClips: (clips) => set({ clips }),

  loadRequest: async (req) => {
    const f = formFromRequest(req)
    const two = twoGpuFormFromRequest(req)
    // As "Use this value" does: the recipe goes to the Merge page, which keeps its own output name.
    const current = useMerge.getState().recipe
    // A Model file sweep has no merge of its own: the Merge page is left alone.
    if (req.axis.kind !== 'modelFile') {
      const merge = mergeOfSweep(req)
      if (mergePageWillChange(current, merge)) toast.info("The Merge page now holds this grid's merge.")
      useMerge.getState().replaceRecipe({ ...merge, outputName: current.outputName })
    }
    set({
      ...(f.models ? { models: f.models } : {}),
      ...(f.loraFiles ? { loraFiles: f.loraFiles } : {}),
      ...(f.loraFileStrength !== null ? { loraFileStrength: f.loraFileStrength } : {}),
      axisKey: f.axisKey,
      ...(f.loraFiles ? { loraFileKey: loraFileKeyOf(f.axisKey) } : {}),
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
      ...(f.seeds ? { seeds: f.seeds } : {}),
      clips: f.clips,
      // Reopen keeps Use both cards on for a two-card sweep and checks it again; no tick is carried over. A one-card sweep
      // turns it off (as it clears the second setting), so Re-run never starts on two cards by surprise.
      twoGpus: two.twoGpus,
      ...(two.twoReferences !== null ? { twoReferences: two.twoReferences } : {}),
      twoSecond: two.twoSecond,
      twoTicks: [],
      twoCheck: null,
      twoCheckedKey: null,
      twoCheckError: null
    })
    return openWorkflow(req.templatePath, 'grid')
  },

  loadTestRows: async (rows, templatePath) => {
    set({
      rowKind: rows.rowKind,
      prompts: rows.prompts.slice(),
      seed: rows.seed,
      ...(rows.seeds.length > 0 ? { seeds: rows.seeds.slice() } : {}),
      pendingStart: null
    })
    if (templatePath !== null) return openWorkflow(templatePath, 'test set')
    // A workflow that is still loading must not arrive now, and the last one must not come back when the page reopens.
    ++templateSeq
    rememberTemplatePath(null)
    set({ template: null, loadingTemplate: false })
    return false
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
    if (get().twoGpus) {
      // Never on trust: the cards, the files and the warnings are asked again now (Re-run from History comes through here too).
      const why = await freshTwoReason()
      if (why) {
        toast.error(`The sweep did not start: ${why}`)
        return
      }
      if (!get().twoGpus) {
        // Turned off while the check ran: the user asked for two cards when they pressed Start, so it never starts on one.
        toast.error(`The sweep did not start: ${TWO_TURNED_OFF}`)
        return
      }
      if (get().starting) return
    }
    const s = get()
    const built = requestFromForm(s, true)
    if (!built) return
    const req = built
    const cells = req.axis.values.length * gridRowCount(req)
    if (cells > GRID_ASK_CELLS) {
      // A big sweep waits for a yes (this also covers Re-run from History).
      set({ pendingStart: { req, cells, estimate: estimateOf(s.grids, req, s.twoCheck, cells) } })
      return
    }
    set({ pendingStart: null })
    await sendSweep(req)
  },

  addToQueue: async () => {
    if (useQueue.getState().adding) return
    if (get().twoGpus) {
      const why = await freshTwoReason()
      if (why) {
        toast.error(`The sweep was not added: ${why}`)
        return
      }
      if (!get().twoGpus) {
        toast.error(`The sweep was not added: ${TWO_TURNED_OFF}`)
        return
      }
    }
    const s = get()
    const req = requestFromForm(s, true)
    if (!req) return
    const cells = req.axis.values.length * gridRowCount(req)
    if (cells > GRID_ASK_CELLS) {
      set({ pendingStart: { req, cells, estimate: estimateOf(s.grids, req, s.twoCheck, cells), queue: true } })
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

  setTwoGpus: (on) => {
    rememberFlag(TWO_GPUS_KEY, on)
    set({ twoGpus: on, ...(on ? {} : { twoTicks: [] }) })
  },

  setTwoReferences: (on) => {
    rememberFlag(TWO_REFERENCES_KEY, on)
    set({ twoReferences: on })
  },

  setTwoSecond: (index) => set({ twoSecond: index, twoTicks: [] }),

  toggleTwoTick: (code, on, message) => set({ twoTicks: setTick(get().twoTicks, get().twoCheck, code, on, message) }),

  scheduleTwoCheck: (stale) => {
    // The old answer no longer counts as soon as the server or the card changed; the form's own changes are seen from the key.
    if (stale) {
      twoStale++
      set({ twoCheckedKey: null })
    }
    clearTimeout(twoTimer)
    twoTimer = setTimeout(() => void runTwoCheck(), TWO_CHECK_DELAY_MS)
  },

  checkTwoNow: () => {
    clearTimeout(twoTimer)
    return runTwoCheck()
  },

  cancelTwoGpuStart: async () => {
    try {
      return !!(await invoke('grid:cancelStart'))
    } catch (e) {
      toast.error(errText(e))
      return false
    }
  },

  cancel: async (id) => {
    const job = await call('grid:cancel', id)
    if (job) set({ grids: upsertGrid(get().grids, job) })
    return !!job
  },

  remove: async (id) => {
    try {
      await invoke('grid:delete', id)
    } catch (e) {
      // Its folder is gone already (deleted in Explorer, say): then it only has to leave the list.
      if (errText(e) !== GRID_UNKNOWN) {
        toast.error(errText(e))
        return
      }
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
      // An image that is made again gets the same file name: the old one must not be shown for it.
      const lost = new Set(lostImageKeys(prev, job).filter((k) => k in get().images))
      set({
        ...(lost.size ? { images: Object.fromEntries(Object.entries(get().images).filter(([k]) => !lost.has(k))) } : {}),
        grids: upsertGrid(get().grids, job),
        ...(cleared ? { failedImages: Object.fromEntries(Object.keys(failed).filter((k) => !changed.includes(k)).map((k) => [k, true as const])) } : {})
      })
    })
    // The second server's part of a sweep, and its own state: an answer that is read at the start never replaces a newer event.
    let twoEvents = 0
    let server2Events = 0
    const offTwo = window.rulz.on('grid:twoGpuState', (st) => {
      twoEvents++
      set({ twoState: st })
    })
    const offServer2 = window.rulz.on('server2:state', (st) => {
      server2Events++
      set({ server2State: st, ...(st.status !== 'stopped' ? { server2Seen: true } : {}) })
    })
    const events = [twoEvents, server2Events]
    void (async () => {
      try {
        const st = await invoke('grid:twoGpuState')
        if (twoEvents === events[0]) set({ twoState: st ?? null })
      } catch {
        /* an older main process has no such channel */
      }
      try {
        const st = await invoke('server2:state')
        if (server2Events === events[1]) set({ server2State: st ?? null, ...(st && st.status !== 'stopped' ? { server2Seen: true } : {}) })
      } catch {
        /* the same */
      }
    })()
    return () => {
      off()
      offTwo()
      offServer2()
    }
  }
}))

const TWO_CHECK_DELAY_MS = 400
let twoTimer: ReturnType<typeof setTimeout> | undefined
let twoSeq = 0
/** Counts the changes of the server or its card: a check that was asked before the last one is asked again. */
let twoStale = 0
const TWO_TURNED_OFF = 'Use both cards was turned off while the cards were checked. Press the button again to use one card.'
let twoLatest: Promise<void> = Promise.resolve()

/** Asks the main process about the two cards for the form as it is now. The newest answer wins; an older one is dropped. */
function runTwoCheck(): Promise<void> {
  const seq = ++twoSeq
  const stale = twoStale
  const p = (async (): Promise<void> => {
    const s = useGrid.getState()
    const recipe = useMerge.getState().recipe
    const key = twoGpuKeyOfForm(s, recipe)
    const req = checkRequestOf(s, recipe)
    useGrid.setState({ twoChecking: true })
    let check: GridTwoGpuCheck | null = null
    let error: string | null = null
    try {
      check = await invoke('grid:checkTwoGpus', req, s.twoSecond)
    } catch (e) {
      error = errText(e)
    }
    if (seq !== twoSeq) return twoLatest
    if (stale !== twoStale) {
      // The server changed while this was asked: the answer is about the old one.
      clearTimeout(twoTimer)
      return runTwoCheck()
    }
    const ticks = useGrid.getState().twoTicks
    // The ticks of a warning that is gone stay behind; a tick never carries over to another card or a changed message.
    useGrid.setState({ twoCheck: check, twoCheckedKey: key, twoCheckError: error, twoChecking: false, twoTicks: keepTwoTicks(ticks, check) })
  })()
  twoLatest = p
  return p
}

/** Checks again now and says why the sweep still cannot go on two cards, or null. */
async function freshTwoReason(): Promise<string | null> {
  await runTwoCheck()
  const s = useGrid.getState()
  return twoGpuReason(s, twoGpuKeyOfForm(s, useMerge.getState().recipe))
}

/** How long the sweep takes: on two cards the card with the most images counts, not all of them. */
function estimateOf(grids: GridJob[], req: GridRequest, check: GridTwoGpuCheck | null, cells: number): SweepEstimate | null {
  if (!req.twoGpus || !check) return estimateSweep(grids, cells)
  const busiest = parallelImages(req.axis.values.length, gridYCount(req), check.pages, req.twoGpus.references)
  return estimateSweep(grids, cells, busiest > 0 ? busiest : null)
}

/** The sweep the form describes, or null when it cannot be built. `report`: say why in a toast when a chosen block is not in the model. */
function requestFromForm(s: GridStore, report: boolean): GridRequest | null {
  const recipe = useMerge.getState().recipe
  const opt = resolveAxisOption(recipe, s.axisKey)
  if (!opt || !s.template) return null
  // The page says so and Start stays off; this guards other callers.
  const gone = loraFileGoneText(opt.key)
  if (gone) {
    if (report) toast.error(gone)
    return null
  }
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
  const req = buildGridRequest({
    recipe,
    axis: opt,
    valuesText: s.valuesText,
    models: s.models,
    loraFiles: s.loraFiles,
    loraFileStrength: s.loraFileStrength,
    blockKeys: s.blockKeys,
    axisY: optY,
    valuesTextY: s.valuesTextY,
    blockKeysY: s.blockKeysY,
    rowKind: s.rowKind,
    prompts: s.prompts,
    seeds: s.seeds,
    seed: s.seed,
    templatePath: s.template.path,
    // On a server reached by URL the switch is off: there are no clips, whatever was chosen before.
    clips: s.template.clip ? s.clips && useApp.getState().settings?.connection.mode !== 'url' : undefined
  })
  if (!s.twoGpus) return req
  // On two cards the request carries the cards of the latest check, never a guess: no current answer, no request.
  if (s.twoCheckedKey !== twoGpuKeyOfForm(s, recipe) || s.twoCheckError) return null
  const two = buildTwoGpus(s.twoCheck, s.twoTicks, s.twoReferences, req.axis.kind === 'modelFile')
  return two ? { ...req, twoGpus: two } : null
}

/** The same rule as the Sweep page and History: ComfyUI is reachable and this app may queue on it. */
function isConnected(): boolean {
  const st = useApp.getState().status
  return !!st?.reachable && (st.own || st.sharedQueueAccepted)
}

/** The files of a sweep over files from a list that may hold anything: at most GRID_MAX_VALUES, each once. */
function columnFiles(names: string[]): string[] {
  return [...new Set(names.filter((n) => typeof n === 'string' && n))].slice(0, GRID_MAX_VALUES)
}

/** What the values editor holds for a sweep over files: their positions. */
function fileColumns(files: string[]): { valuesText: string; steps?: number } {
  return { valuesText: formatValues(modelFileValues(files)), ...(files.length >= 2 ? { steps: clampSteps(files.length) } : {}) }
}

/** What the first setting's values editor holds. `next`: the setting that is being chosen. */
function xForm(s: GridStore, next = s.axisKey): ValuesForm {
  // The files of the new setting when it has files, else those of the setting it replaces.
  const files = isLoraFileKey(next) || (next !== 'modelFile' && isLoraFileKey(s.axisKey)) ? s.loraFiles : s.models
  return { axisKey: s.axisKey, models: files, from: s.from, to: s.to, steps: s.steps, valuesText: s.valuesText }
}

/** The slot LoRA file remembers: that of a LoRA of the merge. An extra one is the default anyway. */
const loraFileKeyOf = (axisKey: string): string => (axisKey === LORA_FILE_EXTRA_KEY ? LORA_FILE_OPTION.key : axisKey)

/** What changes with the first setting besides its own values. */
function withFirstSetting(s: GridStore, axisKey: string): Pick<GridStore, 'axisYKey'> & Partial<Pick<GridStore, 'loraFileKey'>> {
  const axisYKey = secondKeyFor(useMerge.getState().recipe, s.axisYKey, s.axisKey, axisKey)
  const slot = [axisKey, s.axisKey].find(isLoraFileKey)
  return { axisYKey, ...(slot ? { loraFileKey: loraFileKeyOf(slot) } : {}) }
}

// The slot of the LoRA files, like the LoRA whose strength is swept, is a place in the Merge page's list. That list also changes while the Sweep page is closed, so the
// places are followed here, at every change.
useMerge.subscribe((now, was) => {
  const [before, after] = [was.recipe.loras, now.recipe.loras]
  if (before === after) return
  const s = useGrid.getState()
  const next = {
    axisKey: followRow(before, after, followLoraFileKey(before, after, s.axisKey)),
    loraFileKey: followLoraFileKey(before, after, s.loraFileKey),
    // A place that moved must not turn the strength of another LoRA into that of the files.
    axisYKey: isLoraFileKey(s.axisKey) ? followStrengthKey(before, after, s.axisYKey) : followRow(before, after, s.axisYKey)
  }
  // The swept LoRA is gone and the other one took its row: one LoRA cannot be both settings.
  if (next.axisYKey === next.axisKey) next.axisYKey = NO_AXIS_KEY
  if (next.axisKey !== s.axisKey || next.loraFileKey !== s.loraFileKey || next.axisYKey !== s.axisYKey) useGrid.setState(next)
})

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
    // A start the user (or the queue) cancelled is not an error.
    if (!errText(e).includes(GRID_START_CANCELLED)) toast.error(errText(e))
  } finally {
    useGrid.setState({ starting: false })
  }
}

/** The failed marks of grids that still exist. */
function pruneFailures(failed: Record<string, true>, grids: GridJob[]): Record<string, true> {
  const ids = new Set(grids.map((g) => g.id))
  return Object.fromEntries(Object.keys(failed).filter((k) => ids.has(k.slice(0, k.indexOf('/')))).map((k) => [k, true as const]))
}

/** Loads the workflow of an earlier sweep or a test set. Unlike a chosen one, it never fills in its own prompt. */
async function openWorkflow(path: string, of: 'grid' | 'test set'): Promise<boolean> {
  const seq = ++templateSeq
  useGrid.setState({ loadingTemplate: true })
  try {
    const info = await invoke('grid:loadTemplate', path)
    if (seq !== templateSeq) return false
    if (!info) throw new Error('The file was not found.')
    // Without a video there is nothing to choose: the setting waits at its default for the next workflow. A test set says nothing
    // about clips, so another workflow starts with its default too.
    const anew = !info.clip || (of === 'test set' && info.path !== useGrid.getState().template?.path)
    useGrid.setState({ template: info, ...(anew ? { clips: true } : {}) })
    if (info.error) {
      toast.error(`The workflow ${info.name} has a problem: ${info.error}`)
      return false
    }
    rememberTemplatePath(info.path)
    return true
  } catch (e) {
    if (seq !== templateSeq) return false
    useGrid.setState({ template: null })
    toast.error(`The workflow of this ${of} could not be loaded (${path}): ${errText(e)} Choose a workflow again.`)
    return false
  } finally {
    if (seq === templateSeq) useGrid.setState({ loadingTemplate: false })
  }
}

function applyTemplate(info: GridTemplateInfo): void {
  const st = useGrid.getState()
  const prompts = st.prompts.slice()
  // The template's own prompt fills an empty first row.
  if (!info.error && info.defaultPrompt && !(prompts[0] ?? '').trim()) prompts[0] = info.defaultPrompt
  // On by default: a no was for the workflow it was said to.
  useGrid.setState({ template: info, prompts, ...(info.clip && info.path === st.template?.path ? {} : { clips: true }) })
  if (!info.error) rememberTemplatePath(info.path)
}
