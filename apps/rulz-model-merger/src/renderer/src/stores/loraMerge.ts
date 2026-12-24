import { create } from 'zustand'
import { toast } from 'sonner'
import type {
  LoraBlockTable,
  LoraBlockTableProgress,
  LoraMergeCheck,
  LoraMergeDtype,
  LoraMergeJob,
  LoraMergeMode,
  LoraMergeRecipe,
  LoraRankTable,
  LoraRankTableProgress
} from '@shared/loraMerge'
import { call, errText, invoke } from '../lib/api'
import { fileSavedInModels } from '../lib/capabilities'
import { carryRowKeys } from '../lib/rowKeys'
import { loraRowsFromRecipe } from '../lib/history'
import { refreshModelLists } from './app'
import { useQueue } from './queue'
import { blockTableKey } from '../lib/blockTable'
import {
  blocksOfRows,
  buildInspectRequest,
  buildRecipe,
  emptyRows,
  namedList,
  namedRows,
  rankTableKey,
  suggestLoraOutputName,
  upsertLoraJob,
  type LoraRow
} from '../lib/loraMerge'

/** The rank table of the page: computed on demand, valid for the inputs (names, weights and block strengths) it was made for. */
export interface RankTableState {
  status: 'idle' | 'running' | 'done' | 'error'
  table: LoraRankTable | null
  error: string | null
  progress: LoraRankTableProgress | null
  /** rankTableKey of the rows the table is for; null while idle. */
  key: string | null
  /** Id of the request being computed; progress events for any other id are ignored. */
  requestId: string | null
}

const IDLE_TABLE: RankTableState = { status: 'idle', table: null, error: null, progress: null, key: null, requestId: null }
let requestCounter = 0

/** The block table: valid for the named LoRAs it was made for, whatever their weights and block strengths are. */
export interface BlockTableState {
  status: 'idle' | 'running' | 'done' | 'error'
  table: LoraBlockTable | null
  error: string | null
  progress: LoraBlockTableProgress | null
  /** blockTableKey of the rows the table is for; null while idle. */
  key: string | null
  requestId: string | null
}

const IDLE_BLOCKS: BlockTableState = { status: 'idle', table: null, error: null, progress: null, key: null, requestId: null }

interface LoraMergeStore {
  rows: LoraRow[]
  mode: LoraMergeMode
  rank: number
  dtype: LoraMergeDtype
  outputName: string
  /** True once the user typed an output name; until then it follows the named inputs. */
  nameTouched: boolean
  check: LoraMergeCheck | null
  checking: boolean
  checkError: string | null
  jobs: LoraMergeJob[]
  starting: boolean
  rankTable: RankTableState
  blockTable: BlockTableState
  list: string[]
  listLoading: boolean
  listError: string | null
  patchRows: (fn: (rows: LoraRow[]) => LoraRow[]) => void
  setOptions: (patch: Partial<{ mode: LoraMergeMode; rank: number; dtype: LoraMergeDtype }>) => void
  setOutputName: (name: string) => void
  /** Fills the whole form from a saved recipe (History > Reopen); the output name is kept as saved. */
  replaceRecipe: (recipe: LoraMergeRecipe) => void
  runCheck: () => void
  /** Computes the rank table for the named LoRAs and their weights (the chosen rank is always one of its rows). */
  computeRankTable: () => Promise<void>
  /** Stops a running table and clears it. */
  cancelRankTable: () => Promise<boolean>
  computeBlockTable: () => Promise<void>
  /** Stops a running block table and clears it. */
  cancelBlockTable: () => Promise<boolean>
  loadList: () => Promise<void>
  start: () => Promise<void>
  /** Puts the form's job in the queue (the same recipe the start button sends). Resolves true when it was added. */
  addToQueue: () => Promise<boolean>
  /** Resolves true when the main process answered (the job is cancelling), false when it refused. */
  cancel: (id: string) => Promise<boolean>
  init: () => () => void
}

let checkSeq = 0
let tableSeq = 0
let blockSeq = 0
let checkTimer: number | undefined
let listSeq = 0

export const useLoraMerge = create<LoraMergeStore>((set, get) => ({
  rows: emptyRows(),
  mode: 'concat',
  rank: 64,
  dtype: 'source',
  outputName: 'merged-lora',
  nameTouched: false,
  check: null,
  checking: false,
  checkError: null,
  jobs: [],
  starting: false,
  rankTable: IDLE_TABLE,
  blockTable: IDLE_BLOCKS,
  list: [],
  listLoading: false,
  listError: null,

  patchRows: (fn) => {
    const before = get().rows
    const rows = fn(before)
    if (rows === before) return
    carryRowKeys(before, rows)
    const namesChanged = namedList(before).join('\n') !== namedList(rows).join('\n')
    // Names, weights and block strengths: everything the check and the rank table look at.
    const inputsChanged = rankTableKey(before) !== rankTableKey(rows)
    const patch: Partial<LoraMergeStore> = { rows }
    // One LoRA with block strengths is named after them, so the suggested name follows those too.
    if (!get().nameTouched && inputsChanged) patch.outputName = suggestLoraOutputName(rows, get())
    set(patch)
    // A table made for other LoRAs, weights or block strengths no longer says anything about these.
    const rt = get().rankTable
    if (rt.status !== 'idle' && rt.key !== rankTableKey(rows)) void get().cancelRankTable()
    // The block table stays for other weights and strengths, not for other LoRAs.
    const bt = get().blockTable
    if (bt.status !== 'idle' && bt.key !== blockTableKey(rows)) void get().cancelBlockTable()
    // The named inputs (and their order) make a new question. A change of a weight or a block strength asks again
    // too (the check depends on them) but keeps the answer on screen until the new one comes.
    if (!namesChanged && inputsChanged) get().runCheck()
    if (namesChanged) {
      set({ check: null, checkError: null })
      get().runCheck()
    }
  },

  setOptions: (patch) => {
    set(patch)
    // The rank table's card is only there to shrink: one left running could not be seen or cancelled.
    if (patch.mode === 'concat' && get().rankTable.status === 'running') void get().cancelRankTable()
    // One LoRA shrunk is named after its rank, so the suggested name follows the mode and rank.
    if (!get().nameTouched) set({ outputName: suggestLoraOutputName(get().rows, get()) })
    set({ check: null, checkError: null })
    get().runCheck()
  },

  setOutputName: (outputName) => set({ outputName, nameTouched: outputName.trim() !== '' }),

  replaceRecipe: (recipe) => {
    set({
      rows: loraRowsFromRecipe(recipe),
      mode: recipe.mode,
      rank: recipe.rank,
      dtype: recipe.dtype,
      outputName: recipe.outputName,
      nameTouched: true,
      check: null,
      checkError: null
    })
    if (get().rankTable.status !== 'idle') void get().cancelRankTable()
    const bt = get().blockTable
    if (bt.status !== 'idle' && bt.key !== blockTableKey(get().rows)) void get().cancelBlockTable()
    get().runCheck()
  },

  runCheck: () => {
    window.clearTimeout(checkTimer)
    const seq = ++checkSeq
    const { rows, mode, rank, dtype } = get()
    // One LoRA is enough to shrink; with the exact mode the check explains why one is not enough.
    if (namedList(rows).length < 1) {
      set({ check: null, checking: false, checkError: null })
      return
    }
    set({ checking: true, checkError: null })
    checkTimer = window.setTimeout(() => {
      void (async () => {
        try {
          const res = await invoke('loraMerge:inspect', buildInspectRequest(rows, { mode, rank, dtype }))
          if (seq !== checkSeq) return
          set({ check: res, checking: false, checkError: null })
        } catch (e) {
          if (seq !== checkSeq) return
          set({ check: null, checking: false, checkError: errText(e) })
        }
      })()
    }, 400)
  },

  computeRankTable: async () => {
    const { rows, rank, rankTable } = get()
    const named = namedRows(rows)
    // The two tables share one slot.
    if (rankTable.status === 'running' || get().blockTable.status === 'running' || named.length < 1) return
    const seq = ++tableSeq
    const key = rankTableKey(rows)
    const requestId = `table-${++requestCounter}-${Date.now().toString(36)}`
    set({ rankTable: { status: 'running', table: null, error: null, progress: null, key, requestId } })
    try {
      const table = await invoke('loraMerge:rankTable', { id: requestId, names: named.map((r) => r.name), weights: named.map((r) => r.weight), ...blocksOfRows(rows), rank })
      if (seq !== tableSeq) return
      set({ rankTable: { status: 'done', table, error: null, progress: null, key, requestId: null } })
    } catch (e) {
      if (seq !== tableSeq) return
      set({ rankTable: { status: 'error', table: null, error: errText(e), progress: null, key, requestId: null } })
    }
  },

  cancelRankTable: async () => {
    const wasRunning = get().rankTable.status === 'running'
    // A table that arrives after this belongs to nobody: its call is ignored.
    tableSeq++
    set({ rankTable: IDLE_TABLE })
    if (!wasRunning) return true
    try {
      return await invoke('loraMerge:rankTableCancel')
    } catch {
      return false
    }
  },

  computeBlockTable: async () => {
    const { rows, blockTable, rankTable } = get()
    const names = namedList(rows)
    if (blockTable.status === 'running' || rankTable.status === 'running' || names.length < 1) return
    const seq = ++blockSeq
    const key = blockTableKey(rows)
    const requestId = `blocks-${++requestCounter}-${Date.now().toString(36)}`
    set({ blockTable: { status: 'running', table: null, error: null, progress: null, key, requestId } })
    try {
      const table = await invoke('loraMerge:blockTable', { id: requestId, names })
      if (seq !== blockSeq) return
      set({ blockTable: { status: 'done', table, error: null, progress: null, key, requestId: null } })
    } catch (e) {
      if (seq !== blockSeq) return
      set({ blockTable: { status: 'error', table: null, error: errText(e), progress: null, key, requestId: null } })
    }
  },

  cancelBlockTable: async () => {
    const wasRunning = get().blockTable.status === 'running'
    blockSeq++
    set({ blockTable: IDLE_BLOCKS })
    if (!wasRunning) return true
    try {
      return await invoke('loraMerge:blockTableCancel')
    } catch {
      return false
    }
  },

  loadList: async () => {
    const seq = ++listSeq
    set({ listLoading: true, listError: null })
    try {
      const list = await invoke('loraMerge:list')
      if (seq !== listSeq) return
      set({ list, listLoading: false })
    } catch (e) {
      if (seq !== listSeq) return
      set({ list: [], listLoading: false, listError: errText(e) })
    }
  },

  start: async () => {
    if (get().starting) return
    // The main process stops a table when a merge starts; the page drops it too.
    if (get().rankTable.status === 'running') void get().cancelRankTable()
    if (get().blockTable.status === 'running') void get().cancelBlockTable()
    set({ starting: true })
    try {
      const { rows, mode, rank, dtype, outputName } = get()
      const job = await invoke('loraMerge:start', buildRecipe(rows, { mode, rank, dtype, outputName }))
      set({ jobs: upsertLoraJob(get().jobs, job) })
    } catch (e) {
      toast.error(errText(e))
    } finally {
      set({ starting: false })
    }
  },

  addToQueue: () => {
    const { rows, mode, rank, dtype, outputName } = get()
    return useQueue.getState().add({ kind: 'loraMerge', recipe: buildRecipe(rows, { mode, rank, dtype, outputName }) })
  },

  cancel: async (id) => {
    const job = await call('loraMerge:cancel', id)
    if (job) set({ jobs: upsertLoraJob(get().jobs, job) })
    return !!job
  },

  init: () => {
    const off = window.rulz.on('loraMerge:job', (job) => {
      const prev = get().jobs.find((j) => j.id === job.id)
      set({ jobs: upsertLoraJob(get().jobs, job) })
      // The merged LoRA is in the models folder: the Merge page's LoRA pickers and this page's list should show it.
      if (fileSavedInModels(prev, job)) {
        refreshModelLists()
        void get().loadList()
      }
    })
    const offProgress = window.rulz.on('loraMerge:tableProgress', (progress) => {
      const rt = get().rankTable
      if (rt.status === 'running' && rt.requestId === progress.id) set({ rankTable: { ...rt, progress } })
    })
    const offBlocks = window.rulz.on('loraMerge:blockTableProgress', (progress) => {
      const bt = get().blockTable
      if (bt.status === 'running' && bt.requestId === progress.id) set({ blockTable: { ...bt, progress } })
    })
    void (async () => {
      const jobs = await call('loraMerge:jobs')
      if (!jobs) return
      let next = get().jobs
      for (const j of jobs) next = upsertLoraJob(next, j)
      set({ jobs: next })
    })()
    return () => {
      off()
      offProgress()
      offBlocks()
    }
  }
}))
