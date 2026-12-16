import { create } from 'zustand'
import { toast } from 'sonner'
import { DEFAULT_RECIPE, type LoraEntry, type MergeCheck, type MergeJob, type MergeRecipe } from '@shared/merge'
import { call, errText, invoke } from '../lib/api'
import { mergeMovedIn } from '../lib/capabilities'
import { carryRowKeys } from '../lib/rowKeys'
import { loraNames, suggestOutputName, upsertJob } from '../lib/merge'
import { refreshModelLists, useApp } from './app'
import { useQueue } from './queue'
import { useExtract } from './extract'

interface MergeStore {
  recipe: MergeRecipe
  check: MergeCheck | null
  checking: boolean
  /** Text of the last failed inspect call; null when the last call worked or none is pending. */
  checkError: string | null
  jobs: MergeJob[]
  starting: boolean
  /** True once the user typed an output name; until then the name follows A and the LoRAs. */
  nameTouched: boolean
  /** Raised by every edit of the form (setRecipe, replaceRecipe, setBlock, resetBlocks), never by the check's own update of the node. */
  revision: number
  /** Changes the recipe; a change to kind, mode, A, B or C re-runs the check after a short pause. */
  setRecipe: (patch: Partial<MergeRecipe>) => void
  /** Sets a whole recipe from outside (a value picked on the Sweep or Results page, or a History entry reopened); the output name stays as it is in that recipe. */
  replaceRecipe: (recipe: MergeRecipe) => void
  /** Replaces the LoRA list with the result of `fn` (immutable helpers in lib/merge). */
  patchLoras: (fn: (loras: LoraEntry[]) => LoraEntry[]) => void
  setBlock: (inputs: string[], value: number) => void
  resetBlocks: () => void
  runCheck: () => void
  start: () => Promise<void>
  /** Puts the form's job in the queue (the same recipe the start button sends). Resolves true when it was added. */
  addToQueue: () => Promise<boolean>
  /** Resolves true when the main process answered (the job is cancelling), false when it refused. */
  cancel: (id: string) => Promise<boolean>
  moveToModels: (id: string) => Promise<void>
  init: () => () => void
}

let checkSeq = 0
let checkTimer: number | undefined
const CHECK_KEYS: (keyof MergeRecipe)[] = ['kind', 'mode', 'a', 'b', 'c']
const sameLoras = (x: MergeRecipe, y: MergeRecipe): boolean => loraNames(x.loras).join('|') === loraNames(y.loras).join('|')

export const useMerge = create<MergeStore>((set, get) => ({
  recipe: { ...DEFAULT_RECIPE },
  check: null,
  checking: false,
  checkError: null,
  jobs: [],
  starting: false,
  nameTouched: false,
  revision: 0,

  setRecipe: (patch) => {
    const before = get().recipe
    let next: MergeRecipe = { ...before, ...patch }
    // Another kind has other file lists, and another block node has other inputs.
    if (patch.kind && patch.kind !== before.kind) {
      next = {
        ...next,
        a: '',
        b: '',
        c: null,
        blockNode: null,
        blocks: {},
        weightDtype: 'default'
      }
    }
    if (patch.blockNode !== undefined && patch.blockNode !== before.blockNode && patch.blocks === undefined) {
      next = { ...next, blocks: {} }
    }
    let touched = get().nameTouched
    if (patch.outputName !== undefined) touched = patch.outputName.trim() !== ''
    else if (!touched && (before.a !== next.a || !sameLoras(before, next) || patch.kind)) next = { ...next, outputName: suggestOutputName(next) }
    set({ recipe: next, nameTouched: touched, revision: get().revision + 1 })
    if (CHECK_KEYS.some((k) => before[k] !== next[k]) || !sameLoras(before, next)) {
      // A new question makes the shown answer stale.
      set({ check: null, checkError: null })
      get().runCheck()
    }
  },

  replaceRecipe: (recipe) => {
    // The Merge page may still show its Extract half.
    useExtract.getState().setMode('merge')
    set({ recipe, nameTouched: true, check: null, checkError: null, revision: get().revision + 1 })
    get().runCheck()
  },

  patchLoras: (fn) => {
    const before = get().recipe.loras
    const loras = fn(before)
    if (loras !== before) {
      carryRowKeys(before, loras)
      get().setRecipe({ loras })
    }
  },

  setBlock: (inputs, value) => {
    const blocks = { ...get().recipe.blocks }
    for (const i of inputs) blocks[i] = value
    set({ recipe: { ...get().recipe, blocks }, revision: get().revision + 1 })
  },

  resetBlocks: () => set({ recipe: { ...get().recipe, blocks: {} }, revision: get().revision + 1 }),

  runCheck: () => {
    window.clearTimeout(checkTimer)
    const seq = ++checkSeq
    const r = get().recipe
    if (!r.a || (r.mode !== 'bake' && !r.b) || (r.mode === 'addDifference' && !r.c)) {
      set({ check: null, checking: false, checkError: null })
      return
    }
    set({ checking: true, checkError: null })
    checkTimer = window.setTimeout(() => {
      void (async () => {
        try {
          const res = await invoke('merge:inspect', {
            kind: r.kind,
            mode: r.mode,
            a: r.a,
            b: r.b,
            c: r.mode === 'addDifference' ? r.c : null,
            loras: loraNames(r.loras)
          })
          if (seq !== checkSeq) return
          const cur = get().recipe
          let blockNode = cur.blockNode
          if (cur.mode === 'blocks' && (!blockNode || !res.blockNodes.some((b) => b.node === blockNode))) {
            blockNode = res.suggestedBlockNode ?? res.blockNodes[0]?.node ?? null
          }
          set({
            check: res,
            checking: false,
            checkError: null,
            recipe: blockNode === cur.blockNode ? cur : { ...cur, blockNode, blocks: {} }
          })
        } catch (e) {
          if (seq !== checkSeq) return
          set({ check: null, checking: false, checkError: errText(e) })
        }
      })()
    }, 400)
  },

  start: async () => {
    if (get().starting) return
    set({ starting: true })
    try {
      const job = await invoke('merge:start', get().recipe)
      set({ jobs: upsertJob(get().jobs, job) })
    } catch (e) {
      toast.error(errText(e))
    } finally {
      set({ starting: false })
    }
  },

  addToQueue: () => useQueue.getState().add({ kind: 'merge', recipe: get().recipe }),

  cancel: async (id) => {
    const job = await call('merge:cancel', id)
    if (job) set({ jobs: upsertJob(get().jobs, job) })
    return !!job
  },

  moveToModels: async (id) => {
    const job = await call('merge:moveToModels', id)
    if (!job) return
    const prev = get().jobs.find((j) => j.id === job.id)
    set({ jobs: upsertJob(get().jobs, job) })
    if (mergeMovedIn(prev, job)) refreshModelLists()
  },

  init: () => {
    const off = window.rulz.on('merge:job', (job) => {
      const prev = get().jobs.find((j) => j.id === job.id)
      set({ jobs: upsertJob(get().jobs, job) })
      // The moved file is a new model in the pickers.
      if (mergeMovedIn(prev, job)) refreshModelLists()
    })
    void (async () => {
      const jobs = await call('merge:jobs')
      if (!jobs) return
      // The list is the full state; events that arrive later replace single jobs.
      let next = get().jobs
      for (const j of jobs) next = upsertJob(next, j)
      set({ jobs: next })
    })()
    // The file check answers for the server it was made on. When the connection becomes reachable or moves to another
    // address, that answer is stale (the block nodes are the server's): drop it and check again. While disconnected it is
    // dropped too, so no block list is offered from it. Other status events change nothing.
    let seen = useApp.getState().status
    const offApp = useApp.subscribe((st) => {
      const was = seen
      const now = st.status
      if (now === was) return
      seen = now
      const reachable = !!now?.reachable
      if (reachable && (!was?.reachable || was.url !== now?.url)) {
        set({ check: null, checkError: null })
        get().runCheck()
      } else if (!reachable && was?.reachable) {
        checkSeq++
        window.clearTimeout(checkTimer)
        set({ check: null, checking: false, checkError: null })
      }
    })
    return () => {
      off()
      offApp()
    }
  }
}))
