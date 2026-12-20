import { create } from 'zustand'
import { toast } from 'sonner'
import type { DiffCheck, DiffJob, DiffRecipe, DiffResult } from '@shared/diffmap'
import type { MergeCheck, MergeRecipe } from '@shared/merge'
import { call, errText, invoke } from '../lib/api'
import { chosenNode, currentTicks, diffKey, groupLayers, mapTicks, nodeInputsFor, planRatios, type BlockSort, type Prepared } from '../lib/diffmap'
import { extractJobIsActive } from '../lib/extract'
import { useApp } from './app'
import { useExtract } from './extract'
import { useGrid } from './grid'
import { useMerge } from './merge'

/** How long the merge check may take before the follow-up buttons give up on it. */
export const MERGE_CHECK_WAIT_MS = 60_000

export const DEFAULT_DIFF_RECIPE: DiffRecipe = { kind: 'diffusion', a: '', b: '' }

export interface ShownResult {
  result: DiffResult
  /** Kept on disk and valid for the files as they are now. */
  kept: boolean
  createdAt: number | null
  /** Identity key of the files it is for (DiffInspection.key); null when unknown. */
  key: string | null
}

interface DiffStore {
  recipe: DiffRecipe
  models: string[]
  modelsLoading: boolean
  modelsError: string | null
  check: DiffCheck | null
  /** diffKey of the recipe the check on screen was made for. */
  checkKey: string | null
  checking: boolean
  checkError: string | null
  /** The result on screen: the kept one for these files, or the one a run just made that could not be kept. */
  shown: ShownResult | null
  /** Why the kept result could not be read. */
  storedProblem: string | null
  job: DiffJob | null
  starting: boolean
  sort: BlockSort
  /** Share of B in the most changed block, 0..1. */
  strength: number
  /** Blocks the user ticked; null while the default ticks are used. */
  ticked: string[] | null
  /** The node inputs the blocks were grouped by when the user ticked (null: by prefix). Ticks follow a regrouping. */
  tickInputs: string[] | null
  expanded: string[]
  /** 'ratios' or 'sweep' while one of the follow-up buttons prepares the Merge form. */
  preparing: 'ratios' | 'sweep' | null
  /** What the last follow-up button did, or why it did nothing. */
  notice: { tone: 'ok' | 'warn'; text: string } | null
  setRecipe: (patch: Partial<DiffRecipe>) => void
  loadModels: () => Promise<void>
  runCheck: () => void
  start: () => Promise<void>
  cancel: (id: string) => Promise<boolean>
  setSort: (sort: BlockSort) => void
  setStrength: (v: number) => void
  setTicked: (names: string[], inputs?: string[] | null) => void
  toggleExpanded: (name: string) => void
  useAsRatios: () => Promise<void>
  sweepBlocks: () => Promise<void>
  init: () => () => void
}

let checkSeq = 0
/** Raised whenever a run puts a result on screen: an inspect answer asked before that is out of date. */
let resultEpoch = 0
let modelsSeq = 0
let checkTimer: number | undefined

const sameRecipe = (x: DiffRecipe, y: DiffRecipe): boolean => diffKey(x) === diffKey(y)

/** A finished job is never replaced by an unfinished snapshot of the same id (an event can come before the answer of start). */
export const acceptsJob = (cur: DiffJob | null, next: DiffJob): boolean => !(cur && cur.id === next.id && cur.status !== 'running' && next.status === 'running')

export type WaitResult = { ok: true; check: MergeCheck } | { ok: false; reason: string }

/** Waits for the Merge store's check of the form that was just set (replaceRecipe asked for it, and an older check can no
 *  longer answer). `revision` is the form's revision right after that replaceRecipe: the check itself changes the node and
 *  clears the blocks without raising it, while every edit of the user does. Ends early, with a reason, when the form was
 *  changed meanwhile or the check was dropped. */
export function waitForMergeCheck(expected: Pick<MergeRecipe, 'kind' | 'a' | 'b'>, timeoutMs: number = MERGE_CHECK_WAIT_MS, revision?: number): Promise<WaitResult> {
  return new Promise((resolve) => {
    let timer: ReturnType<typeof setTimeout> | undefined
    let off: () => void = () => undefined
    const done = (r: WaitResult): void => {
      clearTimeout(timer)
      off()
      resolve(r)
    }
    const look = (): void => {
      const st = useMerge.getState()
      const r = st.recipe
      const app = useApp.getState().status
      if (!app?.reachable) {
        done({ ok: false, reason: 'ComfyUI was disconnected while the Merge form was being checked, so nothing was filled in.' })
      } else if (r.kind !== expected.kind || r.a !== expected.a || r.b !== expected.b || r.mode !== 'blocks' || (revision !== undefined && st.revision !== revision)) {
        // Any edit of the form (not only of the models and the mode) ends the wait; so a check that an edit asked for cannot answer it.
        done({ ok: false, reason: 'The Merge form was changed meanwhile, so nothing more was filled in.' })
      } else if (st.checkError) done({ ok: false, reason: `The files could not be checked: ${st.checkError}` })
      else if (st.check) done({ ok: true, check: st.check })
      else if (!st.checking) done({ ok: false, reason: 'The check of the Merge form was dropped (ComfyUI may have been disconnected), so nothing was filled in.' })
    }
    const offMerge = useMerge.subscribe(look)
    const offApp = useApp.subscribe(look)
    off = () => {
      offMerge()
      offApp()
    }
    timer = setTimeout(() => done({ ok: false, reason: 'The check of the Merge form took too long, so nothing was filled in.' }), timeoutMs)
    look()
  })
}

export const useDiff = create<DiffStore>((set, get) => ({
  recipe: { ...DEFAULT_DIFF_RECIPE },
  models: [],
  modelsLoading: false,
  modelsError: null,
  check: null,
  checkKey: null,
  checking: false,
  checkError: null,
  shown: null,
  storedProblem: null,
  job: null,
  starting: false,
  sort: 'model',
  strength: 1,
  ticked: null,
  tickInputs: null,
  expanded: [],
  preparing: null,
  notice: null,

  setRecipe: (patch) => {
    const before = get().recipe
    let next: DiffRecipe = { ...before, ...patch }
    const kindChanged = !!patch.kind && patch.kind !== before.kind
    // Another kind has other files.
    if (kindChanged) next = { ...next, a: '', b: '' }
    set({ recipe: next })
    if (kindChanged) {
      // The old list belongs to the other kind: an answer for it must not be shown.
      modelsSeq++
      set({ models: [], modelsError: null })
      void get().loadModels()
    }
    if (kindChanged || before.a !== next.a || before.b !== next.b) {
      // A new question makes the shown answer stale.
      set({ check: null, checkKey: null, checkError: null, shown: null, storedProblem: null, ticked: null, tickInputs: null, expanded: [], notice: null })
      get().runCheck()
    }
  },

  loadModels: async () => {
    const seq = ++modelsSeq
    const kind = get().recipe.kind
    set({ modelsLoading: true, modelsError: null })
    try {
      const models = await invoke('extract:models', kind)
      if (seq !== modelsSeq) return
      set({ models, modelsLoading: false })
    } catch (e) {
      if (seq !== modelsSeq) return
      set({ models: [], modelsLoading: false, modelsError: errText(e) })
    }
  },

  runCheck: () => {
    window.clearTimeout(checkTimer)
    const seq = ++checkSeq
    const r = get().recipe
    if (!r.a || !r.b || r.a === r.b) {
      set({ check: null, checkKey: null, checking: false, checkError: null, shown: null, storedProblem: null })
      return
    }
    const key = diffKey(r)
    const epoch = resultEpoch
    set({ checking: true, checkError: null })
    checkTimer = window.setTimeout(() => {
      void (async () => {
        try {
          const res = await invoke('diff:inspect', { kind: r.kind, a: r.a, b: r.b })
          if (seq !== checkSeq) return
          // A run put a result on screen after this question was asked: the answer may not know it (nothing kept yet), and
          // must not clear it. Ask again.
          if (epoch !== resultEpoch) return get().runCheck()
          const prev = get().shown
          // A result a run made but could not keep stays on screen while the files are the very same ones.
          const keepRun = res.stored === null && prev !== null && !prev.kept && res.key !== null && prev.key === res.key && diffKey(get().recipe) === key
          set({
            check: res.check,
            checkKey: key,
            checking: false,
            checkError: null,
            storedProblem: res.storedProblem,
            shown: res.stored ? { result: res.stored.result, kept: true, createdAt: res.stored.createdAt, key: res.key } : keepRun ? prev : null
          })
        } catch (e) {
          if (seq !== checkSeq) return
          set({ check: null, checkKey: null, checking: false, checkError: errText(e), shown: null })
        }
      })()
    }, 400)
  },

  start: async () => {
    if (get().starting) return
    set({ starting: true })
    try {
      const r = get().recipe
      const job = await invoke('diff:start', { kind: r.kind, a: r.a, b: r.b })
      // The run may have ended (and been announced) before this answer arrives.
      if (acceptsJob(get().job, job)) set({ job })
    } catch (e) {
      toast.error(errText(e))
    } finally {
      set({ starting: false })
    }
  },

  cancel: async (id) => {
    const job = await call('diff:cancel', id)
    if (job) set({ job })
    return !!job
  },

  setSort: (sort) => set({ sort }),
  setStrength: (v) => set({ strength: Math.min(1, Math.max(0, Number.isFinite(v) ? v : 1)) }),
  setTicked: (ticked, inputs = null) => set({ ticked, tickInputs: inputs }),
  toggleExpanded: (name) => {
    const cur = get().expanded
    set({ expanded: cur.includes(name) ? cur.filter((n) => n !== name) : [...cur, name] })
  },

  useAsRatios: async () => {
    if (get().preparing) return
    set({ preparing: 'ratios', notice: null })
    try {
      const prep = await prepareMergeForm(get(), 'ratios')
      if (!prep.ok) return void set({ notice: { tone: 'warn', text: prep.reason } })
      const { node, layers } = prep
      const plan = planRatios(layers, node.inputs, get().strength)
      // setRecipe with only blocks asks for no new check and keeps the node.
      useMerge.getState().setRecipe({ blocks: plan.values })
      useApp.getState().setPage('merge')
      const n = Object.keys(plan.values).length
      const extra =
        plan.uncovered.names.length > 0 && plan.uncovered.first
          ? ` These changed layers are not covered by any input of ${node.node} and follow its first input (${plan.uncovered.first}, share of A ${plan.values[plan.uncovered.first] ?? 'as set there'}): ${plan.uncovered.names.slice(0, 3).join(', ')}${plan.uncovered.names.length > 3 ? ` and ${plan.uncovered.names.length - 3} more` : ''}.`
          : ''
      set({ notice: { tone: 'ok', text: `Filled in the share of A of ${n} ${n === 1 ? 'block' : 'blocks'} on the Merge page (node ${node.node}).${extra}` } })
    } finally {
      set({ preparing: null })
    }
  },

  sweepBlocks: async () => {
    if (get().preparing) return
    set({ preparing: 'sweep', notice: null })
    try {
      const st = get()
      if (!st.shown) return void set({ notice: { tone: 'warn', text: 'There is no result for these two models yet. Press Compare first.' } })
      // What is ticked on screen is what is swept (the default ticks too): the ticks as shown now are mapped to the node's
      // inputs once the node is known. Nothing is chosen again.
      const shownInputs = nodeInputsFor(useMerge.getState(), st.recipe)
      const seen = groupLayers(st.shown.result.layers, shownInputs)
      const ticks = currentTicks(st.shown.result.layers, st.ticked, st.tickInputs, shownInputs)
      if (ticks.size === 0) return void set({ notice: { tone: 'warn', text: 'No block is ticked, so there is nothing to sweep. Tick the blocks in the table first.' } })
      const prep = await prepareMergeForm(st, 'sweep')
      if (!prep.ok) return void set({ notice: { tone: 'warn', text: prep.reason } })
      const { inputs: keys, dropped } = mapTicks(seen, ticks, prep.node.inputs)
      const lost = dropped.length > 0 ? ` Not swept, because no input of ${prep.node.node} covers them: ${dropped.join(', ')}.` : ''
      if (keys.length === 0) return void set({ notice: { tone: 'warn', text: `None of the ticked blocks is an input of the block merge node, so there is nothing to sweep.${lost}` } })
      const grid = useGrid.getState()
      grid.setAxisKey('blockRatio')
      grid.setAxisKeyY('none')
      grid.setBlockKeys('x', keys)
      useApp.getState().setPage('sweep')
      set({ notice: { tone: 'ok', text: `Set up a sweep of Block ratio over ${keys.length} ${keys.length === 1 ? 'input' : 'inputs'} of ${prep.node.node}. Nothing was rendered.${lost}` } })
    } finally {
      set({ preparing: null })
    }
  },

  init: () => {
    const off = window.rulz.on('diff:job', (job) => {
      if (!acceptsJob(get().job, job)) return
      set({ job })
      if (job.status === 'done' && job.result && sameRecipe(job.recipe, get().recipe)) {
        resultEpoch++
        set({ shown: { result: job.result, kept: job.note === null, createdAt: job.finishedAt, key: job.key } })
      }
    })
    void (async () => {
      const job = await call('diff:state')
      if (job) set({ job: get().job ?? job })
    })()
    return off
  }
}))

/** Whether another heavy job (an extract) runs. */
export function extractRunning(): boolean {
  return useExtract.getState().jobs.some((j) => extractJobIsActive(j.status))
}

type Prep = (Extract<Prepared, { ok: true }> & { layers: DiffResult['layers'] }) | { ok: false; reason: string }

/** Puts A, B, the kind and the mode Per block into the Merge form (one replaceRecipe with a full recipe), waits for THAT
 *  form's check and returns the node it chose. The existing LoRAs and the output name of the form are kept. */
async function prepareMergeForm(st: DiffStore, purpose: 'ratios' | 'sweep'): Promise<Prep> {
  const shown = st.shown
  if (!shown) return { ok: false, reason: 'There is no result for these two models yet. Press Compare first.' }
  const r = st.recipe
  const app = useApp.getState()
  const connected = !!app.status?.reachable && (app.status.own || app.status.sharedQueueAccepted)
  if (!connected) return { ok: false, reason: 'ComfyUI is not connected. The block ratios need the block merge node of the connected server: connect on the Server page first.' }
  const caps = app.capabilities
  if (!caps) return { ok: false, reason: 'The models of the server have not been read yet. Try again in a moment.' }
  const listed = r.kind === 'diffusion' ? caps.diffusionModels : caps.checkpoints
  for (const [label, name] of [
    ['A', r.a],
    ['B', r.b]
  ] as const) {
    if (!listed.includes(name)) return { ok: false, reason: `The connected ComfyUI does not list model ${label} (${name}), so it cannot be used in a merge.` }
  }
  const cur = useMerge.getState().recipe
  const kindChanged = cur.kind !== r.kind
  // A node picked for another model A may be one of another model type: the check suggests a new one.
  const keepNode = !kindChanged && cur.a === r.a
  const next: MergeRecipe = {
    ...cur,
    kind: r.kind,
    mode: 'blocks',
    a: r.a,
    b: r.b,
    c: null,
    blockNode: keepNode ? cur.blockNode : null,
    blocks: {},
    weightDtype: kindChanged ? 'default' : cur.weightDtype,
    // The sweep leaves every block that is not ticked at model A.
    ratio: purpose === 'sweep' ? 1 : cur.ratio
  }
  useMerge.getState().replaceRecipe(next)
  const waited = await waitForMergeCheck(r, MERGE_CHECK_WAIT_MS, useMerge.getState().revision)
  if (!waited.ok) return waited
  const node = chosenNode(waited.check, useMerge.getState().recipe.blockNode)
  if (!node.ok) return node
  return { ...node, layers: shown.result.layers }
}
