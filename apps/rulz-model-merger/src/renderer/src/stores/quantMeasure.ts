import { create } from 'zustand'
import { toast } from 'sonner'
import type { GridTemplateInfo } from '@shared/grid'
import { MEASURE_MAX_PROMPTS, type QuantMeasureCheck, type QuantMeasureJob, type QuantMeasureRequest } from '@shared/quant'
import type { GpuInfo } from '@shared/types'
import { call, errText, invoke } from '../lib/api'
import { engineBlockReason, quantJobIsActive, sourceBlockReason } from '../lib/quant'
import {
  buildMeasureRequest,
  checkKey,
  confirmCodes,
  defaultMeasureForm,
  formFromRequest,
  measureInputsReason,
  measureJobIsActive,
  measureStartReason,
  upsertMeasureJob,
  type MeasureForm
} from '../lib/quantMeasure'
import { useApp } from './app'
import { useQuant } from './quant'
import { useVerify } from './quantVerify'
import { verifyJobIsActive } from '../lib/quantVerify'

export const CHECK_DELAY_MS = 400

interface MeasureStore {
  workflow: GridTemplateInfo | null
  loadingWorkflow: boolean
  form: MeasureForm
  /** Confirm codes the user ticked. */
  confirmed: string[]
  gpus: GpuInfo[]
  gpusLoading: boolean
  gpusError: string | null
  check: QuantMeasureCheck | null
  checking: boolean
  checkError: string | null
  jobs: QuantMeasureJob[]
  starting: boolean
  /** Job ids whose captures are being deleted. */
  deleting: string[]
  chooseWorkflow: () => Promise<void>
  /** Loads a workflow by path (History > Reopen). Resolves true when it loaded without error. */
  loadWorkflowPath: (path: string) => Promise<boolean>
  loadGpus: () => Promise<void>
  patchForm: (patch: Partial<MeasureForm>) => void
  setPrompt: (i: number, text: string) => void
  addPrompt: () => void
  removePrompt: (i: number) => void
  setConfirmed: (code: string, on: boolean) => void
  /** The request the form and the source card describe now (confirmations as ticked), or null while incomplete. */
  request: () => QuantMeasureRequest | null
  inputsReason: () => string | null
  startReason: () => string | null
  /** Runs the check after a short pause (at once when delay is 0); clears it when the inputs are incomplete. */
  scheduleCheck: (delay?: number) => void
  runCheck: () => Promise<void>
  start: () => Promise<void>
  cancel: (id: string) => Promise<void>
  deleteCaptures: (id: string) => Promise<void>
  /** Fills the form from a saved request (History > Reopen); confirmations are not restored. */
  replaceRequest: (req: QuantMeasureRequest) => Promise<void>
  /** Reopen, check, and start when nothing blocks and nothing needs a tick; otherwise stops with the reason. */
  rerun: (req: QuantMeasureRequest) => Promise<void>
  init: () => () => void
}

let workflowSeq = 0
let checkSeq = 0
let checkTimer: number | undefined
let checkedKey = ''

export const useMeasure = create<MeasureStore>((set, get) => ({
  workflow: null,
  loadingWorkflow: false,
  form: defaultMeasureForm(),
  confirmed: [],
  gpus: [],
  gpusLoading: false,
  gpusError: null,
  check: null,
  checking: false,
  checkError: null,
  jobs: [],
  starting: false,
  deleting: [],

  chooseWorkflow: async () => {
    const seq = ++workflowSeq
    set({ loadingWorkflow: true })
    try {
      const info = await invoke('quant:loadWorkflow')
      if (seq !== workflowSeq) return
      if (info) applyWorkflow(info)
    } catch (e) {
      if (seq === workflowSeq) toast.error(errText(e))
    } finally {
      if (seq === workflowSeq) set({ loadingWorkflow: false })
    }
  },

  loadWorkflowPath: async (path) => {
    const seq = ++workflowSeq
    set({ loadingWorkflow: true })
    try {
      const info = await invoke('quant:loadWorkflow', path)
      if (seq !== workflowSeq) return false
      if (!info) return false
      applyWorkflow(info, false)
      return !info.error
    } catch (e) {
      if (seq === workflowSeq) {
        set({ workflow: null })
        toast.error(errText(e))
      }
      return false
    } finally {
      if (seq === workflowSeq) set({ loadingWorkflow: false })
    }
  },

  loadGpus: async () => {
    set({ gpusLoading: true, gpusError: null })
    try {
      set({ gpus: await invoke('gpu:list'), gpusLoading: false })
    } catch (e) {
      set({ gpus: [], gpusLoading: false, gpusError: errText(e) })
    }
  },

  patchForm: (patch) => {
    set({ form: { ...get().form, ...patch } })
    get().scheduleCheck()
  },

  setPrompt: (i, text) => {
    const prompts = get().form.prompts.slice()
    if (i < 0 || i >= prompts.length) return
    prompts[i] = text
    get().patchForm({ prompts })
  },

  addPrompt: () => {
    const prompts = get().form.prompts
    if (prompts.length >= MEASURE_MAX_PROMPTS) return
    get().patchForm({ prompts: [...prompts, ''] })
  },

  removePrompt: (i) => {
    const prompts = get().form.prompts
    if (prompts.length <= 1) return
    get().patchForm({ prompts: prompts.filter((_, k) => k !== i) })
  },

  setConfirmed: (code, on) => {
    const rest = get().confirmed.filter((c) => c !== code)
    set({ confirmed: on ? [...rest, code] : rest })
  },

  request: () => buildMeasureRequest(useQuant.getState().source, get().form, get().confirmed),

  inputsReason: () => measureInputsReason({ source: useQuant.getState().source, workflow: get().workflow, form: get().form }),

  startReason: (): string | null => {
    const q = useQuant.getState()
    const m = get()
    if (q.lpipsInstalling) return 'lpips is being installed.'
    return measureStartReason({
      inputs: sourceBlockReason(q) ?? (m.loadingWorkflow ? 'The workflow is loading.' : m.inputsReason()),
      engine: engineBlockReason(q),
      busy: q.jobs.some((j) => quantJobIsActive(j.status)) || m.jobs.some((j) => measureJobIsActive(j.status)) || useVerify.getState().jobs.some((j) => verifyJobIsActive(j.status)),
      starting: m.starting,
      checking: m.checking,
      checkError: m.checkError,
      check: m.check,
      confirmed: m.confirmed
    })
  },

  scheduleCheck: (delay = CHECK_DELAY_MS) => {
    window.clearTimeout(checkTimer)
    const req = buildMeasureRequest(useQuant.getState().source, get().form)
    if (!req || get().inputsReason()) {
      checkSeq++
      checkedKey = ''
      set({ check: null, checking: false, checkError: null, confirmed: [] })
      return
    }
    const key = checkKey(req)
    if (key === checkedKey && get().check) return
    // The old result no longer describes these inputs: the button waits for the new one.
    checkSeq++
    set({ check: key === checkedKey ? get().check : null, checking: true, checkError: null, confirmed: key === checkedKey ? get().confirmed : [] })
    if (delay <= 0) void get().runCheck()
    else checkTimer = window.setTimeout(() => void get().runCheck(), delay)
  },

  runCheck: async () => {
    window.clearTimeout(checkTimer)
    const req = buildMeasureRequest(useQuant.getState().source, get().form)
    if (!req || get().inputsReason()) {
      checkSeq++
      set({ check: null, checking: false, checkError: null })
      return
    }
    const seq = ++checkSeq
    const key = checkKey(req)
    set({ checking: true, checkError: null, confirmed: key === checkedKey ? get().confirmed : [] })
    try {
      const check = await invoke('quant:checkMeasure', { ...req, confirmed: [] })
      if (seq !== checkSeq) return
      // The inputs moved while the check was out: its answer describes another request.
      if (checkKey(buildMeasureRequest(useQuant.getState().source, get().form)) !== key) return
      checkedKey = key
      const codes = confirmCodes(check)
      set({ check, checking: false, confirmed: get().confirmed.filter((c) => codes.includes(c)) })
    } catch (e) {
      if (seq !== checkSeq) return
      checkedKey = ''
      set({ check: null, checking: false, checkError: errText(e) })
    }
  },

  start: async () => {
    if (get().starting) return
    const reason = get().startReason()
    if (reason) {
      toast.error(reason)
      return
    }
    set({ starting: true })
    try {
      const codes = confirmCodes(get().check)
      const req = buildMeasureRequest(
        useQuant.getState().source,
        get().form,
        get().confirmed.filter((c) => codes.includes(c))
      )
      if (!req) return
      const job = await invoke('quant:startMeasure', req)
      set({ jobs: upsertMeasureJob(get().jobs, job) })
    } catch (e) {
      toast.error(errText(e))
    } finally {
      set({ starting: false })
    }
  },

  cancel: async (id) => {
    const job = await call('quant:cancelMeasure', id)
    if (job) set({ jobs: upsertMeasureJob(get().jobs, job) })
  },

  deleteCaptures: async (id) => {
    if (get().deleting.includes(id)) return
    set({ deleting: [...get().deleting, id] })
    try {
      const job = await call('quant:deleteCaptures', id)
      if (job) set({ jobs: upsertMeasureJob(get().jobs, job) })
    } finally {
      set({ deleting: get().deleting.filter((d) => d !== id) })
    }
  },

  replaceRequest: async (req) => {
    // A check that is out belongs to the previous form.
    window.clearTimeout(checkTimer)
    checkSeq++
    const q = useQuant.getState()
    q.setSection('measure')
    q.setSource(req.source)
    set({ form: formFromRequest(req), confirmed: [], check: null, checkError: null })
    checkedKey = ''
    useApp.getState().setPage('quantize')
    await get().loadWorkflowPath(req.workflowPath)
    get().scheduleCheck()
  },

  rerun: async (req) => {
    await get().replaceRequest(req)
    await useQuant.getState().ensureReady()
    get().scheduleCheck(0)
    await waitForCheck()
    const reason = get().startReason()
    if (reason) {
      toast.error(`Re-run did not start: ${reason}`)
      return
    }
    await get().start()
  },

  init: () => {
    const off = window.rulz.on('quant:measureJob', (job) => set({ jobs: upsertMeasureJob(get().jobs, job) }))
    void (async () => {
      const jobs = await call('quant:measureJobs')
      if (!jobs) return
      let next = get().jobs
      for (const j of jobs) next = upsertMeasureJob(next, j)
      set({ jobs: next })
    })()
    return off
  }
}))

function applyWorkflow(info: GridTemplateInfo, prefill = true): void {
  const { form } = useMeasure.getState()
  const blank = form.prompts.every((p) => p.trim() === '')
  const prompts = prefill && blank && info.defaultPrompt ? [info.defaultPrompt] : form.prompts
  useMeasure.setState({ workflow: info, form: { ...form, workflowPath: info.path, prompts } })
  useMeasure.getState().scheduleCheck()
}

/** Resolves when no check is running (or after a minute). */
function waitForCheck(ms = 60000): Promise<void> {
  if (!useMeasure.getState().checking) return Promise.resolve()
  return new Promise((resolve) => {
    const done = (): void => {
      window.clearTimeout(timer)
      off()
      resolve()
    }
    const off = useMeasure.subscribe((s) => {
      if (!s.checking) done()
    })
    const timer = window.setTimeout(done, ms)
  })
}
