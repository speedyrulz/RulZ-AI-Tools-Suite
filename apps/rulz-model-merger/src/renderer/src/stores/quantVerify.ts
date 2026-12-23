import { create } from 'zustand'
import { toast } from 'sonner'
import type { GridTemplateInfo } from '@shared/grid'
import { MEASURE_MAX_PROMPTS, type QuantVerifyCheck, type QuantVerifyJob, type QuantVerifyRequest } from '@shared/quant'
import type { GpuInfo } from '@shared/types'
import { call, errText, invoke } from '../lib/api'
import { IMAGE_FETCH_LIMIT, Limiter } from '../lib/grid'
import { snapshotChanged, snapshotOf } from '../lib/history'
import { engineBlockReason, mergeSnapshot, quantJobIsActive } from '../lib/quant'
import { measureJobIsActive } from '../lib/quantMeasure'
import {
  buildVerifyRequest,
  defaultVerifyForm,
  upsertVerifyJob,
  verifyCheckKey,
  verifyConfirmCodes,
  verifyFormFromRequest,
  verifyImageKey,
  verifyInputsReason,
  verifyJobIsActive,
  verifyStartReason,
  type VerifyForm
} from '../lib/quantVerify'
import { useApp } from './app'
import { useQuant } from './quant'
import { useMeasure } from './quantMeasure'
import { useResults } from './results'

export const VERIFY_CHECK_DELAY_MS = 400

/** Verifications whose images stay cached (each image is a full PNG as base64); the newest used ones. */
export const VERIFY_IMAGE_JOBS_KEPT = 3

interface VerifyStore {
  /** Quantized files that can be verified (relative to diffusion_models). */
  targets: string[]
  targetsLoading: boolean
  targetsError: string | null
  target: string | null
  workflow: GridTemplateInfo | null
  loadingWorkflow: boolean
  form: VerifyForm
  /** Confirm codes the user ticked. */
  confirmed: string[]
  gpus: GpuInfo[]
  gpusLoading: boolean
  gpusError: string | null
  check: QuantVerifyCheck | null
  checking: boolean
  checkError: string | null
  /** This session's and earlier verifications, newest first. */
  jobs: QuantVerifyJob[]
  starting: boolean
  /** Job ids whose reference file is being deleted. */
  deleting: string[]
  /** data: URLs of verification images, by "<jobId>/<file>". */
  images: Record<string, string>
  loadTargets: () => Promise<void>
  setTarget: (name: string | null) => void
  chooseWorkflow: () => Promise<void>
  /** Loads a workflow by path (History > Reopen). Resolves true when it loaded without error. */
  loadWorkflowPath: (path: string) => Promise<boolean>
  loadGpus: () => Promise<void>
  patchForm: (patch: Partial<VerifyForm>) => void
  setPrompt: (i: number, text: string) => void
  addPrompt: () => void
  removePrompt: (i: number) => void
  setConfirmed: (code: string, on: boolean) => void
  request: () => QuantVerifyRequest | null
  inputsReason: () => string | null
  startReason: () => string | null
  /** Runs the check after a short pause (at once when delay is 0); clears it when the inputs are incomplete. */
  scheduleCheck: (delay?: number) => void
  runCheck: () => Promise<void>
  start: () => Promise<void>
  /** Resolves true when the main process answered (the job is cancelling), false when it refused. */
  cancel: (id: string) => Promise<boolean>
  deleteReference: (id: string) => Promise<void>
  /** Removes a stored verification (the quantized file stays). */
  deleteVerification: (id: string) => Promise<boolean>
  ensureImage: (jobId: string, file: string) => Promise<void>
  /** Another page asks to verify this file: opens the Verify section with it as the target. */
  openWithTarget: (name: string) => void
  /** Fills the form from a saved request (History > Reopen); confirmations are not restored. */
  replaceRequest: (req: QuantVerifyRequest) => Promise<void>
  /** Reopen, check, and start when nothing blocks and nothing needs a tick; otherwise stops with the reason. */
  rerun: (req: QuantVerifyRequest) => Promise<void>
  init: () => () => void
}

let workflowSeq = 0
let checkSeq = 0
let targetsSeq = 0
let checkTimer: number | undefined
let checkedKey = ''
const imageLoading = new Set<string>()
/** The page asks for every image of a verification at once: they are read a few at a time. */
const fetchLimiter = new Limiter(IMAGE_FETCH_LIMIT)
/** Verification ids whose images were used, most recent last. */
let imageUse: string[] = []

/** The cache keeping only the images of the most recently used verifications. */
function pruneImageCache(images: Record<string, string>, used: string): Record<string, string> {
  imageUse = [...imageUse.filter((id) => id !== used), used]
  const shown = useResults.getState().verifyId
  const keep = new Set(imageUse.filter((id) => id !== shown).slice(-(VERIFY_IMAGE_JOBS_KEPT - (shown ? 1 : 0))))
  if (shown) keep.add(shown)
  imageUse = imageUse.filter((id) => keep.has(id))
  const next: Record<string, string> = {}
  for (const [k, v] of Object.entries(images)) if (keep.has(k.slice(0, k.indexOf('/')))) next[k] = v
  return next
}

export const useVerify = create<VerifyStore>((set, get) => ({
  targets: [],
  targetsLoading: false,
  targetsError: null,
  target: null,
  workflow: null,
  loadingWorkflow: false,
  form: defaultVerifyForm(),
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
  images: {},

  loadTargets: async () => {
    const seq = ++targetsSeq
    set({ targetsLoading: true, targetsError: null })
    try {
      const targets = await invoke('quant:verifiableFiles')
      if (seq !== targetsSeq) return
      set({ targets, targetsLoading: false })
    } catch (e) {
      if (seq !== targetsSeq) return
      set({ targets: [], targetsLoading: false, targetsError: errText(e) })
    }
  },

  setTarget: (name) => {
    set({ target: name, confirmed: [] })
    get().scheduleCheck()
  },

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

  request: () => buildVerifyRequest(get().target, get().form, get().confirmed),

  inputsReason: () => verifyInputsReason({ target: get().target, workflow: get().workflow, form: get().form }),

  startReason: (): string | null => {
    const q = useQuant.getState()
    const v = get()
    if (q.lpipsInstalling) return 'lpips is being installed.'
    return verifyStartReason({
      inputs: v.loadingWorkflow ? 'The workflow is loading.' : v.inputsReason(),
      engine: engineBlockReason(q),
      busy: q.jobs.some((j) => quantJobIsActive(j.status)) || useMeasure.getState().jobs.some((j) => measureJobIsActive(j.status)) || v.jobs.some((j) => verifyJobIsActive(j.status)),
      starting: v.starting,
      checking: v.checking,
      checkError: v.checkError,
      check: v.check,
      confirmed: v.confirmed
    })
  },

  scheduleCheck: (delay = VERIFY_CHECK_DELAY_MS) => {
    window.clearTimeout(checkTimer)
    const req = buildVerifyRequest(get().target, get().form)
    if (!req || get().inputsReason()) {
      checkSeq++
      checkedKey = ''
      set({ check: null, checking: false, checkError: null, confirmed: [] })
      return
    }
    const key = verifyCheckKey(req)
    if (key === checkedKey && get().check) return
    // The old result no longer describes these inputs: the button waits for the new one.
    checkSeq++
    set({ check: key === checkedKey ? get().check : null, checking: true, checkError: null, confirmed: key === checkedKey ? get().confirmed : [] })
    if (delay <= 0) void get().runCheck()
    else checkTimer = window.setTimeout(() => void get().runCheck(), delay)
  },

  runCheck: async () => {
    window.clearTimeout(checkTimer)
    const req = buildVerifyRequest(get().target, get().form)
    if (!req || get().inputsReason()) {
      checkSeq++
      set({ check: null, checking: false, checkError: null })
      return
    }
    const seq = ++checkSeq
    const key = verifyCheckKey(req)
    set({ checking: true, checkError: null, confirmed: key === checkedKey ? get().confirmed : [] })
    try {
      const check = await invoke('quant:checkVerify', { ...req, confirmed: [] })
      if (seq !== checkSeq) return
      // The inputs moved while the check was out: its answer describes another request.
      if (verifyCheckKey(buildVerifyRequest(get().target, get().form)) !== key) return
      checkedKey = key
      const codes = verifyConfirmCodes(check)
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
      const codes = verifyConfirmCodes(get().check)
      const req = buildVerifyRequest(
        get().target,
        get().form,
        get().confirmed.filter((c) => codes.includes(c))
      )
      if (!req) return
      const job = await invoke('quant:startVerify', req)
      set({ jobs: upsertVerifyJob(get().jobs, job) })
    } catch (e) {
      toast.error(errText(e))
    } finally {
      set({ starting: false })
    }
  },

  cancel: async (id) => {
    const job = await call('quant:cancelVerify', id)
    if (job) set({ jobs: upsertVerifyJob(get().jobs, job) })
    return !!job
  },

  deleteReference: async (id) => {
    if (get().deleting.includes(id)) return
    set({ deleting: [...get().deleting, id] })
    try {
      const job = await call('quant:deleteVerifyFiles', id)
      if (job) set({ jobs: upsertVerifyJob(get().jobs, job) })
    } finally {
      set({ deleting: get().deleting.filter((d) => d !== id) })
    }
  },

  deleteVerification: async (id) => {
    try {
      await invoke('quant:deleteVerification', id)
    } catch (e) {
      toast.error(errText(e))
      return false
    }
    const images: Record<string, string> = {}
    for (const [k, v] of Object.entries(get().images)) if (!k.startsWith(`${id}/`)) images[k] = v
    imageUse = imageUse.filter((x) => x !== id)
    set({ jobs: get().jobs.filter((j) => j.id !== id), images })
    return true
  },

  ensureImage: async (jobId, file) => {
    const key = verifyImageKey(jobId, file)
    if (key in get().images || imageLoading.has(key)) return
    imageLoading.add(key)
    await fetchLimiter.acquire()
    try {
      // The verification may have been deleted while this one waited for its turn.
      if (!get().jobs.some((j) => j.id === jobId)) return
      const url = await invoke('quant:verifyImage', jobId, file)
      // The verification may have been deleted while the image was read.
      if (!get().jobs.some((j) => j.id === jobId)) return
      set({ images: { ...pruneImageCache(get().images, jobId), [key]: url } })
    } catch {
      // The tile keeps saying "Loading image"; a failed read is retried the next time the page asks.
    } finally {
      imageLoading.delete(key)
      fetchLimiter.release()
    }
  },

  openWithTarget: (name) => {
    useQuant.getState().setSection('verify')
    set({ target: name, confirmed: [] })
    useApp.getState().setPage('quantize')
    void get()
      .loadTargets()
      .then(() => {
        // A file that was just built may not be in the list yet: it stays pickable.
        if (get().target === name && !get().targets.includes(name)) set({ targets: [...get().targets, name].sort() })
      })
    get().scheduleCheck()
  },

  replaceRequest: async (req) => {
    // A check that is out belongs to the previous form.
    window.clearTimeout(checkTimer)
    checkSeq++
    useQuant.getState().setSection('verify')
    set({ target: req.target, form: verifyFormFromRequest(req), confirmed: [], check: null, checkError: null })
    checkedKey = ''
    useApp.getState().setPage('quantize')
    void get().loadTargets()
    await get().loadWorkflowPath(req.workflowPath)
    get().scheduleCheck()
  },

  rerun: async (req) => {
    const held = (): unknown => ({ target: get().target, form: get().form })
    const reopening = get().replaceRequest(req)
    // The form is filled at once; an edit made during the waits below must not start another run.
    const snap = snapshotOf(held())
    await reopening
    await useQuant.getState().ensureReady()
    get().scheduleCheck(0)
    await waitForCheck()
    if (snapshotChanged(snap, held())) {
      toast.error('Re-run stopped: the form was changed.')
      return
    }
    const reason = get().startReason()
    if (reason) {
      toast.error(`Re-run did not start: ${reason}`)
      return
    }
    await get().start()
  },

  init: () => {
    const off = window.rulz.on('quant:verifyJob', (job) => set({ jobs: upsertVerifyJob(get().jobs, job) }))
    void (async () => {
      const jobs = await call('quant:verifications')
      if (!jobs) return
      let next = get().jobs
      for (const j of jobs) next = upsertVerifyJob(next, j)
      set({ jobs: next })
      // A page opened after a run started: fill in what was logged before (the log lives in the quantize store).
      for (const j of jobs.filter((x) => verifyJobIsActive(x.status))) {
        const snapshot = await call('quant:log', j.id)
        if (snapshot === undefined) continue
        const q = useQuant.getState()
        useQuant.setState({ logs: { ...q.logs, [j.id]: mergeSnapshot(snapshot, q.logs[j.id] ?? '') } })
      }
    })()
    return off
  }
}))

useResults.subscribe((state, previous) => {
  if (state.verifyId && (state.verifyId !== previous.verifyId || state.kind !== previous.kind)) {
    imageUse = [...imageUse.filter((id) => id !== state.verifyId), state.verifyId]
  }
})

function applyWorkflow(info: GridTemplateInfo, prefill = true): void {
  const { form } = useVerify.getState()
  const blank = form.prompts.every((p) => p.trim() === '')
  const prompts = prefill && blank && info.defaultPrompt ? [info.defaultPrompt] : form.prompts
  // The same path can hold a corrected file: the old check no longer counts.
  checkedKey = ''
  useVerify.setState({ workflow: info, form: { ...form, workflowPath: info.path, prompts } })
  useVerify.getState().scheduleCheck()
}

/** Resolves when no check is running (or after a minute). */
function waitForCheck(ms = 60000): Promise<void> {
  if (!useVerify.getState().checking) return Promise.resolve()
  return new Promise((resolve) => {
    const done = (): void => {
      window.clearTimeout(timer)
      off()
      resolve()
    }
    const off = useVerify.subscribe((s) => {
      if (!s.checking) done()
    })
    const timer = window.setTimeout(done, ms)
  })
}
