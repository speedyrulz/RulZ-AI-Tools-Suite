import { create } from 'zustand'
import { toast } from 'sonner'
import type { GridTemplateInfo } from '@shared/grid'
import { MEASURE_MAX_PROMPTS, type QuantMeasureCheck, type QuantMeasureJob, type QuantMeasureRequest, type QuantRentalState, type QuantVastOffer } from '@shared/quant'
import type { GpuInfo } from '@shared/types'
import { call, errText, invoke } from '../lib/api'
import { snapshotChanged, snapshotOf } from '../lib/history'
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
import { confirmedCapAfterTick, currentOfferError, priceState, rentalEndNotice, vastGateReason } from '../lib/quantVast'
import { useKeys } from './keys'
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
  /** The dry-run offer for `offerKey`. Stale when the request has changed since. */
  offer: QuantVastOffer | null
  offerKey: string | null
  offerBusy: boolean
  offerError: string | null
  /** The request key offerError belongs to: a failure is shown only while that request is on screen. */
  offerErrorKey: string | null
  /** The spend cap the user ticked. Cleared when the cap or any rental option changes. */
  confirmedCapUsd: number | null
  confirmedFor: string | null
  extraFiles: QuantMeasureCheck['extraFiles']
  /** Job ids whose destroy is being checked again. */
  checkingRental: string[]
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
  /** Relaxed input check for quant:checkMeasure (allows empty/invalid vast remote sources). */
  checkInputsReason: () => string | null
  startReason: () => string | null
  /** Runs the check after a short pause (at once when delay is 0); clears it when the inputs are incomplete. */
  scheduleCheck: (delay?: number) => void
  /** `fresh`: the user asked for it, so the custom node packs are read again too. */
  runCheck: (fresh?: boolean) => Promise<void>
  start: () => Promise<void>
  /** Asks vast.ai what this request would cost. Rents nothing. */
  checkPrice: () => Promise<void>
  /** Ticks or clears the spend cap shown now. */
  setCapTick: (on: boolean) => void
  /** Resolves true when the main process answered (the job is cancelling), false when it refused. */
  cancel: (id: string) => Promise<boolean>
  deleteCaptures: (id: string) => Promise<void>
  /** Asks vast.ai whether this job's machine is gone, and stores the answer on the job. */
  checkRental: (id: string) => Promise<void>
  /** Fills the form from a saved request (History > Reopen); confirmations are not restored. */
  replaceRequest: (req: QuantMeasureRequest) => Promise<void>
  /** Reopen, check, and start when nothing blocks and nothing needs a tick; otherwise stops with the reason. */
  rerun: (req: QuantMeasureRequest) => Promise<void>
  init: () => () => void
}

let workflowSeq = 0
let checkSeq = 0
let offerSeq = 0
let checkTimer: number | undefined
let checkedKey = ''

function emptyRental(): QuantRentalState {
  return { offer: null, instanceId: null, label: null, rate: null, rentedAt: null, spentUsd: null, destroyed: null, uploads: [] }
}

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
  offer: null,
  offerKey: null,
  offerBusy: false,
  offerError: null,
  offerErrorKey: null,
  confirmedCapUsd: null,
  confirmedFor: null,
  extraFiles: [],
  checkingRental: [],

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
    const prev = get().form
    const next = { ...prev, ...patch }
    const source = useQuant.getState().source
    const requestChanged = checkKey(buildMeasureRequest(source, prev)) !== checkKey(buildMeasureRequest(source, next))
    set({
      form: next,
      ...(requestChanged ? { confirmedCapUsd: null, confirmedFor: null } : {}),
      // A failure belonged to the previous request.
      ...(requestChanged ? { offerError: null } : {})
    })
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

  checkInputsReason: () => measureInputsReason({ source: useQuant.getState().source, workflow: get().workflow, form: get().form }, { sources: false }),

  startReason: (): string | null => {
    const q = useQuant.getState()
    const m = get()
    if (q.lpipsInstalling) return 'lpips is being installed.'
    const remoteModel = m.form.target === 'vast' && m.form.sourceMode === 'remote'
    const base = measureStartReason({
      inputs: (remoteModel ? null : sourceBlockReason(q)) ?? (m.loadingWorkflow ? 'The workflow is loading.' : m.inputsReason()),
      engine: engineBlockReason(q),
      busy: q.jobs.some((j) => quantJobIsActive(j.status)) || m.jobs.some((j) => measureJobIsActive(j.status)) || useVerify.getState().jobs.some((j) => verifyJobIsActive(j.status)),
      starting: m.starting,
      checking: m.checking,
      checkError: m.checkError,
      check: m.check,
      confirmed: m.confirmed
    })
    if (base || m.form.target !== 'vast') return base
    const keys = useKeys.getState()
    const currentKey = checkKey(buildMeasureRequest(q.source, m.form))
    return vastGateReason({
      loadFailed: keys.error !== null && keys.status === null,
      encryptionAvailable: keys.status ? keys.status.encryptionAvailable : null,
      vastKey: keys.status?.set.VAST_API_KEY ?? false,
      hfToken: keys.status?.set.HF_TOKEN ?? false,
      sshKey: keys.status?.sshKey.exists ?? false,
      needsHf: m.form.buildOn,
      price: priceState({ busy: m.offerBusy, error: currentOfferError(m.offerError, m.offerErrorKey, currentKey), offerKey: m.offerKey, currentKey, hasOffer: m.offer !== null }),
      priceError: currentOfferError(m.offerError, m.offerErrorKey, currentKey),
      capConfirmed: currentKey !== '' && m.confirmedFor === currentKey && m.confirmedCapUsd === m.form.vast.maxTotalUsd
    })
  },

  scheduleCheck: (delay = CHECK_DELAY_MS) => {
    window.clearTimeout(checkTimer)
    const req = buildMeasureRequest(useQuant.getState().source, get().form, [], { sources: false })
    if (!req || get().checkInputsReason()) {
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

  runCheck: async (fresh = false) => {
    window.clearTimeout(checkTimer)
    const req = buildMeasureRequest(useQuant.getState().source, get().form, [], { sources: false })
    if (!req || get().checkInputsReason()) {
      checkSeq++
      set({ check: null, checking: false, checkError: null })
      return
    }
    const seq = ++checkSeq
    const key = checkKey(req)
    set({ checking: true, checkError: null, confirmed: key === checkedKey ? get().confirmed : [] })
    try {
      const check = await (fresh ? invoke('quant:checkMeasure', { ...req, confirmed: [] }, true) : invoke('quant:checkMeasure', { ...req, confirmed: [] }))
      if (seq !== checkSeq) return
      // The inputs moved while the check was out: its answer describes another request.
      if (checkKey(buildMeasureRequest(useQuant.getState().source, get().form, [], { sources: false })) !== key) return
      checkedKey = key
      const codes = confirmCodes(check)
      const extraFiles = check.extraFiles
      const names = extraFiles.map((f) => `${f.comfyFolder}/${f.name}`)
      set({ check, extraFiles, form: { ...get().form, extraFiles: names }, checking: false, confirmed: get().confirmed.filter((c) => codes.includes(c)) })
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
      const sent = get().form.target === 'vast' ? { ...req, confirmedCapUsd: get().confirmedCapUsd } : req
      if (req.target === 'vast') {
        offerSeq++
        set({ confirmedCapUsd: null, confirmedFor: null, offer: null, offerKey: null, offerBusy: false, offerError: null })
      }
      const job = await invoke('quant:startMeasure', sent)
      set({ jobs: upsertMeasureJob(get().jobs, job) })
    } catch (e) {
      toast.error(errText(e))
    } finally {
      set({ starting: false })
    }
  },

  checkPrice: async () => {
    const reason = get().inputsReason()
    const req = buildMeasureRequest(useQuant.getState().source, get().form)
    if (!req || reason) {
      toast.error(reason ?? 'Finish the form first.')
      return
    }
    const seq = ++offerSeq
    const key = checkKey(req)
    set({ offerBusy: true, offerError: null })
    try {
      const offer = await invoke('quant:vastDryRun', req)
      if (seq !== offerSeq) return
      if (checkKey(buildMeasureRequest(useQuant.getState().source, get().form)) !== key) {
        set({ offerBusy: false })
        return
      }
      set({ offer, offerKey: key, offerBusy: false, offerError: null })
    } catch (e) {
      if (seq !== offerSeq) return
      if (checkKey(buildMeasureRequest(useQuant.getState().source, get().form)) !== key) {
        set({ offerBusy: false })
        return
      }
      set({ offer: null, offerKey: null, offerBusy: false, offerError: errText(e), offerErrorKey: key })
    }
  },

  setCapTick: (on) => {
    const key = checkKey(buildMeasureRequest(useQuant.getState().source, get().form))
    set({ confirmedCapUsd: key ? confirmedCapAfterTick(on, get().form.vast.maxTotalUsd) : null, confirmedFor: on && key ? key : null })
  },

  cancel: async (id) => {
    const job = await call('quant:cancelMeasure', id)
    if (job) set({ jobs: upsertMeasureJob(get().jobs, job) })
    return !!job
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

  checkRental: async (id) => {
    if (get().checkingRental.includes(id)) return
    set({ checkingRental: [...get().checkingRental, id] })
    try {
      const res = await call('quant:checkRental', id)
      if (!res || res.jobId !== id) return
      set({
        jobs: get().jobs.map((j) => {
          if (j.id !== id) return j
          const rental = j.rental ?? emptyRental()
          return { ...j, rental: { ...rental, destroyed: res.destroyed, label: res.label ?? rental.label } }
        })
      })
    } finally {
      set({ checkingRental: get().checkingRental.filter((d) => d !== id) })
    }
  },

  replaceRequest: async (req) => {
    // A check or a price lookup that is out belongs to the previous form.
    window.clearTimeout(checkTimer)
    checkSeq++
    offerSeq++
    const q = useQuant.getState()
    q.setSection('measure')
    q.setSource(req.source)
    set({ form: formFromRequest(req), extraFiles: [], confirmed: [], check: null, checkError: null, offer: null, offerKey: null, offerBusy: false, offerError: null, confirmedCapUsd: null, confirmedFor: null })
    checkedKey = ''
    useApp.getState().setPage('quantize')
    await get().loadWorkflowPath(req.workflowPath)
    get().scheduleCheck()
  },

  rerun: async (req) => {
    // The check itself fills in the extra files, so those are left out.
    const held = (): unknown => ({ source: useQuant.getState().source, form: { ...get().form, extraFiles: null } })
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
    // A rented run always needs a new price check and a new cap tick. Re-run never starts one by itself.
    if ((req.target ?? 'local') === 'vast' || get().form.target === 'vast') {
      toast.error('Re-run did not start a rental. Check the price and confirm the spend cap.')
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
    const warned = new Set<string>()
    // Runs this window saw running: their own card shows the notice, so they never get the "earlier run" toast.
    const own = new Set<string>()
    const off = window.rulz.on('quant:measureJob', (job) => {
      const active = get().jobs.find((j) => measureJobIsActive(j.status))
      if (active) own.add(active.id)
      if (measureJobIsActive(job.status)) own.add(job.id)
      if (!get().starting && !own.has(job.id) && job.request?.target === 'vast' && rentalEndNotice(job.rental, true, job.error)?.tone === 'danger' && !warned.has(job.id)) {
        warned.add(job.id)
        toast.error('A vast.ai rental from an earlier run is not confirmed destroyed. Check the Quantize page.')
      }
      set({ jobs: upsertMeasureJob(get().jobs, job) })
    })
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
  const changed = form.workflowPath !== info.path
  // The same path can hold a corrected file: the old check, and the price and the tick made for it, no longer count.
  checkedKey = ''
  offerSeq++
  useMeasure.setState({ workflow: info, offer: null, offerKey: null, offerBusy: false, offerError: null, confirmedCapUsd: null, confirmedFor: null, ...(changed ? { extraFiles: [] } : {}), form: { ...form, workflowPath: info.path, prompts, ...(changed ? { extraFiles: [], extraMode: {}, extraRemote: {} } : {}) } })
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
