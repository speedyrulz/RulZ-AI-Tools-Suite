// The Train page's helper buttons (parity release 4.105.0, slices E and F; docs/new-ui-contract.md, "Parity release:
// Train helpers"): which button sits beside which setting, and the one store that starts their jobs, follows them and
// keeps their results across a reload. Pure helpers first, then the store (module-level, like draftStore).
import { ApiError, getJson, sendJson } from './api'
import { readyToDownload } from './trainActions'
import type { Draft } from './trainTypes'

export const HELPERS_BASE = '/api/v1/train/checks'
export const POLL_MS = 1000
export const LOCAL_REASON = 'Only from a browser on this PC.'
export const FILE_SOURCE = 'Single safetensors files (ComfyUI)'

export type JobKind = 'crops' | 'regions' | 'faces' | 'body' | 'scan' | 'model' | 'files'
export type IconName = 'Image' | 'Layers' | 'ScanFace' | 'PersonStanding' | 'Search' | 'Download'

export interface HelperDef {
  id: JobKind
  label: string
  icon: IconName
  /** The route that starts it (POST, body {}). */
  route: string
  /** What the running status says before the server says more. */
  working: string
  /** The settings the button sits after: the first one the card shows. */
  anchors: string[]
  /** What the button checks, in a few words under it. */
  about: string
  /** Hidden while this is false for the draft (the classic page hides the button the same way). */
  when?: (d: Draft) => boolean
}

const route = (rest: string) => `${HELPERS_BASE}${rest}`

/** The model source the draft holds: single safetensors files, or a Hugging Face repo / diffusers folder. */
export function usesFiles(d: Draft): boolean {
  return d.values.model_source === FILE_SOURCE
}

export const HELPERS: HelperDef[] = [
  { id: 'scan', label: 'Scan dataset', icon: 'Search', route: route('/scan'), working: 'Scanning...', anchors: ['trigger_word'],
    about: 'Counts the pictures and their sizes, and shows the first 24 with their captions.' },
  { id: 'crops', label: 'Analyse faces & preview crops', icon: 'Image', route: route('/previews/crops'), working: 'Preparing the face detector...',
    anchors: ['crop_augment'], about: 'Finds the faces in the dataset and shows the crops the setting above would add.' },
  { id: 'faces', label: 'Preview reference faces', icon: 'ScanFace', route: route('/previews/faces'), working: 'Preparing the face model...',
    anchors: ['face_model', 'face_det_size', 'face_provider', 'face_refs'], about: 'Detects the faces in the reference pictures and shows each crop.' },
  { id: 'body', label: 'Check body references', icon: 'PersonStanding', route: route('/previews/body'), working: 'Preparing the body models...',
    anchors: ['body_device', 'sam3_model', 'body_backend', 'body_score', 'body_refs'], about: 'Tells how many body references can be measured with the score picked.' },
  { id: 'regions', label: 'Preview region maps', icon: 'Layers', route: route('/previews/regions'), working: 'Preparing the face detector...',
    anchors: ['background_loss_weight', 'body_loss_weight', 'face_loss_weight', 'region_weights'], about: 'Draws the loss weights over the first pictures: brighter red counts more.' },
  { id: 'model', label: 'Download / verify model', icon: 'Download', route: route('/download/model'),
    working: 'Downloading / verifying... (the first download can be tens of GB)', anchors: ['model_path'], when: (d) => !usesFiles(d),
    about: 'Downloads the model, or checks that the folder is whole.' },
  { id: 'files', label: 'Download now', icon: 'Download', route: route('/download/files'), working: 'Downloading / checking the model files...',
    anchors: ['model_file_quant', 'transformer_file'], when: usesFiles,
    about: 'Training downloads the files on start anyway; this does it now (the cache keeps them for later runs).' }
]

export const helperById = (id: string): HelperDef | undefined => HELPERS.find((h) => h.id === id)

/**
 * The helpers that sit after the setting `itemId` in a card that shows `shown` (the ids of its settings, in order): a
 * helper goes after the first of its anchors that the card shows, so it is drawn once, and only in the card that has one.
 */
export function helpersAfter(itemId: string, shown: string[], draft: Draft): HelperDef[] {
  return HELPERS.filter((h) => {
    if (h.when && !h.when(draft)) return false
    const at = h.anchors.find((a) => shown.includes(a))
    return at === itemId
  })
}

/** The probe prompt a preset select sits after, by kind. */
export const PRESET_ANCHORS: Record<'face' | 'body', string> = { face: 'probe_face_prompt', body: 'probe_body_prompt' }

export function presetsAfter(itemId: string, shown: string[]): ('face' | 'body')[] {
  return (['face', 'body'] as const).filter((k) => PRESET_ANCHORS[k] === itemId && shown.includes(itemId))
}

// ---------------------------------------------------------------- what the server answers

export interface Picture {
  n: number
  caption: string
  has: boolean
}

export interface JobResult {
  /** Set when a newer job of the same kind replaced this one's pictures. */
  note?: string
  text: string
  pictures: Picture[]
  ok: boolean
}

export interface JobView {
  id: string
  kind: JobKind
  state: 'running' | 'done' | 'failed'
  progress: number
  text: string
  result?: JobResult
  error?: string
}

export const pictureUrl = (job: string, n: number): string => `${HELPERS_BASE}/jobs/${encodeURIComponent(job)}/picture/${n}`

export const isRunning = (j: JobView | undefined): boolean => j?.state === 'running'

/** What the line under a button says: the job's text while it runs, the error, or the result. */
export function jobLine(j: JobView): string {
  if (j.state === 'failed') return j.error ?? j.text
  if (j.state === 'done') return j.result?.text ?? j.text
  return j.text
}

/** The running job's share, in whole percent, or null while it has none. */
export function jobPercent(j: JobView): number | null {
  return j.state === 'running' && j.progress > 0 && j.progress < 1 ? Math.round(j.progress * 100) : null
}

/** The newest job of each kind, from the server's list (running first, then the newest ended). */
export function latestByKind(list: JobView[]): Partial<Record<JobKind, JobView>> {
  const out: Partial<Record<JobKind, JobView>> = {}
  for (const j of list) if (!(j.kind in out)) out[j.kind] = j
  return out
}

// ---------------------------------------------------------------- the store

export interface HelperState {
  jobs: Partial<Record<JobKind, JobView>>
  /** null until the server has said. */
  local: boolean | null
  /** The last refusal of a start, by kind (a setting that is not valid, a GPU in use, a token). */
  errors: Partial<Record<JobKind, string>>
  starting: Partial<Record<JobKind, true>>
}

const EMPTY: HelperState = { jobs: {}, local: null, errors: {}, starting: {} }

const GONE = 'The server no longer knows this check (it was restarted, or the result is older than 10 minutes). Run it again.'

class HelperStore {
  private state: HelperState = EMPTY
  private listeners = new Set<() => void>()
  private timer: ReturnType<typeof setTimeout> | null = null
  private loading: Promise<void> | null = null
  private loaded = false

  subscribe = (l: () => void): (() => void) => {
    this.listeners.add(l)
    this.poll() // (a card that opens while a job runs follows it again; the timer stops with the last card)
    return () => {
      this.listeners.delete(l)
      if (this.listeners.size === 0 && this.timer != null) {
        clearTimeout(this.timer)
        this.timer = null
      }
    }
  }

  getSnapshot = (): HelperState => this.state

  private set(next: Partial<HelperState>): void {
    this.state = { ...this.state, ...next }
    this.listeners.forEach((l) => l())
  }

  private putJob(job: JobView): void {
    this.set({ jobs: { ...this.state.jobs, [job.kind]: job } })
  }

  /** Read the server's jobs once (after a reload they are found again); running ones are followed. */
  ensureLoaded(): Promise<void> {
    if (this.loaded) return Promise.resolve()
    if (!this.loading) {
      this.loading = this.load().finally(() => {
        this.loading = null
      })
    }
    return this.loading
  }

  async load(): Promise<void> {
    try {
      const r = await getJson<{ jobs: JobView[]; local: boolean }>(`${HELPERS_BASE}/jobs`)
      this.loaded = true
      // (a start or a busy answer that came in while this was on its way is newer than the server's list: keep it)
      const jobs = { ...latestByKind(r.jobs), ...this.state.jobs }
      for (const [k, mine] of Object.entries(this.state.jobs) as [JobKind, JobView][]) if (r.jobs.some((s) => s.id === mine.id)) jobs[k] = r.jobs.find((s) => s.id === mine.id)!
      this.set({ jobs, local: r.local })
      this.poll()
    } catch {
      // the buttons stay as they are: a start answers for itself
    }
  }

  private poll(): void {
    if (this.timer != null || this.listeners.size === 0) return
    if (!Object.values(this.state.jobs).some(isRunning)) return
    this.timer = setTimeout(() => {
      this.timer = null
      void this.tick()
    }, POLL_MS)
  }

  private async tick(): Promise<void> {
    const running = Object.values(this.state.jobs).filter(isRunning) as JobView[]
    await Promise.all(running.map(async (j) => {
      try {
        const r = await getJson<{ job: JobView }>(`${HELPERS_BASE}/jobs/${encodeURIComponent(j.id)}`)
        if (this.state.jobs[j.kind]?.id === j.id) this.putJob(r.job)
      } catch (e) {
        if (e instanceof ApiError && e.status === 404 && this.state.jobs[j.kind]?.id === j.id) this.putJob({ ...j, state: 'failed', error: GONE, text: GONE })
      }
    }))
    this.poll()
  }

  /** The button: what waits in the draft is sent first, then the job starts on the draft's settings at this moment. */
  async start(id: JobKind): Promise<void> {
    const def = helperById(id)
    if (!def || this.state.starting[id] || isRunning(this.state.jobs[id])) return
    this.set({ starting: { ...this.state.starting, [id]: true }, errors: { ...this.state.errors, [id]: undefined } })
    try {
      const why = await readyToDownload()
      if (why) {
        this.fail(id, why)
        return
      }
      const r = await sendJson<{ job: JobView }>('POST', def.route, {})
      this.putJob(r.job)
      this.poll()
    } catch (e) {
      if (e instanceof ApiError && e.status === 409 && e.code === 'busy' && (e.body as { job?: JobView } | undefined)?.job) {
        const busy = (e.body as { job: JobView }).job
        this.putJob(busy)
        // (the previews and the scan share one slot, the two downloads another: say which check holds it)
        if (busy.kind !== id) this.fail(id, e.message)
        this.poll()
      } else {
        if (e instanceof ApiError && e.status === 403 && e.code === 'local_only') this.set({ local: false })
        this.fail(id, e instanceof Error ? e.message : 'The request failed.')
      }
    } finally {
      const { [id]: _gone, ...rest } = this.state.starting
      this.set({ starting: rest })
    }
  }

  private fail(id: JobKind, message: string): void {
    this.set({ errors: { ...this.state.errors, [id]: message } })
  }

  /** Clear a finished result from the page (the server keeps it its 10 minutes). */
  dismiss(id: JobKind): void {
    const j = this.state.jobs[id]
    if (!j || isRunning(j)) return
    const { [id]: _gone, ...rest } = this.state.jobs
    this.set({ jobs: rest })
  }

  /** For the tests. */
  reset(): void {
    if (this.timer != null) clearTimeout(this.timer)
    this.timer = null
    this.loaded = false
    this.loading = null
    this.state = EMPTY
    this.listeners.forEach((l) => l())
  }
}

export const helperStore = new HelperStore()
