import { toast } from 'sonner'
import { create } from 'zustand'
import type { HomeFilter } from '@shared/arrange'
import {
  batchSummary,
  INSTALL_BLOCKS_UPDATE_ALL,
  INSTALL_RUNNING,
  UPDATE_ALL_BLOCKS_INSTALL,
  type BatchItem,
  type BatchResult
} from '@shared/backupInstall'
import { appendLogLines } from '@shared/log'
import { refFor } from '@shared/requirements'
import type { PreviewAnswer, RestorePreview } from '@shared/settingsBackup'
import type { SpaceWarning } from '@shared/space'
import type { UpdateAllPlan, UpdateAllState, UpdateAllSummary } from '@shared/updateAll'
import type { ReopenOutcome } from '@shared/updateReopen'
import { updatable as updatableView } from '@shared/versions'
import type { AppView, JobState, SelfUpdate, RequirementRef, RequirementStatus, Settings, ThemeName } from '@shared/types'
import { errorMessage, invoke, on } from '../lib/api'
import { installBatch, type BatchProgress } from '../lib/installBatch'
import { runQueue, type QueueResult } from '../lib/queue'
import { applyThemeClass, initialTheme } from '../lib/theme'

const LOG_LIMIT = 3000
/** As in the main process (LOG_SLACK in apps.ts there). */
const LOG_SLACK = 500
const FINISHED = new Set(['done', 'error', 'cancelled'])
/** How long Update all waits to hear about free space before it starts anyway. */
const SPACE_WAIT_MS = 2000
/** How long a summary of Update all stays when it has lines to read but no warning. */
const SUMMARY_MS = 15_000
let initialized = false
/** The drives that the running Update all has warned about; null while none runs. */
let spaceWarned: Set<string> | null = null

export function isActive(job: JobState | null | undefined): job is JobState {
  return !!job && !FINISHED.has(job.phase)
}

/** Installing the apps of a backup, and its end until the dialog that shows it is closed. */
export interface BackupInstallState {
  backupId: string
  /** The preview the batch started from, then the new one made when it has ended. Null when that could not be made. */
  preview: RestorePreview | null
  running: boolean
  cancelling: boolean
  /** The apps of this batch, in the order they are installed. */
  items: { appId: string; name: string }[]
  progress: BatchProgress | null
  /** Those of the apps that were not tried are there from the start; the others come as they end. */
  results: BatchResult[]
}

interface AppsState {
  apps: AppView[]
  loaded: boolean
  refreshing: boolean
  /** Latest job state per app, kept after a failure until dismissed. */
  jobs: Record<string, JobState>
  logs: Record<string, string[]>
  requirements: RequirementStatus[]
  settings: Settings | null
  selectedId: string | null
  /** The home page's filter chip. Kept here so it is still set after a visit to an app's page. */
  homeFilter: HomeFilter
  /** The prerequisite whose install guide is open, as the app asks for it (a minimum Python version, say). */
  guide: RequirementRef | null
  /** The theme in use; settings.theme stays unset until the first-launch choice. */
  theme: ThemeName
  /** A newer launcher release to offer, and the install progress (null before it starts, -1 on failure). */
  selfUpdate: SelfUpdate | null
  selfProgress: number | null
  /** True while Update all works through the apps one at a time, here or in the main process (batchRunning). */
  updatingAll: boolean
  batchRunning: boolean
  /** Update all looks at which apps are open. */
  checkingAll: boolean
  /** The question of Update all, while its dialog is open. */
  updateAllPlan: UpdateAllPlan | null
  /** Kept here, not in the dialog: closing that does not end the installs. */
  backupInstall: BackupInstallState | null

  init: () => Promise<void>
  refresh: () => Promise<void>
  checkRequirements: (reloadPath?: boolean) => Promise<void>
  select: (id: string | null) => void
  setHomeFilter: (filter: HomeFilter) => void
  dismissJob: (id: string) => void
  updateAll: () => Promise<void>
  /** Opens a backup file. While its apps are being installed, or their end was not seen yet, gives that one's preview. */
  openBackup: () => Promise<PreviewAnswer>
  /** Installs `items` one after the other (see batchPlan). Refused, in words, while Update all runs. */
  installFromBackup: (preview: RestorePreview, items: BatchItem[], left: BatchResult[]) => Promise<void>
  /** Cancels the app being installed and leaves the rest. */
  cancelBackupInstall: () => void
  /** The restore dialog was closed. */
  closeBackup: (backupId: string) => void
  /** Which drives are short of space for installing these apps, asked once for all of them. It only warns. */
  batchSpace: (appIds: string[]) => Promise<SpaceWarning[]>
  updateSettings: (patch: Partial<Settings>) => Promise<void>
  setTheme: (theme: ThemeName) => Promise<void>
}

const ACTION_DONE: Record<JobState['action'], string> = {
  install: 'installed',
  update: 'updated',
  repair: 'repaired',
  'install-version': 'switched version',
  uninstall: 'removed'
}

/** Update all looks, asks or works, here or in the main process: no install from a backup may start beside it. */
export const updateAllBusy = (s: Pick<AppsState, 'updatingAll' | 'batchRunning' | 'checkingAll' | 'updateAllPlan'>): boolean =>
  s.updatingAll || s.batchRunning || s.checkingAll || s.updateAllPlan !== null

export const useApps = create<AppsState>((set, get) => ({
  apps: [],
  loaded: false,
  refreshing: false,
  jobs: {},
  logs: {},
  requirements: [],
  settings: null,
  selectedId: null,
  homeFilter: 'all',
  guide: null,
  theme: initialTheme,
  selfUpdate: null,
  selfProgress: null,
  updatingAll: false,
  batchRunning: false,
  checkingAll: false,
  updateAllPlan: null,
  backupInstall: null,

  init: async () => {
    // StrictMode runs effects twice in development; subscribe only once.
    if (initialized) return
    initialized = true
    on('apps:changed', (apps) => set({ apps }))
    on('apps:spaceWarning', warnSpace)
    on('apps:reopened', tellReopened)
    on('apps:updateAllState', takeUpdateAll)
    // A batch of lines (pip can print hundreds a second) is one store update.
    on('job:log', (lines) => set((s) => ({ logs: appendLogLines(s.logs, lines, LOG_LIMIT, LOG_SLACK) })))
    on('job:update', (job) => {
      const prev = get().jobs[job.appId]
      // A new job starts with a fresh log.
      if (!isActive(prev) && isActive(job)) set((s) => ({ logs: { ...s.logs, [job.appId]: [] } }))
      set((s) => ({ jobs: { ...s.jobs, [job.appId]: job } }))
      // An update that opens the app again says how it ended in one message of its own ('apps:reopened'), and the jobs of
      // an Update all in the main process have one for all of them ('apps:updateAllState').
      if (!job.reopen && !job.batch && (isActive(prev) || !prev)) notify(job, get().apps.find((a) => a.app.id === job.appId)?.app.name ?? job.appId)
      // Something has to be installed by hand: walk them through it.
      if (job.phase === 'error' && job.missing?.length) {
        set({ guide: refFor(get().apps.find((a) => a.app.id === job.appId)?.app.requirements, job.missing[0]) })
        void get().checkRequirements()
      }
      // A prerequisite may have just been installed.
      if (job.phase === 'done') void get().checkRequirements()
      if (job.phase === 'done' || job.phase === 'cancelled') {
        setTimeout(() => {
          if (get().jobs[job.appId] === job) get().dismissJob(job.appId)
        }, 2500)
      }
    })
    const [apps, settings] = await Promise.all([invoke('apps:list'), invoke('settings:get')])
    set({ apps, settings, loaded: true })
    on('self:progress', (f) => set({ selfProgress: f }))
    if (settings.checkUpdatesOnStart) {
      void invoke('self:check').then((u) => {
        if (u && u.tag !== get().settings?.skippedUpdate) set({ selfUpdate: u })
      })
    }
    void get().checkRequirements()
    // One that runs since before a reload of this page, or that ended while it was away.
    void invoke('apps:updateAllState')
      .then(takeUpdateAll)
      .catch(() => undefined)
    // The launcher ended last time while an app was closed for its update.
    void invoke('apps:reopenMissed')
      .then((outcomes) => outcomes.forEach(tellReopened))
      .catch(() => undefined)
  },

  refresh: async () => {
    set({ refreshing: true })
    try {
      set({ apps: await invoke('apps:refresh') })
      // A manual check also offers a newer launcher, even one that was skipped before.
      const u = await invoke('self:check', true)
      if (u) set({ selfUpdate: u })
    } catch (e) {
      toast.error(errorMessage(e))
    } finally {
      set({ refreshing: false })
    }
    void get().checkRequirements()
  },

  checkRequirements: async (reloadPath) => {
    // Called without waiting from several places; a failed check keeps the last answer instead of an unhandled error.
    try {
      set({ requirements: await invoke('requirements:check', reloadPath) })
    } catch (e) {
      console.warn('Requirement check failed:', errorMessage(e))
    }
  },

  select: (id) => {
    set({ selectedId: id })
    // Opening an app's page is what makes it no longer new; the main process sends the views again.
    if (id) void invoke('apps:markSeen', id).catch(() => undefined)
  },

  setHomeFilter: (homeFilter) => set({ homeFilter }),

  dismissJob: (id) =>
    set((s) => {
      const jobs = { ...s.jobs }
      delete jobs[id]
      return { jobs }
    }),

  updateAll: async () => {
    if (get().updatingAll || get().batchRunning || get().checkingAll) return
    if (get().backupInstall?.running) {
      toast.warning(INSTALL_BLOCKS_UPDATE_ALL)
      return
    }
    set({ checkingAll: true })
    let plan: UpdateAllPlan
    try {
      plan = await invoke('apps:updateAllInfo')
    } catch (e) {
      toast.error(errorMessage(e))
      return
    } finally {
      set({ checkingAll: false })
    }
    // An app is open: the dialog asks, and the main process does the work.
    if (plan.dialog) {
      set({ updateAllPlan: plan })
      return
    }
    set({ updatingAll: true })
    let results: QueueResult[]
    try {
      spaceWarned = new Set()
      await warnBeforeUpdates(get().apps.filter((v) => updatable(v) && !isActive(get().jobs[v.app.id] ?? v.job)))
      results = await runQueue({
        next: (tried) => {
          const view = get().apps.find((v) => updatable(v) && !tried.has(v.app.id) && !isActive(get().jobs[v.app.id] ?? v.job))
          return view ? { id: view.app.id, name: view.app.name } : null
        },
        start: (id) => {
          get().dismissJob(id)
          return invoke('apps:update', id)
        },
        wait: waitForJob,
        onResult: (r) => {
          if (r.end === 'refused') toast.error(`${r.name}: ${errorMessage(r.error)}`)
        }
      })
    } finally {
      spaceWarned = null
      set({ updatingAll: false })
    }
    const updated = results.filter((r) => r.end === 'done').length
    const failed = results.length - updated
    if (failed) toast.warning(`Updated ${updated} of ${results.length} ${results.length === 1 ? 'app' : 'apps'}`)
    else if (updated > 1) toast.success(`Updated ${updated} apps`)
  },

  openBackup: async () => {
    const batch = get().backupInstall
    if (batch) {
      if (batch.running && batch.preview) return { ok: true, preview: batch.preview }
      const preview = await invoke('settingsBackup:again', batch.backupId).catch(() => null)
      if (preview) {
        set({ backupInstall: { ...batch, preview } })
        return { ok: true, preview }
      }
      set({ backupInstall: null })
    }
    return invoke('settingsBackup:open')
  },

  installFromBackup: async (preview, items, left) => {
    const refusal = get().backupInstall?.running ? INSTALL_RUNNING : updateAllBusy(get()) ? UPDATE_ALL_BLOCKS_INSTALL : null
    if (refusal) {
      toast.warning(refusal)
      return
    }
    if (!items.length) return
    const { backupId } = preview
    // Set before anything waits, so that Update all can't start beside it.
    const queued = items.map(({ appId, name }) => ({ appId, name }))
    set({ backupInstall: { backupId, preview, running: true, cancelling: false, items: queued, progress: null, results: left } })
    const patch = (change: (batch: BackupInstallState) => Partial<BackupInstallState>): void =>
      set((s) => (s.backupInstall ? { backupInstall: { ...s.backupInstall, ...change(s.backupInstall) } } : {}))
    try {
      await installBatch(items, {
        views: async () => {
          const apps = await invoke('apps:list')
          set({ apps })
          return apps
        },
        job: (id) => get().jobs[id],
        dismissJob: (id) => get().dismissJob(id),
        defaultDir: (id) => invoke('apps:defaultDir', id),
        install: (id, opts) => invoke('apps:install', id, opts),
        installVersion: (id, tag) => invoke('apps:installVersion', id, tag),
        hold: (id) => invoke('apps:setHold', id, true),
        cancel: (id) => invoke('apps:cancel', id),
        wait: waitForJob,
        cancelled: () => get().backupInstall?.cancelling === true,
        onStep: (progress) => patch(() => ({ progress })),
        onResult: (result) => patch((b) => ({ progress: null, results: [...b.results, result] }))
      })
    } finally {
      // The apps just installed can be restored in a new preview; the old confirm id stays as it was.
      const next = await invoke('settingsBackup:again', backupId).catch(() => null)
      patch(() => ({ preview: next, running: false, cancelling: false, progress: null }))
      toast.info(batchSummary(get().backupInstall?.results ?? []).headline)
    }
  },

  cancelBackupInstall: () => {
    const batch = get().backupInstall
    if (!batch?.running) return
    set({ backupInstall: { ...batch, cancelling: true } })
    // Between two jobs there is none to cancel: the queue sees the flag.
    if (batch.progress) void invoke('apps:cancel', batch.progress.appId).catch(() => undefined)
  },

  closeBackup: (backupId) => {
    const batch = get().backupInstall
    if (batch?.running && batch.backupId === backupId) return
    if (batch?.backupId === backupId) set({ backupInstall: null })
    void invoke('settingsBackup:close', backupId).catch(() => undefined)
  },

  batchSpace: async (appIds) => {
    try {
      const items = await Promise.all(appIds.map(async (appId) => ({ appId, dir: await invoke('apps:defaultDir', appId) })))
      return items.length ? await invoke('apps:space', items) : []
    } catch (e) {
      console.warn('Free space not checked:', errorMessage(e))
      return []
    }
  },

  updateSettings: async (patch) => {
    set({ settings: await invoke('settings:update', patch) })
  },

  setTheme: async (theme) => {
    applyThemeClass(theme)
    // Chosen for this session also when it can't be saved: the first-start question would otherwise never close.
    set((s) => ({ theme, settings: s.settings ? { ...s.settings, theme } : s.settings }))
    await get().updateSettings({ theme })
  }
}))

/** Installed, set up, behind its latest release and not held: what Update all updates. */
export function updatable(view: AppView): boolean {
  return updatableView(view)
}

/** One toast per drive: the drive's id keeps a later warning from stacking on an earlier one. */
function warnSpace(warnings: SpaceWarning[]): void {
  for (const w of warnings) {
    if (spaceWarned?.has(w.drive)) continue
    spaceWarned?.add(w.drive)
    toast.warning(w.text, { id: `space-${w.drive}` })
  }
}

/** Warns once for all of Update all. A slow or failed check does not hold the updates up. */
async function warnBeforeUpdates(views: AppView[]): Promise<void> {
  if (!views.length) return
  let timer: ReturnType<typeof setTimeout> | undefined
  try {
    const warnings = await Promise.race([
      invoke(
        'apps:space',
        views.map((v) => ({ appId: v.app.id }))
      ),
      new Promise<SpaceWarning[]>((resolve) => (timer = setTimeout(() => resolve([]), SPACE_WAIT_MS)))
    ])
    warnSpace(warnings)
  } catch (e) {
    console.warn('Free space not checked:', errorMessage(e))
  } finally {
    clearTimeout(timer)
  }
}

/** Resolves with the final phase once the app's job ends. */
function waitForJob(id: string): Promise<JobState['phase']> {
  return new Promise((resolve) => {
    let seen = false
    const check = (s: AppsState): boolean => {
      const job = s.jobs[id]
      if (job && FINISHED.has(job.phase)) return finish(job.phase)
      if (job) seen = true
      // Finished jobs are dismissed after a moment; gone after being seen means it ended well.
      else if (seen) return finish('done')
      return false
    }
    const finish = (phase: JobState['phase']): true => {
      unsubscribe?.()
      resolve(phase)
      return true
    }
    let unsubscribe: (() => void) | undefined
    if (!check(useApps.getState())) unsubscribe = useApps.subscribe(check)
  })
}

/** A warning stays until it is dismissed: it may say that an app was closed and does not run. */
function tellReopened(o: ReopenOutcome): void {
  if (o.level === 'warning') toast.warning(o.text, { duration: Infinity, closeButton: true })
  else toast[o.level](o.text)
}

let updateAllSeq = -1
/** The summaries this page has shown. */
const summariesTold = new Set<string>()

function takeUpdateAll(state: UpdateAllState): void {
  // The answer to init's question may come after a newer event.
  if (state.seq < updateAllSeq) return
  updateAllSeq = state.seq
  useApps.setState({ batchRunning: state.running })
  state.summaries.forEach(tellUpdateAll)
}

/**
 * The one message of an Update all in the main process. That keeps it until it is told that the message was closed here, so
 * a page that is loaded again shows it again.
 */
function tellUpdateAll(s: UpdateAllSummary): void {
  if (summariesTold.has(s.id)) return
  summariesTold.add(s.id)
  const seen = (closed: boolean): void => void invoke('apps:updateAllSeen', s.id, closed).catch(() => undefined)
  const gone = (): void => seen(true)
  toast[s.level](s.title, {
    id: s.id,
    description: s.lines.join('\n') || undefined,
    classNames: { description: 'max-h-60 overflow-y-auto whitespace-pre-line' },
    closeButton: true,
    // A warning may say that an app was closed and does not run. (The time of the others stands still while nobody can see the page.)
    duration: s.level === 'warning' ? Infinity : s.lines.length ? SUMMARY_MS : undefined,
    onDismiss: gone,
    onAutoClose: gone
  })
  whenVisible(() => seen(false))
}

/** Now, or as soon as the page can be seen (the launcher may be in the tray). */
function whenVisible(then: () => void): void {
  if (document.visibilityState !== 'hidden') return then()
  const look = (): void => {
    if (document.visibilityState === 'hidden') return
    document.removeEventListener('visibilitychange', look)
    then()
  }
  document.addEventListener('visibilitychange', look)
}

function notify(job: JobState, name: string): void {
  if (job.phase === 'done') toast.success(`${name} ${ACTION_DONE[job.action]}`)
  else if (job.phase === 'error') toast.error(`${name}: ${job.error ?? 'failed'}`)
}

/** Runs an IPC action and shows its error as a toast. */
export async function act(fn: () => Promise<unknown>): Promise<void> {
  try {
    await fn()
  } catch (e) {
    toast.error(errorMessage(e))
  }
}

/** Opens a web page in the browser. When Windows can't, the address is shown, so it can still be typed in. */
export function openLink(url: string): void {
  void invoke('shell:openExternal', url).catch(() => toast.error(`Couldn't open the link in your browser: ${url}`))
}
