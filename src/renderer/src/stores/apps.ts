import { toast } from 'sonner'
import { create } from 'zustand'
import type { HomeFilter } from '@shared/arrange'
import { appendLogLines } from '@shared/log'
import { refFor } from '@shared/requirements'
import type { SpaceWarning } from '@shared/space'
import type { ReopenOutcome } from '@shared/updateReopen'
import { updatable as updatableView } from '@shared/versions'
import type { AppView, JobState, SelfUpdate, RequirementRef, RequirementStatus, Settings, ThemeName } from '@shared/types'
import { errorMessage, invoke, on } from '../lib/api'
import { applyThemeClass, initialTheme } from '../lib/theme'

const LOG_LIMIT = 3000
/** As in the main process (LOG_SLACK in apps.ts there). */
const LOG_SLACK = 500
const FINISHED = new Set(['done', 'error', 'cancelled'])
/** How long Update all waits to hear about free space before it starts anyway. */
const SPACE_WAIT_MS = 2000
let initialized = false
/** The drives that the running Update all has warned about; null while none runs. */
let spaceWarned: Set<string> | null = null

export function isActive(job: JobState | null | undefined): job is JobState {
  return !!job && !FINISHED.has(job.phase)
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
  /** True while Update all works through the apps one at a time. */
  updatingAll: boolean

  init: () => Promise<void>
  refresh: () => Promise<void>
  checkRequirements: (reloadPath?: boolean) => Promise<void>
  select: (id: string | null) => void
  setHomeFilter: (filter: HomeFilter) => void
  dismissJob: (id: string) => void
  updateAll: () => Promise<void>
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

  init: async () => {
    // StrictMode runs effects twice in development; subscribe only once.
    if (initialized) return
    initialized = true
    on('apps:changed', (apps) => set({ apps }))
    on('apps:spaceWarning', warnSpace)
    on('apps:reopened', tellReopened)
    // A batch of lines (pip can print hundreds a second) is one store update.
    on('job:log', (lines) => set((s) => ({ logs: appendLogLines(s.logs, lines, LOG_LIMIT, LOG_SLACK) })))
    on('job:update', (job) => {
      const prev = get().jobs[job.appId]
      // A new job starts with a fresh log.
      if (!isActive(prev) && isActive(job)) set((s) => ({ logs: { ...s.logs, [job.appId]: [] } }))
      set((s) => ({ jobs: { ...s.jobs, [job.appId]: job } }))
      // An update that opens the app again says how it ended in one message of its own ('apps:reopened').
      if (!job.reopen && (isActive(prev) || !prev)) notify(job, get().apps.find((a) => a.app.id === job.appId)?.app.name ?? job.appId)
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
    if (get().updatingAll) return
    set({ updatingAll: true })
    // Each app is tried once, even if it fails and still shows an update.
    const tried = new Set<string>()
    let updated = 0
    let failed = 0
    try {
      spaceWarned = new Set()
      await warnBeforeUpdates(get().apps.filter((v) => updatable(v) && !isActive(get().jobs[v.app.id] ?? v.job)))
      // One at a time: several setup programs running at once tend to get in each other's way.
      for (;;) {
        const next = get().apps.find((v) => updatable(v) && !tried.has(v.app.id) && !isActive(get().jobs[v.app.id] ?? v.job))
        if (!next) break
        const id = next.app.id
        tried.add(id)
        get().dismissJob(id)
        try {
          await invoke('apps:update', id)
        } catch (e) {
          toast.error(`${next.app.name}: ${errorMessage(e)}`)
          failed++
          continue
        }
        const phase = await waitForJob(id)
        if (phase === 'done') updated++
        else failed++
        // Cancelling one update stops the rest too.
        if (phase === 'cancelled') break
      }
    } finally {
      spaceWarned = null
      set({ updatingAll: false })
    }
    if (failed) toast.warning(`Updated ${updated} of ${updated + failed} apps`)
    else if (updated > 1) toast.success(`Updated ${updated} apps`)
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
