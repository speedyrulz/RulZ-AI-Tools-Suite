import { create } from 'zustand'
import type { AdventureJob } from '@shared/adventure'
import { isRefused } from '../lib/autosave'
import { sameFolder } from '../lib/guidedPlan'
import { isRunning, newlyFinished } from '../lib/jobs'
import { isGuided, keepsAwake, onAdventureStarted, statusOf, worthTelling, type WatchJob, type Watched } from '../lib/jobWatch'
import { link } from '../lib/remote'
import { isChapterCheckJob } from './chapterCheck'
import { useJobs } from './jobs'
import { linkedComputerId, useLink } from './link'
import { useProject } from './project'

// One list of the jobs of every kind, for alerts, keeping the phone awake and quick reconnecting. It listens to the
// connection itself: the screens' stores forget jobs when an adventure or project is left.

/** How long a chain may take to start its next job before the ended one is told after all. */
export const CHAIN_WAIT_MS = 15_000
/** Ended jobs kept so that none is told twice. */
const KEEP_ENDED = 200

export interface JobEnd {
  watched: Watched
  /** reopened: told when its project is opened again (a message in the app). */
  how: 'live' | 'reopened'
  /** A Guided job whose project is not open: the screens show nothing of it now. */
  away: boolean
}

/** Returns false when the owner was not told, for an away job: it is then told when its project is opened again. */
let tell: (end: JobEnd) => boolean = () => true
export function onJobEnd(fn: typeof tell): void {
  tell = fn
}

interface JobWatchStore {
  jobs: Record<string, Watched>
  /** The folder of the project that is open on the computer, or null. */
  openFolder: string | null
  /** Starts listening (once). */
  init: () => void
  /** After a reconnect: what became of the adventure jobs that ran. */
  catchUp: () => Promise<void>
  /**
   * After a reconnect, once the open project was opened again: what became of the writing and Guided jobs that ran.
   * Not sooner: the computer sees a new phone in every connection, and refuses it a job of a project it has not opened.
   */
  catchUpProject: () => Promise<void>
  /** What became of the Guided jobs of the open project. The computer lists them only while it has the project open. */
  checkGuided: () => Promise<void>
}

/** Whether a job runs that the phone should stay awake for. */
export function watchBusy(): boolean {
  const { jobs, openFolder } = useJobWatch.getState()
  const computer = linkedComputerId()
  return Object.values(jobs).some((w) => keepsAwake(w, computer, openFolder))
}

const inFolder = (w: WatchJob, folder: string): boolean => 'folder' in w.job && sameFolder(w.job.folder, folder)

const folderNow = (): string | null => {
  const { state, fromCopy } = useProject.getState()
  return state && !fromCopy ? state.folder : null
}

export const useJobWatch = create<JobWatchStore>((set, get) => {
  let wired = false
  /** Chains waiting for their next job. */
  const chains = new Map<string, ReturnType<typeof setTimeout>>()
  /** Ends of away jobs that nobody was told of. */
  let unsaid: Watched[] = []

  const put = (w: Watched): void => {
    // Of an ended writing job only its end matters here; its texts can be long, and useJobs has them while they are needed.
    const kept: Watched = w.kind === 'writing' && w.status !== 'running' ? { ...w, job: { ...w.job, result: null, partial: '' } } : w
    const jobs = { ...get().jobs, [w.job.id]: kept }
    const ended = Object.values(jobs).filter((x) => x.status !== 'running' && !x.held)
    for (let i = 0; i < ended.length - KEEP_ENDED; i++) delete jobs[ended[i].job.id]
    set({ jobs })
  }
  const forget = (ids: string[]): void => {
    if (!ids.some((id) => get().jobs[id])) return
    const jobs = { ...get().jobs }
    for (const id of ids) {
      clearTimeout(chains.get(id))
      chains.delete(id)
      delete jobs[id]
    }
    set({ jobs })
  }

  const away = (w: Watched): boolean => {
    const open = get().openFolder
    return isGuided(w) && !(open && inFolder(w, open))
  }
  const say = (w: Watched): void => {
    const gone = away(w)
    const how = w.left && !gone ? 'reopened' : 'live'
    if (!tell({ watched: w, how, away: gone }) && gone) unsaid.push(w)
  }

  const release = (id: string): void => {
    clearTimeout(chains.get(id))
    chains.delete(id)
    const w = get().jobs[id]
    if (w?.held) put({ ...w, held: false })
  }

  /** Waits for a chain's next job. Without a connection nothing can be heard of it, so the wait goes on. */
  const awaitNext = (id: string): void => {
    chains.set(
      id,
      setTimeout(() => {
        if (!link.connected) return awaitNext(id)
        const held = get().jobs[id]
        release(id)
        if (held) say(held)
      }, CHAIN_WAIT_MS)
    )
  }

  /** A job ended: told now, held for the rest of its chain, or left to the job it runs inside. */
  const ended = (w: Watched): void => {
    if (!worthTelling(w)) return
    if (w.kind === 'scene' && w.status === 'done' && w.job.kind === 'continuity') {
      // Run by a later scene's job before its own work: that job is the one to tell of.
      const outer = Object.values(get().jobs).some(
        (x) => x.kind === 'scene' && x.job.id !== w.job.id && x.status === 'running' && !x.unsure && sameFolder(x.job.folder, w.job.folder) && x.job.startedAt <= w.job.startedAt
      )
      if (outer) return
      if (w.job.then) {
        // The next job was heard of first (after a reconnect): it says the word for both.
        const { then, folder, startedAt } = w.job
        const next = Object.values(get().jobs).some(
          (x) => x.kind === 'scene' && x.job.id !== w.job.id && x.job.sceneId === then.sceneId && sameFolder(x.job.folder, folder) && x.job.startedAt >= startedAt
        )
        if (next) return
        put({ ...w, held: true })
        awaitNext(w.job.id)
        return
      }
    }
    say(w)
  }

  /** The next job of a chain arrived: the one before it says nothing. */
  const follow = (next: WatchJob): void => {
    if (next.kind !== 'scene') return
    for (const id of [...chains.keys()]) {
      const w = get().jobs[id]
      if (w?.kind === 'scene' && id !== next.job.id && w.job.then?.sceneId === next.job.sceneId && sameFolder(w.job.folder, next.job.folder)) release(id)
    }
  }

  /** What the computer says about a job now. */
  const observe = (next: WatchJob): void => {
    const old = get().jobs[next.job.id]
    if (!old) follow(next)
    // An ended job stays ended: an older snapshot (the answer to a start, a listing) must not make it run again.
    if (old && old.status !== 'running') return
    const silent = !!old?.silent || (next.kind === 'writing' && isChapterCheckJob(next.job.id))
    const w = {
      ...next,
      computer: old?.computer ?? linkedComputerId(),
      status: statusOf(next),
      own: old?.own ?? false,
      silent,
      unsure: false,
      left: old?.left ?? false,
      held: false
    } as Watched
    // Heard of in its open project again.
    if (w.status === 'running' && !away(w)) w.left = false
    put(w)
    if (w.status !== 'running') ended(w)
  }

  /** The computer no longer knows a job that ran. */
  const gone = (id: string): void => {
    const w = get().jobs[id]
    if (w?.status !== 'running') return
    const next: Watched = { ...w, status: 'gone', unsure: false }
    put(next)
    ended(next)
  }
  const unsure = (ids: string[]): void => {
    for (const id of ids) {
      const w = get().jobs[id]
      if (w?.status === 'running') put({ ...w, unsure: true })
    }
  }

  const running = (): Watched[] => Object.values(get().jobs).filter((w) => w.status === 'running' && w.computer === linkedComputerId())

  /** The adventure store says which jobs this phone started (also one whose end arrived before the answer). */
  const startedHere = (job: AdventureJob): void => {
    const old = get().jobs[job.id]
    if (old?.own) return
    if (!old) observe({ kind: 'adventure', job })
    const own = { ...get().jobs[job.id], own: true }
    put(own)
    if (own.status !== 'running') ended(own)
  }

  /** Lists jobs and settles the ones that were running. `all`: the whole list is also looked at for new ones. */
  const settle = async (ids: string[], list: () => Promise<WatchJob[]>): Promise<void> => {
    const computer = linkedComputerId()
    let listed: WatchJob[]
    try {
      listed = await list()
    } catch (e) {
      // No answer: the next connection asks again.
      if (isRefused(e) && linkedComputerId() === computer) unsure(ids)
      return
    }
    if (linkedComputerId() !== computer) return
    // The ones that ran first: a chain's next job must find the one before it ended.
    for (const id of ids) {
      const found = listed.find((l) => l.job.id === id)
      if (found) observe(found)
      else gone(id)
    }
    for (const l of listed) {
      if (ids.includes(l.job.id)) continue
      const follows = l.kind === 'scene' && [...chains.keys()].some((id) => {
        const w = get().jobs[id]
        return w?.kind === 'scene' && w.job.then?.sceneId === l.job.sceneId && l.job.startedAt >= w.job.startedAt
      })
      if (follows || statusOf(l) === 'running') observe(l)
    }
  }

  const openChanged = (): void => {
    const open = folderNow()
    const before = get().openFolder
    if (open === before) return
    const jobs = { ...get().jobs }
    for (const w of Object.values(jobs)) {
      if (before && isGuided(w) && w.status === 'running' && inFolder(w, before)) jobs[w.job.id] = { ...w, left: true }
    }
    set({ openFolder: open, jobs })
    if (!open) return
    const waiting = unsaid.filter((w) => inFolder(w, open))
    unsaid = unsaid.filter((w) => !waiting.includes(w))
    for (const w of waiting) tell({ watched: w, how: 'reopened', away: false })
    if (link.connected && Object.values(jobs).some((w) => w.left)) void get().checkGuided()
  }

  return {
    jobs: {},
    openFolder: null,

    init: () => {
      if (wired) return
      wired = true
      set({ openFolder: folderNow() })
      onAdventureStarted(startedHere)
      link.on('adventure:job', (job) => observe({ kind: 'adventure', job }))
      link.on('guided:job', (job) => observe({ kind: 'assist', job }))
      link.on('guided:planJob', (job) => observe({ kind: 'plan', job }))
      link.on('guided:sceneJob', (job) => observe({ kind: 'scene', job }))
      // Writing jobs come from their own store, which hears every event and listing whatever is on screen.
      useJobs.subscribe((s, prev) => {
        if (s.removedAt !== prev.removedAt) forget(Object.keys(s.removedAt).filter((id) => s.removedAt[id] !== prev.removedAt[id] && get().jobs[id]?.status === 'running'))
        if (s.jobs === prev.jobs) return
        // Ran, and a listing no longer has it (one dismissed here was forgotten just above).
        for (const job of Object.values(prev.jobs)) if (isRunning(job) && !s.jobs[job.id]) gone(job.id)
        for (const job of newlyFinished(prev.jobs, s.jobs)) observe({ kind: 'writing', job })
        for (const job of Object.values(s.jobs)) if (job !== prev.jobs[job.id] && isRunning(job)) observe({ kind: 'writing', job })
      })
      useProject.subscribe(openChanged)
      useLink.subscribe((s, prev) => {
        if (s.currentId === prev.currentId) return
        // Another computer: nothing of the old one is waited for.
        forget(Object.values(get().jobs).filter((w) => w.status === 'running' || w.held).map((w) => w.job.id))
        unsaid = []
      })
      link.onState((s) => {
        if (s.kind === 'connected') void get().catchUp()
      })
    },

    catchUp: async () => {
      if (!link.connected) return
      const jobs = running()
      const asked: Promise<void>[] = []
      const adventures = new Set(jobs.flatMap((w) => (w.kind === 'adventure' ? [w.job.adventureId] : [])))
      for (const id of adventures) {
        const ids = jobs.filter((w) => w.kind === 'adventure' && w.job.adventureId === id).map((w) => w.job.id)
        asked.push(settle(ids, async () => (await link.invoke('adventure:jobs', id)).map((job) => ({ kind: 'adventure', job }))))
      }
      await Promise.all(asked)
    },

    catchUpProject: async () => {
      if (!link.connected) return
      const writing = running()
        .filter((w) => w.kind === 'writing')
        .map((w) =>
          settle([w.job.id], async () => {
            const job = await link.invoke('writing:job', w.job.id)
            return job ? [{ kind: 'writing', job }] : []
          })
        )
      await Promise.all([...writing, get().checkGuided()])
    },

    checkGuided: async () => {
      openChanged()
      const folder = get().openFolder
      if (!folder || !link.connected) return
      const jobs = running().filter((w) => isGuided(w) && inFolder(w, folder))
      const ids = (kind: WatchJob['kind']): string[] => jobs.filter((w) => w.kind === kind).map((w) => w.job.id)
      const asked: Promise<void>[] = []
      if (ids('plan').length) asked.push(settle(ids('plan'), async () => (await link.invoke('guided:planJobs', folder)).map((job) => ({ kind: 'plan', job }))))
      // Also for a chain whose next job may have started unheard.
      const chained = [...chains.keys()].some((id) => {
        const w = get().jobs[id]
        return w?.kind === 'scene' && inFolder(w, folder)
      })
      if (ids('scene').length || chained) asked.push(settle(ids('scene'), async () => (await link.invoke('guided:sceneJobs', folder)).map((job) => ({ kind: 'scene', job }))))
      if (ids('assist').length) asked.push(settle(ids('assist'), async () => (await link.invoke('guided:jobs', folder)).map((job) => ({ kind: 'assist', job }))))
      await Promise.all(asked)
    }
  }
})
