import { toast } from 'sonner'
import { create } from 'zustand'
import type { WritingJob } from '@shared/phone'
import { findChapter, findScene } from '@shared/novelOutline'
import {
  advance,
  findAdoptable,
  findingsKey,
  isActive,
  jobState,
  newRun,
  pruneStored,
  sceneDecision,
  storeFindings,
  summary,
  type ChapterRun,
  type SceneOutcome,
  type StoredChecks
} from '../lib/chapterCheck'
import { isDirty } from '../lib/autosave'
import { errorMessage } from '../lib/format'
import { loadPref, onResume, savePref } from '../lib/native'
import { scenePath } from '../lib/outlineOps'
import { link } from '../lib/remote'
import { cardRequest } from '../lib/runs'
import { hasDraftFor, useScene } from './editor'
import { useJobs } from './jobs'
import { linkedComputerId } from './link'
import { useProject } from './project'

// The chapter check: the scene check run on every scene of a chapter, one at a time, resumable. The run is kept in
// Preferences and matched with the jobs the computer holds after a restart or a reconnect. The findings stay on the
// phone per scene and text hash, because the computer drops old jobs. The pure rules are in lib/chapterCheck.ts.

const RUN_KEY = 'chapterCheckRun'
/** Version 2: keyed by computer and folder. Entries of the first version (folder only) are ignored. */
const FINDINGS_KEY = 'chapterCheckFindings2'

/** How long to wait before asking again after a failed listing, and how often to ask while waiting on a job. */
export const chapterTiming = { retryMs: 2000, pollMs: 60_000 }
const MAX_MISSES = 3

interface ChapterCheckStore {
  run: ChapterRun | null
  /** folder -> scene id -> findings for the text with the stored hash. */
  findings: StoredChecks
  loaded: boolean
  /** Loads the saved run and findings, and resumes the run when it can. Call once at start (App.tsx). */
  init: () => Promise<void>
  /** Starts a check of the chapter's scenes. Resolves true when it started. */
  start: (chapterId: string) => Promise<boolean>
  /** Goes on after a pause (a busy computer, another computer, a closed project). */
  resume: () => void
  /** Cancels the rest. Aborts only the job this run started. */
  stop: () => Promise<void>
  /** Removes the finished or stopped run from the screen. */
  clearRun: () => void
}

/**
 * Lets the app say the summary as a phone notification when it is in the background. Resolves 'sent' when the
 * notification was posted, 'foreground' when the app is open (a toast does it), 'failed' when posting it failed.
 */
type SummarySink = (s: { title: string; body: string }) => Promise<'sent' | 'foreground' | 'failed'>
let sink: SummarySink | null = null
/** A summary whose notification failed while the app was in the background: toasted when the app is back. */
let pendingSummary: { title: string; body: string } | null = null
/** Counts the times the app came back to the foreground. */
let resumes = 0
/** Failed listings in a row (while connected). */
let misses = 0
export function setChapterSummarySink(fn: SummarySink | null): void {
  sink = fn
}

/** Bumped by every new loop and by Stop: an older loop sees that and leaves without touching anything. */
let generation = 0
let aliveGen: number | null = null
let wired = false
/** The scene whose job is being started (the answer to writing:run is not in yet). */
let starting: { folder: string; sceneId: string; gen: number } | null = null
const waiters = new Set<() => void>()
const wakeAll = (): void => {
  for (const w of [...waiters]) w()
}
/** Resolves on the next change of the jobs or when woken (a reconnect, Stop); 'timeout' after `ms` when given. */
function sleepUntilChange(ms?: number): Promise<'change' | 'timeout'> {
  return new Promise((resolve) => {
    let unsub = (): void => undefined
    let timer: ReturnType<typeof setTimeout> | undefined
    const end = (why: 'change' | 'timeout'): void => {
      unsub()
      waiters.delete(done)
      if (timer) clearTimeout(timer)
      resolve(why)
    }
    const done = (): void => end('change')
    unsub = useJobs.subscribe(done)
    waiters.add(done)
    if (ms !== undefined) timer = setTimeout(() => end('timeout'), ms)
  })
}

/**
 * Jobs this run started itself: alerts.ts leaves them out (one summary comes at the end of the run). A job the run
 * only found on the computer is somebody else's and notifies as usual.
 */
export function isChapterCheckJob(jobId: string): boolean {
  const run = useChapterCheck.getState().run
  if (!isActive(run)) return false
  if (run.jobId === jobId && run.ownsJob) return true
  const job = useJobs.getState().jobs[jobId]
  if (starting && starting.gen === generation && job && job.folder === starting.folder && job.request.action === 'checkScene' && job.request.sceneId === starting.sceneId) return true
  return Object.values(run.outcomes).some((o) => o.kind === 'checked' && o.jobId === jobId)
}

export const useChapterCheck = create<ChapterCheckStore>((set, get) => {
  const persistRun = (run: ChapterRun | null): void => void savePref(RUN_KEY, run)
  const commit = (run: ChapterRun): void => {
    set({ run })
    persistRun(run)
  }
  const current = (gen: number): ChapterRun | null => {
    const run = get().run
    return gen === generation && run && run.status === 'running' ? run : null
  }
  const pause = (run: ChapterRun, reason: string): void => commit({ ...run, status: 'paused', reason })

  // (A project open from the phone's copy only is not open on the computer, which would refuse every scene.)
  const ready = (run: ChapterRun): boolean =>
    link.connected && linkedComputerId() === run.computerId && useProject.getState().state?.folder === run.folder && !useProject.getState().fromCopy

  const finish = (run: ChapterRun): void => {
    const done: ChapterRun = { ...run, status: 'finished', jobId: null, jobHash: null, ownsJob: false, reason: '' }
    commit(done)
    announce(done)
  }
  const announce = (run: ChapterRun): void => {
    const s = summary(run, useProject.getState().state?.project.title)
    const say = (): void => void toast.success(`${s.title}. ${s.body}`)
    if (!sink) return say()
    const mark = resumes
    // A failed delivery is toasted at once when the app came back meanwhile and is still open; else when it next does.
    const shown = (): boolean => typeof document === 'undefined' || document.visibilityState === 'visible'
    const keep = (): void => (resumes !== mark && shown() ? say() : void (pendingSummary = s))
    void sink(s).then((how) => {
      if (how === 'foreground') say()
      else if (how === 'failed') keep()
    }, keep)
  }
  /** The run, only while its loop is current and its project is open on its computer. */
  const live = (gen: number): ChapterRun | null => {
    const run = current(gen)
    return run && ready(run) ? run : null
  }
  /** Asks the computer for its jobs of the run's project. Counts failures while connected. */
  const list = async (run: ChapterRun): Promise<boolean> => {
    const ok = await useJobs.getState().refresh(run.folder)
    if (ok) misses = 0
    else if (link.connected) misses++
    return ok
  }
  /** After too many failed listings: pauses the run (Resume asks again). */
  const giveUp = (gen: number): boolean => {
    if (misses < MAX_MISSES) return false
    const run = current(gen)
    misses = 0
    if (run) pause(run, 'Couldn’t get the list of jobs from the computer. Resume to try again.')
    return true
  }
  const outlineIds = (folder: string): Set<string> | null => {
    const open = useProject.getState().state
    return open && open.folder === folder ? new Set(open.outline.chapters.flatMap((c) => c.scenes.map((s) => s.id))) : null
  }

  /** The scene's text for the check, or why it is skipped, or null when the connection was lost. */
  const readScene = async (
    run: ChapterRun,
    sceneId: string,
    gen: number
  ): Promise<{ kind: 'skip'; reason: string } | { kind: 'ready'; text: string; hash: string } | { kind: 'lost' } | { kind: 'failed'; message: string } | null> => {
    if (!ready(run)) return null
    const outline = useProject.getState().state?.outline
    const found = outline && findScene(outline, sceneId)
    if (!found) return { kind: 'skip', reason: 'is no longer in the outline' }
    const path = scenePath(found.scene)
    let blocked: string | null = null
    let opened: { text: string; hash: string } | null = null
    let b = useScene.getState().buffer
    if (b && b.folder === run.folder && b.path === path) {
      await useScene.getState().saveNow()
      if (!live(gen)) return null
      b = useScene.getState().buffer
      if (b && b.folder === run.folder && b.path === path) {
        if (b.conflict) blocked = 'is waiting for your answer about a save conflict'
        else if (isDirty(b)) blocked = 'still has unsaved text'
        else opened = { text: b.text, hash: b.baseHash }
      }
    }
    const hasDraft = await hasDraftFor(run.folder, path)
    if (!live(gen)) return null
    const stored = get().findings[findingsKey(run.computerId, run.folder)]?.[sceneId]
    if (hasDraft || blocked) return sceneDecisionToRead(sceneDecision({ hasDraft, blocked, text: '', hash: '', storedHash: undefined }))
    let text: string
    let hash: string
    if (opened) ({ text, hash } = opened)
    else {
      try {
        const file = await link.invoke('novel:readFile', run.folder, path)
        text = file.text
        hash = file.hash
      } catch (e) {
        if (!live(gen)) return null
        return link.connected ? { kind: 'failed', message: errorMessage(e) } : { kind: 'lost' }
      }
      if (!live(gen)) return null
    }
    return sceneDecisionToRead(sceneDecision({ hasDraft: false, blocked: null, text, hash, storedHash: stored?.hash }), text, hash)
  }

  /** Waits for the run's job, then records what became of it. */
  const settle = async (gen: number): Promise<'next' | 'stop'> => {
    let deadline = Date.now() + chapterTiming.pollMs
    for (;;) {
      const run = live(gen)
      // Not its project or computer now: the job stays pending until they are back (maybeResume starts the loop again).
      if (!run || !run.jobId) return 'stop'
      const state = jobState(useJobs.getState().jobs, run.jobId)
      if (state.kind === 'waiting') {
        // Events can be missed, so ask now and then: the deadline holds across wake-ups from other jobs.
        // A deadline already past asks at once, so a stream of other updates can't keep putting it off.
        const left = deadline - Date.now()
        if (left <= 0 || (await sleepUntilChange(left)) === 'timeout') {
          deadline = Date.now() + chapterTiming.pollMs
          if (link.connected) {
            await list(run)
            if (giveUp(gen)) return 'stop'
          }
        }
        continue
      }
      if (state.kind === 'gone') {
        // Only a listing that worked can say the computer let it go.
        const ok = await list(run)
        if (!live(gen)) return 'stop'
        if (!ok) {
          if (!link.connected || giveUp(gen)) return 'stop'
          await sleepUntilChange(chapterTiming.retryMs)
          continue
        }
        if (jobState(useJobs.getState().jobs, run.jobId).kind !== 'gone') continue
        commit({ ...run, jobId: null, jobHash: null, ownsJob: false })
        return 'next'
      }
      const job = state.job
      let outcome: SceneOutcome
      if (state.kind === 'done') {
        const hash = job.request.baseHash
        const key = findingsKey(run.computerId, run.folder)
        let all = storeFindings(get().findings, key, state.sceneId, { hash, findings: state.findings, at: Date.now() })
        const ids = outlineIds(run.folder)
        if (ids) all = pruneStored(all, key, ids)
        set({ findings: all })
        await savePref(FINDINGS_KEY, all)
        outcome = { kind: 'checked', jobId: run.ownsJob ? job.id : null, hash, findings: state.findings.length }
      } else outcome = { kind: 'failed', message: state.message }
      if (!live(gen)) return 'stop'
      commit(advance(run, outcome))
      if (run.ownsJob) void useJobs.getState().dismiss(job.id)
      return 'next'
    }
  }

  /** One round of the loop: the scene at the run's index. */
  const step = async (gen: number): Promise<'next' | 'stop'> => {
    const run = current(gen)
    if (!run) return 'stop'
    if (run.index >= run.sceneIds.length) {
      finish(run)
      return 'stop'
    }
    if (run.jobId) return settle(gen)
    const sceneId = run.sceneIds[run.index]
    const read = await readScene(run, sceneId, gen)
    if (!read) return 'stop'
    if (read.kind === 'lost') return 'stop'
    if (read.kind === 'skip') {
      commit(advance(run, { kind: 'skipped', reason: read.reason }))
      return 'next'
    }
    if (read.kind === 'failed') {
      commit(advance(run, { kind: 'failed', message: read.message }))
      return 'next'
    }

    // A job for this scene and this text may already be there (a lost answer, a restart, the scene's own check).
    // Without a listing the computer can't be asked, and starting a job anyway could duplicate one.
    const listed = await list(run)
    if (!live(gen)) return 'stop'
    if (!listed) {
      if (!link.connected || giveUp(gen)) return 'stop'
      await sleepUntilChange(chapterTiming.retryMs)
      return 'next'
    }
    const adopt = findAdoptable(useJobs.getState().jobs, run.folder, sceneId, read.hash)
    if (adopt) {
      commit({ ...run, jobId: adopt.id, jobHash: read.hash, ownsJob: false })
      return 'next'
    }

    starting = { folder: run.folder, sceneId, gen }
    let job: WritingJob | null
    try {
      job = await useJobs.getState().run(cardRequest(run.folder, 'checkScene', { text: read.text, baseHash: read.hash }, { sceneId }))
    } finally {
      if (starting?.gen === gen) starting = null
    }
    if (gen !== generation) {
      // Stop came while the computer was answering: that job is ours and nobody tracks it any more.
      if (job) void useJobs.getState().abort(job.id)
      return 'stop'
    }
    const running = current(gen)
    if (!running) return 'stop'
    if (job) {
      commit({ ...running, jobId: job.id, jobHash: read.hash, ownsJob: true })
      return 'next'
    }
    // Refused, or the answer was lost: ask what the computer holds before deciding. A job found now may be ours
    // (a lost answer) or another phone's; that can't be told, so it is never aborted by Stop.
    const again = await list(running)
    if (!current(gen)) return 'stop'
    if (!again) {
      if (link.connected) pause(running, 'Couldn’t check what the computer is doing. Resume to try again.')
      return 'stop'
    }
    const lost = findAdoptable(useJobs.getState().jobs, running.folder, sceneId, read.hash)
    if (lost) {
      commit({ ...running, jobId: lost.id, jobHash: read.hash, ownsJob: false })
      return 'next'
    }
    if (!link.connected) return 'stop'
    pause(running, 'The computer didn’t start the check, probably because it is busy with another job. Resume when it is free.')
    return 'stop'
  }

  const drive = async (): Promise<void> => {
    const gen = ++generation
    aliveGen = gen
    misses = 0
    try {
      const first = get().run
      if (first && first.status === 'running' && ready(first)) await list(first)
      for (;;) {
        const run = current(gen)
        if (!run || !ready(run)) return
        if ((await step(gen)) === 'stop') return
      }
    } finally {
      if (aliveGen === gen) aliveGen = null
    }
  }

  /** Starts the loop when a running run has what it needs and no loop is going. */
  const maybeResume = (): void => {
    const run = get().run
    if (!run || run.status !== 'running') return
    if (aliveGen !== null && aliveGen === generation) return
    if (!link.connected) return
    const linked = linkedComputerId()
    if (linked && run.computerId !== linked) {
      pause(run, 'This check started on another computer. Connect to that one to continue, or stop it.')
      return
    }
    if (useProject.getState().state?.folder !== run.folder || useProject.getState().fromCopy) return
    void drive()
  }

  return {
    run: null,
    findings: {},
    loaded: false,

    init: async () => {
      const [run, findings] = await Promise.all([loadPref<ChapterRun | null>(RUN_KEY, null), loadPref<StoredChecks>(FINDINGS_KEY, {})])
      set({ run: run && Array.isArray(run.sceneIds) ? run : null, findings: findings && typeof findings === 'object' ? findings : {}, loaded: true })
      if (!wired) {
        wired = true
        link.onState((s) => {
          if (s.kind !== 'connected') return
          const r = get().run
          if (!isActive(r)) return
          void (async () => {
            await useJobs.getState().refresh(r.folder)
            wakeAll()
            maybeResume()
          })()
        })
        onResume(() => {
          resumes++
          if (!pendingSummary) return
          const p = pendingSummary
          pendingSummary = null
          toast.success(`${p.title}. ${p.body}`)
        })
        useProject.subscribe((s, prev) => {
          if (s.state?.folder !== prev.state?.folder || (!prev.state && s.state) || (prev.fromCopy && !s.fromCopy)) maybeResume()
        })
      }
      maybeResume()
    },

    start: async (chapterId) => {
      const project = useProject.getState().state
      if (isActive(get().run)) {
        toast.error('A chapter check is already going.')
        return false
      }
      const computerId = linkedComputerId()
      if (!project || !link.connected || !computerId || useProject.getState().fromCopy) {
        toast.error('Connect to your computer first.')
        return false
      }
      const found = findChapter(project.outline, chapterId)
      if (!found || found.chapter.scenes.length === 0) {
        toast.error('This chapter has no scenes to check.')
        return false
      }
      commit(newRun({ folder: project.folder, computerId, chapterId, chapterTitle: found.chapter.title, sceneIds: found.chapter.scenes.map((s) => s.id), now: Date.now() }))
      void drive()
      return true
    },

    resume: () => {
      const run = get().run
      if (!run || run.status !== 'paused') return
      if (!link.connected) return void toast.error('Not connected to the computer.')
      if (linkedComputerId() !== run.computerId) return void toast.error('This check started on another computer. Connect to that one to continue.')
      if (useProject.getState().state?.folder !== run.folder) return void toast.error('Open the project this check belongs to first.')
      if (useProject.getState().fromCopy) return void toast.error('The project is not open on your computer yet.')
      commit({ ...run, status: 'running', reason: '' })
      if (aliveGen !== null && aliveGen === generation) wakeAll()
      else void drive()
    },

    stop: async () => {
      const run = get().run
      if (!isActive(run)) return
      generation++
      const owned = run.jobId && run.ownsJob ? run.jobId : null
      commit({ ...run, status: 'stopped', jobId: null, jobHash: null, ownsJob: false, reason: '' })
      wakeAll()
      if (owned) await useJobs.getState().abort(owned)
      toast.message('Chapter check stopped.')
    },

    clearRun: () => {
      const run = get().run
      if (!run || isActive(run)) return
      set({ run: null })
      persistRun(null)
    }
  }
})

function sceneDecisionToRead(
  d: ReturnType<typeof sceneDecision>,
  text = '',
  hash = ''
): { kind: 'skip'; reason: string } | { kind: 'ready'; text: string; hash: string } {
  return d.kind === 'skip' ? { kind: 'skip', reason: d.reason } : { kind: 'ready', text, hash }
}
