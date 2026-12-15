import { toast } from 'sonner'
import { create } from 'zustand'
import type { WritingJob } from '@shared/phone'
import { findChapter, findScene } from '@shared/novelOutline'
import {
  advance,
  findAdoptable,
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
import { loadPref, savePref } from '../lib/native'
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
const FINDINGS_KEY = 'chapterCheckFindings'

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

/** Lets the app say the summary as a phone notification when it is in the background. Returns true when it did. */
type SummarySink = (s: { title: string; body: string }) => boolean
let sink: SummarySink | null = null
export function setChapterSummarySink(fn: SummarySink | null): void {
  sink = fn
}

/** Bumped by every new loop and by Stop: an older loop sees that and leaves without touching anything. */
let generation = 0
let aliveGen: number | null = null
let wired = false
/** The scene whose job is being started (the answer to writing:run is not in yet). */
let starting: { folder: string; sceneId: string } | null = null
const waiters = new Set<() => void>()
const wakeAll = (): void => {
  for (const w of [...waiters]) w()
}
/** Resolves on the next change of the jobs, or when woken (a reconnect, Stop). */
function sleepUntilChange(): Promise<void> {
  return new Promise((resolve) => {
    let unsub = (): void => undefined
    const done = (): void => {
      unsub()
      waiters.delete(done)
      resolve()
    }
    unsub = useJobs.subscribe(done)
    waiters.add(done)
  })
}

/** Jobs of the run that is going: alerts.ts leaves them out (one summary comes at the end of the run). */
export function isChapterCheckJob(jobId: string): boolean {
  const run = useChapterCheck.getState().run
  if (!isActive(run)) return false
  if (run.jobId === jobId) return true
  const job = useJobs.getState().jobs[jobId]
  if (starting && job && job.folder === starting.folder && job.request.action === 'checkScene' && job.request.sceneId === starting.sceneId) return true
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

  const ready = (run: ChapterRun): boolean => link.connected && linkedComputerId() === run.computerId && useProject.getState().state?.folder === run.folder

  const finish = (run: ChapterRun): void => {
    const done: ChapterRun = { ...run, status: 'finished', jobId: null, jobHash: null, ownsJob: false, reason: '' }
    commit(done)
    announce(done)
  }
  const announce = (run: ChapterRun): void => {
    const s = summary(run, useProject.getState().state?.project.title)
    if (sink?.(s)) return
    toast.success(`${s.title}. ${s.body}`)
  }

  /** The scene's text for the check, or why it is skipped, or null when the connection was lost. */
  const readScene = async (
    run: ChapterRun,
    sceneId: string,
    gen: number
  ): Promise<{ kind: 'skip'; reason: string } | { kind: 'ready'; text: string; hash: string } | { kind: 'lost' } | { kind: 'failed'; message: string } | null> => {
    const outline = useProject.getState().state?.outline
    const found = outline && findScene(outline, sceneId)
    if (!found) return { kind: 'skip', reason: 'is no longer in the outline' }
    const path = scenePath(found.scene)
    let blocked: string | null = null
    let opened: { text: string; hash: string } | null = null
    let b = useScene.getState().buffer
    if (b && b.folder === run.folder && b.path === path) {
      await useScene.getState().saveNow()
      if (!current(gen)) return null
      b = useScene.getState().buffer
      if (b && b.folder === run.folder && b.path === path) {
        if (b.conflict) blocked = 'is waiting for your answer about a save conflict'
        else if (isDirty(b)) blocked = 'still has unsaved text'
        else opened = { text: b.text, hash: b.baseHash }
      }
    }
    const hasDraft = await hasDraftFor(run.folder, path)
    if (!current(gen)) return null
    const stored = get().findings[run.folder]?.[sceneId]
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
        if (!current(gen)) return null
        return link.connected ? { kind: 'failed', message: errorMessage(e) } : { kind: 'lost' }
      }
      if (!current(gen)) return null
    }
    return sceneDecisionToRead(sceneDecision({ hasDraft: false, blocked: null, text, hash, storedHash: stored?.hash }), text, hash)
  }

  /** Waits for the run's job, then records what became of it. */
  const settle = async (gen: number): Promise<'next' | 'stop'> => {
    for (;;) {
      const run = current(gen)
      if (!run || !run.jobId) return 'stop'
      const state = jobState(useJobs.getState().jobs, run.jobId)
      if (state.kind === 'waiting') {
        await sleepUntilChange()
        continue
      }
      if (state.kind === 'gone') {
        // The computer let it go (or never had it): look for the scene again.
        commit({ ...run, jobId: null, jobHash: null, ownsJob: false })
        return 'next'
      }
      const job = state.job
      let outcome: SceneOutcome
      if (state.kind === 'done') {
        const hash = job.request.baseHash
        const all = pruneStored(storeFindings(get().findings, run.folder, state.sceneId, { hash, findings: state.findings, at: Date.now() }), run.folder, outlineIds())
        set({ findings: all })
        await savePref(FINDINGS_KEY, all)
        outcome = { kind: 'checked', jobId: job.id, hash, findings: state.findings.length }
      } else outcome = { kind: 'failed', message: state.message }
      if (!current(gen)) return 'stop'
      commit(advance(run, outcome))
      void useJobs.getState().dismiss(job.id)
      return 'next'
    }
  }

  const outlineIds = (): Set<string> => new Set((useProject.getState().state?.outline.chapters ?? []).flatMap((c) => c.scenes.map((s) => s.id)))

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
    await useJobs.getState().refresh(run.folder)
    if (!current(gen)) return 'stop'
    const adopt = findAdoptable(useJobs.getState().jobs, run.folder, sceneId, read.hash)
    if (adopt) {
      commit({ ...run, jobId: adopt.id, jobHash: read.hash, ownsJob: false })
      return 'next'
    }

    starting = { folder: run.folder, sceneId }
    let job: WritingJob | null
    try {
      job = await useJobs.getState().run(cardRequest(run.folder, 'checkScene', { text: read.text, baseHash: read.hash }, { sceneId }))
    } finally {
      starting = null
    }
    if (gen !== generation) {
      // Stop came while the computer was answering: that job is ours and nobody tracks it any more.
      if (job) void useJobs.getState().abort(job.id)
      return 'stop'
    }
    const live = current(gen)
    if (!live) return 'stop'
    if (job) {
      commit({ ...live, jobId: job.id, jobHash: read.hash, ownsJob: true })
      return 'next'
    }
    // Refused, or the answer was lost: ask what the computer holds before deciding.
    await useJobs.getState().refresh(live.folder)
    if (!current(gen)) return 'stop'
    const lost = findAdoptable(useJobs.getState().jobs, live.folder, sceneId, read.hash)
    if (lost) {
      commit({ ...live, jobId: lost.id, jobHash: read.hash, ownsJob: true })
      return 'next'
    }
    if (!link.connected) return 'stop'
    pause(live, 'The computer didn’t start the check, probably because it is busy with another job. Resume when it is free.')
    return 'stop'
  }

  const drive = async (): Promise<void> => {
    const gen = ++generation
    aliveGen = gen
    try {
      const first = get().run
      if (first && first.status === 'running' && ready(first)) await useJobs.getState().refresh(first.folder)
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
    if (useProject.getState().state?.folder !== run.folder) return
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
        useProject.subscribe((s, prev) => {
          if (s.state?.folder !== prev.state?.folder || (!prev.state && s.state)) maybeResume()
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
      if (!project || !link.connected || !computerId) {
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
