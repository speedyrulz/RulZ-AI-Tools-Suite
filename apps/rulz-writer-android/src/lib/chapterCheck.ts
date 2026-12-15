import type { CheckFinding } from '@shared/novel'
import type { WritingJob } from '@shared/phone'
import { isRunning, isTerminal, type JobMap } from './jobs'

// The chapter check: the scene check run on the scenes of one chapter, one after another. This file is the pure part:
// what a run looks like, which scenes are skipped, which job a scene can adopt, and how a saved run is matched with
// the jobs the computer still holds. The loop that uses it is in stores/chapterCheck.ts.

/** What happened to one scene of the run. */
export type SceneOutcome =
  | { kind: 'checked'; jobId: string | null; hash: string; findings: number }
  | { kind: 'skipped'; reason: string }
  | { kind: 'failed'; message: string }

export type RunStatus = 'running' | 'paused' | 'finished' | 'stopped'

export interface ChapterRun {
  folder: string
  /** The computer the run started on. Jobs and scene hashes belong to it, so the run goes on only there. */
  computerId: string | null
  chapterId: string
  chapterTitle: string
  sceneIds: string[]
  /** The scene being checked now (an index into sceneIds); equal to the length when all are done. */
  index: number
  /** The check job of the scene at `index`, once there is one. */
  jobId: string | null
  /** The text hash that job was started for. */
  jobHash: string | null
  /** The run started that job (or its answer was lost), so Stop may abort it. A job found on the computer is not ours. */
  ownsJob: boolean
  outcomes: Record<string, SceneOutcome>
  status: RunStatus
  /** Why the run is paused. */
  reason: string
  startedAt: number
}

/** The findings of one scene kept on the phone, for the text with this hash. */
export interface StoredCheck {
  hash: string
  findings: CheckFinding[]
  at: number
}
/** folder -> scene id -> findings. */
export type StoredChecks = Record<string, Record<string, StoredCheck>>

export function newRun(input: { folder: string; computerId: string | null; chapterId: string; chapterTitle: string; sceneIds: string[]; now: number }): ChapterRun {
  return {
    folder: input.folder,
    computerId: input.computerId,
    chapterId: input.chapterId,
    chapterTitle: input.chapterTitle,
    sceneIds: [...input.sceneIds],
    index: 0,
    jobId: null,
    jobHash: null,
    ownsJob: false,
    outcomes: {},
    status: 'running',
    reason: '',
    startedAt: input.now
  }
}

/** Where a run belongs relative to the project and computer on screen: 'here', somewhere else, or there is none. */
export function runScope(run: ChapterRun | null, folder: string, computerId: string | null): 'none' | 'here' | 'elsewhere' {
  if (!run) return 'none'
  return run.folder === folder && run.computerId === computerId ? 'here' : 'elsewhere'
}

/** The key of one project on one computer in StoredChecks (the same path on two computers is two projects). */
export const findingsKey = (computerId: string | null, folder: string): string => `${computerId ?? ''}\n${folder}`

export const isActive = (run: ChapterRun | null): run is ChapterRun => !!run && (run.status === 'running' || run.status === 'paused')

/** Writes the outcome of the scene at the run's index and moves on to the next one. */
export function advance(run: ChapterRun, outcome: SceneOutcome): ChapterRun {
  const sceneId = run.sceneIds[run.index]
  if (sceneId === undefined) return run
  return { ...run, outcomes: { ...run.outcomes, [sceneId]: outcome }, index: run.index + 1, jobId: null, jobHash: null, ownsJob: false }
}

export interface SceneFacts {
  /** The phone keeps a draft of this scene (text the computer has not confirmed). */
  hasDraft: boolean
  /** Why the open scene can't be checked now (still unsaved, in conflict); null when it can. */
  blocked: string | null
  text: string
  hash: string
  /** The hash the stored findings of this scene were made for, if any. */
  storedHash: string | undefined
}

export type SceneDecision = { kind: 'check' } | { kind: 'skip'; reason: string }

/** Whether a scene gets a check job, and if not, why (shown in the summary). */
export function sceneDecision(f: SceneFacts): SceneDecision {
  if (f.hasDraft) return { kind: 'skip', reason: 'has unsaved text on this phone' }
  if (f.blocked) return { kind: 'skip', reason: f.blocked }
  if (!f.text.trim()) return { kind: 'skip', reason: 'has no text' }
  if (f.storedHash !== undefined && f.storedHash === f.hash) return { kind: 'skip', reason: 'already checked, text unchanged' }
  return { kind: 'check' }
}

/**
 * A check job for this scene and exactly this text that the computer already holds, running or finished. After a
 * lost answer to writing:run, or after a restart, the job exists although the phone never learned its id. A running
 * one wins over a finished one, newer over older. Failed and stopped jobs are not adopted: those are checked again.
 */
export function findAdoptable(jobs: JobMap, folder: string, sceneId: string, hash: string): WritingJob | null {
  let best: WritingJob | null = null
  for (const job of Object.values(jobs)) {
    if (job.folder !== folder || job.request.action !== 'checkScene' || job.request.sceneId !== sceneId || job.request.baseHash !== hash) continue
    const usable = isRunning(job) || (job.status === 'done' && job.result?.kind === 'check')
    if (!usable) continue
    if (!best) best = job
    else if (isRunning(job) !== isRunning(best)) best = isRunning(job) ? job : best
    else if (job.startedAt > best.startedAt) best = job
  }
  return best
}

/** What the saved run's job has become, from the jobs the phone knows after asking the computer. */
export type JobState =
  | { kind: 'waiting'; job: WritingJob }
  | { kind: 'done'; job: WritingJob; findings: CheckFinding[]; sceneId: string }
  | { kind: 'failed'; job: WritingJob; message: string }
  /** The computer no longer holds it (it keeps 50 and drops the oldest finished ones): look again for the scene. */
  | { kind: 'gone' }

export function jobState(jobs: JobMap, jobId: string): JobState {
  const job = jobs[jobId]
  if (!job) return { kind: 'gone' }
  if (!isTerminal(job.status)) return { kind: 'waiting', job }
  if (job.status === 'done') {
    return job.result?.kind === 'check' ? { kind: 'done', job, findings: job.result.findings, sceneId: job.result.sceneId } : { kind: 'failed', job, message: 'The computer sent no check result.' }
  }
  if (job.status === 'stopped') return { kind: 'failed', job, message: 'The check was stopped on the computer.' }
  return { kind: 'failed', job, message: job.error ?? 'The check didn’t finish.' }
}

/** "Scene 3 of 7": the scene being checked, never past the last one. */
export function progressLine(run: ChapterRun): string {
  const total = run.sceneIds.length
  return `Scene ${Math.min(run.index + 1, total)} of ${total}`
}

export interface RunCounts {
  checked: number
  skipped: number
  failed: number
  /** Not reached (the run was stopped). */
  left: number
  /** Findings in the scenes that were checked. */
  findings: number
}

export function countOutcomes(run: ChapterRun): RunCounts {
  const c: RunCounts = { checked: 0, skipped: 0, failed: 0, left: 0, findings: 0 }
  for (const id of run.sceneIds) {
    const o = run.outcomes[id]
    if (!o) c.left++
    else if (o.kind === 'checked') {
      c.checked++
      c.findings += o.findings
    } else if (o.kind === 'skipped') c.skipped++
    else c.failed++
  }
  return c
}

const plural = (n: number, one: string, many: string): string => `${n} ${n === 1 ? one : many}`

/** The one message at the end of a run (notification or toast). */
export function summary(run: ChapterRun, project?: string): { title: string; body: string } {
  const c = countOutcomes(run)
  const title = `Chapter check ${run.status === 'stopped' ? 'stopped' : 'is done'} · ${run.chapterTitle}${project ? ` · ${project}` : ''}`
  const parts = [`${plural(c.checked, 'scene', 'scenes')} checked`]
  parts.push(c.findings ? `${plural(c.findings, 'possible problem', 'possible problems')} found` : 'nothing found')
  if (c.skipped) parts.push(`${c.skipped} skipped`)
  if (c.failed) parts.push(`${c.failed} didn’t finish`)
  if (c.left) parts.push(`${c.left} not reached`)
  return { title, body: `${parts.join(', ')}.` }
}

/** Keeps findings for a scene, replacing older ones. */
export function storeFindings(all: StoredChecks, folder: string, sceneId: string, check: StoredCheck): StoredChecks {
  return { ...all, [folder]: { ...(all[folder] ?? {}), [sceneId]: check } }
}

/** Drops findings of scenes the outline no longer has. */
export function pruneStored(all: StoredChecks, folder: string, sceneIds: ReadonlySet<string>): StoredChecks {
  const mine = all[folder]
  if (!mine) return all
  const kept = Object.fromEntries(Object.entries(mine).filter(([id]) => sceneIds.has(id)))
  return Object.keys(kept).length === Object.keys(mine).length ? all : { ...all, [folder]: kept }
}
