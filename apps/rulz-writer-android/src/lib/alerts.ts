import type { AdventureJob } from '@shared/adventure'
import type { GuidedPlanJobKind } from '@shared/guided'
import type { GuidedSceneJobKind } from '@shared/guidedScene'
import type { WritingJob } from '@shared/phone'
import { jobLine } from './jobs'
import type { Watched } from './jobWatch'
import { counted } from './format'

// Which writing events become phone notifications. Kept free of the phone's plugins so it can be tested.

export interface AlertPrefs {
  /** A job finished (or didn't): writing, an adventure passage, a Guided plan or scene job. */
  finished: boolean
  /** Keep the connection in the background (needed for notifications while the app is closed). */
  background: boolean
}

export const DEFAULT_ALERT_PREFS: AlertPrefs = { finished: true, background: true }

/** Finished notifications rotate through a few ids, so several can show at once. */
const FINISHED_BASE = 100
const FINISHED_SLOTS = 20

export interface Alert {
  id: number
  channel: 'finished'
  title: string
  body: string
}

const clip = (s: string, n = 160): string => (s.length > n ? `${s.slice(0, n - 1).trimEnd()}…` : s)

/** The title of the project a job belongs to: the open project, else the project list, else the folder's name. */
export function projectTitleFor(
  folder: string,
  open: { folder: string; title: string } | undefined,
  list: readonly { folder: string; title: string }[]
): string {
  if (open && open.folder === folder) return open.title
  const listed = list.find((p) => p.folder === folder)
  if (listed) return listed.title
  return folder.split(/[\\/]/).filter(Boolean).pop() ?? 'your project'
}

/** The notification for a finished job; null for one that was stopped on purpose. */
export function alertForJob(job: WritingJob, project: string, count: number): Alert | null {
  if (job.status === 'stopped') return null
  const id = FINISHED_BASE + (count % FINISHED_SLOTS)
  if (job.status === 'error') return { id, channel: 'finished', title: `${job.label} didn’t finish · ${project}`, body: clip(job.error ?? 'Something went wrong on the computer.') }
  return { id, channel: 'finished', title: `${job.label} is ready · ${project}`, body: resultLine(job) }
}

/** What a Guided job makes, and what is said when it has. */
const PLAN_JOBS: Record<GuidedPlanJobKind, [name: string, done: string]> = {
  planChapters: ['Chapter plan', 'Chapter plan is ready'],
  redoChapter: ['Chapter redo', 'Chapter redo is ready'],
  planScenes: ['Scene list', 'Scene list is ready'],
  planAll: ['Scene lists', 'Scene lists are ready'],
  storyCheck: ['Story check', 'Story check is done'],
  planActs: ['Act suggestion', 'Act suggestion is ready']
}
const SCENE_JOBS: Record<GuidedSceneJobKind, [name: string, done: string]> = {
  questions: ['Scene questions', 'Questions are ready'],
  plan: ['Scene plan', 'Scene plan is ready'],
  draft: ['Scene draft', 'Scene draft is ready'],
  change: ['Scene change', 'Scene change is ready'],
  continuity: ['Continuity', 'Continuity is saved'],
  check: ['Scene check', 'Scene check is done']
}

const adventureNames = (job: AdventureJob): [string, string] => (job.kind === 'retryChoices' ? ['New choices', 'New choices are ready'] : ['New passage', 'New passage is ready'])

/** A job's name and the line for its success (a writing job's own words come from alertForJob). */
function names(w: Watched): [name: string, done: string] {
  switch (w.kind) {
    case 'writing':
      return [w.job.label, `${w.job.label} is ready`]
    case 'adventure':
      return adventureNames(w.job)
    case 'plan':
      return PLAN_JOBS[w.job.kind] ?? ['Planning', 'Planning is done']
    case 'scene':
      return SCENE_JOBS[w.job.kind] ?? ['Scene job', 'Scene job is done']
    case 'assist':
      return ['Wizard help', 'Wizard help is ready']
  }
}

/**
 * The notification for a job of any kind that ended. `where`: the project or adventure; `detail`: the scene, when
 * known. Null when there is nothing to say (it was stopped on purpose).
 */
export function alertForWatched(w: Watched, where: string, count: number, detail?: string): Alert | null {
  if (w.status === 'stopped' || w.status === 'running') return null
  const [name, done] = names(w)
  const id = FINISHED_BASE + (count % FINISHED_SLOTS)
  const alert = (title: string, body: string): Alert => ({ id, channel: 'finished', title: `${title} · ${where}`, body })
  // The computer no longer has it, so it can't be said to have worked or failed.
  if (w.status === 'gone') return alert(`${name} ended`, 'Your computer no longer has this job. Open the app to see where it got to.')
  if (w.kind === 'writing') return alertForJob(w.job, where, count)
  if (w.status === 'error') return alert(`${name} didn’t finish`, clip(w.job.error ?? 'Something went wrong on the computer.'))
  let body = detail ?? 'Open the app to see it.'
  if (w.kind === 'adventure') body = clip(w.job.text.replace(/\s+/g, ' ').trim()) || body
  if (w.kind === 'plan' && w.job.failed?.length) body = w.job.failed.length === 1 ? '1 chapter could not be planned.' : `${w.job.failed.length} chapters could not be planned.`
  return alert(done, body)
}

/** What the ongoing notification says about a running job. */
export function watchedLine(w: Watched): string {
  if (w.kind === 'writing') return jobLine(w.job)
  const name = w.kind === 'adventure' ? 'Adventure' : names(w)[0]
  return `${name} · ${w.job.status === 'queued' ? 'waiting in line' : 'working'}`
}

function resultLine(job: WritingJob): string {
  const r = job.result
  if (!r) return 'Open the app to see it.'
  switch (r.kind) {
    case 'prose': {
      const first = r.alts[0]?.generated.replace(/\s+/g, ' ').trim()
      return first ? clip(first) : 'Open the app to see it.'
    }
    case 'summary':
      return clip(r.reply.summary.replace(/\s+/g, ' ').trim())
    case 'chapters':
      return `${counted(r.reply.chapters.length, 'chapter')} proposed.`
    case 'scenes':
      return `${counted(r.reply.scenes.length, 'scene')} proposed.`
    case 'check':
      return r.findings.length ? `${r.findings.length} possible problems found.` : 'Nothing found.'
    case 'state':
      return r.items.length ? `${counted(r.items.length, 'change')} to the tracked state proposed.` : 'No changes proposed.'
    case 'interview':
      return clip(r.reply.replace(/\s+/g, ' ').trim())
  }
}

export interface StatusInput {
  computer: string
  link: 'connected' | 'connecting' | 'stopped'
  project?: string
  /** The running job's line, e.g. "Continue · writing 2 of 3". */
  job?: string
  /** The job is not a writing job: an adventure or a Guided one. */
  other?: boolean
}

/** What the ongoing notification says. */
export function statusLine(s: StatusInput): { title: string; text: string } {
  if (s.link === 'connecting') return { title: `Reconnecting to ${s.computer}…`, text: 'I keep trying. Notifications resume once connected.' }
  if (s.link === 'stopped') return { title: `Not connected to ${s.computer}`, text: 'Open the app to see why.' }
  const where = s.project ? ` · ${s.project}` : ''
  if (s.job) return { title: `${s.other ? 'Working' : 'Writing'}${where}`, text: s.job }
  return { title: `Connected to ${s.computer}`, text: 'Nothing running. You’ll get a notification when a job finishes.' }
}
