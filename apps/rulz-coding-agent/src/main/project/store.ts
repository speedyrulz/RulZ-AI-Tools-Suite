// Recent projects and per-project history (conversation, tasks, steps), kept in the app's data folder.
import { createHash } from 'node:crypto'
import { join, resolve } from 'node:path'
import { cleanPointedList, type PointedElement } from '@shared/pointed'
import type { ContextUsage, GithubRepoInfo, ProjectInfo, QueueItem, QueueRunState, TaskRecord, TimelineItem, WireMessage } from '@shared/types'
import type { CheckRun, SavedCheck } from '../agent/savedChecks'
import type { UndoEntry } from '../agent/undos'
import { readJson, writeJsonAtomic } from '../util/jsonFile'

export interface ProjectData {
  version: 1
  path: string
  runCommand: string | null
  /** The owner typed `runCommand` (rather than the AI working it out), since 0.19.0. */
  runCommandByOwner?: boolean
  /** Summary of conversation that no longer fits. */
  summary: string
  /** The conversation with the model (without the system prompt). */
  messages: WireMessage[]
  /** Notes for the model, added to the next request (e.g. "the owner undid the last task"). */
  notes: string[]
  timeline: TimelineItem[]
  tasks: TaskRecord[]
  /** The owner's "Things to always remember", always in the system prompt. */
  memory: string
  /** Last measured context use, for the meter. */
  context: ContextUsage | null
  /** Saved checks: written only through the session, never reachable by the model's file tools. */
  checks?: SavedCheck[]
  /** The results of the last runs of the saved checks, per task (for "Fix these" and "This changed on purpose"). */
  checkRuns?: CheckRun[]
  /** What "Bring it back" can still return, newest last (since 0.40.0; older versions keep it as it is, see usableUndos). */
  undos?: UndoEntry[]
  /** The task queue: requests that run one after another (see agent/queue.ts). */
  queue?: QueueItem[]
  queueState?: QueueRunState
  /** Why the queue paused, in plain words. */
  queuePausedWhy?: string
  /** The private GitHub repository "Save to GitHub" created for this project (see github/save.ts). */
  github?: GithubRepoInfo
  /** Files and folders the owner left out of Save to GitHub: kept here, never in the project. */
  githubLeftOut?: string[]
}

/** Why a queue that was running when the app closed is paused when the project opens again. */
export const QUEUE_CLOSED_WHY = 'The app was closed while the queue ran.'

const MAX_TIMELINE = 600
const MAX_TASKS = 60
const MAX_STEP_OUTPUT = 6000
const MAX_RECENT = 30
const MAX_CHECK_RUNS = 20
/** Retired checks are kept a while (Undo of the task that retired one brings it back). */
const MAX_RETIRED_CHECKS = 50

export const projectKey = (path: string): string => createHash('sha1').update(resolve(path).toLowerCase()).digest('hex').slice(0, 16)

export const emptyProject = (path: string): ProjectData => ({
  version: 1,
  path,
  runCommand: null,
  summary: '',
  messages: [],
  notes: [],
  timeline: [],
  tasks: [],
  memory: '',
  context: null
})

/** A finished step's output as it is kept: its end. (One already cut is a character longer: its `…`.) */
export const shortStepOutput = (output: string): string => (output.length > MAX_STEP_OUTPUT + 1 ? `…${output.slice(-MAX_STEP_OUTPUT)}` : output)

/** Trims what is saved: old timeline items, old tasks, long step output. */
export function trimForSave(data: ProjectData): ProjectData {
  const tasks = data.tasks.slice(-MAX_TASKS)
  // A check retired by a task still in the history stays (Undo of that task brings it back); the cap is for the rest.
  const kept = new Set(tasks.map((t) => t.id))
  const undoable = (c: SavedCheck): boolean => !!c.retiredBy && kept.has(c.retiredBy)
  return {
    ...data,
    ...(data.checks
      ? {
          checks: [
            ...data.checks.filter((c) => !c.retiredAt || undoable(c)),
            ...data.checks.filter((c) => c.retiredAt && !undoable(c)).slice(-MAX_RETIRED_CHECKS)
          ]
        }
      : {}),
    ...(data.checkRuns ? { checkRuns: data.checkRuns.slice(-MAX_CHECK_RUNS) } : {}),
    timeline: data.timeline.slice(-MAX_TIMELINE),
    tasks: tasks.map((t) => ({
      ...t,
      steps: t.steps.map((s) => (s.output ? { ...s, output: shortStepOutput(s.output) } : s))
    }))
  }
}

/** What a page wrote is as little to be trusted after it was saved. */
function cleanSavedPointed(o: { pointed?: PointedElement[] } | null | undefined): void {
  if (!o || !('pointed' in o)) return
  const list = cleanPointedList(o.pointed)
  if (list.length) o.pointed = list
  else delete o.pointed
}

export class ProjectStore {
  constructor(private readonly dir: string) {}

  private file = (path: string): string => join(this.dir, 'projects', `${projectKey(path)}.json`)
  private recentFile = (): string => join(this.dir, 'recent-projects.json')

  snapshotDir(path: string): string {
    return join(this.dir, 'snapshots', `${projectKey(path)}.git`)
  }

  backupDir(path: string): string {
    return join(this.dir, 'backups', projectKey(path))
  }

  async load(path: string): Promise<ProjectData> {
    const data = await readJson<ProjectData | null>(this.file(path), null)
    if (!data || data.version !== 1) return emptyProject(path)
    // A task can't still be running after a restart.
    for (const t of data.tasks) {
      if (t.outcome === 'running') {
        t.outcome = 'stopped'
        for (const s of t.steps) if (s.status === 'running' || s.status === 'waiting') s.status = 'skipped'
      }
    }
    // Nor can the queue: it is paused (never resumed on its own), and the request it was running counts as stopped.
    if (!Array.isArray(data.queue)) delete data.queue
    if (data.queue) {
      for (const item of data.queue) {
        if (item.status === 'running') {
          item.status = 'stopped'
          item.note = QUEUE_CLOSED_WHY
        }
      }
    }
    for (const i of data.timeline) if (i.kind === 'user') cleanSavedPointed(i)
    for (const t of data.tasks) cleanSavedPointed(t.request)
    data.queue?.forEach(cleanSavedPointed)
    if (data.queueState === 'running') {
      data.queueState = 'paused'
      data.queuePausedWhy = QUEUE_CLOSED_WHY
    }
    return { ...emptyProject(path), ...data, path }
  }

  save(data: ProjectData): Promise<void> {
    return writeJsonAtomic(this.file(data.path), trimForSave(data), { compact: true })
  }

  async recent(): Promise<ProjectInfo[]> {
    const list = await readJson<ProjectInfo[]>(this.recentFile(), [])
    return Array.isArray(list) ? list.sort((a, b) => b.lastOpened - a.lastOpened) : []
  }

  /** The recent list's read-modify-writes, one at a time (a touch from the window and one from the phone must not lose a flag). */
  private recentTail: Promise<unknown> = Promise.resolve()
  private recentChange<T>(fn: () => Promise<T>): Promise<T> {
    const result = this.recentTail.then(fn)
    this.recentTail = result.then(
      () => undefined,
      () => undefined
    )
    return result
  }

  /**
   * Puts the project first in the recent list. `openedHere` is true only when this computer's own window opened or
   * created it; it is never taken from `info`, and an entry that already counts as opened here keeps that (an entry
   * written before the field existed counts as opened here, and is now written as such).
   */
  touch(info: Pick<ProjectInfo, 'path' | 'name' | 'lastOpened'>, openedHere = false): Promise<ProjectInfo[]> {
    return this.recentChange(async () => {
      const key = resolve(info.path).toLowerCase()
      const old = await this.recent()
      const prev = old.find((p) => resolve(p.path).toLowerCase() === key)
      const entry: ProjectInfo = {
        path: info.path,
        name: info.name,
        lastOpened: info.lastOpened,
        openedHere: openedHere === true || (prev ? prev.openedHere !== false : false)
      }
      const list = [entry, ...old.filter((p) => resolve(p.path).toLowerCase() !== key)].slice(0, MAX_RECENT)
      await writeJsonAtomic(this.recentFile(), list)
      return list
    })
  }

  /** Marks the project as opened on this computer (its window opened it, perhaps when it was already open). A project not in the list is left out. */
  markOpenedHere(path: string): Promise<ProjectInfo[]> {
    return this.recentChange(async () => {
      const key = resolve(path).toLowerCase()
      const list = await this.recent()
      const prev = list.find((p) => resolve(p.path).toLowerCase() === key)
      if (!prev || prev.openedHere === true) return list
      prev.openedHere = true
      await writeJsonAtomic(this.recentFile(), list)
      return list
    })
  }

  /** Whether the project may be browsed from the phone: in the recent list and opened on this computer (missing field: yes). */
  async openedHere(path: string): Promise<boolean> {
    const key = resolve(path).toLowerCase()
    const prev = (await this.recent()).find((p) => resolve(p.path).toLowerCase() === key)
    return !!prev && prev.openedHere !== false
  }

  forget(path: string): Promise<ProjectInfo[]> {
    return this.recentChange(async () => {
      const key = resolve(path).toLowerCase()
      const list = (await this.recent()).filter((p) => resolve(p.path).toLowerCase() !== key)
      await writeJsonAtomic(this.recentFile(), list)
      return list
    })
  }
}
