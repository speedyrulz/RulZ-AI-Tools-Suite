import { create } from 'zustand'
import type { Computer } from '../lib/computers'
import type { Observation } from '../lib/notifier'
import { runningTask } from '../lib/projectState'
import { link, type RemoteLink } from '../lib/remote'
import type { RunSeen } from '../lib/runWatch'
import { Watcher, WatcherSet, type WatchSummary } from '../lib/watchers'
import { useLink } from './link'
import { useWorkspace } from './workspace'

// The watchers of every saved computer that isn't on screen (see lib/watchers.ts). They never touch the screen
// stores; the Computers page reads their summaries, and the notifications (stores/alerts.ts) their observations.
//
// They run while the app is open. With the app in the background they keep running only while "Stay connected
// in the background" is on (stores/alerts.ts says so with setKeepInBackground); otherwise they stop, and start
// again when the app comes back.

interface WatchersState {
  /** By computer id. */
  summaries: Record<string, WatchSummary>
}

export const useWatchers = create<WatchersState>(() => ({ summaries: {} }))

/** Where the watchers report to: their states, what their queues and practice batches do, and tasks a stopped watcher saw running but couldn't report. */
export interface WatchObserver {
  observe: (computer: Computer, o: Observation) => void
  runs: (computer: Computer, seen: RunSeen) => void
  carry: (computerId: string, taskIds: string[]) => void
}

let observer: WatchObserver | null = null
/** Tasks handed over by watchers that stopped before the observer was set. */
const pendingCarry = new Map<string, string[]>()
let active = true
let keepInBackground = false

// A computer that just left the screen: its watcher shows what the workspace showed until it has connected (WatcherSet.seed).
const watchers = new WatcherSet((computer, seed) => new Watcher(computer, useLink.getState().device, hooks, undefined, seed))

const hooks = {
  changed: (w: Watcher): void => {
    if (watchers.watchers.get(w.computer.id) !== w) return
    w.link.backgroundIdle = !active && !w.summary.running
    useWatchers.setState((s) => ({ summaries: { ...s.summaries, [w.computer.id]: w.summary } }))
  },
  observed: (w: Watcher, o: Observation): boolean => {
    if (watchers.watchers.get(w.computer.id) !== w) return true
    if (!observer) return false
    observer.observe(w.computer, o)
    return true
  },
  runs: (w: Watcher, seen: RunSeen): boolean => {
    if (watchers.watchers.get(w.computer.id) !== w) return true
    if (!observer) return false
    observer.runs(w.computer, seen)
    return true
  },
  denied: (w: Watcher, reason: string): void => {
    if (watchers.watchers.get(w.computer.id) === w) useLink.getState().setDenied(w.computer.id, reason)
  },
  unreported: (w: Watcher, taskIds: string[]): void => {
    if (watchers.watchers.get(w.computer.id) !== w) return
    if (observer) observer.carry(w.computer.id, taskIds)
    else pendingCarry.set(w.computer.id, [...(pendingCarry.get(w.computer.id) ?? []), ...taskIds])
  }
}

function sync(): void {
  const { loaded, computers, currentId } = useLink.getState()
  watchers.sync(computers, currentId, loaded && (active || keepInBackground))
  const summaries: Record<string, WatchSummary> = {}
  for (const [id, w] of watchers.watchers) summaries[id] = w.summary
  useWatchers.setState({ summaries })
}

useLink.subscribe((s, prev) => {
  if (s.device !== prev.device) for (const w of watchers.watchers.values()) w.setDevice(s.device)
  if (s.currentId !== prev.currentId && prev.currentId && s.computers.some((c) => c.id === prev.currentId)) {
    const ws = useWorkspace.getState()
    const task = runningTask(ws.tasks)
    watchers.seed(
      prev.currentId,
      ws.project
        ? { project: { path: ws.project.path, name: ws.project.name }, running: ws.running, task: task ? { id: task.id, title: task.title } : null, prompt: ws.prompt }
        : {}
    )
  }
  if (s.loaded !== prev.loaded || s.computers !== prev.computers || s.currentId !== prev.currentId) sync()
})

/** Where the watchers' observations go (the notifications). What watchers saw before it was set is handed over now. */
export function setWatchObserver(o: WatchObserver): void {
  observer = o
  for (const [id, ids] of pendingCarry) o.carry(id, ids)
  pendingCarry.clear()
  watchers.replayRuns((w, seen) => o.runs(w.computer, seen))
  watchers.replay((w, obs) => o.observe(w.computer, obs))
}

/** Hands every watcher's current state (or only computer `only`'s) to the observer again (e.g. notifications became allowed: what failed to post is posted now). */
export function observeWatchersAgain(only?: string): void {
  const o = observer
  if (o) watchers.replay((w, obs) => { if (!only || w.computer.id === only) o.observe(w.computer, obs) })
}

/** Whether the watchers keep running while the app is in the background (owner's Decision 5). */
export function setKeepInBackground(keep: boolean): void {
  if (keep === keepInBackground) return
  keepInBackground = keep
  sync()
}

/** The app came to the front or went to the background. */
export function setAppActive(isActive: boolean): void {
  active = isActive
  for (const w of watchers.watchers.values()) w.link.backgroundIdle = !active && !w.summary.running
  sync()
}

export function watcherFor(id: string): Watcher | undefined {
  return watchers.watchers.get(id)
}

/** Every connection: the computer on screen's and each watcher's. Lifecycle hooks (app resume) go through here so no watcher misses one. */
export function allLinks(): RemoteLink[] {
  return [link, ...[...watchers.watchers.values()].map((w) => w.link)]
}
