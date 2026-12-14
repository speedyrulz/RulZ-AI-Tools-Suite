import { create } from 'zustand'
import type { Computer } from '../lib/computers'
import type { Observation } from '../lib/notifier'
import { link, type RemoteLink } from '../lib/remote'
import { EMPTY_SUMMARY, Watcher, WatcherSet, type WatchSummary } from '../lib/watchers'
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

let observer: ((computer: Computer, o: Observation) => void) | null = null
let active = true
let keepInBackground = false
/** What the workspace showed of the computer that was just on screen: a new watcher shows it until it has connected. */
let seed: { id: string; summary: Partial<WatchSummary> } | null = null

const watchers = new WatcherSet((computer) => {
  const s = seed?.id === computer.id ? seed.summary : undefined
  seed = null
  return new Watcher(computer, useLink.getState().device, hooks, undefined, s)
})

const hooks = {
  changed: (w: Watcher): void => {
    if (watchers.watchers.get(w.computer.id) !== w) return
    w.link.backgroundIdle = !active && !w.summary.running
    useWatchers.setState((s) => ({ summaries: { ...s.summaries, [w.computer.id]: w.summary } }))
  },
  observed: (w: Watcher, o: Observation): void => {
    if (watchers.watchers.get(w.computer.id) === w) observer?.(w.computer, o)
  },
  denied: (w: Watcher, reason: string): void => {
    if (watchers.watchers.get(w.computer.id) === w) useLink.getState().setDenied(w.computer.id, reason)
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
  if (s.currentId !== prev.currentId && prev.currentId && s.computers.some((c) => c.id === prev.currentId)) {
    const ws = useWorkspace.getState()
    const task = [...ws.tasks].reverse().find((t) => t.outcome === 'running')
    seed = {
      id: prev.currentId,
      summary: ws.project
        ? { project: { path: ws.project.path, name: ws.project.name }, running: ws.running, task: task ? { id: task.id, title: task.title } : null, prompt: ws.prompt }
        : {}
    }
  }
  if (s.loaded !== prev.loaded || s.computers !== prev.computers || s.currentId !== prev.currentId) sync()
})

/** Where the watchers' observations go (the notifications). */
export function setWatchObserver(fn: (computer: Computer, o: Observation) => void): void {
  observer = fn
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

/** A watched computer's summary, or an empty one. */
export function summaryOf(id: string): WatchSummary {
  return useWatchers.getState().summaries[id] ?? EMPTY_SUMMARY
}
