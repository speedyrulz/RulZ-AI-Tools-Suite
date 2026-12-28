// The llama.cpp updater (Settings, Engine): types shared by main (src/main/engine/updater.ts) and the window.
import type { AppSettings, EngineInfo } from './types'

export type EngineBuildState = 'building' | 'ready' | 'failed' | 'cancelled'

/** One build the updater made (settings.engineBuilds). */
export interface EngineBuildRecord {
  /** The build folder, e.g. C:\coding\llama.cpp\build-cuda-b13171. */
  dir: string
  /** The folder holding llama-server.exe inside it (what settings.enginePath is set to on a switch). */
  exeDir: string
  /** The llama.cpp build number it was made from. */
  build: number
  /** Short commit hash it was made from ('' = not known). */
  commit: string
  createdAt: number
  state: EngineBuildState
  /** The exact cmake configure arguments. */
  cmakeArgs: string[]
  /** Why it failed, or a warning; '' = none. */
  note: string
}

/** What Check found. */
export interface EngineUpdateCheck {
  /** The build in use (from llama-server --version). */
  installed: { build: number | null; commit: string | null; exePath: string | null }
  /** The llama.cpp checkout the build in use was made from; null when there is none (see `problem`). */
  checkout: { dir: string; buildDir: string; head: number; branch: string | null } | null
  /** The newest b<N> build release of ggml-org/llama.cpp; null when it could not be looked up (see `newestError`). */
  newest: { tag: string; build: number } | null
  newestError: string | null
  /** The remote that points at ggml-org/llama.cpp; null = none yet (Update asks to add `upstream`). */
  upstreamRemote: string | null
  /** cmake configure arguments the update would use (the new folder's name is filled in at the start). */
  cmakeArgs: string[] | null
  /** The CMake generator of the build in use (Visual Studio 17 2022, Ninja…); null when not known. */
  generator: string | null
  /** The folder the new build would go in (beside the build folder in use); null when not known. */
  newFolder: string | null
  /** Why no update can be made; null = it can. */
  problem: string | null
  /** True when the newest release is newer than the build in use. */
  updateAvailable: boolean
}

export interface EngineUpdateStatus {
  /** Grows with each snapshot; the window ignores one older than what it has. */
  seq: number
  /** Grows with each accepted update; a new one means a new log. */
  runId: number
  /** An update is running. */
  running: boolean
  /** A switch is running. */
  switching: boolean
  /** Clean up is listing or removing old builds. */
  cleaning: boolean
  /** What the running update is doing ('' when idle). */
  step: string
  /** Cancel works now (only while cmake runs). */
  cancelable: boolean
  /** How the last update ended; null = none since the app started. `cancelled`: the user cancelled it, so it did not fail. */
  outcome: { ok: boolean; message: string; warnings: string[]; build: EngineBuildRecord | null; cancelled?: true } | null
  check: EngineUpdateCheck | null
  builds: EngineBuildRecord[]
  /** The exe folder Switch back returns to ('' = none). */
  previousEngineDir: string
  /** The folder of the llama-server in use (null = none found). */
  currentExeDir: string | null
}

/** A folder Clean up offers to send to the Recycle Bin. */
export interface EngineCleanupItem {
  dir: string
  build: number
  state: EngineBuildState
  /** Size on disk in bytes (0 when the folder is gone). */
  bytes: number
  exists: boolean
}

export type EngineSwitchTarget = { kind: 'build'; dir: string } | { kind: 'previous' }

export type EngineSwitchResult =
  | { ok: true; info: EngineInfo; settings: AppSettings }
  /** Models on this PC are loaded or loading; the window offers "Unload all and switch". */
  | { ok: false; needsUnload: string[] }
  | { ok: false; error: string }

export interface EngineUpdateStartRequest {
  /** The build number the user confirmed (the check's newest release). */
  build: number
  /** The user agreed to add the `upstream` remote. */
  addUpstream: boolean
}

export interface EngineUpdateIpcInvoke {
  'engineUpdate:status': () => EngineUpdateStatus
  /** Looks up the newest release and the checkout (read-only). */
  'engineUpdate:check': () => EngineUpdateStatus
  /** Starts an update (refused with a sentence); progress arrives as engineUpdate:changed and engineUpdate:log. */
  'engineUpdate:start': (req: EngineUpdateStartRequest) => EngineUpdateStatus
  /** Stops the running cmake (only then). */
  'engineUpdate:cancel': () => void
  /** The running or last update's log lines, with the run they belong to. */
  'engineUpdate:log': () => EngineLogSnapshot
  /** `unloadFirst`: unload every model on this PC (inside the same gate hold), then switch. */
  'engineUpdate:switch': (target: EngineSwitchTarget, unloadFirst: boolean) => EngineSwitchResult
  'engineUpdate:cleanupList': () => EngineCleanupItem[]
  /** Sends the named folders (only ones cleanupList offers) to the Recycle Bin. */
  'engineUpdate:cleanup': (dirs: string[]) => { removed: string[]; failed: { dir: string; error: string }[] }
}

export interface EngineUpdateIpcEvents {
  'engineUpdate:changed': EngineUpdateStatus
  'engineUpdate:log': EngineLogLine
}

/** One log line of an update; `index` counts the run's lines from 1. */
export interface EngineLogLine {
  runId: number
  index: number
  line: string
}

/** The log as main has it: the lines kept (the newest LOG_MAX) and the index of the last one. */
export interface EngineLogSnapshot {
  runId: number
  lines: string[]
  lastIndex: number
}

/** The window's copy of the log: the lines, the run they belong to and the index of the last one. */
export interface EngineLogView {
  lines: string[]
  runId: number
  lastIndex: number
}

export const ENGINE_LOG_MAX = 3000

/** A log line event: a new run starts a new log; a line already shown (same or lower index) is dropped. */
export function applyLogLine(view: EngineLogView, e: EngineLogLine): EngineLogView {
  if (e.runId !== view.runId) return { lines: [e.line], runId: e.runId, lastIndex: e.index }
  if (e.index <= view.lastIndex) return view
  const lines = [...view.lines, e.line]
  return { lines: lines.length > ENGINE_LOG_MAX ? lines.slice(-ENGINE_LOG_MAX) : lines, runId: view.runId, lastIndex: e.index }
}

/**
 * The snapshot from engineUpdate:log, applied over what events already brought: lines of the same run with a higher
 * index than the snapshot's last are kept after it. A snapshot of another run than `currentRunId` is ignored.
 */
export function applyLogSnapshot(view: EngineLogView, snap: EngineLogSnapshot, currentRunId: number): EngineLogView {
  if (snap.runId !== currentRunId) return view
  const newer = view.runId === snap.runId && view.lastIndex > snap.lastIndex ? view.lines.slice(-(view.lastIndex - snap.lastIndex)) : []
  const lines = [...snap.lines, ...newer]
  return { lines: lines.slice(-ENGINE_LOG_MAX), runId: snap.runId, lastIndex: Math.max(snap.lastIndex, view.runId === snap.runId ? view.lastIndex : 0) }
}
