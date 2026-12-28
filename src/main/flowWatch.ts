import { watch, type FSWatcher } from 'node:fs'
import { stat } from 'node:fs/promises'
import { join } from 'node:path'
import type { RunId } from '@shared/flow/window'
import type { RunnerInfo } from '../runner/lock'
import { runIdOf } from './flowFiles'
import { SETTLED_EVERY_MS } from './flowNotices'

// While the Workflows window is open: tells it when the list of runs or a run changed (`changed` of window.ts). The
// folder of runs.json and each run folder are watched (folders, not state.json: it is replaced by a rename, and a watch
// on the file goes dead), and the times of the files are looked at every second besides, since a watch can miss things
// (network drives, a folder made later). What cannot be read right now is looked at again on the next tick. The list of
// runs only grows, so one that is done or closed is looked at once a minute, or when its watch says something.

export type Change = { overview: boolean; run: RunId | null }

export interface WatchDeps {
  userData: string
  runs(): Promise<string[]>
  alive(): Promise<RunnerInfo | 'unknown' | null>
  emit(change: Change): void
  /** The run is over and nothing of it is left to wait for. Without this each run is looked at every time. */
  settled?(folder: string): Promise<boolean>
  /** Tests give their own; null when the folder cannot be watched. `onGone`: the watch broke and was closed. */
  watchDir?(dir: string, onChange: () => void, onGone: () => void): { close(): void } | null
  everyMs?: number
  /** How long after a watch event the files are looked at. */
  settleMs?: number
  /** The clock for the slower looks, in ms (tests only). */
  now?(): number
}

/** What is known of a run folder from the last look. */
interface Seen {
  sig: string
  /** Asked once its files stayed the same for a look; null until then. */
  settled: boolean | null
  /** Not looked at before this time (a settled run). */
  restUntil: number
}

/** At most this many run folders are watched; the rest are looked at by the tick only. */
const WATCH_MAX = 64
const FILES = ['state.json', 'events.jsonl', 'workflow.json']

function realWatch(dir: string, onChange: () => void, onGone: () => void): { close(): void } | null {
  try {
    const w: FSWatcher = watch(dir, { persistent: false }, () => onChange())
    w.on('error', () => {
      w.close()
      onGone()
    })
    return w
  } catch {
    return null
  }
}

/** The times and sizes of some files: a text that changes when one of them does; null when one cannot be read now. */
async function signature(dir: string, names: string[]): Promise<string | null> {
  const parts: string[] = []
  for (const n of names) {
    try {
      const st = await stat(join(dir, n))
      parts.push(`${st.mtimeMs}:${st.size}`)
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code !== 'ENOENT') return null
      parts.push('-')
    }
  }
  return parts.join('|')
}

export class FlowWatch {
  private timer: ReturnType<typeof setInterval> | null = null
  private soon: ReturnType<typeof setTimeout> | null = null
  private busy: Promise<void> | null = null
  private again = false
  private first = true
  private list: string | null = null
  private live: string | null = null
  private readonly seen = new Map<string, Seen>()
  private readonly watchers = new Map<string, { close(): void }>()

  constructor(private readonly d: WatchDeps) {}

  get running(): boolean {
    return this.timer !== null
  }

  start(): void {
    if (this.timer) return
    // (a look still under way from before the last stop may have noted things: they are taken anew)
    this.first = true
    this.seen.clear()
    this.list = null
    this.live = null
    this.timer = setInterval(() => void this.tick().catch(() => undefined), this.d.everyMs ?? 1000)
    this.timer.unref?.()
    this.watchFolder(join(this.d.userData, 'flow'))
    void this.tick().catch(() => undefined)
  }

  stop(): void {
    this.gen++
    if (this.timer) clearInterval(this.timer)
    if (this.soon) clearTimeout(this.soon)
    this.timer = null
    this.soon = null
    for (const w of this.watchers.values()) w.close()
    this.watchers.clear()
    this.seen.clear()
    this.list = null
    this.live = null
  }

  /** Counts the stops. */
  private gen = 0

  private watchFolder(dir: string): void {
    // (not after stop(): a look that was under way then must not watch again)
    if (!this.timer || this.watchers.has(dir)) return
    const w = (this.d.watchDir ?? realWatch)(
      dir,
      () => this.wake(dir),
      // (made again at a later look; the tick sees the changes meanwhile)
      () => {
        if (this.watchers.get(dir) === w) this.watchers.delete(dir)
      }
    )
    if (w) this.watchers.set(dir, w)
  }

  /**
   * Something changed in a watched folder, or the user asked something of its run: a look a moment later, once the writes
   * have settled. The run does not rest then.
   */
  wake(dir: string): void {
    const seen = this.seen.get(dir)
    if (seen) seen.restUntil = 0
    if (!this.timer || this.soon) return
    this.soon = setTimeout(() => {
      this.soon = null
      void this.tick().catch(() => undefined)
    }, this.d.settleMs ?? 150)
  }

  /** Looks at the files, and tells the window what changed since the last look. The first look only takes note. */
  tick(): Promise<void> {
    // (one look at a time: a tick asked meanwhile is one more look after it, and resolves with it)
    if (this.busy) {
      this.again = true
      return this.busy
    }
    this.busy = (async () => {
      try {
        do {
          this.again = false
          await this.look()
        } while (this.again && this.timer)
      } finally {
        this.busy = null
      }
    })()
    return this.busy
  }

  private async look(): Promise<void> {
    // (a look that was under way at a stop() leaves everything as it is from there on)
    const gen = this.gen
    const stale = (): boolean => gen !== this.gen
    const changes: Change[] = []
    let overview = false
    const flowDir = join(this.d.userData, 'flow')
    const list = await signature(flowDir, ['runs.json'])
    if (stale()) return
    let folders: string[] = []
    try {
      folders = await this.d.runs()
    } catch {
      // (tried again on the next tick)
      return
    }
    if (stale()) return
    if (list !== null && list !== this.list) {
      if (this.list !== null) overview = true
      this.list = list
    }
    const info = await this.d.alive().catch(() => 'unknown' as const)
    if (stale()) return
    const live = info === null ? '' : info === 'unknown' ? '?' : runIdOf(info.folder)
    const ids = new Set<string>()
    if (this.live !== null && live !== this.live) {
      overview = true
      for (const id of [this.live, live]) if (/^[0-9a-f]{16}$/.test(id)) ids.add(id)
    }
    this.live = live
    const now = (this.d.now ?? (() => performance.now()))()
    for (const f of folders) {
      const id = runIdOf(f)
      const was = this.seen.get(f)
      // (one that a runner works on, may work on or has just left does not rest)
      const mayRest = live !== '?' && id !== live && !ids.has(id)
      if (was && mayRest && now < was.restUntil) continue
      // (set before the files are looked at: what the watch says from here on ends the rest)
      if (was) was.restUntil = was.settled && mayRest ? now + SETTLED_EVERY_MS : 0
      const sig = await signature(f, FILES)
      if (stale()) return
      if (sig === null) {
        if (was) was.restUntil = 0
        continue
      }
      if (was?.sig === sig) {
        // (it rests from the next look on, if the files are still these: they may have changed while this is asked)
        if (was.settled !== null) continue
        was.settled = (await this.d.settled?.(f).catch(() => false)) ?? false
        if (stale()) return
        continue
      }
      this.seen.set(f, { sig, settled: null, restUntil: 0 })
      if (was) ids.add(id)
    }
    for (const f of [...this.seen.keys()]) if (!folders.includes(f)) this.seen.delete(f)
    // The newest folders are watched; one that left the list is let go.
    const keep = new Set(folders.slice(-WATCH_MAX))
    for (const [dir, w] of this.watchers) {
      if (dir !== flowDir && !keep.has(dir)) {
        w.close()
        this.watchers.delete(dir)
      }
    }
    // (a watch that broke is made again here)
    this.watchFolder(flowDir)
    for (const f of keep) this.watchFolder(f)
    if (this.first) {
      this.first = false
      return
    }
    for (const id of ids) changes.push({ overview: true, run: id })
    if (!changes.length && overview) changes.push({ overview: true, run: null })
    for (const c of changes) this.d.emit(c)
  }
}
