// The app's side of the HTML and SVG preview: starts the preview process (child.ts), gives it the page over a pipe, and kills it.
// Nothing of the app runs there, and the only thing that comes back is a word of a fixed list.
import { type ChildProcess, spawn } from 'node:child_process'
import { mkdtempSync, promises as fs, rmSync } from 'node:fs'
import type { Duplex } from 'node:stream'
import { dirname, join } from 'node:path'
import type { PreviewIpcInvoke, PreviewNews } from '@shared/preview'
import { killTree } from '../engine/process'
import { folderPrefix, MAX_PAGE_BYTES, packPage, PIPE_FD, previewArgs, previewEnv, previewFolderOf, type PreviewWord, WordReader } from './policy'

type Opened = ReturnType<PreviewIpcInvoke['preview:open']>

export interface PreviewDeps {
  /** The app's own window, the only one that may open a preview. */
  mainWindow: () => number | null
  tell: (id: string, news: PreviewNews) => void
  exe: string
  /** The app's folder, where Electron has to be told (see previewArgs). */
  appPath?: string
  tempDir: string
  env?: Record<string, string | undefined>
}

/** How often the preview is checked for a sign of life, and how many checks without one it gets while it starts and later (30 s and 16 s). */
export const CHECK_MS = 2000
export const START_CHECKS = 15
export const QUIET_CHECKS = 8

const ERRORS = {
  start: 'The preview could not be opened.',
  refused: 'The preview was not opened: its protection could not be confirmed.',
  big: 'This page is too big for a preview (over 2 MB).'
}

/** All of its processes at once. Outside Windows it is the leader of a process group of its own. */
function kill(child: ChildProcess, sync: boolean): void {
  if (process.platform === 'win32') return killTree(child.pid, sync)
  try {
    process.kill(-child.pid!, 'SIGKILL')
  } catch {
    // already gone
  }
}

export class PreviewHost {
  /** Ends the open preview; `sync`: waits until it is killed. */
  private stop: ((sync: boolean) => void) | null = null
  private disposed = false
  /** Every preview that is not completely gone yet, by its data folder. */
  private readonly left = new Map<string, ChildProcess>()

  constructor(private readonly deps: PreviewDeps) {}

  open(sender: number, id: unknown, page: unknown): Promise<Opened> {
    if (this.disposed || sender !== this.deps.mainWindow() || typeof id !== 'string' || typeof page !== 'string') return Promise.resolve({ ok: false, error: ERRORS.start })
    if (Buffer.byteLength(page, 'utf8') > MAX_PAGE_BYTES) return Promise.resolve({ ok: false, error: ERRORS.big })
    this.close()
    return new Promise((resolve) => {
      let folder: string
      let child: ChildProcess
      try {
        folder = mkdtempSync(join(this.deps.tempDir, folderPrefix(process.pid)))
        const stdio = ['ignore', 'ignore', 'ignore'] as ('ignore' | 'overlapped')[]
        // On Windows the child's end of a 'pipe' cannot write while a read is waiting, and one always is. Elsewhere the two are the same.
        stdio[PIPE_FD] = 'overlapped'
        child = spawn(this.deps.exe, previewArgs(folder, this.deps.appPath), { cwd: dirname(this.deps.exe), env: previewEnv(this.deps.env ?? process.env), stdio, detached: process.platform !== 'win32' })
      } catch {
        return resolve({ ok: false, error: ERRORS.start })
      }
      this.left.set(folder, child)
      const pipe = child.stdio[PIPE_FD] as Duplex | undefined
      const words = new WordReader()
      let ready = false
      let over = false
      let quiet = 0

      const finish = (news: Exclude<PreviewNews, 'blocked'>, error: string | null = ERRORS.start, sync = false): void => {
        if (over) return
        over = true
        clearInterval(timer)
        if (this.stop === stop) this.stop = null
        if (isAlive(child)) kill(child, sync)
        pipe?.destroy()
        if (ready) this.deps.tell(id, news)
        else resolve(error ? { ok: false, error } : { ok: false })
      }
      // On purpose (another preview, the app hides or quits): no error.
      const stop = (sync: boolean): void => finish('closed', null, sync)
      const timer = setInterval(() => {
        words.tick()
        if (++quiet >= (ready ? QUIET_CHECKS : START_CHECKS)) finish('hung')
      }, CHECK_MS)
      const hear = (word: PreviewWord): void => {
        if (over) return
        quiet = 0
        if (word === 'alive') return
        if (word === 'refused') return finish('crashed', ERRORS.refused)
        if (word === 'blocked') return ready ? this.deps.tell(id, word) : undefined
        if (word !== 'ready') return finish(word)
        if (ready) return
        ready = true
        resolve({ ok: true })
      }
      // Its files are free only once its processes are gone.
      const gone = (): void => {
        finish('crashed')
        void fs.rm(folder, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 }).then(
          () => this.left.delete(folder),
          () => undefined
        )
      }
      child.on('error', gone)
      child.on('exit', gone)
      pipe?.on('error', () => undefined)
      pipe?.on('data', (chunk: Buffer) => {
        if (over) return
        try {
          words.push(chunk).forEach(hear)
        } catch {
          // Not something the preview says.
          finish('crashed')
        }
      })
      this.stop = stop
      pipe?.write(packPage(page))
    })
  }

  close(): void {
    this.stop?.(false)
  }

  /** For when the app quits: waits until everything of it is gone. */
  dispose(): void {
    this.disposed = true
    this.stop?.(true)
    for (const [folder, child] of this.left) {
      if (isAlive(child)) kill(child, true)
      try {
        rmSync(folder, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 })
      } catch {
        // Deleted at the next start (cleanLeftovers).
      }
    }
  }

  /** Deletes the folders of previews whose app crashed. One whose app still runs (another copy) stays. */
  async cleanLeftovers(): Promise<void> {
    const names = await fs.readdir(this.deps.tempDir).catch(() => [])
    for (const name of names) {
      const app = previewFolderOf(name)
      if (!app || app === process.pid || isRunning(app)) continue
      const folder = join(this.deps.tempDir, name)
      try {
        if ((await fs.lstat(folder)).isDirectory()) await fs.rm(folder, { recursive: true, force: true })
      } catch {
        // Still in use: next time.
      }
    }
  }
}

const isAlive = (child: ChildProcess): boolean => !!child.pid && child.exitCode === null && child.signalCode === null

function isRunning(pid: number): boolean {
  try {
    process.kill(pid, 0)
    return true
  } catch (e) {
    return (e as NodeJS.ErrnoException).code === 'EPERM'
  }
}
