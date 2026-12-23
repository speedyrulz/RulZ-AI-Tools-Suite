// Picture previews: Windows' own thumbnails, a few at a time, kept in memory up to a limit.
import { win32 } from 'node:path'
import type { FileSystem } from './fileSystem'
import { isShellSafe } from './paths'

export interface ThumbnailDeps {
  fs: FileSystem
  /** A data URL, or null when Windows has no preview. */
  make: (path: string, size: number) => Promise<string | null>
  atOnce?: number
  maxBytes?: number
  timeoutMs?: number
}

/** A preview of a program or a shortcut is only its icon, or that of another file. */
const NO_PREVIEW = new Set(['.exe', '.com', '.scr', '.msi', '.dll', '.lnk', '.url', '.bat', '.cmd', '.ps1'])
const MAX_ENTRIES = 5000

export class Thumbnails {
  private readonly kept = new Map<string, string | null>()
  private readonly waiting = new Map<string, Promise<string | null>>()
  private readonly queue: (() => void)[] = []
  private bytes = 0
  private running = 0

  constructor(private readonly deps: ThumbnailDeps) {}

  async get(path: string, size: number, modified: number | null): Promise<string | null> {
    if (NO_PREVIEW.has(win32.extname(path).toLowerCase()) || !isShellSafe(path)) return null
    const edge = Math.round(Math.min(512, Math.max(32, size)))
    const key = `${path.toLowerCase()}|${edge}|${modified}`
    const old = this.kept.get(key)
    if (old !== undefined) {
      // used again: the last one to go
      this.kept.delete(key)
      this.kept.set(key, old)
      return old
    }
    let job = this.waiting.get(key)
    if (!job) {
      job = this.make(path, edge)
        .then((url) => {
          this.keep(key, url)
          return url
        })
        .finally(() => this.waiting.delete(key))
      this.waiting.set(key, job)
    }
    return job
  }

  private async make(path: string, size: number): Promise<string | null> {
    if (this.running >= (this.deps.atOnce ?? 4)) await new Promise<void>((go) => this.queue.push(go))
    else this.running++
    let timer: NodeJS.Timeout | undefined
    try {
      const picture = async (): Promise<string | null> => ((await this.deps.fs.lstat(path)).isFile() ? this.deps.make(path, size) : null)
      // a file Windows never answers about must not keep its place for good
      const late = new Promise<null>((give) => {
        timer = setTimeout(() => give(null), this.deps.timeoutMs ?? 15_000)
      })
      return await Promise.race([picture(), late])
    } catch {
      return null
    } finally {
      clearTimeout(timer)
      // the place goes straight to the next one; the newest first, as it is the one on the screen
      const next = this.queue.pop()
      if (next) next()
      else this.running--
    }
  }

  private keep(key: string, url: string | null): void {
    this.kept.set(key, url)
    this.bytes += url?.length ?? 0
    for (const [k, v] of this.kept) {
      if (this.bytes <= (this.deps.maxBytes ?? 96 * 1024 * 1024) && this.kept.size <= MAX_ENTRIES) break
      this.kept.delete(k)
      this.bytes -= v?.length ?? 0
    }
  }
}
