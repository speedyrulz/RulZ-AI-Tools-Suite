// Picture thumbnails: asked for only while a tile is on screen, a few at a time, newest request first (the tile you
// scrolled to, not the one you scrolled past), and remembered by path + modified time + size in a bounded cache.
import type { FileManagerApi } from '@shared/types'

export interface ThumbRequest {
  path: string
  /** Edge of the thumbnail in CSS px. */
  edge: number
  modified: number | null
  bytes: number | null
}

export const THUMB_CACHE_MAX = 300
/** Characters of the data URLs kept: large thumbnails are few, small ones many. */
export const THUMB_CACHE_CHARS = 64 * 1024 * 1024
export const THUMB_PARALLEL = 4
export const THUMB_START_DELAY_MS = 80

/** What Windows is asked for: a few fixed sizes, so that a move of the size slider mostly needs no new thumbnail. */
export function thumbEdge(shown: number): number {
  return shown <= 128 ? 128 : shown <= 256 ? 256 : 512
}

/** The box a picture of this shape gets: its longest side is `edge`. */
export function fitted(width: number, height: number, edge: number): { width: number; height: number } {
  const scale = edge / Math.max(width, height, 1)
  return { width: Math.max(1, Math.round(width * scale)), height: Math.max(1, Math.round(height * scale)) }
}

export function thumbKey(r: ThumbRequest): string {
  return `${r.path.toLowerCase()}|${r.modified ?? ''}|${r.bytes ?? ''}|${r.edge}`
}

interface Job {
  req: ThumbRequest
  key: string
  cancelled: boolean
  done: (url: string | null) => void
}

export class ThumbLoader {
  private cache = new Map<string, string | null>()
  private queue: Job[] = []
  private active = 0
  private chars = 0

  constructor(private readonly api: Pick<FileManagerApi, 'thumbnail'>, private readonly parallel = THUMB_PARALLEL, private readonly maxCache = THUMB_CACHE_MAX, private readonly maxChars = THUMB_CACHE_CHARS) {}

  /** What is remembered: undefined when nothing is. */
  peek(r: ThumbRequest): string | null | undefined {
    const key = thumbKey(r)
    if (!this.cache.has(key)) return undefined
    const v = this.cache.get(key) as string | null
    this.cache.delete(key)
    this.cache.set(key, v) // most recently used last
    return v
  }

  get size(): number {
    return this.cache.size
  }

  /** Asks for a thumbnail. The returned function cancels: a tile that left the screen calls it. */
  request(r: ThumbRequest, done: (url: string | null) => void): () => void {
    const key = thumbKey(r)
    const job: Job = { req: r, key, cancelled: false, done }
    const timer = setTimeout(() => {
      if (job.cancelled) return
      this.queue.push(job)
      this.pump()
    }, THUMB_START_DELAY_MS)
    return () => {
      job.cancelled = true
      clearTimeout(timer)
      const at = this.queue.indexOf(job)
      if (at >= 0) this.queue.splice(at, 1)
    }
  }

  private pump(): void {
    while (this.active < this.parallel) {
      const job = this.queue.pop() // the newest first
      if (!job) return
      if (job.cancelled) continue
      const hit = this.peek(job.req)
      if (hit !== undefined) {
        job.done(hit)
        continue
      }
      this.active++
      void this.api
        .thumbnail(job.req.path, job.req.edge, job.req.modified)
        .catch(() => null)
        .then((url) => {
          this.active--
          this.remember(job.key, url)
          if (!job.cancelled) job.done(url)
          this.pump()
        })
    }
  }

  private remember(key: string, url: string | null): void {
    this.chars += (url?.length ?? 0) - (this.cache.get(key)?.length ?? 0)
    this.cache.delete(key)
    this.cache.set(key, url)
    for (const [oldest, old] of this.cache) {
      if (oldest === key || (this.cache.size <= this.maxCache && this.chars <= this.maxChars)) break
      this.cache.delete(oldest)
      this.chars -= old?.length ?? 0
    }
  }
}
