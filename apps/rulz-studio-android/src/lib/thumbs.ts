// Thumbnails and previews arrive as base64 JPEG from the computer, one request each. This keeps the last few hundred as
// data URLs, never asks for one twice at the same time, and asks for only a few at once, so a screen of thumbnails
// does not put hundreds of requests on the connection (and so the newest scroll position is served first).

export class PictureCache {
  private readonly cache = new Map<string, string | null>()
  private readonly inflight = new Map<string, Promise<string | null>>()
  private readonly waiting: (() => void)[] = []
  private running = 0

  constructor(
    private readonly fetchOne: (id: string) => Promise<string | null>,
    private readonly max = 400,
    private readonly concurrency = 4
  ) {}

  /** The picture if it is already here (a data URL), null when the computer said it is gone, undefined when unknown. */
  peek(id: string): string | null | undefined {
    if (!this.cache.has(id)) return undefined
    const v = this.cache.get(id) ?? null
    // Most recently used goes to the end.
    this.cache.delete(id)
    this.cache.set(id, v)
    return v
  }

  load(id: string): Promise<string | null> {
    const have = this.peek(id)
    if (have !== undefined) return Promise.resolve(have)
    const running = this.inflight.get(id)
    if (running) return running
    const p = this.schedule(id).finally(() => this.inflight.delete(id))
    this.inflight.set(id, p)
    return p
  }

  /** Drops one picture (its file changed) or everything. */
  forget(id?: string): void {
    if (id === undefined) this.cache.clear()
    else this.cache.delete(id)
  }

  get size(): number {
    return this.cache.size
  }

  private async schedule(id: string): Promise<string | null> {
    if (this.running >= this.concurrency) await new Promise<void>((resolve) => this.waiting.push(resolve))
    this.running++
    try {
      const b64 = await this.fetchOne(id)
      const url = b64 ? `data:image/jpeg;base64,${b64}` : null
      this.cache.set(id, url)
      while (this.cache.size > this.max) this.cache.delete(this.cache.keys().next().value as string)
      return url
    } finally {
      this.running--
      this.waiting.shift()?.()
    }
  }
}
