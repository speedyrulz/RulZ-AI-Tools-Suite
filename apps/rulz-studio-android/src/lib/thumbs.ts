// Thumbnails and previews arrive as base64 JPEG from the computer, one request each. This keeps the last few hundred as
// data URLs, never asks for one twice at the same time, and asks for only a few at once, so a screen of thumbnails
// does not put hundreds of requests on the connection (and so the newest scroll position is served first).
//
// Only a definite "it is gone" answer (null from the computer) is kept as null. A request that failed (the connection
// dropped, the computer was busy) is not kept: the next load asks again. Pictures that were gone are asked for again
// after a reconnection (forgetMissing), and everything is dropped when the phone talks to another computer (clear),
// because ids are only unique per computer.

export class PictureCache {
  private readonly cache = new Map<string, string | null>()
  private readonly inflight = new Map<string, Promise<string | null>>()
  private readonly waiting: (() => void)[] = []
  private running = 0
  /** Counts clear() calls: an answer that comes back after one belongs to the old computer and is not kept. */
  private generation = 0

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
    const p: Promise<string | null> = this.schedule(id).finally(() => {
      if (this.inflight.get(id) === p) this.inflight.delete(id)
    })
    this.inflight.set(id, p)
    return p
  }

  /** Drops one picture (its file changed). */
  forget(id: string): void {
    this.cache.delete(id)
  }

  /** Drops the pictures the computer said were gone, so they are asked for again (after a reconnection). */
  forgetMissing(): void {
    for (const [id, v] of [...this.cache]) if (v === null) this.cache.delete(id)
  }

  /** Drops everything, also what is still on its way: for when the phone talks to another computer. */
  clear(): void {
    this.generation++
    this.cache.clear()
    this.inflight.clear()
  }

  get size(): number {
    return this.cache.size
  }

  private async schedule(id: string): Promise<string | null> {
    // Taken now, not after the wait: a request that waited through a clear() belongs to the computer before it.
    const generation = this.generation
    if (this.running >= this.concurrency) {
      await new Promise<void>((resolve) => this.waiting.push(resolve))
      if (generation !== this.generation) {
        // Not asked for: the cache was cleared (another computer) while this one waited. Its place goes on to the next.
        this.waiting.shift()?.()
        throw new Error('The picture was not asked for: the phone moved to another computer.')
      }
    }
    this.running++
    try {
      const b64 = await this.fetchOne(id)
      // null is the computer's "gone"; anything else that is not a picture is a failure, which is not kept.
      if (b64 !== null && (typeof b64 !== 'string' || b64 === '')) throw new Error('The computer sent no picture.')
      const url = b64 === null ? null : `data:image/jpeg;base64,${b64}`
      if (generation === this.generation) {
        this.cache.set(id, url)
        while (this.cache.size > this.max) this.cache.delete(this.cache.keys().next().value as string)
      }
      return url
    } finally {
      this.running--
      this.waiting.shift()?.()
    }
  }
}
