// The last /object_info answer (several MB with many custom nodes), shared by the capabilities, the merges and the sweeps.
// One entry only: the app talks to one server at a time.

export interface ObjectInfoClient {
  objectInfo(): Promise<Record<string, unknown>>
}

type Info = Record<string, unknown>

export class ObjectInfoCache {
  private entry: { url: string; at: number; data: Info } | null = null
  /** The newest request that has not answered yet. */
  private flight: { url: string; data: Promise<Info> } | null = null
  private readonly ttlMs: number
  private readonly now: () => number

  constructor(o: { ttlMs?: number; now?: () => number } = {}) {
    this.ttlMs = o.ttlMs ?? 60_000
    this.now = o.now ?? Date.now
  }

  private valid(url: string): Info | null {
    const e = this.entry
    return e && e.url === url && this.now() - e.at < this.ttlMs ? e.data : null
  }

  /** True when get(url) would not ask the server itself (cached, or joining a request): the answer may be a bit old. */
  has(url: string): boolean {
    return this.valid(url) !== null || this.flight?.url === url
  }

  /** `fresh` always asks the server: a request that is already under way may have missed a file added just now. */
  async get(url: string, client: ObjectInfoClient, fresh = false): Promise<Info> {
    if (!fresh) {
      const data = this.valid(url)
      if (data) return data
      if (this.flight?.url === url) return this.flight.data
    }
    const flight = { url, data: client.objectInfo() }
    this.flight = flight
    try {
      const data = await flight.data
      // Not after clear() or a newer request: this answer may be older than what they stand for.
      if (this.flight === flight) this.entry = { url, at: this.now(), data }
      return data
    } finally {
      if (this.flight === flight) this.flight = null
    }
  }

  /** Forgets everything, for example after the app's own server was restarted. A request under way does not refill it. */
  clear(): void {
    this.entry = null
    this.flight = null
  }
}
