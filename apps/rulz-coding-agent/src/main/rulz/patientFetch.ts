// fetch for requests that may stay silent for a long time: a model that takes many minutes to load, a long summary.

/** What fetch takes as `dispatcher`; Node has no public way to make one without the undici package. */
type Dispatcher = NonNullable<RequestInit extends { dispatcher?: infer D } ? D : never>

let made: Dispatcher | null | undefined

/**
 * A connection pool without a limit on how long the server may stay silent. Node's own fetch gives up after 5 minutes without
 * headers or data, long before the limits in `timeouts` (client.ts), so whoever uses this must set a limit of their own.
 * It is made from the class of fetch's own pool. Null when that can't be done (another Node version keeps it differently):
 * then fetch works as usual, with its 5 minutes.
 */
export function patientDispatcher(): Dispatcher | null {
  if (made !== undefined) return made
  made = null
  try {
    // Node loads its fetch, and with it the pool, at the first use.
    void fetch('data:,').catch(() => undefined)
    const known = globalThis as unknown as Record<symbol, object | undefined>
    for (const key of ['undici.globalDispatcher.1', 'undici.globalDispatcher.2']) {
      const pool = known[Symbol.for(key)]
      // Only an Agent (or EnvHttpProxyAgent) takes these options; a newer Node may keep a wrapper under the old name.
      if (!pool || !/Agent$/.test(pool.constructor.name)) continue
      const agent = new (pool.constructor as new (o: object) => Dispatcher)({ headersTimeout: 0, bodyTimeout: 0 })
      if (typeof (agent as { dispatch?: unknown }).dispatch !== 'function') continue
      made = agent
      break
    }
  } catch {
    // Without it: fetch's own limits.
  }
  return made
}

/** fetch without its own 5-minute limits (see patientDispatcher). */
export function patientFetch(url: string, init: RequestInit): Promise<Response> {
  const dispatcher = patientDispatcher()
  return fetch(url, dispatcher ? ({ ...init, dispatcher } as RequestInit) : init)
}
