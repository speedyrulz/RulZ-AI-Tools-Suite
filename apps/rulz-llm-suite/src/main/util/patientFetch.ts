// fetch without its own time limits, for requests to a model server. Node's fetch gives up when a server sends no
// headers, or nothing more of its answer, for 5 minutes. A llama-server sends nothing while a request waits for a busy
// slot, however long that takes. The caller's signal, the server's end and a lost tunnel still end the request.

interface DispatcherLike {
  dispatch: (options: Record<string, unknown>, handler: unknown) => boolean
}

/** Where Node keeps the dispatcher its fetch uses (undici, lib/global.js; the second name is of older versions). */
const GLOBAL_DISPATCHER = [Symbol.for('undici.globalDispatcher.2'), Symbol.for('undici.globalDispatcher.1')]

function globalDispatcher(): DispatcherLike | undefined {
  const all = globalThis as unknown as Record<symbol, DispatcherLike | undefined>
  return GLOBAL_DISPATCHER.map((s) => all[s]).find((d) => typeof d?.dispatch === 'function')
}

/** Node's own dispatcher with both limits off for each request. */
const patient: DispatcherLike = {
  dispatch: (options, handler) => globalDispatcher()!.dispatch({ ...options, headersTimeout: 0, bodyTimeout: 0 }, handler)
}

export function patientFetch(url: string, init?: RequestInit): Promise<Response> {
  // Node makes the dispatcher when one of the fetch classes is first used, and this may be the first use.
  void globalThis.Response
  // Without one (another version of Node may keep it elsewhere) this is a plain fetch.
  if (!globalDispatcher()) return fetch(url, init)
  return fetch(url, { ...init, dispatcher: patient } as RequestInit)
}
