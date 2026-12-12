// Plain calls to /api/v1 (docs/new-ui-contract.md). Reads need no token; every other method sends X-RulZ-Token.
import { readToken } from './store'

export class ApiError extends Error {
  constructor(public readonly status: number, public readonly code: string, message: string, public readonly body?: unknown) {
    super(message)
  }
}

async function parse(r: Response): Promise<unknown> {
  const text = await r.text()
  if (!text) return null
  try {
    return JSON.parse(text)
  } catch {
    return null
  }
}

function fail(r: Response, body: unknown): never {
  const o = (body && typeof body === 'object' ? body : {}) as { error?: string; message?: string }
  throw new ApiError(r.status, o.error ?? String(r.status), o.message ?? `The server answered ${r.status}`, body)
}

export async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const r = await fetch(path, { cache: 'no-store', signal })
  const body = await parse(r)
  if (!r.ok) fail(r, body)
  return body as T
}

export async function sendJson<T>(method: 'POST' | 'PUT' | 'PATCH' | 'DELETE', path: string, data?: unknown): Promise<T> {
  const headers: Record<string, string> = { 'X-RulZ-Token': readToken() }
  if (data !== undefined) headers['content-type'] = 'application/json'
  const r = await fetch(path, { method, headers, body: data === undefined ? undefined : JSON.stringify(data), cache: 'no-store' })
  const body = await parse(r)
  if (!r.ok) fail(r, body)
  return body as T
}

/** A DELETE that is sent even while the page closes (keepalive) and never throws: for ending a server-side session
 * when its view goes away. Best effort: the server also drops idle sessions on its own. */
export function endQuietly(path: string): void {
  try {
    void fetch(path, { method: 'DELETE', headers: { 'X-RulZ-Token': readToken() }, cache: 'no-store', keepalive: true }).catch(() => undefined)
  } catch {
    // nothing to do: the session times out on the server
  }
}

/** A run id in a path: encoded as one segment ("history:x" -> "history%3Ax"). */
export function runPath(id: string, rest = ''): string {
  return `/api/v1/runs/${encodeURIComponent(id)}${rest}`
}

/** A PUT with a raw body (an upload piece). Sends X-RulZ-Token like every write. */
export async function putRaw<T>(path: string, body: Blob, signal?: AbortSignal): Promise<T> {
  const r = await fetch(path, { method: 'PUT', headers: { 'X-RulZ-Token': readToken(), 'content-type': 'application/octet-stream' }, body, cache: 'no-store', signal })
  const answer = await parse(r)
  if (!r.ok) fail(r, answer)
  return answer as T
}
