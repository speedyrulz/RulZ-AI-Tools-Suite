// HTTP and WebSocket client for one ComfyUI server (checked against ComfyUI 0.48 server.py).
// Adapted from rulz-model-merger src/main/comfy/client.ts at ab0dc32e.
import { randomUUID } from 'node:crypto'
import { WebSocket as WsWebSocket, type RawData } from 'ws'
import type { ApiGraph } from '@shared/types'
import {
  ComfyHttpError,
  type ComfyClient,
  type ComfyEvent,
  type HistoryEntry,
  type QueueState,
  type SystemStats
} from '../contracts'
import { slashed, subfolderNames, withServerNames } from './modelNames'
import {
  describePromptError,
  isWorkflowPath,
  normalizeServerUrl,
  parseBinaryFrame,
  parseHistoryEntry,
  parseQueue,
  parseSocketMessage,
  parseSystemStats,
  parseWorkflowList,
  rec,
  str
} from './parse'

export interface ComfyClientOptions {
  fetch?: typeof fetch
  /** A WebSocket class with the `ws` package's API (tests pass their own). */
  WebSocket?: typeof WsWebSocket
  clientId?: string
  /** Timeout of an ordinary request, ms (default 10 s). */
  timeoutMs?: number
  /** How long a file on its way may stand still, and the timeout of other long requests, ms (default 60 s). */
  longTimeoutMs?: number
  /** Reconnect wait: first and longest, ms (default 1 s doubling to 15 s). */
  reconnectMs?: { initial: number; max: number }
}

/** Extras beyond the contract's ComfyClient (optional there; the scheduler checks for them). */
export interface StudioComfyClient extends ComfyClient {
  /** POST /prompt; `promptId` (a canonical lowercase UUID) is sent as the prompt's id, so a lost answer can be looked
   *  up by it. The answer's prompt_id is returned either way (a server that ignores the field makes its own). */
  queuePrompt(graph: ApiGraph, extra: { previewMethod?: string; promptId?: string }): Promise<{ promptId: string; number: number }>
  /** GET /history?max_items=1: the id of the prompt the server finished last, or null when its history is empty. */
  latestHistoryId(): Promise<string | null>
}

const DEFAULT_TIMEOUT_MS = 10_000
const LONG_TIMEOUT_MS = 60_000
/** Extra time an upload gets for its size: enough for 100 kB per second (a clip of 30 MB over a slow line to a rental). */
export const uploadExtraMs = (bytes: number): number => Math.ceil(bytes / 100)

export function createComfyClient(baseUrl: string, opts: ComfyClientOptions = {}): StudioComfyClient {
  const base = normalizeServerUrl(baseUrl)
  const clientId = opts.clientId ?? randomUUID()
  const fetchFn: typeof fetch = opts.fetch ?? ((input, init) => fetch(input, init))
  const WS = opts.WebSocket ?? WsWebSocket
  const timeoutMs = opts.timeoutMs ?? DEFAULT_TIMEOUT_MS
  const longMs = opts.longTimeoutMs ?? Math.max(timeoutMs, LONG_TIMEOUT_MS)
  const backoff = opts.reconnectMs ?? { initial: 1000, max: 15_000 }
  let objectInfoCache: Promise<Record<string, unknown>> | undefined
  /** Model names as this server spells them, by their '/' form (see modelNames.ts). */
  const listed = new Map<string, string>()

  /** One request with a timeout that stays armed until `read` is done with the body. `read` may call `alive` to start
   *  the time afresh. */
  async function call<T>(path: string, init: RequestInit, read: (res: Response, alive: () => void) => Promise<T>, ms = timeoutMs): Promise<T> {
    const url = `${base}${path}`
    const ctrl = new AbortController()
    let timedOut = false
    const timer = setTimeout(() => {
      timedOut = true
      ctrl.abort()
    }, ms)
    try {
      const res = await fetchFn(url, { ...init, signal: ctrl.signal })
      return await read(res, () => void timer.refresh())
    } catch (e) {
      if (e instanceof ComfyHttpError) throw e
      if (timedOut) throw new ComfyHttpError(`No answer from ${url} after ${Math.round(ms / 1000)} s.`, 0, null)
      const reason = e instanceof Error ? (e.cause instanceof Error ? e.cause.message : e.message) : String(e)
      throw new ComfyHttpError(`Could not reach ${url}: ${reason}`, 0, null)
    } finally {
      clearTimeout(timer)
    }
  }

  async function httpError(res: Response, path: string): Promise<ComfyHttpError> {
    const text = (await res.text()).slice(0, 300)
    return new ComfyHttpError(`${base}${path} answered HTTP ${res.status}${text ? `: ${text}` : ''}`, res.status, text)
  }

  async function jsonBody(res: Response, path: string): Promise<unknown> {
    const text = await res.text()
    try {
      return JSON.parse(text)
    } catch {
      throw new ComfyHttpError(`${base}${path} did not return JSON. Is this a ComfyUI server?`, res.status, text.slice(0, 300))
    }
  }

  function getJson(path: string, ms?: number, missing?: unknown): Promise<unknown> {
    return call(
      path,
      {},
      async (res) => {
        if (res.status === 404 && missing !== undefined) {
          await res.text()
          return missing
        }
        if (!res.ok) throw await httpError(res, path)
        return jsonBody(res, path)
      },
      ms
    )
  }

  function postJson(path: string, body: unknown): Promise<void> {
    return call(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }, async (res) => {
      if (!res.ok) throw await httpError(res, path)
      await res.text()
    })
  }

  function viewPath(file: { filename: string; subfolder: string; type: string }): string {
    const q = new URLSearchParams({ filename: file.filename, subfolder: file.subfolder, type: file.type })
    return `/view?${q.toString()}`
  }

  function connect(onEvent: (e: ComfyEvent) => void): () => void {
    const wsUrl = `${base.replace(/^http/, 'ws')}/ws?clientId=${encodeURIComponent(clientId)}`
    let stopped = false
    let ws: WsWebSocket | undefined
    let timer: ReturnType<typeof setTimeout> | undefined
    let wait = backoff.initial

    const emit = (e: ComfyEvent): void => {
      try {
        onEvent(e)
      } catch {
        /* a listener must not break the stream */
      }
    }

    const open = (): void => {
      if (stopped) return
      const socket = new WS(wsUrl)
      ws = socket
      let opened = false
      let closedReported = false
      socket.on('open', () => {
        if (stopped || ws !== socket) return
        opened = true
        wait = backoff.initial
        emit({ type: 'socket', state: 'open' })
      })
      socket.on('message', (data: RawData, isBinary: boolean) => {
        if (stopped || ws !== socket) return
        if (isBinary) {
          const bytes = toBytes(data)
          const ev = bytes ? parseBinaryFrame(bytes) : null
          if (ev) emit(ev)
          return
        }
        const ev = parseSocketMessage(toBytesText(data))
        if (ev) emit(ev)
      })
      socket.on('error', () => {
        /* a close event follows */
      })
      socket.on('close', () => {
        if (closedReported) return
        closedReported = true
        if (stopped || ws !== socket) return
        if (opened) emit({ type: 'socket', state: 'closed' })
        timer = setTimeout(open, wait)
        wait = Math.min(backoff.max, wait * 2)
      })
    }
    open()

    return () => {
      if (stopped) return
      stopped = true
      if (timer) clearTimeout(timer)
      try {
        // close() on a socket that is still connecting errors; terminate() is safe in every state.
        ws?.terminate()
      } catch {
        /* already closed */
      }
    }
  }

  function objectInfo(): Promise<Record<string, unknown>> {
    if (!objectInfoCache) {
      const p = getJson('/object_info', longMs).then(rec)
      p.catch(() => {
        if (objectInfoCache === p) objectInfoCache = undefined
      })
      objectInfoCache = p
    }
    return objectInfoCache
  }

  /** The node inputs' choices for spelling a job's names, or none after an ordinary timeout: the job must not wait long. */
  async function choices(): Promise<Record<string, unknown>> {
    let timer: ReturnType<typeof setTimeout> | undefined
    const late = new Promise<Record<string, unknown>>((resolve) => {
      timer = setTimeout(() => resolve({}), timeoutMs)
    })
    try {
      return await Promise.race([objectInfo().catch(() => ({})), late])
    } finally {
      clearTimeout(timer)
    }
  }

  return {
    baseUrl: base,
    clientId,

    async systemStats(): Promise<SystemStats> {
      return parseSystemStats(await getJson('/system_stats'))
    },

    objectInfo,

    refresh(): void {
      objectInfoCache = undefined
    },

    async listModels(folder: string): Promise<string[]> {
      const data = await getJson(`/models/${encodeURIComponent(folder)}`, undefined, [])
      const files = Array.isArray(data) ? data.filter((x): x is string => typeof x === 'string') : []
      for (const f of files) listed.set(slashed(f), f)
      return files.map(slashed)
    },

    async modelFolders(): Promise<string[]> {
      const data = await getJson('/models')
      return Array.isArray(data) ? data.filter((x): x is string => typeof x === 'string') : []
    },

    async listWorkflows(): Promise<{ path: string; modified?: number }[]> {
      // 404: the server has no workflows folder yet (nothing was ever saved)
      return parseWorkflowList(await getJson('/api/userdata?dir=workflows&recurse=true&split=false&full_info=true', undefined, []))
    },

    readWorkflow(path: string): Promise<unknown> {
      if (!isWorkflowPath(path)) return Promise.reject(new Error('That is not a file in the workflows folder.'))
      const url = `/api/userdata/${encodeURIComponent(`workflows/${path}`)}`
      return call(url, {}, async (res) => {
        // not jsonBody or httpError: both quote the answer, and a workflow can hold a key
        const text = await res.text()
        if (res.status === 404) return null
        if (!res.ok) throw new ComfyHttpError(`${base} could not read that workflow (HTTP ${res.status}).`, res.status, null)
        try {
          return JSON.parse(text) as unknown
        } catch {
          throw new ComfyHttpError('That workflow file is not readable JSON.', res.status, null)
        }
      })
    },

    async viewMetadata(folder: string, file: string): Promise<Record<string, string> | null> {
      const q = new URLSearchParams({ filename: file })
      const data = await getJson(`/view_metadata/${encodeURIComponent(folder)}?${q.toString()}`, undefined, null)
      if (data === null) return null
      const out: Record<string, string> = {}
      for (const [k, v] of Object.entries(rec(data))) out[k] = typeof v === 'string' ? v : JSON.stringify(v)
      return out
    },

    // Never retried here: a request that timed out may still have been queued.
    async queuePrompt(graph: ApiGraph, extra: { previewMethod?: string; promptId?: string }): Promise<{ promptId: string; number: number }> {
      const path = '/prompt'
      const names = subfolderNames(graph)
      const prompt = names.length > 0 ? withServerNames(graph, names.every((n) => listed.has(n)) ? {} : await choices(), listed) : graph
      const extraData: Record<string, unknown> = {}
      if (extra.previewMethod) extraData.preview_method = extra.previewMethod
      const body: Record<string, unknown> = { prompt, client_id: clientId, extra_data: extraData }
      if (extra.promptId) body.prompt_id = extra.promptId
      return call(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }, async (res) => {
        if (res.status === 400) {
          const text = await res.text()
          let parsed: unknown = null
          try {
            parsed = JSON.parse(text)
          } catch {
            /* not JSON */
          }
          const message = parsed === null ? `${base}${path} answered HTTP 400: ${text.slice(0, 300)}` : describePromptError(parsed)
          throw new ComfyHttpError(message, 400, rec(parsed).node_errors ?? parsed)
        }
        if (!res.ok) throw await httpError(res, path)
        const data = rec(await jsonBody(res, path))
        const promptId = str(data.prompt_id)
        if (!promptId) throw new ComfyHttpError(`${base}${path} did not return a prompt_id.`, res.status, data)
        return { promptId, number: typeof data.number === 'number' ? data.number : 0 }
      })
    },

    async queue(): Promise<QueueState> {
      return parseQueue(await getJson('/queue'))
    },

    async history(promptId: string): Promise<HistoryEntry | null> {
      const data = rec(await getJson(`/history/${encodeURIComponent(promptId)}`))
      const entry = data[promptId]
      return entry === undefined || entry === null ? null : parseHistoryEntry(promptId, entry)
    },

    async latestHistoryId(): Promise<string | null> {
      // ComfyUI keeps the history in finishing order; max_items=1 gives the newest entry
      const keys = Object.keys(rec(await getJson('/history?max_items=1')))
      return keys.length > 0 ? keys[keys.length - 1] : null
    },

    async deletePending(promptIds: string[]): Promise<void> {
      if (promptIds.length === 0) return
      await postJson('/queue', { delete: promptIds })
    },

    async freeMemory(): Promise<void> {
      await postJson('/free', { unload_models: true, free_memory: true })
    },

    async interruptIfRunning(promptId: string): Promise<boolean> {
      const q = parseQueue(await getJson('/queue'))
      if (!q.running.some((r) => r.promptId === promptId)) return false
      // ComfyUI's /interrupt checks the id again itself (interrupt_if_running), so a prompt that just finished is safe.
      await postJson('/interrupt', { prompt_id: promptId })
      return true
    },

    fetchFile(file): Promise<Uint8Array | null> {
      const path = viewPath(file)
      return call(
        path,
        {},
        async (res, alive) => {
          if (res.status === 404) {
            await res.text()
            return null
          }
          if (!res.ok) throw await httpError(res, '/view')
          if (!res.body) return new Uint8Array(await res.arrayBuffer())
          // a long video over a slow line takes minutes: it is given up only when nothing more arrives
          const parts: Uint8Array[] = []
          for await (const part of res.body as unknown as AsyncIterable<Uint8Array>) {
            alive()
            parts.push(part)
          }
          const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0))
          let at = 0
          for (const p of parts) {
            out.set(p, at)
            at += p.length
          }
          return out
        },
        longMs
      )
    },

    uploadImage(name, bytes, o = {}): Promise<{ name: string; subfolder: string }> {
      const path = '/upload/image'
      const form = new FormData()
      form.append('image', new Blob([bytes as Uint8Array<ArrayBuffer>]), name)
      form.append('type', 'input')
      form.append('overwrite', o.overwrite ? 'true' : 'false')
      if (o.subfolder) form.append('subfolder', o.subfolder)
      return call(
        path,
        { method: 'POST', body: form },
        async (res) => {
          if (!res.ok) throw await httpError(res, path)
          const data = rec(await jsonBody(res, path))
          return { name: str(data.name) ?? name, subfolder: str(data.subfolder) ?? '' }
        },
        longMs + uploadExtraMs(bytes.length)
      )
    },

    connect
  }
}

function toBytes(data: RawData): Uint8Array | null {
  if (Buffer.isBuffer(data)) return data
  if (Array.isArray(data)) return Buffer.concat(data)
  if (data instanceof ArrayBuffer) return new Uint8Array(data)
  return null
}

function toBytesText(data: RawData): string {
  const bytes = toBytes(data)
  return bytes ? Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('utf8') : ''
}
