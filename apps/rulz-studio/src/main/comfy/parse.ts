// Pure parsing helpers for ComfyUI responses and socket frames. No I/O here.
// Adapted from rulz-model-merger src/main/comfy/parse.ts at ab0dc32e.
import type { ComfyEvent, HistoryEntry, HistoryOutputFile, QueueState, SystemStats } from '../contracts'

export function rec(v: unknown): Record<string, unknown> {
  return v !== null && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : {}
}

export function str(v: unknown): string | undefined {
  return typeof v === 'string' ? v : undefined
}

function num(v: unknown): number | undefined {
  return typeof v === 'number' && Number.isFinite(v) ? v : undefined
}

/** "localhost:8188", "http://10.0.0.5:8188/" -> "scheme://host[:port]". Throws an Error with a plain message. */
export function normalizeServerUrl(input: string): string {
  const trimmed = (input ?? '').trim()
  if (!trimmed) throw new Error('Enter the address of a ComfyUI server, for example http://127.0.0.1:8188.')
  const scheme = /^([a-z][a-z0-9+.-]*):\/\//i.exec(trimmed)?.[1]?.toLowerCase()
  if (scheme && scheme !== 'http' && scheme !== 'https') throw new Error(`Only http:// and https:// addresses work (got ${scheme}://).`)
  let url: URL
  try {
    url = new URL(scheme ? trimmed : `http://${trimmed}`)
  } catch {
    throw new Error(`"${trimmed}" is not a valid server address.`)
  }
  if (!url.hostname) throw new Error(`"${trimmed}" is not a valid server address.`)
  return `${url.protocol}//${url.host}`
}

const GIB = 1024 ** 3
const MIB = 1024 ** 2

/** "cuda:0 NVIDIA GeForce RTX 5060 Ti : cudaMallocAsync" -> "RTX 5060 Ti". */
export function cleanGpuName(device: string): string {
  return device
    .trim()
    .replace(/^[a-z]+:\d+\s+/i, '')
    .replace(/\s+:\s+\S+$/, '')
    .replace(/^NVIDIA\s+/i, '')
    .replace(/^GeForce\s+/i, '')
    .trim()
}

/** GET /system_stats. Tolerates missing fields; missing RAM figures are NaN. */
export function parseSystemStats(json: unknown): SystemStats {
  const root = rec(json)
  const system = rec(root.system)
  const argv = Array.isArray(system.argv) ? system.argv.filter((a): a is string => typeof a === 'string') : []
  const device = rec(Array.isArray(root.devices) ? root.devices[0] : undefined)
  const name = str(device.name)
  const ramTotal = num(system.ram_total)
  const ramFree = num(system.ram_free)
  const vramTotal = num(device.vram_total)
  const vramFree = num(device.vram_free)
  return {
    comfyVersion: str(system.comfyui_version) ?? '',
    // unknown is NaN, never 0 or a guess: the scheduler treats it as "cannot check" (the contract type is number)
    ramTotalGiB: ramTotal === undefined ? Number.NaN : ramTotal / GIB,
    ramFreeGiB: ramFree === undefined ? Number.NaN : ramFree / GIB,
    gpuName: name ? cleanGpuName(name) : undefined,
    vramTotalMiB: vramTotal === undefined ? undefined : Math.round(vramTotal / MIB),
    vramFreeMiB: vramFree === undefined ? undefined : Math.round(vramFree / MIB),
    argv
  }
}

/** GET /queue: items are [number, prompt_id, prompt, extra_data, outputs_to_execute]. */
export function parseQueue(json: unknown): QueueState {
  const data = rec(json)
  const items = (v: unknown): QueueState['running'] => {
    if (!Array.isArray(v)) return []
    const out: QueueState['running'] = []
    for (const item of v) {
      if (!Array.isArray(item)) continue
      const promptId = str(item[1])
      if (!promptId) continue
      const clientId = str(rec(item[3]).client_id)
      out.push(clientId ? { promptId, clientId } : { promptId })
    }
    return out
  }
  return { running: items(data.queue_running), pending: items(data.queue_pending) }
}

const VIDEO_EXT = /\.(mp4|webm|mov|mkv|avi|m4v)$/i
const ANIMATED_EXT = /\.(gif|apng)$/i

function outputKind(list: 'images' | 'gifs' | 'videos', filename: string, animatedFlag: boolean): HistoryOutputFile['kind'] {
  if (list === 'videos' || VIDEO_EXT.test(filename)) return 'video'
  if (list === 'gifs' || ANIMATED_EXT.test(filename) || animatedFlag) return 'animated'
  return 'image'
}

function parseOutputFiles(out: Record<string, unknown>): HistoryOutputFile[] {
  const files: HistoryOutputFile[] = []
  const animated = Array.isArray(out.animated) && out.animated[0] === true
  for (const list of ['images', 'gifs', 'videos'] as const) {
    const items = out[list]
    if (!Array.isArray(items)) continue
    for (const item of items) {
      const o = rec(item)
      const filename = str(o.filename)
      if (!filename) continue
      const type = str(o.type)
      const file: HistoryOutputFile = {
        filename,
        subfolder: str(o.subfolder) ?? '',
        type: type === 'temp' || type === 'input' ? type : 'output',
        kind: outputKind(list, filename, animated && list === 'images')
      }
      // SaveVideo's metadata sits beside the file: { kind: 'video', width, height, duration, fps, frame_count }.
      const m = rec(o.metadata)
      const meta: NonNullable<HistoryOutputFile['meta']> = {}
      const w = num(m.width)
      const h = num(m.height)
      const d = num(m.duration)
      const f = num(m.fps)
      const n = num(m.frame_count)
      if (w !== undefined) meta.width = w
      if (h !== undefined) meta.height = h
      if (d !== undefined) meta.duration = d
      if (f !== undefined) meta.fps = f
      if (n !== undefined) meta.frames = n
      if (Object.keys(meta).length > 0) file.meta = meta
      files.push(file)
    }
  }
  return files
}

/** One entry of GET /history/<id> (already picked out of the `{ id: entry }` wrapper). */
export function parseHistoryEntry(promptId: string, entry: unknown): HistoryEntry {
  const e = rec(entry)
  const status = rec(e.status)
  const statusStr = str(status.status_str)
  const outputs: HistoryEntry['outputs'] = {}
  for (const [nodeId, out] of Object.entries(rec(e.outputs))) {
    const files = parseOutputFiles(rec(out))
    if (files.length > 0) outputs[nodeId] = files
  }
  let error: string | undefined
  let execStartMs: number | undefined
  let execEndMs: number | undefined
  let interrupted = false
  for (const m of Array.isArray(status.messages) ? status.messages : []) {
    if (!Array.isArray(m)) continue
    const d = rec(m[1])
    const ts = num(d.timestamp)
    if (m[0] === 'execution_start') execStartMs = ts
    else if (m[0] === 'execution_success') execEndMs = ts
    else if (m[0] === 'execution_error') {
      execEndMs = ts
      const text = str(d.exception_message)?.trim() || 'The server reported an error.'
      const type = str(d.node_type)
      error = type ? `${type}: ${text}` : text
    } else if (m[0] === 'execution_interrupted') {
      interrupted = true
      execEndMs = ts
    }
  }
  if (error === undefined && interrupted) error = 'Interrupted'
  let state: HistoryEntry['status'] = 'unknown'
  if (statusStr === 'success') state = 'success'
  else if (statusStr === 'error' || error !== undefined) state = 'error'
  else if (status.completed === false) state = 'running'
  if (state === 'error' && error === undefined) error = 'The server reported an error.'
  const result: HistoryEntry = { promptId, status: state, outputs }
  if (error !== undefined) result.error = error
  if (execStartMs !== undefined) result.execStartMs = execStartMs
  if (execEndMs !== undefined) result.execEndMs = execEndMs
  return result
}

/** A readable text for a 400 from POST /prompt: the error plus the first problems per node. */
export function describePromptError(body: unknown): string {
  const b = rec(body)
  const err = b.error
  let head: string
  if (typeof err === 'string') head = err
  else {
    const e = rec(err)
    const message = str(e.message) ?? 'The prompt was rejected'
    const details = str(e.details)
    head = details && details !== message ? `${message}: ${details}` : message
  }
  const lines: string[] = []
  for (const [nodeId, value] of Object.entries(rec(b.node_errors))) {
    const ne = rec(value)
    const cls = str(ne.class_type)
    for (const x of Array.isArray(ne.errors) ? ne.errors : []) {
      const xe = rec(x)
      const d = str(xe.details)
      lines.push(`node ${nodeId}${cls ? ` (${cls})` : ''}: ${str(xe.message) ?? 'error'}${d ? ` ${d}` : ''}`)
    }
  }
  return lines.length > 0 ? `${head}. ${lines.slice(0, 5).join('; ')}` : head
}

function nodeStr(v: unknown): string | undefined {
  if (typeof v === 'string') return v
  if (typeof v === 'number') return String(v)
  return undefined
}

/** One JSON socket message -> a ComfyEvent, or null for every type Studio does not use (crystools.monitor,
 *  progress_state, ...) and for malformed ones. */
export function parseSocketMessage(text: string): ComfyEvent | null {
  let msg: Record<string, unknown>
  try {
    msg = rec(JSON.parse(text))
  } catch {
    return null
  }
  const d = rec(msg.data)
  const promptId = str(d.prompt_id)
  switch (msg.type) {
    case 'status': {
      const remaining = num(rec(rec(d.status).exec_info).queue_remaining)
      return remaining === undefined ? null : { type: 'status', queueRemaining: remaining }
    }
    case 'execution_start':
      return promptId ? { type: 'execution_start', promptId } : null
    case 'executing': {
      if (!promptId) return null
      const node = d.node === null ? null : (nodeStr(d.node) ?? null)
      return { type: 'executing', promptId, node }
    }
    case 'progress': {
      const node = nodeStr(d.node)
      const value = num(d.value)
      const max = num(d.max)
      return promptId && node && value !== undefined && max !== undefined ? { type: 'progress', promptId, node, value, max } : null
    }
    case 'executed': {
      const node = nodeStr(d.node)
      return promptId && node ? { type: 'executed', promptId, node } : null
    }
    case 'execution_success':
      return promptId ? { type: 'execution_success', promptId } : null
    case 'execution_error': {
      if (!promptId) return null
      const message = str(d.exception_message)?.trim() || 'The server reported an error.'
      const ev: Extract<ComfyEvent, { type: 'execution_error' }> = { type: 'execution_error', promptId, message }
      const nodeId = nodeStr(d.node_id)
      const nodeType = str(d.node_type)
      if (nodeId) ev.nodeId = nodeId
      if (nodeType) ev.nodeType = nodeType
      return ev
    }
    case 'execution_interrupted':
      return promptId ? { type: 'execution_interrupted', promptId } : null
    case 'execution_cached': {
      if (!promptId) return null
      const nodes = Array.isArray(d.nodes) ? d.nodes.map(nodeStr).filter((n): n is string => n !== undefined) : []
      return { type: 'execution_cached', promptId, nodes }
    }
    default:
      return null
  }
}

function sniffMime(b: Uint8Array): 'image/jpeg' | 'image/png' | null {
  if (b.length >= 3 && b[0] === 0xff && b[1] === 0xd8) return 'image/jpeg'
  if (b.length >= 4 && b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47) return 'image/png'
  return null
}

/**
 * One binary socket frame (see ComfyUI server.py). A 4-byte big-endian event type, then
 * - type 1 PREVIEW_IMAGE: a 4-byte image type (1 JPEG, 2 PNG) and the image bytes (no prompt id);
 * - type 4 PREVIEW_IMAGE_WITH_METADATA: a 4-byte metadata length, that many bytes of JSON (prompt_id, node_id,
 *   image_type as a mime type, ...) and the image bytes.
 * Every other type, and a frame that is too short or holds no image, gives null.
 */
export function parseBinaryFrame(frame: Uint8Array): ComfyEvent | null {
  if (frame.length < 8) return null
  const view = new DataView(frame.buffer, frame.byteOffset, frame.byteLength)
  const type = view.getUint32(0)
  if (type === 1) {
    const bytes = frame.subarray(8)
    const imageType = view.getUint32(4)
    const mime = imageType === 2 ? 'image/png' : imageType === 1 ? 'image/jpeg' : sniffMime(bytes)
    return mime && bytes.length > 0 ? { type: 'preview', mime, bytes: new Uint8Array(bytes) } : null
  }
  if (type === 4) {
    const metaLen = view.getUint32(4)
    if (metaLen > frame.length - 8) return null
    let meta: Record<string, unknown> = {}
    try {
      meta = rec(JSON.parse(new TextDecoder().decode(frame.subarray(8, 8 + metaLen))))
    } catch {
      /* metadata we cannot read: the image is still usable */
    }
    const bytes = frame.subarray(8 + metaLen)
    const declared = str(meta.image_type)
    const mime = declared === 'image/png' || declared === 'image/jpeg' ? declared : sniffMime(bytes)
    if (!mime || bytes.length === 0) return null
    const ev: Extract<ComfyEvent, { type: 'preview' }> = { type: 'preview', mime, bytes: new Uint8Array(bytes) }
    const promptId = str(meta.prompt_id)
    if (promptId) ev.promptId = promptId
    return ev
  }
  return null
}

// ---- saved workflows ---------------------------------------------------------------------------------------------------

/** A path inside the server's workflows folder, as its list gives it: no way out of the folder, no Windows separators. */
export function isWorkflowPath(path: unknown): path is string {
  return (
    typeof path === 'string' &&
    path.length > 0 &&
    path.length <= 1000 &&
    !/[\\\u0000-\u001f]/.test(path) &&
    !path.startsWith('/') &&
    !path.split('/').some((part) => part === '' || part === '.' || part === '..')
  )
}

/** GET /api/userdata?dir=workflows&full_info=true: { path, size, modified } per file, `modified` in ms. Only .json files
 *  whose path can be asked for again. Older servers answer with plain paths. */
export function parseWorkflowList(data: unknown): { path: string; modified?: number }[] {
  const out: { path: string; modified?: number }[] = []
  for (const entry of Array.isArray(data) ? data : []) {
    // the server of a Windows ComfyUI lists backslashes; its own file calls take forward ones
    const path = (typeof entry === 'string' ? entry : str(rec(entry).path))?.replace(/\\/g, '/')
    if (!isWorkflowPath(path) || !/\.json$/i.test(path)) continue
    const modified = num(rec(entry).modified)
    out.push({ path, ...(modified !== undefined ? { modified } : {}) })
  }
  return out
}
