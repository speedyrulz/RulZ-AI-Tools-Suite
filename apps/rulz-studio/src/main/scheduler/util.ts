// Small helpers of the scheduler.
import { ComfyHttpError } from '../contracts'

const GIB = 1024 ** 3

export const toGiB = (bytes: number): number => bytes / GIB

export const errMsg = (e: unknown): string => (e instanceof Error ? e.message : String(e))

/** "cuda:0 NVIDIA GeForce RTX 5060 Ti : cudaMallocAsync" -> "RTX 5060 Ti". */
export function cleanGpuName(name?: string): string | undefined {
  if (!name) return undefined
  const s = name
    .replace(/^cuda:\d+\s+/i, '')
    .replace(/\s+:\s+\S+$/, '')
    .replace(/^NVIDIA\s+/i, '')
    .replace(/^GeForce\s+/i, '')
    .trim()
  return s || undefined
}

/** One readable line out of ComfyUI's 400 answer (its error and node_errors). */
export function describeComfyError(e: ComfyHttpError): string {
  const body = e.body as { error?: { message?: string; details?: string }; node_errors?: Record<string, unknown> } | null
  const parts: string[] = []
  if (body && typeof body === 'object') {
    if (body.error?.message) parts.push(body.error.details ? `${body.error.message}: ${body.error.details}` : body.error.message)
    for (const [id, n] of Object.entries(body.node_errors ?? {})) {
      const node = n as { class_type?: string; errors?: { message?: string; details?: string }[] }
      for (const err of node.errors ?? []) {
        const what = err.details ? `${err.message ?? 'error'} (${err.details})` : (err.message ?? 'error')
        parts.push(`${node.class_type ?? 'node'} ${id}: ${what}`)
      }
    }
  }
  if (parts.length === 0) return e.message || `The server answered ${e.status}`
  const shown = parts.slice(0, 4).join('; ')
  return parts.length > 4 ? `${shown}; and ${parts.length - 4} more` : shown
}

export function sniffExt(bytes: Uint8Array, filename: string): 'png' | 'jpg' | 'webp' | 'mp4' | 'webm' {
  if (bytes[0] === 0x89 && bytes[1] === 0x50) return 'png'
  // MP4: a box size, then 'ftyp'; WebM: the EBML header
  if (bytes[4] === 0x66 && bytes[5] === 0x74 && bytes[6] === 0x79 && bytes[7] === 0x70) return 'mp4'
  if (bytes[0] === 0x1a && bytes[1] === 0x45 && bytes[2] === 0xdf && bytes[3] === 0xa3) return 'webm'
  if (bytes[0] === 0xff && bytes[1] === 0xd8) return 'jpg'
  if (bytes[0] === 0x52 && bytes[1] === 0x49 && bytes[2] === 0x46 && bytes[3] === 0x46) return 'webp'
  const m = /\.([A-Za-z0-9]+)$/.exec(filename)
  const e = m ? m[1].toLowerCase() : 'png'
  return e === 'jpeg' || e === 'jpg' ? 'jpg' : e === 'webp' ? 'webp' : e === 'mp4' ? 'mp4' : e === 'webm' ? 'webm' : 'png'
}

/** The RAM pool of every WSL server: all distros run in the one WSL VM. */
export const WSL_POOL = 'wsl'

/** Which machine's RAM a server draws from. A rental says itself which computer it stands on: its address is a tunnel
 *  on 127.0.0.1, so it is never judged by that. Every server with a WSL distro is in the one WSL VM; a loopback address
 *  (localhost, 127.x, ::1) may be WSL's forwarded localhost, so it counts as WSL too (the safe side). Any other host
 *  is its own machine. */
export function hostKey(url: string, wslDistro?: string, machineId?: string): string {
  if (machineId) return `machine:${machineId}`
  if (wslDistro) return WSL_POOL
  try {
    const h = new URL(url).hostname.toLowerCase()
    if (h === 'localhost' || h === '::1' || h === '[::1]' || /^127\.\d+\.\d+\.\d+$/.test(h)) return WSL_POOL
    return h
  } catch {
    return url
  }
}

/** Whether two servers share RAM. */
export function sameMachine(
  a: { url: string; wslDistro?: string; machineId?: string },
  b: { url: string; wslDistro?: string; machineId?: string }
): boolean {
  return hostKey(a.url, a.wslDistro, a.machineId) === hostKey(b.url, b.wslDistro, b.machineId)
}

/** Whether an MP4's top-level boxes fill the file exactly and its index (moov) is there. */
function wholeMp4(b: Uint8Array): boolean {
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength)
  let moov = false
  let at = 0
  while (at < b.length) {
    if (at + 8 > b.length) return false
    let size = dv.getUint32(at)
    const type = String.fromCharCode(b[at + 4], b[at + 5], b[at + 6], b[at + 7])
    if (size === 1) {
      if (at + 16 > b.length) return false
      size = Number(dv.getBigUint64(at + 8))
    } else if (size === 0) size = b.length - at // the last box: it goes to the end of the file
    if (size < 8) return false
    if (type === 'moov') moov = true
    at += size
  }
  return moov && at === b.length
}

/**
 * Whether a downloaded picture or clip is all there, as far as its own format tells. The client already refuses a
 * download shorter than its Content-Length; this also catches a cut one that came without a length. A format that does
 * not say where it ends counts as whole, unless it is empty.
 */
export function wholeFile(b: Uint8Array): boolean {
  const n = b.length
  if (n === 0) return false
  const ext = sniffExt(b, '')
  if (b[0] === 0x89 && b[1] === 0x50) {
    // ends with an IEND chunk: length 0, its name, 4 bytes of checksum
    return n >= 20 && [0, 0, 0, 0, 0x49, 0x45, 0x4e, 0x44].every((x, i) => b[n - 12 + i] === x)
  }
  if (ext === 'mp4') return wholeMp4(b)
  if (ext === 'jpg') return n > 4 && b[n - 2] === 0xff && b[n - 1] === 0xd9
  if (ext === 'webp') return n >= 12 && new DataView(b.buffer, b.byteOffset, n).getUint32(4, true) + 8 <= n
  return true
}

/** A wait that does not keep the process alive. */
export const sleep = (ms: number): Promise<void> =>
  new Promise((r) => {
    const t = setTimeout(r, ms)
    ;(t as { unref?: () => void }).unref?.()
  })
