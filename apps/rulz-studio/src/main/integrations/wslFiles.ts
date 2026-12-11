// Files of this PC's WSL distros, read over \\wsl.localhost, and safetensors headers.
import { createHash } from 'node:crypto'
import { open, stat } from 'node:fs/promises'
import type { SchedulerDeps } from '../contracts'

/** `\\wsl.localhost\<distro>\home\x\file` for the Linux path `/home/x/file`. */
export function toUncPath(distro: string, linuxPath: string): string {
  const rest = linuxPath.replace(/^\/+/, '').split('/').filter(Boolean).join('\\')
  return `\\\\wsl.localhost\\${distro}${rest ? `\\${rest}` : ''}`
}

/** Size in bytes, or undefined when the file is missing or unreadable. */
export async function fileSize(path: string): Promise<number | undefined> {
  try {
    const s = await stat(path)
    return s.isFile() ? s.size : undefined
  } catch {
    return undefined
  }
}

export const MAX_HEADER_BYTES = 64 * 1024 * 1024

export interface SafetensorsHeader {
  /** The `__metadata__` entry (string values; others are written as JSON text). */
  metadata: Record<string, string>
  /** Tensor names. */
  keys: string[]
  /** sha256 (hex) of the header JSON bytes: a stable key for a LoRA that survives a rename. */
  headerHash: string
}

/** Reads the header of a .safetensors file: 8 bytes little-endian length, then that many bytes of JSON. Throws an
 *  Error with a plain message when the file is not one or the header is over 64 MB. */
export async function readSafetensorsHeader(path: string): Promise<SafetensorsHeader> {
  const fh = await open(path, 'r')
  try {
    const lenBuf = Buffer.alloc(8)
    const { bytesRead } = await fh.read(lenBuf, 0, 8, 0)
    if (bytesRead < 8) throw new Error('Not a safetensors file (too short).')
    const len = lenBuf.readBigUInt64LE(0)
    if (len === 0n || len > BigInt(MAX_HEADER_BYTES)) throw new Error(`Safetensors header of ${len} bytes refused.`)
    const n = Number(len)
    const buf = Buffer.alloc(n)
    const read = await fh.read(buf, 0, n, 8)
    if (read.bytesRead < n) throw new Error('Safetensors header is cut short.')
    let parsed: unknown
    try {
      parsed = JSON.parse(buf.toString('utf8'))
    } catch {
      throw new Error('Safetensors header is not JSON.')
    }
    if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error('Safetensors header is not an object.')
    const metadata: Record<string, string> = {}
    const keys: string[] = []
    for (const [k, v] of Object.entries(parsed as Record<string, unknown>)) {
      if (k === '__metadata__') {
        if (v !== null && typeof v === 'object' && !Array.isArray(v)) {
          for (const [mk, mv] of Object.entries(v as Record<string, unknown>)) metadata[mk] = typeof mv === 'string' ? mv : JSON.stringify(mv)
        }
      } else keys.push(k)
    }
    return { metadata, keys, headerHash: createHash('sha256').update(buf).digest('hex') }
  } finally {
    await fh.close()
  }
}

export interface FileSizeDeps {
  uncPath?: typeof toUncPath
  fileSize?: typeof fileSize
}

/** SchedulerDeps.fileSize: `<wslComfyRoot>/models/<folder>/<file>` over UNC; undefined for a server without a WSL
 *  root, a missing file, or any error. */
export function createFileSize(deps: FileSizeDeps = {}): SchedulerDeps['fileSize'] {
  const unc = deps.uncPath ?? toUncPath
  const size = deps.fileSize ?? fileSize
  return async (server, folder, file) => {
    const { wslComfyRoot, wslDistro } = server.config
    if (!wslComfyRoot || !wslDistro) return undefined
    if (file.split(/[\\/]/).includes('..') || folder.includes('..')) return undefined
    try {
      return await size(unc(wslDistro, `${wslComfyRoot.replace(/\/+$/, '')}/models/${folder}/${file}`))
    } catch {
      return undefined
    }
  }
}
