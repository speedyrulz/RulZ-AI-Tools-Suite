// Where a server's model files are on this PC's disk (a Windows ComfyUI folder, or a WSL one read over
// \\wsl.localhost), and safetensors headers.
import { createHash } from 'node:crypto'
import { open, stat } from 'node:fs/promises'
import { join, win32 } from 'node:path'
import type { ServerConfig } from '@shared/types'
import type { SchedulerDeps } from '../contracts'

/** `\\wsl.localhost\<distro>\home\x\file` for the Linux path `/home/x/file`. */
export function toUncPath(distro: string, linuxPath: string): string {
  const rest = linuxPath.replace(/^\/+/, '').split('/').filter(Boolean).join('\\')
  return `\\\\wsl.localhost\\${distro}${rest ? `\\${rest}` : ''}`
}

/** The part of a server's config that says where its ComfyUI folder is. */
export type ServerRoot = Pick<ServerConfig, 'comfyRoot' | 'wslDistro' | 'wslComfyRoot'>

/** What turns a WSL path into one this program can open; replaceable for tests. */
export type UncPath = (distro: string, linuxPath: string) => string

/** A name of a model file or folder that cannot climb out of `models`: no `..`, and on a Windows folder also no
 *  empty or dotted-away part, no drive letter or stream (`:`) and no leading slash. */
function safeName(name: string, windows: boolean): boolean {
  const parts = name.split(/[\\/]/)
  if (parts.includes('..')) return false
  if (!windows) return true
  return !name.includes(':') && parts.every((p) => p !== '' && p !== '.' && !/[. ]$/.test(p))
}

/** The one place that decides where a server's files are on disk: `<ComfyUI folder>\models\<folder>` (the `folder`
 *  may be left out for `models` itself). A Windows folder (`comfyRoot`) gives a normal Windows path, a WSL root the
 *  `\\wsl.localhost` path, and a server with neither (a remote one) gives undefined. */
export function modelsDirOf(server: ServerRoot, folder?: string, unc: UncPath = toUncPath): string | undefined {
  const windows = !!server.comfyRoot
  if (folder !== undefined && (folder === '' || !safeName(folder, windows))) return undefined
  if (server.comfyRoot) return folder === undefined ? join(server.comfyRoot, 'models') : join(server.comfyRoot, 'models', ...folder.split(/[\\/]/))
  if (!server.wslComfyRoot || !server.wslDistro) return undefined
  return unc(server.wslDistro, `${server.wslComfyRoot.replace(/\/+$/, '')}/models${folder === undefined ? '' : `/${folder}`}`)
}

/** Where `models/<folder>/<file>` of a server lies on disk (`file` may hold `/` subfolders), or undefined when the
 *  server has no folder on this PC or the name is not a plain one. */
export function modelFilePath(server: ServerRoot, folder: string, file: string, unc: UncPath = toUncPath): string | undefined {
  const windows = !!server.comfyRoot
  if (!file || !folder || !safeName(file, windows) || !safeName(folder, windows)) return undefined
  if (server.comfyRoot) return join(server.comfyRoot, 'models', ...folder.split(/[\\/]/), ...file.split(/[\\/]/))
  if (!server.wslComfyRoot || !server.wslDistro) return undefined
  return unc(server.wslDistro, `${server.wslComfyRoot.replace(/\/+$/, '')}/models/${folder}/${file}`)
}

/** One key per ComfyUI install on this PC (case and slashes of a Windows folder do not matter), or undefined. */
export function rootKeyOf(server: ServerRoot): string | undefined {
  if (server.comfyRoot) return `win|${win32.normalize(server.comfyRoot).replace(/[\\/]+$/, '').toLowerCase()}`
  return server.wslDistro && server.wslComfyRoot ? `${server.wslDistro}|${server.wslComfyRoot.replace(/\/+$/, '')}` : undefined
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

export interface FileInfo {
  size: number
  /** Epoch ms: the later of modified and created, so a copied file that kept its old modified time counts from the copy.
   *  Left out when the drive says neither. */
  addedAt?: number
}

/** Size and date of a file from one stat, or undefined when it is missing or unreadable. */
export async function fileInfo(path: string): Promise<FileInfo | undefined> {
  try {
    const s = await stat(path)
    if (!s.isFile()) return undefined
    const at = Math.round(Math.max(s.mtimeMs || 0, s.birthtimeMs || 0))
    return at > 0 ? { size: s.size, addedAt: at } : { size: s.size }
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

/** SchedulerDeps.fileSize: `models/<folder>/<file>` of the server's Windows or WSL folder; undefined for a server
 *  without a folder on this PC, a missing file, or any error (a drive or WSL that does not answer is "unknown"). */
export function createFileSize(deps: FileSizeDeps = {}): SchedulerDeps['fileSize'] {
  const unc = deps.uncPath ?? toUncPath
  const size = deps.fileSize ?? fileSize
  return async (server, folder, file) => {
    try {
      const path = modelFilePath(server.config, folder, file, unc)
      return path ? await size(path) : undefined
    } catch {
      return undefined
    }
  }
}
