// Server profiles of RulZ ComfyUI Launcher (%APPDATA%\RulZ ComfyUI Launcher\config.json) as Studio servers.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import type { ServerConfig } from '@shared/types'
import { cleanGpuName } from '../comfy/parse'

export interface LauncherDefaults {
  /** The WSL distro a profile with no distro of its own runs in. */
  distro?: string
  /** The WSL user a profile with no user of its own runs as (for `~`). */
  user?: string
}

function rec(v: unknown): Record<string, unknown> {
  return v !== null && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : {}
}

/** Linux path of the ComfyUI folder: `~` needs the user's name; undefined when it is not known. */
function resolveComfyDir(dir: string, user: string): string | undefined {
  if (dir === '~' || dir.startsWith('~/')) {
    if (!user) return undefined
    return `${user === 'root' ? '/root' : `/home/${user}`}${dir.slice(1)}`.replace(/\/+$/, '')
  }
  return dir.startsWith('/') ? dir.replace(/\/+$/, '') : undefined
}

/** %APPDATA%\RulZ ComfyUI Launcher\config.json -> servers. [] when the file is missing or unreadable. The second
 *  argument is optional (the type ReadLauncherServers takes only the first): defaults for profiles that leave the WSL
 *  distro or user empty. */
export function readLauncherServers(appData: string, defaults: LauncherDefaults = {}): ServerConfig[] {
  let data: Record<string, unknown>
  try {
    data = rec(JSON.parse(readFileSync(join(appData, 'RulZ ComfyUI Launcher', 'config.json'), 'utf8')))
  } catch {
    return []
  }
  const out: ServerConfig[] = []
  const used = new Set<string>()
  for (const raw of Array.isArray(data.profiles) ? data.profiles : []) {
    const p = rec(raw)
    const port = typeof p.port === 'number' ? p.port : Number(p.port)
    if (!Number.isInteger(port) || port < 1 || port > 65535) continue
    const profileName = typeof p.name === 'string' && p.name.trim() ? p.name.trim() : `ComfyUI ${port}`
    let id = `launcher:${profileName}`
    for (let n = 2; used.has(id); n++) id = `launcher:${profileName} (${n})`
    used.add(id)
    const gpus = p.gpu_mode === 'select' && Array.isArray(p.gpus) ? p.gpus : []
    const gpuName = gpus.map((g) => (typeof rec(g).name === 'string' ? cleanGpuName(rec(g).name as string) : '')).find((n) => n)
    const distro = (typeof p.distro === 'string' && p.distro) || defaults.distro || undefined
    const user = (typeof p.user === 'string' && p.user) || defaults.user || ''
    const comfyDir = typeof p.comfy_dir === 'string' ? resolveComfyDir(p.comfy_dir.trim(), user) : undefined
    const server: ServerConfig = {
      id,
      name: `${profileName}${gpuName ? ` - ${gpuName}` : ''} (:${port})`,
      url: `http://127.0.0.1:${port}`,
      source: 'launcher',
      enabled: true
    }
    if (distro && comfyDir) {
      server.wslDistro = distro
      server.wslComfyRoot = comfyDir
    }
    out.push(server)
  }
  return out
}
