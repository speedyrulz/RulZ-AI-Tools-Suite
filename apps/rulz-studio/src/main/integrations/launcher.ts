// Server profiles of RulZ ComfyUI Launcher (%APPDATA%\RulZ ComfyUI Launcher\config.json) as Studio servers.
import { readFileSync } from 'node:fs'
import { join, win32 } from 'node:path'
import type { ServerConfig } from '@shared/types'
import { cleanGpuName } from '../comfy/parse'
import { isFullWindowsPath } from '../comfyFolder'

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

/** Windows folder of a "windows" profile: an absolute path (drive letter or \\server\share), cleaned of a closing
 *  slash; undefined for an empty or relative one (the launcher reports that as a mistake of the profile). */
function resolveWindowsDir(dir: string): string | undefined {
  if (!isFullWindowsPath(dir)) return undefined
  const clean = win32.normalize(dir).replace(/[\\/]+$/, '')
  return /^[A-Za-z]:$/.test(clean) ? `${clean}\\` : clean
}

/** The launcher's own rule: only the exact word "windows" is a Windows profile; a missing or any other value is WSL. */
function isWindowsProfile(p: Record<string, unknown>): boolean {
  return p.backend === 'windows'
}

/** The profiles of the launcher's config file; [] when it is missing or unreadable. */
function readProfiles(appData: string): Record<string, unknown>[] {
  try {
    const data = rec(JSON.parse(readFileSync(join(appData, 'RulZ ComfyUI Launcher', 'config.json'), 'utf8')))
    return (Array.isArray(data.profiles) ? data.profiles : []).map(rec)
  } catch {
    return []
  }
}

/** Whether a WSL profile leaves its distro or user empty, so the WSL defaults (`wsl.exe`) are worth asking for. A PC
 *  with no WSL profile never needs them. */
export function launcherNeedsWsl(appData: string): boolean {
  return readProfiles(appData).some((p) => {
    const port = typeof p.port === 'number' ? p.port : Number(p.port)
    if (!Number.isInteger(port) || port < 1 || port > 65535) return false // not a server of the list
    return !isWindowsProfile(p) && (!(typeof p.distro === 'string' && p.distro) || !(typeof p.user === 'string' && p.user))
  })
}

/** %APPDATA%\RulZ ComfyUI Launcher\config.json -> servers. [] when the file is missing or unreadable. The second
 *  argument is optional (the type ReadLauncherServers takes only the first): defaults for profiles that leave the WSL
 *  distro or user empty. */
export function readLauncherServers(appData: string, defaults: LauncherDefaults = {}): ServerConfig[] {
  const out: ServerConfig[] = []
  const used = new Set<string>()
  for (const p of readProfiles(appData)) {
    const port = typeof p.port === 'number' ? p.port : Number(p.port)
    if (!Number.isInteger(port) || port < 1 || port > 65535) continue
    const profileName = typeof p.name === 'string' && p.name.trim() ? p.name.trim() : `ComfyUI ${port}`
    let id = `launcher:${profileName}`
    for (let n = 2; used.has(id); n++) id = `launcher:${profileName} (${n})`
    used.add(id)
    const gpus = p.gpu_mode === 'select' && Array.isArray(p.gpus) ? p.gpus : []
    const gpuName = gpus.map((g) => (typeof rec(g).name === 'string' ? cleanGpuName(rec(g).name as string) : '')).find((n) => n)
    const windows = isWindowsProfile(p)
    // a Windows profile has no WSL distro or user: its folder is a Windows one
    const distro = windows ? undefined : (typeof p.distro === 'string' && p.distro) || defaults.distro || undefined
    const user = windows ? '' : (typeof p.user === 'string' && p.user) || defaults.user || ''
    const dir = typeof p.comfy_dir === 'string' ? p.comfy_dir.trim() : ''
    const comfyDir = windows ? resolveWindowsDir(dir) : resolveComfyDir(dir, user)
    const server: ServerConfig = {
      id,
      name: `${profileName}${gpuName ? ` - ${gpuName}` : ''} (:${port})`,
      url: `http://127.0.0.1:${port}`,
      source: 'launcher',
      enabled: true
    }
    if (windows) {
      if (comfyDir) server.comfyRoot = comfyDir
    } else if (distro && comfyDir) {
      server.wslDistro = distro
      server.wslComfyRoot = comfyDir
    }
    out.push(server)
  }
  return out
}
