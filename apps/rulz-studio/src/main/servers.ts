// The server list: the RulZ ComfyUI Launcher's profiles plus the servers the user added by hand, minus the ones
// switched off, plus the rented card while there is one. Hands out one ComfyUI client per server (kept while its address
// stays the same).
import { execFile } from 'node:child_process'
import { isThisPcUrl, type ComfyFolderResult } from '@shared/modelsCheck'
import type { ServerConfig, StudioSettings } from '@shared/types'
import { createComfyClient } from './comfy/client'
import { normalizeServerUrl } from './comfy/parse'
import { cleanFolder, comfyFolderProblem, isDirectory } from './comfyFolder'
import type { ComfyClient, ServerHandle } from './contracts'
import { launcherNeedsWsl, readLauncherServers } from './integrations/launcher'
import { isRentalServerId, type RentalService } from './rental/contract'
import type { SettingsStore } from './settings'
import { text } from './validate'

// ---- WSL defaults ------------------------------------------------------------------------------------------------------
// A launcher profile with no distro or user means "WSL's own defaults": the first distro `wsl -l -q` lists, and that
// distro's default user (what `whoami` answers when no -u is given). That is how the launcher itself starts them.

export interface WslInfo {
  distro?: string
  user?: string
}

/** wsl.exe's own messages can be UTF-16 (with NUL bytes); program output is UTF-8. */
export function decodeWsl(data: Uint8Array): string {
  const buf = Buffer.from(data)
  const nuls = buf.reduce((n, b) => n + (b === 0 ? 1 : 0), 0)
  const s = nuls > buf.length / 4 ? buf.toString('utf16le') : buf.toString('utf8')
  return s.replace(/\0/g, '').replace(/^\ufeff/, '')
}

export type RunWsl = (args: string[]) => Promise<string>

export function runWslExe(args: string[], timeoutMs = 5000): Promise<string> {
  return new Promise((resolve, reject) => {
    execFile(
      'wsl.exe',
      args,
      { timeout: timeoutMs, encoding: 'buffer', windowsHide: true, env: { ...process.env, WSL_UTF8: '1' } },
      (err, stdout) => (err ? reject(err) : resolve(decodeWsl(stdout)))
    )
  })
}

/** One `wsl -l -q` and one `wsl -d <distro> --exec whoami`; any failure gives no WSL info (sizes stay unknown). */
export async function detectWsl(run: RunWsl = runWslExe): Promise<WslInfo> {
  try {
    const names = (await run(['-l', '-q'])).split(/\r?\n/).map((l) => l.trim()).filter(Boolean)
    const distro = names.find((n) => !/^docker-desktop/i.test(n))
    if (!distro) return {}
    const user = (await run(['-d', distro, '--exec', 'whoami'])).split(/\r?\n/)[0]?.trim()
    return user && /^[\w.-]+$/.test(user) ? { distro, user } : { distro }
  } catch {
    return {}
  }
}

/** WSL's defaults, asked for only when a launcher profile of WSL leaves its distro or user empty and so needs them: a PC
 *  with no WSL never starts `wsl.exe`. */
export async function detectWslIfNeeded(appData: string, run: RunWsl = runWslExe, needs: (appData: string) => boolean = launcherNeedsWsl): Promise<WslInfo> {
  return needs(appData) ? detectWsl(run) : {}
}

// ---- the registry ----------------------------------------------------------------------------------------------------

export const DEFAULT_MANUAL_SERVERS = [
  { name: 'ComfyUI (:8188)', url: 'http://127.0.0.1:8188' },
  { name: 'ComfyUI (:8189)', url: 'http://127.0.0.1:8189' }
]

export interface ServerRegistryDeps {
  appData: string
  settings: Pick<SettingsStore, 'get' | 'set'>
  wsl?: WslInfo
  readLauncher?: typeof readLauncherServers
  makeClient?: (url: string, clientId: string) => ComfyClient
  /** Replaceable for tests: whether a path is a folder. */
  isDirectory?: (path: string) => Promise<boolean>
  /** Looks up WSL's defaults. Asked once, when the launcher list first has a WSL profile that needs them (see `needsWsl`). */
  detectWsl?: () => Promise<WslInfo>
  /** Whether a launcher profile needs the WSL defaults (empty distro or user); replaceable for tests. */
  needsWsl?: (appData: string) => boolean
  /** Called when the lazily found WSL defaults arrive, so lists made from them can be read again. */
  onWsl?: () => void
  /** The rented card (RentalService.server): in the list while it can be used, and only its manager changes that. */
  rental?: () => ServerConfig | undefined
  /** STUDIO_NO_SERVERS=1: the list is empty, so nothing ever contacts a server. */
  noServers?: boolean
  now?: () => number
}

export interface ServerRegistry {
  /** Every known server with its enabled flag. */
  list(): ServerConfig[]
  /** The enabled servers, each with its client. */
  handles(): ServerHandle[]
  config(id: string): ServerConfig | undefined
  addManual(name: string, url: string): ServerConfig[]
  removeManual(id: string): ServerConfig[]
  setEnabled(id: string, enabled: boolean): ServerConfig[]
  /** First start only: no launcher config and no manual server yet, so offer the two usual local ports. */
  seedDefaults(): void
  /** Sets (or, with null or empty text, clears) the ComfyUI folder on this PC of a server of this PC. A folder that is
   *  not one (missing, no `models` inside) is not saved, and the answer says why. Throws for a server that cannot have
   *  one (a rental, another computer, one that is not in the list). */
  setComfyFolder(id: string, folder: string | null): Promise<ComfyFolderResult>
  /** WSL defaults found after start; launcher profiles with an empty distro or user pick them up. */
  setWsl(info: WslInfo): void
}

/**
 * Takes a rental that is gone out of the settings that remember a card: the default card becomes 'both', the last used
 * one the default. A rental that is only away is kept. Returns whether anything was changed.
 */
export function forgetGoneRental(settings: Pick<SettingsStore, 'get' | 'set'>, unavailable: RentalService['unavailable']): boolean {
  const s = settings.get()
  const gone = (gpu: string): boolean => isRentalServerId(gpu) && unavailable(gpu)?.state === 'gone'
  const defaultGpu = gone(s.defaultGpu) ? 'both' : s.defaultGpu
  const last = s.last && gone(s.last.gpu) ? { ...s.last, gpu: defaultGpu } : undefined
  if (defaultGpu === s.defaultGpu && !last) return false
  settings.set({ defaultGpu, ...(last ? { last } : {}) })
  return true
}

/** Whether two addresses lead to the same port of this PC (localhost, 127.x and ::1 are one), or are the same. */
function sameAddress(a: string, b: string): boolean {
  const key = (url: string): string => {
    try {
      const u = new URL(url)
      const host = /^(localhost|127(\.\d{1,3}){3}|\[::1\]|0\.0\.0\.0)$/i.test(u.hostname) ? 'this-pc' : u.hostname.toLowerCase()
      return `${host}:${u.port || (u.protocol === 'https:' ? '443' : '80')}`
    } catch {
      return url
    }
  }
  return key(a) === key(b)
}

const LAUNCHER_CACHE_MS = 5000

export function createServerRegistry(deps: ServerRegistryDeps): ServerRegistry {
  const now = deps.now ?? Date.now
  const readLauncher = deps.readLauncher ?? readLauncherServers
  const isDir = deps.isDirectory ?? isDirectory
  const makeClient = deps.makeClient ?? ((url, clientId) => createComfyClient(url, { clientId }))
  let wsl: WslInfo = deps.wsl ?? {}
  const clients = new Map<string, { url: string; clientId: string; client: ComfyClient }>()
  let launcherCache: { at: number; servers: ServerConfig[] } | undefined
  let wslAsked = false
  const needsWsl = deps.needsWsl ?? launcherNeedsWsl

  function launcherServers(): ServerConfig[] {
    if (!launcherCache || now() - launcherCache.at > LAUNCHER_CACHE_MS) {
      // Once: the first time the list meets a profile that needs WSL's defaults and none are known. A PC with no such
      // profile never starts wsl.exe; a profile added later is met at the next re-read.
      if (deps.detectWsl && !wslAsked && !wsl.distro && needsWsl(deps.appData)) {
        wslAsked = true
        void deps
          .detectWsl()
          .then((info) => {
            wsl = info
            launcherCache = undefined
            deps.onWsl?.()
          })
          .catch(() => undefined)
      }
      launcherCache = { at: now(), servers: readLauncher(deps.appData, { distro: wsl.distro, user: wsl.user }) }
    }
    return launcherCache.servers
  }

  function all(s: StudioSettings): ServerConfig[] {
    if (deps.noServers) return []
    const out: ServerConfig[] = launcherServers().map((c) => ({ ...c }))
    for (const m of s.manualServers) {
      let url: string
      try {
        url = normalizeServerUrl(m.url)
      } catch {
        continue
      }
      if (out.some((o) => o.url === url)) continue // the launcher already lists it
      const c: ServerConfig = { id: `manual:${url}`, name: m.name, url, source: 'manual', enabled: true }
      if (m.wslComfyRoot && m.wslDistro) {
        c.wslComfyRoot = m.wslComfyRoot
        c.wslDistro = m.wslDistro
      }
      out.push(c)
    }
    const off = new Set(s.disabledServerIds)
    for (const c of out) {
      c.enabled = !off.has(c.id)
      // the folder the user gave wins over the launcher's profile (which may name a WSL that is gone)
      const folder = s.comfyFolders?.[c.id]
      if (folder && isThisPcUrl(c.url)) {
        c.comfyRoot = folder
        delete c.wslComfyRoot
        delete c.wslDistro
      }
    }
    // last, so it is never the first server of the list while there is another
    const rented = deps.rental?.()
    if (!rented) return out
    // An own entry at the rental's address would be the rental under another name: "Both" and the phone could use it.
    const own = out.filter((c) => !sameAddress(c.url, rented.url))
    return [...own, { ...rented, source: 'rental', enabled: true }]
  }

  function clientFor(c: ServerConfig, clientId: string): ComfyClient {
    const have = clients.get(c.id)
    if (have && have.url === c.url && have.clientId === clientId) return have.client
    const client = makeClient(c.url, clientId)
    clients.set(c.id, { url: c.url, clientId, client })
    return client
  }

  const list = (): ServerConfig[] => all(deps.settings.get())

  return {
    list,
    handles() {
      const s = deps.settings.get()
      return all(s)
        .filter((c) => c.enabled)
        .map((config) => ({ config, client: clientFor(config, s.clientId) }))
    },
    config: (id) => list().find((c) => c.id === id),
    addManual(name, url) {
      const clean = text(name, 'The server name', 80).trim()
      const normalized = normalizeServerUrl(url)
      const rented = deps.rental?.()
      if (rented && sameAddress(normalized, rented.url)) throw new Error('That address leads to your rental, which is in the list already.')
      if (list().some((c) => c.url === normalized)) throw new Error('That server is already in the list.')
      const s = deps.settings.get()
      deps.settings.set({ manualServers: [...s.manualServers, { name: clean, url: normalized }] })
      return list()
    },
    removeManual(id) {
      const s = deps.settings.get()
      const url = id.startsWith('manual:') ? id.slice('manual:'.length) : undefined
      if (!url || !s.manualServers.some((m) => m.url === url)) throw new Error('Only servers added by hand can be removed.')
      const { [id]: _gone, ...folders } = s.comfyFolders ?? {}
      deps.settings.set({
        manualServers: s.manualServers.filter((m) => m.url !== url),
        disabledServerIds: s.disabledServerIds.filter((d) => d !== id),
        comfyFolders: folders
      })
      clients.delete(id)
      return list()
    },
    setEnabled(id, enabled) {
      if (isRentalServerId(id)) throw new Error('A rented card cannot be switched off here. Stop or destroy it on the Rental page.')
      if (!list().some((c) => c.id === id)) throw new Error('That server is not in the list.')
      const s = deps.settings.get()
      const rest = s.disabledServerIds.filter((d) => d !== id)
      deps.settings.set({ disabledServerIds: enabled ? rest : [...rest, id] })
      return list()
    },
    async setComfyFolder(id, folder) {
      const c = list().find((x) => x.id === id)
      if (!c) throw new Error('That server is not in the list.')
      if (isRentalServerId(id) || c.source === 'rental') throw new Error('A rented card has no folder on this PC.')
      if (!isThisPcUrl(c.url)) throw new Error('Only a server on this PC can have a ComfyUI folder here.')
      const s = deps.settings.get()
      const { [id]: _old, ...rest } = s.comfyFolders ?? {}
      const clean = folder === null ? '' : cleanFolder(text(folder, 'The folder', 1000, true))
      if (clean) {
        const problem = await comfyFolderProblem(clean, isDir)
        if (problem) return { saved: false, problem, servers: list() }
      }
      deps.settings.set({ comfyFolders: clean ? { ...rest, [id]: clean } : rest })
      return { saved: true, servers: list() }
    },
    setWsl(info) {
      wsl = info
      launcherCache = undefined
    },
    seedDefaults() {
      if (deps.noServers) return
      const s = deps.settings.get()
      if (s.manualServers.length > 0 || launcherServers().length > 0) return
      deps.settings.set({ manualServers: DEFAULT_MANUAL_SERVERS.map((m) => ({ ...m })) })
    }
  }
}
