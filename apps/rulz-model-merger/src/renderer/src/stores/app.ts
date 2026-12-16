import { create } from 'zustand'
import { toast } from 'sonner'
import type { AppSettings, ConnectionStatus, OwnServerSettings, ServerCapabilities, ServerState, Theme } from '@shared/types'
import { call, errText, invoke } from '../lib/api'
import { CAPABILITY_RETRY_MS } from '../lib/capabilities'

export type Page = 'merge' | 'loras' | 'quantize' | 'sweep' | 'queue' | 'results' | 'history' | 'server' | 'settings'

export function applyTheme(theme: Theme): void {
  document.documentElement.classList.toggle('dark', theme === 'dark')
}

type SettingsPatch = Omit<Partial<AppSettings>, 'ownServer'> & { ownServer?: Partial<OwnServerSettings> }

interface AppStore {
  page: Page
  settings: AppSettings | null
  serverState: ServerState | null
  status: ConnectionStatus | null
  capabilities: ServerCapabilities | null
  /** Text of the last failed capabilities read; null when the last read worked or none ran. */
  capabilitiesError: string | null
  setPage: (p: Page) => void
  /** Saves a patch; the screen updates at once and is replaced by what the main process kept. */
  patchSettings: (patch: SettingsPatch) => Promise<void>
  setTheme: (t: Theme) => Promise<void>
  setStatus: (s: ConnectionStatus) => void
  refreshStatus: () => Promise<ConnectionStatus | undefined>
  /** Reads the server's model lists again. The automatic retries after a failure pass `retry`. */
  refreshCapabilities: (retry?: boolean) => Promise<void>
  init: () => () => void
}

// Counters so a slow answer never overwrites a newer one.
let saveSeq = 0
let statusSeq = 0
let capSeq = 0
/** Automatic retries made since the last read the user or a connection change asked for. */
let capAttempt = 0
let capRetryTimer: number | undefined
/** Changes made before the first settings:get came back; applied once it has. */
let pendingPatch: SettingsPatch | null = null

function mergePatch(a: SettingsPatch | null, b: SettingsPatch): SettingsPatch {
  return { ...a, ...b, ownServer: a?.ownServer || b.ownServer ? { ...a?.ownServer, ...b.ownServer } : undefined }
}

/** Reads the server's model lists again after a file landed in the models folder; does nothing while disconnected. */
export function refreshModelLists(): void {
  const app = useApp.getState()
  if (app.status?.reachable) void app.refreshCapabilities()
}

export const useApp = create<AppStore>((set, get) => ({
  page: 'server',
  settings: null,
  serverState: null,
  status: null,
  capabilities: null,
  capabilitiesError: null,

  setPage: (page) => set({ page }),

  patchSettings: async (patch) => {
    const cur = get().settings
    if (!cur) {
      pendingPatch = mergePatch(pendingPatch, patch)
      return
    }
    const seq = ++saveSeq
    const optimistic: AppSettings = {
      ...cur,
      ...patch,
      ownServer: { ...cur.ownServer, ...patch.ownServer }
    }
    set({ settings: optimistic })
    const saved = await call('settings:set', patch as Partial<AppSettings>)
    if (seq !== saveSeq) return
    if (saved) {
      set({ settings: saved })
      return
    }
    const fresh = await call('settings:get')
    if (fresh && seq === saveSeq) set({ settings: fresh })
  },

  setTheme: async (theme) => {
    applyTheme(theme)
    await get().patchSettings({ theme })
  },

  setStatus: (status) => {
    statusSeq++
    const was = get().status
    set({ status })
    if (!status.reachable) {
      capSeq++
      capAttempt = 0
      window.clearTimeout(capRetryTimer)
      set({ capabilities: null, capabilitiesError: null })
    } else if (!was || !was.reachable || was.url !== status.url) {
      // A connection that just became reachable (or changed server) has new models and nodes; the old server's lists do not apply.
      if (was?.reachable && was.url !== status.url) set({ capabilities: null })
      void get().refreshCapabilities()
    }
  },

  refreshStatus: async () => {
    const seq = statusSeq + 1
    statusSeq = seq
    const s = await call('comfy:status')
    if (s && seq === statusSeq) get().setStatus(s)
    return s
  },

  refreshCapabilities: async (retry = false) => {
    const seq = ++capSeq
    window.clearTimeout(capRetryTimer)
    if (!retry) capAttempt = 0
    const url = get().status?.url ?? null
    try {
      const caps = await invoke('comfy:capabilities')
      const now = get().status
      if (seq === capSeq && now?.reachable && now.url === url) set({ capabilities: caps, capabilitiesError: null })
    } catch (e) {
      if (seq !== capSeq) return
      const text = errText(e)
      // A list that was read before stays; the error is kept beside it.
      set({ capabilitiesError: text })
      const delay = CAPABILITY_RETRY_MS[capAttempt]
      if (delay === undefined) {
        toast.error(text)
        return
      }
      capAttempt++
      // Tries again while the server stays reachable at the same address; a disconnect or a new address cancels it.
      capRetryTimer = window.setTimeout(() => {
        const now = get().status
        if (now?.reachable && now.url === url) void get().refreshCapabilities(true)
      }, delay)
    }
  },

  init: () => {
    const offState = window.rulz.on('server:state', (serverState) => set({ serverState }))
    const offStatus = window.rulz.on('comfy:status', (s) => get().setStatus(s))
    void (async () => {
      const [settings, serverState] = await Promise.all([call('settings:get'), call('server:state')])
      if (serverState) set({ serverState })
      if (settings) {
        set({ settings })
        const early = pendingPatch
        pendingPatch = null
        if (early) await get().patchSettings(early)
        applyTheme(get().settings?.theme ?? settings.theme)
      }
      await get().refreshStatus()
    })()
    return () => {
      offState()
      offStatus()
    }
  }
}))
