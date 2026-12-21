import type { ComfyFolderResult } from '@shared/modelsCheck'
import type { ServerConfig, ServerStatus } from '@shared/types'
import { create } from 'zustand'
import { api } from '../lib/api'
import { onlineServerIds } from '../lib/create'
import { guard } from '../lib/notify'
import { useApp } from './app'

interface ServersState {
  servers: ServerConfig[]
  statuses: ServerStatus[]
  loaded: boolean
  load: () => Promise<void>
  setStatuses: (statuses: ServerStatus[]) => void
  refresh: () => Promise<void>
  addManual: (name: string, url: string) => Promise<boolean>
  removeManual: (id: string) => Promise<void>
  setEnabled: (id: string, enabled: boolean) => Promise<void>
  /** Saves the ComfyUI folder of a server on this PC (empty text clears it). Undefined when the call itself failed. */
  setComfyFolder: (id: string, folder: string) => Promise<ComfyFolderResult | undefined>
}

/** The main process pushes every 2 s: `checkedAt` always moves, so it does not count as a change. */
function sameStatuses(a: ServerStatus[], b: ServerStatus[]): boolean {
  if (a.length !== b.length) return false
  return a.every((x, i) => JSON.stringify({ ...x, checkedAt: 0 }) === JSON.stringify({ ...b[i], checkedAt: 0 }))
}

export const useServers = create<ServersState>()((set) => ({
  setComfyFolder: async (id, folder) => {
    const r = await guard(() => api().servers.setComfyFolder(id, folder.trim() === '' ? null : folder))
    if (!r) return undefined
    set({ servers: r.servers })
    if (r.saved) {
      // the saved folders are part of the settings the page shows
      const settings = await guard(() => api().settings.get())
      if (settings) useApp.setState({ settings })
    }
    return r
  },
  servers: [],
  statuses: [],
  loaded: false,
  load: async () => {
    const [servers, statuses] = await Promise.all([guard(() => api().servers.list()), guard(() => api().servers.status())])
    set((s) => ({ servers: servers ?? s.servers, statuses: statuses ?? s.statuses, loaded: true }))
  },
  setStatuses: (statuses) =>
    set((s) => (sameStatuses(s.statuses, statuses) ? s : { statuses })),
  refresh: async () => {
    const statuses = await guard(() => api().servers.refresh())
    if (statuses) set({ statuses })
  },
  addManual: async (name, url) => {
    const servers = await guard(() => api().servers.addManual(name, url))
    if (!servers) return false
    set({ servers })
    const statuses = await guard(() => api().servers.status())
    if (statuses) set({ statuses })
    return true
  },
  removeManual: async (id) => {
    const servers = await guard(() => api().servers.removeManual(id))
    if (servers) set({ servers })
  },
  setEnabled: async (id, enabled) => {
    const servers = await guard(() => api().servers.setEnabled(id, enabled))
    if (!servers) return
    set({ servers })
    const statuses = await guard(() => api().servers.status())
    if (statuses) set({ statuses })
  }
}))

export function selectOnlineIds(s: Pick<ServersState, 'servers' | 'statuses'>): string[] {
  return onlineServerIds(s.servers, s.statuses)
}
