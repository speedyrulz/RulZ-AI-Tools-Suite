// The preload of the Workflows window: it gives the window `window.flow` (src/shared/flow/window.ts) and nothing else.
// Every call is one IPC message; main answers only messages from the Workflows window.
import { contextBridge, ipcRenderer } from 'electron'
import { FLOW_CHANNELS as C, type FlowApi } from '@shared/flow/window'

const api: FlowApi = {
  overview: () => ipcRenderer.invoke(C.overview),
  run: (id) => ipcRenderer.invoke(C.run, id),
  items: (id, step) => ipcRenderer.invoke(C.items, id, step),
  stepReport: (id, step) => ipcRenderer.invoke(C.stepReport, id, step),
  facts: () => ipcRenderer.invoke(C.facts),
  options: (app, kind) => ipcRenderer.invoke(C.options, app, kind),
  chooseFolder: (purpose) => ipcRenderer.invoke(C.chooseFolder, purpose),
  create: (draft) => ipcRenderer.invoke(C.create, draft),
  draftFrom: (id) => ipcRenderer.invoke(C.draftFrom, id),
  send: (id, request) => ipcRenderer.invoke(C.send, id, request),
  openFolder: (id, step) => ipcRenderer.invoke(C.openFolder, id, step),
  openInApp: (id, step) => ipcRenderer.invoke(C.openInApp, id, step),
  openRentals: () => ipcRenderer.invoke(C.openRentals),
  settings: () => ipcRenderer.invoke(C.settings),
  setSettings: (change) => ipcRenderer.invoke(C.setSettings, change),
  setRunsFolder: (pick) => ipcRenderer.invoke(C.setRunsFolder, pick),
  onChanged: (listener) => {
    const on = (_e: Electron.IpcRendererEvent, change: { overview: boolean; run: string | null }): void => listener(change)
    ipcRenderer.on(C.changed, on)
    return () => ipcRenderer.removeListener(C.changed, on)
  }
}

contextBridge.exposeInMainWorld('flow', api)
