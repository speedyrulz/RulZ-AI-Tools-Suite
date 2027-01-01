import { contextBridge, ipcRenderer, webUtils } from 'electron'
import type { Command } from '@shared/commands'
import type { Api, AppState } from '@shared/types'

declare const location: { search: string }
declare const document: {
  documentElement: { dataset: Record<string, string> }
  addEventListener(type: 'readystatechange', run: () => void, options: { once: true }): void
}

const call =
  <T>(name: string) =>
  (...args: unknown[]): Promise<T> =>
    ipcRenderer.invoke(`upscaler:${name}`, ...args) as Promise<T>

const api: Api = {
  state: call('state'),
  onState: (listener) => {
    const wrapped = (_e: Electron.IpcRendererEvent, state: AppState): void => listener(state)
    ipcRenderer.on('upscaler:event.state', wrapped)
    return () => {
      ipcRenderer.removeListener('upscaler:event.state', wrapped)
    }
  },

  setSettings: call('setSettings'),
  pickFolder: call('pickFolder'),
  clearFolder: call('clearFolder'),
  agree: call('agree'),
  agreeH3: call('agreeH3'),

  openDialog: call('openDialog'),
  openDropped: (file) => call<never>('openDropped')(webUtils.getPathForFile(file)),
  openResultAsSource: call('openResultAsSource'),
  closeSource: call('closeSource'),
  saveProject: call('saveProject'),
  saveProjectFile: call('saveProjectFile'),
  findCuts: call('findCuts'),
  thumbs: call('thumbs'),
  skinShot: call('skinShot'),
  followFace: call('followFace'),
  stopFollowing: call('stopFollowing'),
  pickPhoto: call('pickPhoto'),
  dropPhoto: (file) => call<never>('dropPhoto')(webUtils.getPathForFile(file)),

  remember: call('remember'),
  forget: call('forget'),
  forgetEverything: call('forgetEverything'),

  start: call('start'),
  stop: call('stop'),

  showResult: call('showResult'),
  playResult: call('playResult'),
  removeResult: call('removeResult'),

  checkEngine: call('checkEngine'),
  install: call('install'),
  cancelInstall: call('cancelInstall'),
  checkModels: call('checkModels'),
  releaseMemory: call('releaseMemory'),
  measureParts: call('measureParts'),
  clearParts: call('clearParts'),
  engineLog: call('engineLog'),

  onCommand: (listener) => {
    const wrapped = (_e: Electron.IpcRendererEvent, ask: { id: number; command: Command }): void => listener(ask)
    ipcRenderer.on('upscaler:event.command', wrapped)
    return () => {
      ipcRenderer.removeListener('upscaler:event.command', wrapped)
    }
  },
  commandsReady: call('commandsReady'),
  commandDone: call('commandDone'),

  helperSetup: call('helperSetup'),
  helperKey: call('helperKey'),
  helperAgree: call('helperAgree'),
  helperModels: call('helperModels'),
  helperSend: call('helperSend'),
  helperStop: call('helperStop'),
  helperAnswer: call('helperAnswer'),
  helperNew: call('helperNew'),

  openLink: call('openLink'),
  openFolder: call('openFolder')
}

contextBridge.exposeInMainWorld('upscaler', api)

// The page starts dark. main says in the address which theme is right, and the first change of this state comes when the
// page is read but nothing is drawn yet.
const theme = new URLSearchParams(location.search).get('theme')
if (theme === 'light') document.addEventListener('readystatechange', () => (document.documentElement.dataset.theme = theme), { once: true })
