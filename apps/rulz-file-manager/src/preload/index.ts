import { contextBridge, ipcRenderer, webUtils } from 'electron'
import type { FileManagerApi } from '@shared/types'

const VERSION = '--rulz-version='

const call =
  <T>(name: string) =>
  (...args: unknown[]): Promise<T> =>
    ipcRenderer.invoke(`files:${name}`, ...args) as Promise<T>

function subscribe<T>(name: string, listener: (payload: T) => void): () => void {
  const channel = `files:event.${name}`
  const wrapped = (_e: Electron.IpcRendererEvent, payload: unknown): void => listener(payload as T)
  ipcRenderer.on(channel, wrapped)
  return () => {
    ipcRenderer.removeListener(channel, wrapped)
  }
}

const api: FileManagerApi = {
  version: process.argv.find((a) => a.startsWith(VERSION))?.slice(VERSION.length) ?? '',
  startFolder: call('startFolder'),
  getSettings: call('getSettings'),
  setSettings: call('setSettings'),
  places: call('places'),
  drives: call('drives'),
  list: call('list'),
  watch: call('watch'),
  onFolderChanged: (listener) => subscribe('folder', listener),
  open: call('open'),
  showInExplorer: call('showInExplorer'),
  newWindow: call('newWindow'),
  thumbnail: call('thumbnail'),
  newFolder: call('newFolder'),
  rename: call('rename'),
  clipboardSet: call('clipboardSet'),
  copyPathText: call('copyPathText'),
  pasteCheck: call('pasteCheck'),
  pathOf: (file) => webUtils.getPathForFile(file),
  dropCheck: call('dropCheck'),
  paste: call('paste'),
  recycle: call('recycle'),
  cancelOperation: call('cancelOperation'),
  onProgress: (listener) => subscribe('progress', listener),
  onProblems: (listener) => subscribe('problems', listener),
  searchStart: call('searchStart'),
  searchStop: call('searchStop'),
  onSearch: (listener) => subscribe('search', listener),
  pin: call('pin'),
  onPins: (listener) => subscribe('pins', listener),
  dragOut: call('dragOut'),
  dragCancel: call('dragCancel'),
  setFolderView: call('setFolderView'),
  onFolderViews: (listener) => subscribe('folder-views', listener),
  gitRepo: call('gitRepo'),
  gitPull: call('gitPull'),
  openHelp: call('openHelp')
}

contextBridge.exposeInMainWorld('files', api)
