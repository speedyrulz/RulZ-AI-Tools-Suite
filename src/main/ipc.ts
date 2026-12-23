import { BrowserWindow, ipcMain, type WebContents } from 'electron'
import type { EventChannel, InvokeChannel, IpcEvents, IpcInvoke } from '@shared/ipc'

type Handler<K extends InvokeChannel> = (
  ...args: Parameters<IpcInvoke[K]>
) => ReturnType<IpcInvoke[K]> | Promise<ReturnType<IpcInvoke[K]>>

/** Windows with an API of their own (the Workflows window): the launcher's channels neither answer nor reach them. */
const apart = new Set<WebContents>()

export function keepApart(win: BrowserWindow): void {
  const contents = win.webContents
  apart.add(contents)
  contents.once('destroyed', () => apart.delete(contents))
}

export function handle<K extends InvokeChannel>(channel: K, fn: Handler<K>): void {
  ipcMain.handle(channel, (event, ...args) => {
    if (apart.has(event.sender)) throw new Error('This window cannot ask that.')
    return fn(...(args as Parameters<IpcInvoke[K]>))
  })
}

/** The quick-launch box (see quickBox.ts): of the broadcasts it gets only the app list. */
let quietWindow: BrowserWindow | null = null
const QUIET_CHANNELS: ReadonlySet<EventChannel> = new Set<EventChannel>(['apps:changed'])

export function setQuietWindow(win: BrowserWindow | null): void {
  quietWindow = win
}

export function broadcast<K extends EventChannel>(channel: K, payload: IpcEvents[K]): void {
  for (const win of BrowserWindow.getAllWindows()) {
    if (win.isDestroyed() || apart.has(win.webContents)) continue
    if (win === quietWindow && !QUIET_CHANNELS.has(channel)) continue
    win.webContents.send(channel, payload)
  }
}
