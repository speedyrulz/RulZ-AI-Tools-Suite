import { BrowserWindow, ipcMain } from 'electron'
import type { EventChannel, InvokeChannel, IpcEvents, IpcInvoke } from '@shared/ipc'

type Handler<K extends InvokeChannel> = (
  ...args: Parameters<IpcInvoke[K]>
) => ReturnType<IpcInvoke[K]> | Promise<ReturnType<IpcInvoke[K]>>

export function handle<K extends InvokeChannel>(channel: K, fn: Handler<K>): void {
  ipcMain.handle(channel, (event, ...args) => {
    // Only one of our windows may call, from its top frame: a sub frame (an iframe) is refused. A frame that is already
    // gone (senderFrame null, e.g. the save flushed while the page unloads) counts when its web contents are a window's.
    const frame = event.senderFrame
    const ok = frame ? frame.parent === null : BrowserWindow.fromWebContents(event.sender) !== null
    if (!ok) throw new Error('This request did not come from the app window.')
    return fn(...(args as Parameters<IpcInvoke[K]>))
  })
}

export function broadcast<K extends EventChannel>(channel: K, payload: IpcEvents[K]): void {
  for (const win of BrowserWindow.getAllWindows()) {
    if (!win.isDestroyed()) win.webContents.send(channel, payload)
  }
}
