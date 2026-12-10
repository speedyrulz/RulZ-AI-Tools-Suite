import { BrowserWindow, ipcMain } from 'electron'
import type { EventChannel, InvokeChannel, IpcEvents, IpcInvoke } from '@shared/ipc'

type Handler<K extends InvokeChannel> = (
  ...args: Parameters<IpcInvoke[K]>
) => ReturnType<IpcInvoke[K]> | Promise<ReturnType<IpcInvoke[K]>>

export function handle<K extends InvokeChannel>(channel: K, fn: Handler<K>): void {
  ipcMain.handle(channel, (_event, ...args) => fn(...(args as Parameters<IpcInvoke[K]>)))
}

/**
 * Like handle, with the id of the window that asked (its webContents) first: for channels whose answer depends on which
 * window sent them, such as a model gate token, which only counts from the window that took it.
 */
export function handleFrom<K extends InvokeChannel>(
  channel: K,
  fn: (sender: number, ...args: Parameters<IpcInvoke[K]>) => ReturnType<IpcInvoke[K]> | Promise<ReturnType<IpcInvoke[K]>>
): void {
  ipcMain.handle(channel, (event, ...args) => fn(event.sender.id, ...(args as Parameters<IpcInvoke[K]>)))
}

export function broadcast<K extends EventChannel>(channel: K, payload: IpcEvents[K]): void {
  for (const win of BrowserWindow.getAllWindows()) {
    if (!win.isDestroyed()) win.webContents.send(channel, payload)
  }
}
