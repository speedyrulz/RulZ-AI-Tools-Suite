// Connects the calls of app.ts to the window. Only the window's own page is answered.
import type { Calls } from './app'

/** Minimal slice of Electron's ipcMain, so tests can pass a fake. */
export interface IpcMainLike {
  handle(channel: string, listener: (event: unknown, ...args: unknown[]) => unknown): void
}

export const STATE_CHANNEL = 'upscaler:event.state'
/** Commands from outside that the window carries out. It answers with the call commandDone. */
export const COMMAND_CHANNEL = 'upscaler:event.command'

export function registerIpc(ipcMain: IpcMainLike, calls: Calls, trusted: (event: unknown) => boolean): void {
  for (const [name, run] of Object.entries(calls)) {
    ipcMain.handle(`upscaler:${name}`, (event, ...args) => {
      if (!trusted(event)) throw new Error('This call did not come from the app window.')
      return run(...args)
    })
  }
}
