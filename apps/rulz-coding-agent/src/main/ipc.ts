import { AsyncLocalStorage } from 'node:async_hooks'
import { BrowserWindow, ipcMain } from 'electron'
import type { EventChannel, InvokeChannel, IpcEvents, IpcInvoke } from '@shared/ipc'

type Handler<K extends InvokeChannel> = (
  ...args: Parameters<IpcInvoke[K]>
) => ReturnType<IpcInvoke[K]> | Promise<ReturnType<IpcInvoke[K]>>

type AnyHandler = (...args: unknown[]) => unknown

// The same handlers serve this computer's window and the phone app.
const handlers = new Map<InvokeChannel, AnyHandler>()
const listeners = new Set<(channel: EventChannel, payload: unknown) => void>()

/** Runs before every handler, for the window and the phone alike: throws to refuse the request (see setGate). */
let gate: ((channel: InvokeChannel, args: unknown[]) => void) | null = null

/** Sets the check that runs before every handler (a coding practice run refuses the requests that would change its task). */
export function setGate(fn: ((channel: InvokeChannel, args: unknown[]) => void) | null): void {
  gate = fn
}

export function handle<K extends InvokeChannel>(channel: K, fn: Handler<K>): void {
  const gated = ((...args: Parameters<IpcInvoke[K]>) => {
    gate?.(channel, args)
    return fn(...args)
  }) as Handler<K>
  handlers.set(channel, gated as AnyHandler)
  ipcMain.handle(channel, (_event, ...args) => gated(...(args as Parameters<IpcInvoke[K]>)))
}

/** Who is calling a handler: this computer's window, or one phone connection (its id). */
const callers = new AsyncLocalStorage<string>()
export const WINDOW_CALLER = 'window'
/** The caller of the handler running now ('window' for this computer's window). Read it before the handler's first await. */
export const currentCaller = (): string => callers.getStore() ?? WINDOW_CALLER

/** Calls a handler for the phone app; `caller` is the phone connection's id. */
export async function invokeHandler(channel: string, args: unknown[], caller?: string): Promise<unknown> {
  const fn = handlers.get(channel as InvokeChannel)
  if (!fn) throw new Error(`Unknown request "${channel}".`)
  return caller === undefined ? fn(...args) : callers.run(caller, () => fn(...args))
}

/** Hears every broadcast (the phone app's connection uses it). */
export function onBroadcast(listener: (channel: EventChannel, payload: unknown) => void): () => void {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

export function broadcast<K extends EventChannel>(channel: K, payload: IpcEvents[K]): void {
  for (const win of BrowserWindow.getAllWindows()) {
    if (!win.isDestroyed()) win.webContents.send(channel, payload)
  }
  for (const listener of listeners) listener(channel, payload)
}
