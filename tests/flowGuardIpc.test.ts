import { EventEmitter } from 'node:events'
import { describe, expect, it, vi } from 'vitest'

// The launcher's own IPC channels neither answer nor reach the Workflows window (src/main/ipc.ts keepApart): that window
// has its own API, window.flow, and nothing else.

const handlers = new Map<string, (event: { sender: unknown }, ...args: unknown[]) => unknown>()
const windows: FakeWindow[] = []

class FakeContents extends EventEmitter {
  sent: [string, unknown][] = []
  send(channel: string, payload: unknown): void {
    this.sent.push([channel, payload])
  }
}
class FakeWindow {
  webContents = new FakeContents()
  isDestroyed = (): boolean => false
}

vi.mock('electron', () => ({
  ipcMain: { handle: (channel: string, fn: (event: { sender: unknown }, ...args: unknown[]) => unknown) => void handlers.set(channel, fn) },
  BrowserWindow: { getAllWindows: () => windows }
}))
const { broadcast, handle, keepApart } = await import('../src/main/ipc')

describe("the launcher's IPC and the Workflows window", () => {
  it('refuses the Workflows window on every launcher channel, and sends it no broadcast', async () => {
    const main = new FakeWindow()
    const flow = new FakeWindow()
    windows.push(main, flow)
    keepApart(flow as never)
    const fn = vi.fn(() => 'settings' as never)
    handle('settings:get', fn)
    const h = handlers.get('settings:get')!
    expect(() => h({ sender: flow.webContents })).toThrow('This window cannot ask that.')
    expect(fn).not.toHaveBeenCalled()
    expect(h({ sender: main.webContents })).toBe('settings')
    broadcast('apps:changed', [])
    expect(main.webContents.sent).toEqual([['apps:changed', []]])
    expect(flow.webContents.sent).toEqual([])
    // a window made later with the same contents object is not kept apart once the old one is gone
    flow.webContents.emit('destroyed')
    expect(h({ sender: flow.webContents })).toBe('settings')
  })
})
