// The app's window in an end-to-end test that runs in background mode (RULZ_BACKGROUND, as an AI coding agent's shell
// sets it). The app then starts minimized, and a minimized window draws nothing: page.screenshot, fill and click wait
// for a frame that never comes. So the test moves the window far off the screen and shows it without activating it. It
// draws as usual, but nothing comes in front of the user's work and the focus stays where it is. Without background
// mode both helpers do nothing, so the window shows as it always did.
import type { ElectronApplication, Page } from 'playwright-core'
import { isBackgroundMode } from '../../src/main/backgroundMode'

/**
 * Chromium switches to put before the app's folder in electron.launch's args. In background mode a window off the
 * screen must not count as covered: Chromium would stop drawing it just as when it is minimized.
 */
export function windowArgs(): string[] {
  return isBackgroundMode() ? ['--disable-features=CalculateNativeWinOcclusion'] : []
}

/** app.firstWindow(), and in background mode the window moved off the screen and shown without focus. */
export async function firstWindow(app: ElectronApplication): Promise<Page> {
  const page = await app.firstWindow()
  if (!isBackgroundMode()) return page
  const placed = await app.evaluate(async ({ BrowserWindow }) => {
    // The app minimizes its window when it is ready to show: wait for that, or showInactive would be undone.
    const end = Date.now() + 15_000
    let win = BrowserWindow.getAllWindows()[0]
    while (Date.now() < end && !win?.isMinimized()) {
      await new Promise((r) => setTimeout(r, 50))
      win = BrowserWindow.getAllWindows()[0]
    }
    if (!win) return 'no window'
    // Not minimized yet after 15 s: showing it now would be undone by the app's minimize a moment later.
    if (!win.isMinimized()) return 'the app did not minimize its window within 15 seconds'
    const { width, height } = win.getBounds()
    const away = { x: -30_000, y: -30_000, width, height }
    win.setBounds(away) // the place it comes back to
    win.showInactive()
    win.setBounds(away)
    return win.isMinimized() ? 'still minimized' : win.isFocused() ? 'focused' : 'ok'
  })
  if (placed !== 'ok') throw new Error(`The test window could not be kept out of the way: ${placed}`)
  return page
}
