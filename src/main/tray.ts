import { TRAY_FLAG } from '@shared/launchRequest'
import type { JumpListMode } from './jumpList'

// No runtime import of electron here: the decisions of the tray mode, so tests can load this file. The tray icon
// itself is in trayIcon.ts.

/**
 * What closing the main window does. `trayActive`: the tray icon is there (so the tray setting is on); `realQuit`: the
 * launcher is quitting for real (a quit that went through, or Windows shutting down or signing out).
 * - hide: the window is hidden and the launcher stays in the tray; nothing is quitting, so nothing is asked.
 * - close: as without the tray: ask first while an install runs, then close (and quit).
 * Never a hide without a tray icon: the launcher would be left running with no way back to it.
 */
export function closeDecision(o: { trayActive: boolean; realQuit: boolean }): 'hide' | 'close' {
  return o.trayActive && !o.realQuit ? 'hide' : 'close'
}

/**
 * What a quit does while installs or a Destroy on the Rentals page may be running (confirmQuit in index.ts):
 * - quit: nothing to stop it (no jobs, or the jobs were stopped already; no Destroy, or the quit was agreed to).
 * - stop-and-quit: Windows is ending the session; the jobs are told to stop and nothing is asked.
 * - wait: the question is open, or "Cancel install and quit" is stopping the jobs (at most CANCEL_WAIT_MS): the quit
 *   that follows that comes by itself.
 * - ask: ask whether to cancel the installs (and, with `destroying`, to quit without the outcome of the Destroy).
 * - ask-destroy: only a Destroy runs: ask whether to quit without its outcome.
 */
export function quitDecision(o: {
  quitting: boolean
  hasJobs: boolean
  sessionEnding: boolean
  cancelling: boolean
  asking: boolean
  /** A Destroy runs that the user has not agreed to quit during. */
  destroying: boolean
}): 'quit' | 'stop-and-quit' | 'wait' | 'ask' | 'ask-destroy' {
  const jobs = o.hasJobs && !o.quitting
  // (a Destroy never holds up the end of the session)
  if (o.sessionEnding) return jobs ? 'stop-and-quit' : 'quit'
  if (!jobs && !o.destroying) return 'quit'
  if (o.asking || (o.cancelling && jobs)) return 'wait'
  return jobs ? 'ask' : 'ask-destroy'
}

/** The question of confirmQuit: `names` are the apps being installed or updated. The second button quits. */
export function quitQuestion(names: string[], destroying: boolean): { message: string; detail: string; buttons: [string, string] } {
  const jobs = `${names.join(', ')} ${names.length > 1 ? 'are' : 'is'} still being installed or updated.`
  const cancels = 'Quitting now cancels it. You can install or repair it again later.'
  const destroy = 'A vast.ai instance is still being destroyed.'
  const lost =
    'The request may already have been sent. If you quit now, its result will not be shown: check vast.ai to see whether the instance is gone.'
  if (!destroying) return { message: jobs, detail: cancels, buttons: ['Keep installing', 'Cancel install and quit'] }
  if (!names.length) return { message: destroy, detail: lost, buttons: ['Keep waiting', 'Quit anyway'] }
  return {
    message: `${jobs} ${destroy}`,
    detail: `Quitting now cancels the install. You can install or repair it again later.\n\n${lost}`,
    buttons: ['Keep the launcher open', 'Cancel install and quit']
  }
}

/** The login item the setting asks for: on only while the tray and Start with Windows are both on. */
export function loginItemPlan(o: { trayMode: boolean | undefined; startWithWindows: boolean | undefined }): {
  openAtLogin: boolean
  args: string[]
} {
  // The same args when turning it off: Windows finds the entry to remove by them.
  return { openAtLogin: o.trayMode === true && o.startWithWindows === true, args: [TRAY_FLAG] }
}

/**
 * Whether this run may change things outside its own folder that belong to the owner's installed launcher (the
 * login item, a global shortcut): only the installed launcher on its normal profile (the jump list's 'real' mode).
 * Every other run writes a preview file instead, except 'off' (the folder may be the owner's real profile while the run
 * is not the installed launcher's normal start): nothing at all, as the jump list does.
 */
export function systemMode(jumpMode: JumpListMode): 'real' | 'preview' | 'off' {
  return jumpMode === 'real' ? 'real' : jumpMode === 'off' ? 'off' : 'preview'
}

/**
 * The global shortcut: in the 'real' mode, or with `testHotkey` (RULZ_TEST_HOTKEY) set to 1 (never the login item),
 * but never in 'off'.
 */
export function hotkeyAllowed(jumpMode: JumpListMode, testHotkey: string | undefined): boolean {
  return jumpMode === 'real' || (jumpMode !== 'off' && testHotkey === '1')
}
