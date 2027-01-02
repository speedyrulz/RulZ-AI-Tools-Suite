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
 * - quit: nothing to stop it (no jobs and no Destroy), or the quit is certain already.
 * - stop-and-quit: Windows is ending the session; the jobs are told to stop and nothing is asked.
 * - wait: the question is open, or "Cancel install and quit" is stopping the jobs (at most CANCEL_WAIT_MS): the quit
 *   that follows that comes by itself.
 * - ask: ask whether to cancel the installs (and, with `destroying`, to quit without the outcome of the Destroy).
 * - ask-destroy: only a Destroy runs: ask whether to quit without its outcome.
 *
 * Once the quit is certain (`quitting`, or `cancelling` while the jobs are being stopped) nothing is asked any more:
 * the installs are closed for good by then (AppManager.cancelAll), so an answer that keeps the launcher open would
 * leave one that cannot install. No Destroy can begin from then on either (Rentals.close), so one that still runs is
 * one the question was about.
 */
export function quitDecision(o: {
  /** The quit is certain: it was agreed to and the jobs were stopped, or it went through before-quit. */
  quitting: boolean
  hasJobs: boolean
  sessionEnding: boolean
  cancelling: boolean
  asking: boolean
  /** A Destroy runs. */
  destroying: boolean
}): 'quit' | 'stop-and-quit' | 'wait' | 'ask' | 'ask-destroy' {
  if (o.quitting) return 'quit'
  // (a Destroy never holds up the end of the session)
  if (o.sessionEnding) return o.hasJobs ? 'stop-and-quit' : 'quit'
  if (o.cancelling) return o.hasJobs ? 'wait' : 'quit'
  if (!o.hasJobs && !o.destroying) return 'quit'
  if (o.asking) return 'wait'
  return o.hasJobs ? 'ask' : 'ask-destroy'
}

/**
 * Whether a "yes, quit" must be asked for again, because something began while the question was open (without a parent
 * window the launcher can still be used behind it): a Destroy it did not mention, or an install when it was only about
 * a Destroy. `destroyRun` is Rentals.destroyRunning(), which goes up with every new Destroy.
 */
export function askAgain(
  asked: { decision: 'ask' | 'ask-destroy'; destroyRun: number },
  now: { hasJobs: boolean; destroyRun: number }
): boolean {
  return now.destroyRun > asked.destroyRun || (asked.decision === 'ask-destroy' && now.hasJobs)
}

/**
 * The question of confirmQuit: `names` are the apps being installed or updated, `closed` the ones of them that are closed
 * (or closing) for the update and would have been opened again after it. The second button quits.
 */
export function quitQuestion(names: string[], destroying: boolean, closed: string[] = []): { message: string; detail: string; buttons: [string, string] } {
  const jobs = `${names.join(', ')} ${names.length > 1 ? 'are' : 'is'} still being installed or updated.`
  const stays = closed.length
    ? ` ${closed.join(', ')} ${closed.length > 1 ? 'were' : 'was'} closed for the update and will not be opened again by ${closed.length > 1 ? 'themselves' : 'itself'}.`
    : ''
  const cancels = `Quitting now cancels it. You can install or repair it again later.${stays}`
  const destroy = 'A vast.ai instance is still being destroyed.'
  const lost =
    'The request may already have been sent. If you quit now, its result will not be shown: check vast.ai to see whether the instance is gone.'
  if (!destroying) return { message: jobs, detail: cancels, buttons: ['Keep installing', 'Cancel install and quit'] }
  if (!names.length) return { message: destroy, detail: lost, buttons: ['Keep waiting', 'Quit anyway'] }
  return {
    message: `${jobs} ${destroy}`,
    detail: `Quitting now cancels the install. You can install or repair it again later.${stays}\n\n${lost}`,
    buttons: ['Keep the launcher open', 'Cancel install and quit']
  }
}

/** The question of a quit while Clean up moves folders or settings are restored (`doing`: AppManager.lockText). */
export function lockQuestion(doing: string): { message: string; detail: string; buttons: [string, string] } {
  return {
    message: `${doing.split(':')[0]}.`,
    detail: 'If you quit now, only part of it may be done. It normally takes a few seconds.',
    buttons: ['Keep waiting', 'Quit anyway']
  }
}

/**
 * Remembers "Quit anyway" for the one quit it was the answer to: that quit asks several times whether it may go on (the
 * window closes, then the launcher ends). A quit that is called off after all, or a lock that ended, forgets it.
 */
export class LockAnswer {
  private agreed = false

  /** Whether the quit may go on. `ask` shows the question and gives true for "Quit anyway". */
  mayQuit(doing: string | null, ask: (question: ReturnType<typeof lockQuestion>) => boolean): boolean {
    if (!doing) this.agreed = false
    else if (!this.agreed) this.agreed = ask(lockQuestion(doing))
    return !doing || this.agreed
  }

  calledOff(): void {
    this.agreed = false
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
