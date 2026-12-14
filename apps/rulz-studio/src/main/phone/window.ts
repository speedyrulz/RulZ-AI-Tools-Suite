// The window's side of phone access: its phone.* IPC calls (window only; none of them is in PHONE_INVOKE, and the
// phone host answers nothing else) and the close-to-tray decision. No Electron imports, so tests can run it.
import type { PhonePairing, PhoneStatus } from '@shared/phone'
import type { Handler } from '../ipc'
import { int, text } from '../validate'

export interface PhoneAccessControl {
  status(): PhoneStatus
  setEnabled(enabled: boolean): Promise<PhoneStatus>
  pairing(): Promise<PhonePairing>
  newToken(): Promise<PhonePairing>
  disconnect(clientId: string): void
  setPort(port: number): Promise<PhoneStatus>
}

/** 'studio:phone.status' and the rest (registered with the window's other handlers in index.ts). */
export function phoneWindowHandlers(access: PhoneAccessControl): Record<string, Handler> {
  return {
    'phone.status': () => access.status(),
    'phone.setEnabled': (enabled) => {
      if (typeof enabled !== 'boolean') throw new Error('Enabled must be true or false.')
      return access.setEnabled(enabled)
    },
    'phone.pairing': () => access.pairing(),
    'phone.newCode': () => access.newToken(),
    'phone.disconnect': (clientId) => {
      const s = text(clientId, 'The phone id', 60)
      if (!/^[0-9a-f-]{36}$/.test(s)) throw new Error('The phone id is not valid.')
      access.disconnect(s)
    },
    'phone.setPort': (port) => access.setPort(int(port, 'The port', 1024, 65535))
  }
}

/** Closing the window hides it to the tray only while phone access is on (renders go on, phones stay connected).
 *  A real quit (tray Quit, before-quit) and Windows logoff always close it. */
export function shouldHideOnClose(s: { quitting: boolean; sessionEnding: boolean; phoneEnabled: boolean }): boolean {
  return s.phoneEnabled && !s.quitting && !s.sessionEnding
}

/**
 * Windows is logging off or shutting down (the window's 'session-end'). The window may be hidden in the tray, so no
 * close and no before-quit would come on their own: the queue is written to disk at once (the scheduler's stop()
 * writes jobs.json before its first await, and a second stop() is the same promise, so the quit path that follows
 * cannot stop it twice), then the normal quit runs. 'query-session-end' is not used: the logoff can still be cancelled
 * there.
 */
export function onSessionEnd(s: { markEnding(): void; stopScheduler(): void; quit(): void }): void {
  s.markEnding()
  try {
    s.stopScheduler()
  } finally {
    s.quit()
  }
}
