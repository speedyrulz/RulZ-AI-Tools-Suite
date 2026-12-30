// What the ongoing "stay connected" notification says, and the notification settings. Kept free of the phone's
// plugins so it can be tested. (The batch notifications themselves are worked out in batchAlerts.ts.)

export interface AlertPrefs {
  /** A batch finished (or didn't). */
  finished: boolean
  /** Keep the connection in the background (needed for notifications while the app is closed). */
  background: boolean
}

export const DEFAULT_ALERT_PREFS: AlertPrefs = { finished: true, background: true }

export interface StatusInput {
  computer: string
  link: 'connected' | 'connecting' | 'stopped'
  /** Jobs unfinished on the computer (any started there or here). */
  active: number
  /** Jobs running right now. */
  running: number
}

/** What the ongoing notification says. */
export function statusLine(s: StatusInput): { title: string; text: string } {
  if (s.link === 'connecting') return { title: `Reconnecting to ${s.computer}…`, text: 'The app keeps trying. Notifications resume once connected.' }
  if (s.link === 'stopped') return { title: `Not connected to ${s.computer}`, text: 'Open the app to see why.' }
  if (s.active > 0) {
    // Jobs, not pictures: they may be clips.
    const left = `${s.active} ${s.active === 1 ? 'job' : 'jobs'} to go`
    return { title: `Rendering on ${s.computer}`, text: s.running > 0 ? `${left}, ${s.running} running now.` : `${left}.` }
  }
  return { title: `Connected to ${s.computer}`, text: 'Nothing rendering. You’ll get a notification when a batch finishes.' }
}
