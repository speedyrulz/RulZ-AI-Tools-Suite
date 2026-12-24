// Windows notifications about the rented card. `decide` says what is news in a state of the rental; the service around it
// remembers, in <userData>/rental-notices.json, what was told, so that neither the state events that come every few
// seconds nor a restart tell it again. A notification is shown before it is written down: a crash in between tells it
// twice, the other order could lose "it still costs money" for good. No electron import: index.ts hands Electron in.
import { mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import type { NotificationPage, NotificationSettings } from '@shared/notifications'
import { RENTAL_STOP_REASONS, type RentalState, type RentalStopReason, type RentalView } from '@shared/rental'
import type { Handler } from '../ipc'

export const NOTICES_FILE_NAME = 'rental-notices.json'
const TITLE = 'RulZ Render'
/** How long the Test button waits for Windows to say something. */
const TEST_WAIT_MS = 3000
/** Notifications kept for their click: enough for a day, and never more. */
const MAX_KEPT = 20

export interface Note {
  title: string
  body: string
}

/** What was told about one rental. Its size does not grow. */
export interface Told {
  /** '' = no rental seen yet. */
  label: string
  ready: boolean
  setup: boolean
  stopped: boolean
  gone: boolean
  destroyed: boolean
  /** `since` of the countdown that was told. */
  askSince: number | null
  /** What that countdown said would happen: it changes when a result arrives or goes missing, and that is news. */
  askAction: 'stop' | 'destroy' | null
  /** Why it is being destroyed, as last seen: once it is gone there is nothing left to ask. */
  destroying: RentalStopReason | null
}

export const NOTHING_TOLD: Told = { label: '', ready: false, setup: false, stopped: false, gone: false, destroyed: false, askSince: null, askAction: null, destroying: null }

const perHour = (n: number): string => `$${n.toFixed(3)} per hour`

const WHY: Record<Exclude<RentalStopReason, 'user'>, string> = {
  hours: 'Your rental reached its limit of hours and was stopped.',
  dollars: 'Your rental reached its limit in dollars and was stopped.',
  limit: 'Your rental reached its limit and was stopped.',
  idle: 'Your rental has stopped while RulZ Render was not connected. It stops itself when nothing runs for 30 minutes.',
  'no-answer': 'Nobody answered the question about your rental, so it was stopped.',
  unknown: 'Your rental has stopped.'
}

function countdownText(r: RentalView, now: number): string {
  const ask = r.ask!
  const minutes = Math.max(1, Math.round((ask.actsAt - now) / 60_000))
  const lost = ask.missing === 0 ? '' : ask.missing === 1 ? ' 1 result is not on this PC yet.' : ` ${ask.missing} results are not on this PC yet.`
  return `Without an answer your rental is ${ask.action === 'stop' ? 'stopped' : 'destroyed'} in ${minutes} ${minutes === 1 ? 'minute' : 'minutes'}.${lost}`
}

/** What is news in `state`, and what has been told after it. */
export function decide(previous: Told, state: RentalState, now: number): { told: Told; notes: Note[] } {
  const notes: Note[] = []
  const say = (body: string): void => void notes.push({ title: TITLE, body })
  const r = state.rental
  if (!r) {
    // Only an end that nobody chose just now is news; a destroy of the user's own is not.
    if (previous.destroying !== 'no-answer' || previous.destroyed) return { told: previous, notes }
    say('Nobody answered the question about your rental, so it was destroyed. It costs nothing any more.')
    return { told: { ...previous, destroyed: true, destroying: null }, notes }
  }
  const told: Told = { ...(previous.label === r.label ? previous : NOTHING_TOLD), label: r.label }
  told.destroying = r.phase === 'ending' && r.endAction === 'destroy' ? (r.stopReason ?? null) : null

  if (r.gone) {
    if (!told.gone) say('vast.ai no longer has your rental. It costs nothing any more, and what was on it is lost.')
    told.gone = true
    return { told, notes }
  }

  // What can happen again is told again once it has been over in between.
  if (r.phase === 'stopped' || r.phase === 'starting' || r.phase === 'ending') told.ready = false
  if (r.phase !== 'stopped' && r.phase !== 'ending') told.stopped = false
  if (!r.setupFailed) told.setup = false

  if (r.setupFailed) {
    if (!told.setup) say(`The setup of your rental failed. It still costs ${perHour(r.dollarsPerHour)}. Open the Rental page to try again or destroy it.`)
    told.setup = true
  } else if (r.phase === 'ready') {
    if (!told.ready) say('Your rental is ready.')
    told.ready = true
  }
  if (r.phase === 'stopped') {
    // Without a reason the notes are from an older version: the stop may be the user's own, long ago.
    if (!told.stopped && r.stopReason && r.stopReason !== 'user') {
      const disk = r.storageDollarsPerHour === null ? 'money' : perHour(r.storageDollarsPerHour)
      say(`${WHY[r.stopReason]} Its disk still costs ${disk} until you destroy it.`)
    }
    told.stopped = true
  }
  if (r.ask && (r.ask.since !== told.askSince || r.ask.action !== told.askAction) && r.ask.actsAt > now) {
    say(countdownText(r, now))
    told.askSince = r.ask.since
    told.askAction = r.ask.action
  }
  return { told, notes }
}

/** Anything that is not right means nothing was told: at worst something is said twice. */
function parseTold(content: string): Told {
  try {
    const o = JSON.parse(content) as Record<string, unknown>
    if (typeof o.label !== 'string' || o.label.length > 60) return NOTHING_TOLD
    return {
      label: o.label,
      ready: o.ready === true,
      setup: o.setup === true,
      stopped: o.stopped === true,
      gone: o.gone === true,
      destroyed: o.destroyed === true,
      askSince: typeof o.askSince === 'number' && Number.isFinite(o.askSince) ? o.askSince : null,
      askAction: o.askAction === 'stop' || o.askAction === 'destroy' ? o.askAction : null,
      destroying: RENTAL_STOP_REASONS.find((x) => x === o.destroying) ?? null
    }
  } catch {
    return NOTHING_TOLD
  }
}

export interface RentalNotifierDeps {
  userDataDir: string
  /** The switch in Settings. Off: nothing is shown, but it counts as told, so switching on brings no old news. */
  enabled: () => boolean
  show: (note: Note) => void
  now?: () => number
}

export function createRentalNotifier(deps: RentalNotifierDeps): { state(s: RentalState): void } {
  const file = join(deps.userDataDir, NOTICES_FILE_NAME)
  let told = NOTHING_TOLD
  try {
    told = parseTold(readFileSync(file, 'utf8'))
  } catch {
    // no file yet
  }
  /** The rental seen by this run: an empty state before it was read says nothing about a destroy. */
  let seen = ''
  return {
    state(s) {
      if (s.rental) seen = s.rental.label
      else if (seen !== told.label) return
      const next = decide(told, s, (deps.now ?? Date.now)())
      if (deps.enabled()) {
        for (const note of next.notes) {
          try {
            deps.show(note)
          } catch (e) {
            console.error('RulZ Render: a notification could not be shown:', e)
          }
        }
      }
      if (JSON.stringify(next.told) === JSON.stringify(told)) return
      told = next.told
      try {
        mkdirSync(dirname(file), { recursive: true })
        writeFileSync(`${file}.tmp`, `${JSON.stringify(told)}\n`, 'utf8')
        renameSync(`${file}.tmp`, file)
      } catch (e) {
        // Kept in memory; at worst a restart tells it again.
        console.error('RulZ Render: what was notified could not be saved:', e)
      }
    }
  }
}

// ---------- Electron's side ----------

/** What is used of Electron's Notification. */
export interface ToastLike {
  on(event: 'show' | 'click' | 'close' | 'failed', fn: (event?: { reason?: string }, error?: string) => void): unknown
  show(): void
}

export interface ToasterDeps {
  supported: () => boolean
  create: (note: Note) => ToastLike
  onClick: () => void
}

export interface Toaster {
  show(note: Note): void
  /** Shows one and says why it did not appear; null when it did, or when Windows said nothing. */
  test(): Promise<{ error: string | null }>
}

export function createToaster(deps: ToasterDeps): Toaster {
  // Electron forgets a notification nothing refers to, and its click with it.
  const kept = new Set<ToastLike>()
  const make = (note: Note, result: (error: string | null) => void): void => {
    const toast = deps.create(note)
    kept.add(toast)
    for (const old of kept) {
      if (kept.size <= MAX_KEPT) break
      kept.delete(old)
    }
    toast.on('show', () => result(null))
    toast.on('click', () => {
      kept.delete(toast)
      deps.onClick()
    })
    // One that timed out waits in the Windows notification list and can still be clicked there.
    toast.on('close', (e) => {
      if (e?.reason !== 'timedOut') kept.delete(toast)
    })
    toast.on('failed', (_e, error) => {
      kept.delete(toast)
      const why = String(error ?? '').replace(/\s+/g, ' ').trim().slice(0, 200)
      console.error('RulZ Render: Windows did not show a notification:', why)
      result(`Windows did not show the notification${why ? ` (${why})` : ''}. Check the notification settings of Windows.`)
    })
    toast.show()
  }
  const unsupported = 'This computer cannot show notifications.'
  return {
    show(note) {
      if (deps.supported()) make(note, () => undefined)
    },
    test() {
      return new Promise((resolve) => {
        if (!deps.supported()) return resolve({ error: unsupported })
        const timer = setTimeout(() => resolve({ error: null }), TEST_WAIT_MS)
        const done = (error: string | null): void => {
          clearTimeout(timer)
          resolve({ error })
        }
        try {
          make({ title: TITLE, body: 'This is a test. Click it to open the Rental page.' }, done)
        } catch (e) {
          done(`The notification could not be shown: ${e instanceof Error ? e.message : String(e)}`)
        }
      })
    }
  }
}

/** Holds a page to open until the window's page listens: an event sent while it loads is lost. */
export function createPageOpener(send: (page: NotificationPage) => void): { open(page: NotificationPage): void; loading(): void; ready(): void } {
  let listening = false
  let waiting: NotificationPage | null = null
  return {
    open(page) {
      if (listening) send(page)
      else waiting = page
    },
    loading() {
      listening = false
    },
    ready() {
      listening = true
      if (waiting) send(waiting)
      waiting = null
    }
  }
}

// ---------- the window's calls ----------

/** For the window only, like the rental's own: index.ts never hands them to the phone. */
export function createNotificationHandlers(
  settings: { notifications(): NotificationSettings; setNotifications(s: NotificationSettings): NotificationSettings },
  toaster: Pick<Toaster, 'test'>
): Record<string, Handler> {
  return {
    'notifications.get': () => settings.notifications(),
    'notifications.set': (raw) => {
      const rental = typeof raw === 'object' && raw !== null ? (raw as { rental?: unknown }).rental : undefined
      if (typeof rental !== 'boolean') throw new Error('That notification setting is not valid.')
      return settings.setNotifications({ rental })
    },
    'notifications.test': () => toaster.test()
  }
}
