// Pure logic of the news list of finished jobs (the bell in the top bar, its panel and the Settings switches). No window,
// no clock of its own (`now` is always passed in), so tests/jobNewsUi.test.ts can run it all.
import { countsText, JOB_APPS, resultWord, type JobNewsItem, type JobNewsState, type JobResult } from '@shared/jobNews'
import { duration } from './rentals'

export const EMPTY_TEXT = 'No finished jobs yet. Training runs, captions, renders and merges show here when they end.'

export const NOTIFY_LABEL = 'Notify me when a job ends'
export const NOTIFY_HINT =
  'Shows a Windows notification and a line in the list behind the bell when a training run, a caption run, a render or a merge ends. It works while the launcher runs, and with its window closed, while it sits in the tray.'

/** A state counts only when it is newer than the one shown, whichever way it came. */
export function acceptNews(shown: JobNewsState | null, incoming: JobNewsState): JobNewsState {
  return shown === null || incoming.seq > shown.seq ? incoming : shown
}

/** The number on the bell: nothing for 0, "9+" from 10. */
export function badgeText(unread: number): string {
  return unread <= 0 ? '' : unread > 9 ? '9+' : String(unread)
}

/** The bell's label for screen readers and the tooltip. */
export function bellLabel(unread: number): string {
  return unread > 0 ? `Finished jobs (${unread} new)` : 'Finished jobs'
}

/** "just now", "12 min ago", "3 h ago", "yesterday", "4 days ago". */
export function whenText(at: number, now: number): string {
  const ms = Math.max(0, now - at)
  const min = Math.floor(ms / 60_000)
  if (min < 1) return 'just now'
  if (min < 60) return `${min} min ago`
  const hours = Math.floor(min / 60)
  if (hours < 24) return `${hours} h ago`
  const days = Math.floor(hours / 24)
  return days === 1 ? 'yesterday' : `${days} days ago`
}

/** How long the job ran: "1 h 30 min"; null when the note does not say. */
export function ranText(seconds: number | null): string | null {
  return seconds === null ? null : duration(seconds * 1000)
}

export interface ResultInfo {
  word: string
  /** Which icon to draw (the component maps it to a Lucide icon). */
  icon: 'done' | 'failed' | 'ended'
  tone: 'ok' | 'danger' | 'muted'
}

/** A result always carries a word and an icon, so it never depends on colour alone. */
export function resultInfo(result: JobResult): ResultInfo {
  if (result === 'done') return { word: resultWord(result), icon: 'done', tone: 'ok' }
  if (result === 'failed') return { word: resultWord(result), icon: 'failed', tone: 'danger' }
  return { word: resultWord(result), icon: 'ended', tone: 'muted' }
}

/** The word and icon of a rental that was still billed after a job: it is not a result of the job. */
export const BILLED_INFO = { word: 'Still billed', icon: 'billed', tone: 'warn' } as const

/** The word, icon and tone of one entry. */
export function entryInfo(i: Pick<JobNewsItem, 'kind' | 'result'>): ResultInfo | typeof BILLED_INFO {
  return i.kind === 'billed' ? BILLED_INFO : resultInfo(i.result)
}

/** The facts under an item's title, in order: "on vast.ai", "12 done, 1 failed", "ran 1 h 30 min", "3 h ago". */
export function detailParts(i: JobNewsItem, now: number): string[] {
  const ran = ranText(i.seconds)
  return [i.where === 'vast' ? 'on vast.ai' : null, countsText(i), ran ? `ran ${ran}` : null, whenText(i.at, now)].filter(
    (p): p is string => !!p
  )
}

/** The item's title line: its job name, or the app's own name when the job had none. */
export function itemTitle(i: Pick<JobNewsItem, 'title'>, appName: string): string {
  return i.title || `${appName} job`
}

/** The muted list after one app's switch is set: on = announced. Only known apps, in catalog order; [] when none is muted. */
export function mutedAfter(off: readonly string[] | undefined, app: string, on: boolean): string[] {
  const set = new Set(off ?? [])
  if (on) set.delete(app)
  else set.add(app)
  return JOB_APPS.filter((id) => set.has(id))
}
