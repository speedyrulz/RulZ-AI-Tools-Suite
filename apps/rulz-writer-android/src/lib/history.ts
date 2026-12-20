// Pure helpers for the scene history sheet: the computer's version stamps, their display, and the "same text" check.

/** `20261122T101500` or `20261122T101500-2` (UTC, a suffix when two land in the same second) -> epoch ms, or null. */
export function parseStamp(stamp: string): number | null {
  const m = /^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})(?:-(\d+))?$/.exec(stamp)
  if (!m) return null
  const [y, mo, d, h, mi, s] = m.slice(1, 7).map(Number)
  if (mo < 1 || mo > 12 || d < 1 || d > 31 || h > 23 || mi > 59 || s > 59) return null
  const ms = Date.UTC(y, mo - 1, d, h, mi, s)
  // Date.UTC rolls 31 February into March: reject that.
  const back = new Date(ms)
  if (back.getUTCMonth() !== mo - 1 || back.getUTCDate() !== d) return null
  return ms
}

/** Order of two stamps in the same second: the suffix number (none counts as 1). */
export function stampSuffix(stamp: string): number {
  const m = /-(\d+)$/.exec(stamp)
  return m ? Number(m[1]) : 1
}

const pad = (n: number): string => String(n).padStart(2, '0')

function startOfDay(d: Date): number {
  return new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime()
}

/** "Today 10:15", "Yesterday 18:02", otherwise "22 Nov 10:15" (with the year when it is not this year), in local time. */
export function formatWhen(ms: number, now: number = Date.now()): string {
  const d = new Date(ms)
  const time = `${pad(d.getHours())}:${pad(d.getMinutes())}`
  const today = startOfDay(new Date(now))
  const day = startOfDay(d)
  if (day === today) return `Today ${time}`
  const yesterday = new Date(today)
  yesterday.setDate(yesterday.getDate() - 1)
  if (day === yesterday.getTime()) return `Yesterday ${time}`
  const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
  const sameYear = d.getFullYear() === new Date(now).getFullYear()
  return `${d.getDate()} ${months[d.getMonth()]}${sameYear ? '' : ` ${d.getFullYear()}`} ${time}`
}

/** "812 B", "4.2 KB", "1.3 MB". */
export function formatSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return ''
  if (bytes < 1024) return `${Math.round(bytes)} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

/** True when two texts differ only in line endings. */
export function sameText(a: string, b: string): boolean {
  return a.replace(/\r\n/g, '\n') === b.replace(/\r\n/g, '\n')
}

export interface HistoryRow {
  stamp: string
  snapshot: string
  bytes: number
  at: number
  label: string
  size: string
}

/** Rows for the list, newest first; entries whose stamp cannot be read are skipped. */
export function historyRows(items: { stamp: string; snapshot: string; bytes: number }[], now: number = Date.now()): HistoryRow[] {
  const rows: HistoryRow[] = []
  for (const it of items) {
    const at = parseStamp(it.stamp)
    if (at === null) continue
    rows.push({ ...it, at, label: formatWhen(at, now), size: formatSize(it.bytes) })
  }
  return rows.sort((a, b) => b.at - a.at || stampSuffix(b.stamp) - stampSuffix(a.stamp))
}
