export const LOG_KEEP = 600

export interface LogEvent {
  id?: string
  reset?: boolean
  lines?: string[]
  append?: string[]
}

/** The lines after one run.log event, or null when the event is not this run's or changes nothing. */
export function applyLogEvent(lines: string[], data: unknown, id: string): string[] | null {
  if (!data || typeof data !== 'object') return null
  const o = data as LogEvent
  if (o.id !== id) return null
  if (o.reset && Array.isArray(o.lines)) return o.lines.slice(-LOG_KEEP)
  if (Array.isArray(o.append) && o.append.length) return lines.concat(o.append).slice(-LOG_KEEP)
  return null
}
