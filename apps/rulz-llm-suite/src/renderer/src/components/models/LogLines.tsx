import { memo } from 'react'

/** A program's output, one row per line, with errors and warnings in colour (`notes`: also a compiler's "note:" lines). */
export const LogLines = memo(function LogLines({ lines, notes = false }: { lines: string[]; notes?: boolean }) {
  const warn = notes ? /warn|note:/i : /warn/i
  return lines.map((l, i) => (
    <div key={i} className={/error|failed/i.test(l) ? 'text-danger' : warn.test(l) ? 'text-warn' : undefined}>
      {l}
    </div>
  ))
})
