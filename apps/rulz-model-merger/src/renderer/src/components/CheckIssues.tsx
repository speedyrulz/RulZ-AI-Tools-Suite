import { AlertTriangle, XCircle } from 'lucide-react'

/** What a check of the files found: the problems in red, then the warnings in yellow; nothing when there are none. */
export function CheckIssues({ problems, warnings }: { problems: string[]; warnings: string[] }) {
  return (
    <>
      {problems.length > 0 && (
        <ul className="space-y-1.5 rounded-lg border border-danger-border bg-danger-bg px-3 py-2">
          {problems.map((p) => (
            <li key={p} className="flex items-start gap-2 text-[13px] text-danger-text">
              <XCircle size={14} className="mt-0.5 shrink-0" />
              {p}
            </li>
          ))}
        </ul>
      )}
      {warnings.length > 0 && (
        <ul className="space-y-1.5 rounded-lg border border-warn/25 bg-warn/10 px-3 py-2">
          {warnings.map((w) => (
            <li key={w} className="flex items-start gap-2 text-[13px] text-warn-text">
              <AlertTriangle size={14} className="mt-0.5 shrink-0" />
              {w}
            </li>
          ))}
        </ul>
      )}
    </>
  )
}
