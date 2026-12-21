import { AlertTriangle, Loader2, XCircle } from 'lucide-react'
import type { CombineCheck } from '@shared/combine'
import { cn } from '../../lib/format'
import { formatSize } from '../../lib/loraMerge'
import { Card } from '../ui'
import { SourceLine } from '../merge/CheckPanel'

function Totals({ check }: { check: CombineCheck }) {
  const tightDisk = check.estimatedBytes !== null && check.diskFreeBytes !== null && check.estimatedBytes > check.diskFreeBytes
  const tightRam = check.ramNeededBytes !== null && check.ramFreeBytes !== null && check.ramNeededBytes > check.ramFreeBytes
  const item = (label: string, value: string, warn = false) => (
    <div>
      <dt className="text-xs text-faint">{label}</dt>
      <dd className={cn('text-[13px] tabular-nums', warn && 'text-warn-text')}>{value}</dd>
    </div>
  )
  return (
    <dl className="flex flex-wrap gap-x-8 gap-y-2">
      {item('Layers that can be combined', check.layers === null ? 'unknown' : check.layers.toLocaleString('en-US'))}
      {item('Size of the saved file', formatSize(check.estimatedBytes))}
      {item('Free disk space', formatSize(check.diskFreeBytes), tightDisk)}
      {item('Memory needed', formatSize(check.ramNeededBytes), tightRam)}
      {item('Memory free in WSL', formatSize(check.ramFreeBytes), tightRam)}
    </dl>
  )
}

export function CheckPanel({
  check,
  checking,
  checkError,
  ready
}: {
  check: CombineCheck | null
  checking: boolean
  checkError: string | null
  ready: boolean
}) {
  return (
    <Card title="Check" description="Looks at the file headers before anything is loaded.">
      {!ready && !checking && !checkError && <p className="text-[13px] text-muted">Choose the base model and at least one fine-tune to check them.</p>}
      {checking && (
        <p className="flex items-center gap-2 text-[13px] text-muted">
          <Loader2 size={14} className="animate-spin" />
          Checking the files.
        </p>
      )}
      {checkError && !checking && <p className="text-[13px] break-words text-danger-text">The files could not be checked: {checkError}</p>}
      {check && !checking && (
        <div className="space-y-4">
          <ul className="space-y-2">
            {check.a && <SourceLine letter="A" info={check.a} />}
            {(Array.isArray(check.tunes) ? check.tunes : []).map((t, i) => t && <SourceLine key={`${i}-${t.name}`} letter={String(i + 1)} info={t} />)}
          </ul>
          <Totals check={check} />
          {check.problems.length > 0 && (
            <ul className="space-y-1.5 rounded-lg border border-danger-border bg-danger-bg px-3 py-2">
              {check.problems.map((p) => (
                <li key={p} className="flex items-start gap-2 text-[13px] text-danger-text">
                  <XCircle size={14} className="mt-0.5 shrink-0" />
                  {p}
                </li>
              ))}
            </ul>
          )}
          {check.warnings.length > 0 && (
            <ul className="space-y-1.5 rounded-lg border border-warn/25 bg-warn/10 px-3 py-2">
              {check.warnings.map((w) => (
                <li key={w} className="flex items-start gap-2 text-[13px] text-warn-text">
                  <AlertTriangle size={14} className="mt-0.5 shrink-0" />
                  {w}
                </li>
              ))}
            </ul>
          )}
          {check.problems.length === 0 && check.warnings.length === 0 && <p className="text-[13px] text-ok">These files can be combined.</p>}
        </div>
      )}
    </Card>
  )
}
