import { Copy, XCircle } from 'lucide-react'
import { useEffect, useState } from 'react'
import { toast } from 'sonner'
import { EXTRACT_SUBFOLDER, type ExtractJob } from '@shared/extract'
import { cn } from '../../lib/format'
import {
  DIFFS_NOTE,
  QUANTIZED_NOTE,
  extractFraction,
  extractJobIsActive,
  extractProgressLabel,
  extractRecipeSummary,
  extractStatusView,
  extractVerifyView,
  keptText,
  parentFolder,
  resultCounts
} from '../../lib/extract'
import { formatSize } from '../../lib/loraMerge'
import { formatElapsed, jobElapsed } from '../../lib/merge'
import { useExtract } from '../../stores/extract'
import { CancelButton, Card, IconButton, StatusChip } from '../ui'

/** Current time, ticking every second while `active`. */
export function useNow(active: boolean): number {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!active) return
    setNow(Date.now())
    const t = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(t)
  }, [active])
  return now
}

export function copyText(text: string): void {
  navigator.clipboard.writeText(text).then(
    () => toast.success('Copied'),
    () => toast.error('Could not copy.')
  )
}

function Result({ job }: { job: ExtractJob }) {
  const out = job.output
  if (!out) return null
  const kept = keptText(out.kept)
  const verify = extractVerifyView(out)
  const folder = parentFolder(out.wslPath)
  const sample = (out.unmatchedSample ?? []).join('\n')
  return (
    <div className="mt-3 space-y-2">
      <div className="flex items-center gap-1">
        <code className="min-w-0 flex-1 rounded-md border border-border bg-panel px-2 py-1 font-mono text-xs break-all select-text">{out.loraName}</code>
        <IconButton label="Copy LoRA name" onClick={() => copyText(out.loraName)}>
          <Copy size={14} />
        </IconButton>
      </div>
      {folder && (
        <p className="text-xs break-all text-faint" title={out.wslPath}>
          Folder: <span className="font-mono select-text">{folder}</span>
        </p>
      )}
      <p className="text-xs text-faint">{formatSize(out.sizeBytes)}</p>
      <dl className="flex flex-wrap gap-x-8 gap-y-2">
        {resultCounts(out).map((c) => (
          <div key={c.label}>
            <dt className="text-xs text-faint">{c.label}</dt>
            <dd className="text-[13px] tabular-nums">{c.value}</dd>
          </div>
        ))}
      </dl>
      {out.unmatched > 0 && sample && (
        <p className="text-xs break-words text-muted" title={sample}>
          Only one model has these weights, for example {(out.unmatchedSample ?? []).join(', ')}.
        </p>
      )}
      {kept ? (
        <p className="text-[13px] text-muted">{kept}</p>
      ) : (
        <p className="text-[13px] text-muted">No layer was saved as a low-rank pair, so there is no kept share to report.</p>
      )}
      {out.quantized && <p className="text-[13px] text-warn-text">{QUANTIZED_NOTE}</p>}
      {out.diffs > 0 && <p className="text-[13px] text-muted">{DIFFS_NOTE}</p>}
      {verify &&
        (verify.ok ? (
          <p className="text-[13px] text-ok">{verify.text}</p>
        ) : (
          <p className="flex items-start gap-2 rounded-lg border border-danger-border bg-danger-bg px-3 py-2 text-[13px] break-words text-danger-text">
            <XCircle size={14} className="mt-0.5 shrink-0" />
            {verify.text}
          </p>
        ))}
    </div>
  )
}

function JobRow({ job, now }: { job: ExtractJob; now: number }) {
  const cancel = useExtract((s) => s.cancel)
  const st = extractStatusView(job)
  const active = extractJobIsActive(job.status)
  const frac = job.status === 'saving' ? null : extractFraction(job.progress)
  const summary = extractRecipeSummary(job.recipe)

  return (
    <li className="rounded-lg border border-border bg-panel-2 p-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex min-w-0 flex-wrap items-center gap-x-4 gap-y-1">
          <StatusChip tone={st.tone} label={st.label} busy={st.busy} />
          <span className="text-xs text-faint tabular-nums">{formatElapsed(jobElapsed(job, now))}</span>
        </div>
        {job.status === 'running' && <CancelButton onCancel={() => cancel(job.id)} />}
      </div>
      <p className="mt-1 truncate text-xs text-muted" title={summary}>
        {summary}
      </p>

      {active && (
        <div className="mt-3">
          <div className="mb-1 flex justify-between text-xs text-muted">
            <span>{extractProgressLabel(job)}</span>
            {job.status === 'running' && job.progress && (
              <span className="tabular-nums">
                {job.progress.done.toLocaleString('en-US')} / {job.progress.total.toLocaleString('en-US')}
              </span>
            )}
          </div>
          <div
            className="h-1.5 overflow-hidden rounded-full bg-border"
            role="progressbar"
            aria-label={extractProgressLabel(job)}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={frac === null ? undefined : Math.round(frac * 100)}
          >
            <div className={cn('h-full bg-accent transition-[width]', frac === null && 'w-1/3 animate-pulse')} style={frac === null ? undefined : { width: `${frac * 100}%` }} />
          </div>
        </div>
      )}

      {job.error && <p className="mt-3 text-[13px] break-words text-danger-text">{job.error}</p>}

      <Result job={job} />
    </li>
  )
}

export function JobsCard() {
  const jobs = useExtract((s) => s.jobs)
  const now = useNow(jobs.some((j) => extractJobIsActive(j.status)))
  return (
    <Card title="Extracts of this session" description={`They are gone from this list when the app closes. The files stay in models/loras/${EXTRACT_SUBFOLDER}/.`}>
      {jobs.length === 0 ? (
        <p className="text-[13px] text-muted">No extract yet.</p>
      ) : (
        <ul className="space-y-3">
          {jobs.map((j) => (
            <JobRow key={j.id} job={j} now={now} />
          ))}
        </ul>
      )}
    </Card>
  )
}
