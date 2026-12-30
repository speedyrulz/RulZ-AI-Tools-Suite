import { AlertTriangle, Copy, XCircle } from 'lucide-react'
import { COMBINE_SUBFOLDER, combineNonFiniteWarning, type CombineJob } from '@shared/combine'
import { cn, runningPercent } from '../../lib/format'
import {
  combineCounts,
  combineFraction,
  combineJobIsActive,
  combineProgressCount,
  combineProgressLabel,
  combineRecipeSummary,
  combineStatusView
} from '../../lib/combine'
import { extractVerifyView, parentFolder } from '../../lib/extract'
import { formatSize } from '../../lib/loraMerge'
import { formatElapsed, jobElapsed } from '../../lib/merge'
import { useCombine } from '../../stores/combine'
import { CancelButton, Card, IconButton, StatusChip } from '../ui'
import { copyText, useNow } from '../jobs'

function Result({ job }: { job: CombineJob }) {
  const out = job.output
  if (!out) return null
  const verify = extractVerifyView(out)
  const folder = parentFolder(out.wslPath)
  return (
    <div className="mt-3 space-y-2">
      <div className="flex items-center gap-1">
        <code className="min-w-0 flex-1 rounded-md border border-border bg-panel px-2 py-1 font-mono text-xs break-all select-text">{out.modelName}</code>
        <IconButton label="Copy model name" onClick={() => copyText(out.modelName)}>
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
        {combineCounts(out).map((c) => (
          <div key={c.label}>
            <dt className="text-xs text-faint">{c.label}</dt>
            <dd className="text-[13px] tabular-nums">{c.value}</dd>
          </div>
        ))}
      </dl>
      {out.combined === 0 && out.single > 0 && (
        <p className="text-[13px] text-muted">No layer was changed by two or more fine-tunes, so TIES or DARE had nothing to combine. Each changed layer comes from its one fine-tune, at the weight you set.</p>
      )}
      {Array.isArray(out.nonFinite) && out.nonFinite.length > 0 && (
        <ul className="space-y-1.5 rounded-lg border border-warn/25 bg-warn/10 px-3 py-2">
          {out.nonFinite.map((n) => (
            <li key={n.tune} className="flex items-start gap-2 text-[13px] break-words text-warn-text">
              <AlertTriangle size={14} className="mt-0.5 shrink-0" />
              {combineNonFiniteWarning(n)}
            </li>
          ))}
        </ul>
      )}
      {verify &&
        (verify.ok ? (
          <p className="text-[13px] text-ok-text">{verify.text}</p>
        ) : (
          <p className="flex items-start gap-2 rounded-lg border border-danger-border bg-danger-bg px-3 py-2 text-[13px] break-words text-danger-text">
            <XCircle size={14} className="mt-0.5 shrink-0" />
            {verify.text}
          </p>
        ))}
    </div>
  )
}

function JobRow({ job, now }: { job: CombineJob; now: number }) {
  const cancel = useCombine((s) => s.cancel)
  const st = combineStatusView(job)
  const active = combineJobIsActive(job.status)
  const frac = combineFraction(job)
  const count = combineProgressCount(job)
  const summary = combineRecipeSummary(job.recipe, job.output)

  return (
    <li className="rounded-lg border border-border bg-panel-2 p-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex min-w-0 flex-wrap items-center gap-x-4 gap-y-1">
          <StatusChip tone={st.tone} label={st.label} busy={st.busy} />
          <span className="text-xs text-faint tabular-nums">{formatElapsed(jobElapsed(job, now))}</span>
        </div>
        {(job.status === 'running' || job.status === 'checking') && <CancelButton onCancel={() => cancel(job.id)} />}
      </div>
      <p className="mt-1 truncate text-xs text-muted" title={summary}>
        {summary}
      </p>

      {active && (
        <div className="mt-3">
          <div className="mb-1 flex justify-between text-xs text-muted">
            <span>{combineProgressLabel(job)}</span>
            {count && <span className="tabular-nums">{count}</span>}
          </div>
          <div
            className="h-1.5 overflow-hidden rounded-full bg-border"
            role="progressbar"
            aria-label={combineProgressLabel(job)}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={frac === null ? undefined : runningPercent(frac)}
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
  const jobs = useCombine((s) => s.jobs)
  const now = useNow(jobs.some((j) => combineJobIsActive(j.status)))
  return (
    <Card title="Combines of this session" description={`They are gone from this list when the app closes. The files stay in ${COMBINE_SUBFOLDER}/ inside models/diffusion_models or models/checkpoints.`}>
      {jobs.length === 0 ? (
        <p className="text-[13px] text-muted">No combine yet.</p>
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
