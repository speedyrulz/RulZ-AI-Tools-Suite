import { Copy, Diff, FolderInput, Shrink } from 'lucide-react'
import { useEffect, useState } from 'react'
import { toast } from 'sonner'
import type { MergeJob } from '@shared/merge'
import { cn } from '../../lib/format'
import {
  JOB_STATUS,
  formatBytesGiB,
  formatElapsed,
  formulaText,
  jobElapsed,
  jobIsActive,
  loraSummary,
  loraVerifyText,
  progressFraction,
  splitName,
  verifyText
} from '../../lib/merge'
import { extractFromMergeState } from '../../lib/extract'
import { quantizeThisState } from '../../lib/quant'
import { useExtract } from '../../stores/extract'
import { useMerge } from '../../stores/merge'
import { useQuant } from '../../stores/quant'
import { Button, CancelButton, Card, IconButton, StatusChip } from '../ui'

/** Current time, ticking every second while `active`. */
function useNow(active: boolean): number {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!active) return
    setNow(Date.now())
    const t = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(t)
  }, [active])
  return now
}

function copyText(text: string): void {
  navigator.clipboard.writeText(text).then(
    () => toast.success('Copied'),
    () => toast.error('Could not copy.')
  )
}

function summary(job: MergeJob): string {
  const r = job.recipe
  const sources = r.mode === 'bake' ? splitName(r.a).file : `${splitName(r.a).file} and ${splitName(r.b).file}${r.c ? ` and ${splitName(r.c).file}` : ''}`
  const loras = loraSummary(r.loras ?? [], r.kind)
  return loras ? `${sources} + LoRAs: ${loras}` : sources
}

function LoraResult({ verify, hasLoras }: { verify: NonNullable<NonNullable<MergeJob['output']>['verify']>; hasLoras: boolean }) {
  const res = loraVerifyText(verify, hasLoras)
  const sample = (verify.loraKeysNotLoadedSample ?? []).join('\n')
  return (
    <>
      {res && (
        <p className={cn('text-[13px]', res.tone === 'ok' ? 'text-ok' : 'text-warn-text')} title={res.tone === 'warn' && sample ? sample : undefined}>
          {res.text}
        </p>
      )}
      {verify.loraTextEncoderKeysSkipped > 0 && (
        <p className="text-[13px] text-muted">{verify.loraTextEncoderKeysSkipped.toLocaleString('en-US')} text-encoder weights left out</p>
      )}
    </>
  )
}

function JobRow({ job, now }: { job: MergeJob; now: number }) {
  const cancel = useMerge((s) => s.cancel)
  const moveToModels = useMerge((s) => s.moveToModels)
  const [moving, setMoving] = useState(false)
  // The check on screen belongs to the recipe on screen; quantizeThisState compares its source A with this job's.
  const checkedA = useMerge((s) => (s.check?.a ? s.recipe.a : null))
  const checkedAQuantized = useMerge((s) => s.check?.a?.quantized === true)
  const quantize = quantizeThisState(job, checkedA === null ? null : { name: checkedA, quantized: checkedAQuantized })
  const extractThis = extractFromMergeState(job)
  const st = JOB_STATUS[job.status]
  const active = jobIsActive(job.status)
  const frac = progressFraction(job.progress)
  const out = job.output

  return (
    <li className="rounded-lg border border-border bg-panel-2 p-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex min-w-0 flex-wrap items-center gap-x-4 gap-y-1">
          <StatusChip tone={st.tone} label={st.label} busy={st.busy} />
          <span className="font-mono text-xs">{formulaText(job.recipe)}</span>
          <span className="text-xs text-faint tabular-nums">{formatElapsed(jobElapsed(job, now))}</span>
        </div>
        {(job.status === 'queued' || job.status === 'running') && (
          <CancelButton onCancel={() => cancel(job.id)} />
        )}
      </div>
      <p className="mt-1 truncate text-xs text-muted" title={summary(job)}>
        {summary(job)}
      </p>

      {active && job.progress && (
        <div className="mt-3">
          <div className="mb-1 flex justify-between text-xs text-muted">
            <span>{job.progress.node ?? 'Working'}</span>
            {job.progress.max > 0 && (
              <span className="tabular-nums">
                {job.progress.value} / {job.progress.max}
              </span>
            )}
          </div>
          <div
            className="h-1.5 overflow-hidden rounded-full bg-border"
            role="progressbar"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={frac === null ? undefined : Math.round(frac * 100)}
          >
            <div
              className={cn('h-full bg-accent transition-[width]', frac === null && 'w-1/3 animate-pulse')}
              style={frac === null ? undefined : { width: `${frac * 100}%` }}
            />
          </div>
        </div>
      )}

      {job.error && <p className="mt-3 text-[13px] break-words text-danger-text">{job.error}</p>}

      {out && (
        <div className="mt-3 space-y-2">
          <div className="flex items-center gap-1">
            <code className="min-w-0 flex-1 rounded-md border border-border bg-panel px-2 py-1 font-mono text-xs break-all select-text">
              {out.wslPath ?? out.relPath}
            </code>
            <IconButton label="Copy path" onClick={() => copyText(out.wslPath ?? out.relPath)}>
              <Copy size={14} />
            </IconButton>
          </div>
          {out.sizeBytes !== null && <p className="text-xs text-faint">{formatBytesGiB(out.sizeBytes)}</p>}
          {out.verify && <p className={cn('text-[13px]', out.verify.ok ? 'text-ok' : 'text-danger-text')}>{verifyText(out.verify)}</p>}
          {out.verify && <LoraResult verify={out.verify} hasLoras={(job.recipe.loras ?? []).some((l) => l.name)} />}
          {!job.own && job.status === 'done' && (job.recipe.loras ?? []).some((l) => l.name) && (
            <p className="text-[13px] text-muted">Whether every LoRA weight was applied is only known on the app's own server.</p>
          )}
          {out.movedTo ? (
            <p className="text-[13px] text-muted">
              Now in models: <code className="font-mono text-xs break-all select-text">{out.movedTo}</code>
            </p>
          ) : (
            job.own &&
            job.status === 'done' &&
            out.wslPath && (
              <Button
                size="sm"
                disabled={moving}
                onClick={() => {
                  setMoving(true)
                  void moveToModels(job.id).finally(() => setMoving(false))
                }}
              >
                <FolderInput size={14} />
                Move into models
              </Button>
            )
          )}
          {quantize.show && (
            <div className="flex flex-wrap items-center gap-2">
              <Button size="sm" disabled={quantize.disabled} onClick={() => quantize.name && useQuant.getState().openWithSource(quantize.name)}>
                <Shrink size={14} />
                Quantize this
              </Button>
              {quantize.reason && <span className="text-xs text-muted">{quantize.reason}</span>}
            </div>
          )}
          {extractThis.show && (
            <div className="flex flex-wrap items-center gap-2">
              <Button size="sm" disabled={extractThis.disabled} onClick={() => useExtract.getState().fillFromMerge(job)}>
                <Diff size={14} />
                Extract a LoRA from this merge
              </Button>
              {extractThis.reason && <span className="text-xs text-muted">{extractThis.reason}</span>}
            </div>
          )}
        </div>
      )}
    </li>
  )
}

export function JobsCard() {
  const jobs = useMerge((s) => s.jobs)
  const now = useNow(jobs.some((j) => jobIsActive(j.status)))
  return (
    <Card title="Merges of this session" description="They are gone from this list when the app closes. The files stay on the server.">
      {jobs.length === 0 ? (
        <p className="text-[13px] text-muted">No merge yet.</p>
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
