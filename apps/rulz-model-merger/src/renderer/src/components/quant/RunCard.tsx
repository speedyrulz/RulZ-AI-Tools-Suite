import { Copy, ShieldCheck, Square } from 'lucide-react'
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { toast } from 'sonner'
import type { QuantJob } from '@shared/quant'
import { cn } from '../../lib/format'
import { formatElapsed, jobElapsed } from '../../lib/merge'
import {
  QUANT_JOB_STATUS,
  formatBytes,
  layerCountsText,
  quantFraction,
  quantJobIsActive,
  quantFormatLabel,
  quantRecipeSummary,
  stageText
} from '../../lib/quant'
import { TerminalBuffer } from '../../lib/terminal'
import { useQuant } from '../../stores/quant'
import { useVerify } from '../../stores/quantVerify'
import { Button, Card, IconButton, StatusChip } from '../ui'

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

export function copyText(text: string, done: string): void {
  navigator.clipboard.writeText(text).then(
    () => toast.success(done),
    () => toast.error('Could not copy.')
  )
}

/** The log of one run, drawn the way a terminal draws it (progress lines update in place). */
export function QuantLog({ text, height = 'h-72', label = 'Quantize log' }: { text: string; height?: string; label?: string }) {
  const rendered = useMemo(() => {
    const t = new TerminalBuffer(2000)
    t.write(text)
    return t.text()
  }, [text])
  const box = useRef<HTMLPreElement>(null)
  const stick = useRef(true)
  useLayoutEffect(() => {
    const el = box.current
    if (el && stick.current) el.scrollTop = el.scrollHeight
  }, [rendered])
  return (
    <div>
      <pre
        ref={box}
        tabIndex={0}
        aria-label={label}
        onScroll={(e) => {
          const el = e.currentTarget
          stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24
        }}
        className={cn(height, 'overflow-auto rounded-lg border border-border bg-black/[0.03] p-3 font-mono text-xs leading-relaxed whitespace-pre text-body dark:bg-black/40')}
      >
        {rendered || <span className="text-faint">The log of this run appears here.</span>}
      </pre>
      <div className="mt-2 flex justify-end">
        <Button variant="ghost" size="sm" disabled={!rendered} onClick={() => copyText(rendered, 'Log copied')}>
          <Copy size={14} />
          Copy log
        </Button>
      </div>
    </div>
  )
}

function Result({ job }: { job: QuantJob }) {
  const out = job.output
  if (!out) return null
  const counts = layerCountsText(out.layers)
  return (
    <div className="mt-3 space-y-2">
      <div className="flex items-center gap-1">
        <code className="min-w-0 flex-1 rounded-md border border-border bg-panel px-2 py-1 font-mono text-xs break-all select-text">{out.modelName}</code>
        <IconButton label="Copy model name" onClick={() => copyText(out.modelName, 'Copied')}>
          <Copy size={14} />
        </IconButton>
      </div>
      <p className="text-xs text-faint tabular-nums">
        {formatBytes(out.sizeBytes)}
        {counts ? `, layers: ${counts}` : ''}
        {job.mix ? `. Expected ${formatBytes(job.mix.estimate.bytes)}.` : ''}
      </p>
      <p className="text-[13px] text-muted">
        It is in diffusion_models/quantized/. ComfyUI lists it under the name above; load it with a diffusion model loader.
      </p>
      {job.status === 'done' && (
        <Button size="sm" onClick={() => useVerify.getState().openWithTarget(out.modelName)}>
          <ShieldCheck size={14} />
          Verify this
        </Button>
      )}
    </div>
  )
}

function JobHead({ job, now, cancel }: { job: QuantJob; now: number; cancel?: (id: string) => void }) {
  const st = QUANT_JOB_STATUS[job.status]
  return (
    <div className="flex flex-wrap items-center justify-between gap-3">
      <div className="flex min-w-0 flex-wrap items-center gap-x-4 gap-y-1">
        <StatusChip tone={st.tone} label={st.label} busy={st.busy} />
        <span className="font-mono text-xs">{quantFormatLabel(job.recipe.format, job.mix)}</span>
        <span className="text-xs text-faint tabular-nums">{formatElapsed(jobElapsed(job, now))}</span>
      </div>
      {cancel && job.status === 'running' && (
        <Button size="sm" variant="danger" onClick={() => cancel(job.id)}>
          <Square size={12} />
          Cancel
        </Button>
      )}
    </div>
  )
}

function Current({ job, now }: { job: QuantJob; now: number }) {
  const cancel = useQuant((s) => s.cancel)
  const log = useQuant((s) => s.logs[job.id] ?? '')
  const active = quantJobIsActive(job.status)
  const frac = quantFraction(job)
  const summary = quantRecipeSummary(job.recipe, job.mix)
  return (
    <div>
      <div className="rounded-lg border border-border bg-panel-2 p-4">
        <JobHead job={job} now={now} cancel={(id) => void cancel(id)} />
        <p className="mt-1 truncate text-xs text-muted" title={summary}>
          {summary}
        </p>
        {active && (
          <div className="mt-3">
            <div className="mb-1 flex justify-between text-xs text-muted">
              <span>{stageText(job)}</span>
              {job.progress && job.stage === 'build' && job.progress.total > 0 && (
                <span className="tabular-nums">{Math.round((frac ?? 0) * 100)}%</span>
              )}
            </div>
            <div
              className="h-1.5 overflow-hidden rounded-full bg-border"
              role="progressbar"
              aria-label="Layers done"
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
      </div>
      <div className="mt-4">
        <QuantLog text={log} />
      </div>
    </div>
  )
}

function Earlier({ job, now }: { job: QuantJob; now: number }) {
  const summary = quantRecipeSummary(job.recipe, job.mix)
  return (
    <li className="rounded-lg border border-border bg-panel-2 p-4">
      <JobHead job={job} now={now} />
      <p className="mt-1 truncate text-xs text-muted" title={summary}>
        {summary}
      </p>
      {job.error && <p className="mt-2 text-[13px] break-words text-danger-text">{job.error}</p>}
      <Result job={job} />
    </li>
  )
}

/** The current or last run with its progress and log, and the earlier runs of this session. */
export function RunCard() {
  const jobs = useQuant((s) => s.jobs)
  const now = useNow(jobs.some((j) => quantJobIsActive(j.status)))
  const [latest, ...earlier] = jobs
  return (
    <>
      <Card title="Run" description="The newest run of this session. A finished file goes to models/diffusion_models/quantized/; every run is also listed on the History page.">
        {latest ? <Current job={latest} now={now} /> : <p className="text-[13px] text-muted">No quantize run yet.</p>}
      </Card>
      {earlier.length > 0 && (
        <Card title="Earlier runs of this session">
          <ul className="space-y-3">
            {earlier.map((j) => (
              <Earlier key={j.id} job={j} now={now} />
            ))}
          </ul>
        </Card>
      )}
    </>
  )
}
