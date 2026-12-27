import { Square, X } from 'lucide-react'
import { isPlanJobRunning, planJobTitle } from '../../lib/guidedPlan'
import { planBusy, useGuidedPlan } from '../../stores/guidedPlan'
import { Button, IconButton, Spinner } from '../ui'

/** The running planning job (or how the last one ended): Stop while it runs, Retry after an error. */
export function JobStrip() {
  const job = useGuidedPlan((s) => (s.shownJobId ? s.jobs[s.shownJobId] : undefined))
  const busy = useGuidedPlan(planBusy)
  const abort = useGuidedPlan((s) => s.abort)
  const retry = useGuidedPlan((s) => s.retry)
  const dismiss = useGuidedPlan((s) => s.dismissShown)
  if (!job) return null
  const running = isPlanJobRunning(job)
  const failedChapters = job.failed.length
  // A finished job with nothing to say needs no strip: its proposals are on the screen.
  if (job.status === 'done' && failedChapters === 0) return null

  return (
    <section className="space-y-2 rounded-2xl border border-border bg-panel-2 p-3" aria-live="polite">
      {running && (
        <div className="flex items-center gap-2">
          <Spinner className="text-accent" />
          <div className="min-w-0 flex-1 text-[14px] font-medium">{planJobTitle(job)}</div>
          <Button size="sm" onClick={() => void abort()}>
            <Square size={13} /> Stop
          </Button>
        </div>
      )}
      {job.status === 'stopped' && (
        <div className="flex items-center gap-2">
          <p className="min-w-0 flex-1 text-[14px] text-muted">{job.proposalIds.length > 0 ? 'Stopped. What was planned so far is kept below.' : 'Stopped.'}</p>
          <IconButton label="Dismiss" onClick={dismiss}>
            <X size={17} />
          </IconButton>
        </div>
      )}
      {job.status === 'error' && (
        <div className="space-y-2">
          <p className="text-[14px] text-danger-text">{job.error ?? 'The planning did not work.'}</p>
          <div className="flex gap-2">
            <Button disabled={busy} onClick={() => void retry()}>
              Retry
            </Button>
            <Button variant="ghost" onClick={dismiss}>
              Dismiss
            </Button>
          </div>
        </div>
      )}
      {failedChapters > 0 && !running && (
        <div className="space-y-1">
          <p className="text-[13.5px] text-warn-text">
            {failedChapters === 1 ? '1 chapter could not be planned' : `${failedChapters} chapters could not be planned`}. Plan all remaining again to try them.
          </p>
          {job.status === 'done' && (
            <Button variant="ghost" onClick={dismiss}>
              Dismiss
            </Button>
          )}
        </div>
      )}
    </section>
  )
}
