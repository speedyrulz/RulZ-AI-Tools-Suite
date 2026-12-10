import { LoaderCircle, Square } from 'lucide-react'
import { planJobLabel } from '../../../lib/guidedPlanView'
import { activeJobOf, activePlanJobOf, useGuided } from '../../../stores/guided'
import { useNovel } from '../../../stores/novel'
import { Button } from '../../ui'

const WHAT: Record<string, string> = {
  fill: 'Filling the empty fields',
  options: 'Writing options',
  interview: 'Thinking of questions',
  interviewFill: 'Filling the fields from your answers',
  suggest: 'Thinking of suggestions',
  sample: 'Writing a sample',
  describeStyle: 'Reading your text'
}

/** Progress of the running AI help or planning job, with Stop. Nothing is shown when no job runs. */
export function JobStrip() {
  const job = useGuided((s) => activeJobOf(s.jobs, s.folder))
  const planJob = useGuided((s) => activePlanJobOf(s.planJobs, s.folder))
  const outline = useNovel((s) => s.state?.outline ?? null)
  if (!job && !planJob) return null
  const label = job ? `${WHAT[job.kind] ?? 'Working'}${job.status === 'queued' || job.status === 'waiting' ? '. Waiting for the model.' : '.'}` : planJobLabel(planJob!, outline)
  return (
    <div role="status" className="flex items-center gap-3 rounded-xl border border-border bg-panel-2 px-3 py-2 text-[13px] text-body">
      <LoaderCircle size={16} className="shrink-0 animate-spin text-muted" aria-hidden />
      <span className="min-w-0 flex-1">{label}</span>
      <Button size="sm" onClick={() => useGuided.getState().abort()}>
        <Square size={12} aria-hidden /> Stop
      </Button>
    </div>
  )
}
