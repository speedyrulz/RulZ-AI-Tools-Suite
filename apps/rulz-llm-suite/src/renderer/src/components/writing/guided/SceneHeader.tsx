import { ChevronRight, LoaderCircle, Square, TriangleAlert } from 'lucide-react'
import { useState } from 'react'
import { isLiveSceneJob } from '@shared/guidedScene'
import { cn } from '../../../lib/format'
import { STEP_MARKS, currentStep, locationLabel, sceneJobLabel, sceneLocation } from '../../../lib/guidedSceneView'
import { useGuided } from '../../../stores/guided'
import { useGuidedScene, useSceneCan } from '../../../stores/guidedScene'
import { useNovel } from '../../../stores/novel'
import { Badge, Button } from '../../ui'

/** The running job (with Stop), or a job that failed (its error, its reply, Dismiss). */
function SceneJobStrip() {
  const job = useGuidedScene((s) => s.job)
  const elsewhere = useGuidedScene((s) => s.elsewhere)
  const outline = useNovel((s) => s.state?.outline ?? null)
  const [raw, setRaw] = useState(false)
  if (job && isLiveSceneJob(job)) {
    return (
      <div role="status" className="flex items-center gap-3 rounded-xl border border-border bg-panel-2 px-3 py-2 text-[13px] text-body">
        <LoaderCircle size={16} className="shrink-0 animate-spin text-muted" aria-hidden />
        <span className="min-w-0 flex-1">{sceneJobLabel(job)}</span>
        <Button size="sm" onClick={() => void useGuidedScene.getState().stop()}>
          <Square size={12} aria-hidden /> Stop
        </Button>
      </div>
    )
  }
  if (job && job.status === 'error') {
    return (
      <div role="alert" className="space-y-2 rounded-xl border border-danger-border bg-danger-bg p-3 text-[13px] text-danger-text">
        <p className="flex items-start gap-2">
          <TriangleAlert size={16} className="mt-0.5 shrink-0" aria-hidden /> <span>{job.error ?? 'The reply could not be used.'}</span>
        </p>
        {job.warnings.map((w, i) => (
          <p key={i}>{w}</p>
        ))}
        {job.raw && raw && <pre className="max-h-48 overflow-auto rounded-lg bg-panel-2 p-2 font-mono text-xs break-words whitespace-pre-wrap text-body">{job.raw}</pre>}
        <div className="flex gap-2">
          {job.raw && (
            <Button size="sm" onClick={() => setRaw((v) => !v)}>
              {raw ? 'Hide the reply' : 'Show the reply'}
            </Button>
          )}
          <Button size="sm" variant="ghost" onClick={() => useGuidedScene.getState().dismissJob()}>
            Dismiss
          </Button>
        </div>
      </div>
    )
  }
  if (elsewhere) {
    const loc = sceneLocation(outline, elsewhere.sceneId)
    return (
      <div role="status" className="flex items-center gap-3 rounded-xl border border-border bg-panel-2 px-3 py-2 text-[13px] text-body">
        <LoaderCircle size={16} className="shrink-0 animate-spin text-muted" aria-hidden />
        <span className="min-w-0 flex-1">
          {locationLabel(loc)}: {sceneJobLabel(elsewhere).replace(/\.$/, '')}.
        </span>
        <Button size="sm" variant="ghost" onClick={() => useGuided.getState().openScene(elsewhere.sceneId)}>
          Open
        </Button>
      </div>
    )
  }
  return null
}

/** Chapter and scene title, the step marks (Questions, Plan, Draft, Review, Approved) and the job strip. */
export function SceneHeader({ sceneId }: { sceneId: string }) {
  const outline = useNovel((s) => s.state?.outline ?? null)
  const view = useGuidedScene((s) => s.view)
  const loc = sceneLocation(outline, sceneId)
  const step = currentStep(view)
  const at = step ? STEP_MARKS.findIndex((m) => m.step === step) : -1
  const can = useSceneCan()
  const calling = useGuidedScene((s) => s.calling)
  // S4 (12.9): a reopened scene is at Review; the mark says so, and Cancel reopen puts the approval back.
  const reopened = !!view?.index?.reopened
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <div className="min-w-0 flex-1">
          <p className="text-xs text-faint">{loc ? `${locationLabel(loc)} · ${loc.chapterTitle}` : 'Scene'}</p>
          <h2 className="truncate font-[family-name:var(--font-display)] text-lg font-semibold">{loc?.title ?? 'Scene'}</h2>
        </div>
        <Button size="sm" variant="ghost" onClick={() => useGuided.getState().openChapters()}>
          Chapter guide
        </Button>
      </div>
      <ol className="flex flex-wrap items-center gap-1 text-xs" aria-label="Steps of this scene">
        {STEP_MARKS.map((m, i) => (
          <li key={m.step} className="flex items-center gap-1" aria-current={i === at ? 'step' : undefined}>
            <span className={cn('rounded-full border px-2 py-0.5', i === at ? 'border-accent bg-accent-soft text-text' : i < at ? 'border-border text-muted' : 'border-border text-faint')}>{m.label}</span>
            {i < STEP_MARKS.length - 1 && <ChevronRight size={12} className="text-faint" aria-hidden />}
          </li>
        ))}
        {reopened && (
          <li className="ml-2 flex items-center gap-2">
            <Badge tone="warn">Reopened</Badge>
            {can.cancelReopen && (
              <Button size="sm" variant="ghost" disabled={calling > 0} onClick={() => void useGuidedScene.getState().cancelReopen()}>
                Cancel reopen
              </Button>
            )}
          </li>
        )}
      </ol>
      <SceneJobStrip />
    </div>
  )
}
