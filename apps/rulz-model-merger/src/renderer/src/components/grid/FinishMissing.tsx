import { AlertTriangle, Info, Loader2, OctagonAlert, PlayCircle, RefreshCw } from 'lucide-react'
import type { GridJob } from '@shared/grid'
import { FINISH_CHECKED_TEXT, FINISH_UNCHECKED_TEXT, finishIntro, finishLabel, finishReason, missingCount } from '../../lib/finish'
import { useFinish } from '../../stores/finish'
import { useGrid } from '../../stores/grid'
import { Button, Checkbox, Dialog } from '../ui'

/** "Finish missing images (N)" for a stopped sweep that lacks images; nothing for any other. */
export function FinishMissingButton({ job }: { job: GridJob }) {
  const missing = useGrid((s) => missingCount(job, s.failedImages))
  if (missing === 0) return null
  return (
    <Button size="sm" onClick={() => useFinish.getState().open(job)}>
      <PlayCircle size={14} />
      {finishLabel(missing)}
    </Button>
  )
}

/** What will happen, what is in the way and what has to be agreed to. One for the whole app (see App.tsx). */
export function FinishMissingDialog() {
  const s = useFinish()
  const { job, plan } = s
  const reason = finishReason(s)
  const blocked = !!plan && plan.blocks.length > 0
  return (
    <Dialog
      open={s.job !== null}
      onOpenChange={(o) => {
        if (!o) s.close()
      }}
      title="Finish missing images"
      footer={
        <>
          <Button disabled={s.starting} onClick={s.close}>
            Cancel
          </Button>
          {(blocked || (!plan && !s.checking)) && (
            <Button disabled={s.checking || s.starting} onClick={() => void s.check()}>
              <RefreshCw size={14} />
              Check again
            </Button>
          )}
          <Button variant="primary" disabled={reason !== null} title={reason ?? undefined} onClick={() => void s.finish()}>
            {s.starting && <Loader2 size={14} className="animate-spin" />}
            Finish
          </Button>
        </>
      }
    >
      <div className="space-y-3 text-[13px]">
        {plan && plan.missing > 0 && job && <p>{finishIntro(job, plan.missing)}</p>}
        <p className="text-muted">{FINISH_CHECKED_TEXT}</p>
        {s.checking && (
          <p className="flex items-center gap-1.5 text-muted" aria-live="polite">
            <Loader2 size={14} className="animate-spin" />
            Checking the sweep and its files.
          </p>
        )}
        {s.error && (
          <p className="flex items-start gap-1.5 break-words text-danger-text" role="alert">
            <OctagonAlert size={16} className="mt-px shrink-0" />
            <span className="min-w-0">{s.error}</span>
          </p>
        )}
        {blocked && (
          <ul className="space-y-1.5 rounded-lg border border-danger-border bg-danger-bg px-3 py-2" role="alert">
            {plan.blocks.map((b) => (
              <li key={b} className="flex items-start gap-1.5 break-words text-danger-text">
                <OctagonAlert size={16} className="mt-px shrink-0" />
                <span className="min-w-0">{b}</span>
              </li>
            ))}
          </ul>
        )}
        {plan && !blocked && plan.confirms.length > 0 && (
          <div className="space-y-2.5 rounded-lg border border-warn/30 bg-warn/10 p-3">
            {plan.confirms.map((c) => (
              <div key={c.code} role="group" aria-labelledby={`finish-${c.code}`} className="space-y-1.5">
                <p id={`finish-${c.code}`} className="flex items-start gap-2 break-words text-warn-text">
                  <AlertTriangle size={16} className="mt-px shrink-0" />
                  <span className="min-w-0">{c.message}</span>
                </p>
                <div className="pl-6">
                  <Checkbox checked={s.ticks.includes(c.code)} onChange={(on) => s.tick(c.code, on)}>
                    Make the images anyway
                  </Checkbox>
                </div>
              </div>
            ))}
          </div>
        )}
        {plan && !blocked && (
          <p className="flex items-start gap-2 text-xs text-muted">
            <Info size={14} className="mt-px shrink-0" />
            <span>{FINISH_UNCHECKED_TEXT}</span>
          </p>
        )}
        {reason && !s.checking && <p className="text-xs text-muted">{reason}</p>}
      </div>
    </Dialog>
  )
}
