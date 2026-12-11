import { CircleAlert, ScanSearch, X } from 'lucide-react'
import { staleCheckMessage } from '../../../lib/guidedActsView'
import { activeJobOf, activePlanJobOf, useGuided } from '../../../stores/guided'
import { useGuidedPlan } from '../../../stores/guidedPlan'
import { Badge, Button } from '../../ui'
import { timeLabel } from '../common'

/**
 * The optional AI check under Ready to write: up to 10 gaps and contradictions, each with Open when the PC could tell where it
 * is. It changes nothing in the story. The last result stays until the next check or Clear.
 */
export function StoryCheck() {
  const check = useGuided((s) => s.plan?.check ?? null)
  const plan = useGuided((s) => s.plan)
  const setup = useGuided((s) => s.story?.setup)
  // 0.59.0: the result stays, with a sentence when the act guide or canon rules changed since it was made.
  const stale = staleCheckMessage(check, plan, setup)
  const damaged = useGuided((s) => !!s.planDamaged)
  const busy = useGuided((s) => activeJobOf(s.jobs, s.folder) !== null || activePlanJobOf(s.planJobs, s.folder) !== null)
  const starting = useGuidedPlan((s) => s.starting)
  const store = useGuidedPlan.getState()
  return (
    <section className="space-y-3 rounded-xl border border-border bg-panel p-4" aria-label="Story check">
      <div className="space-y-0.5">
        <h3 className="text-[13px] font-semibold">Story check</h3>
        <p className="text-xs text-faint">Optional. The AI reads your overview, characters, places and chapter plan and points out gaps and contradictions. It changes nothing.</p>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <Button disabled={busy || starting || damaged} onClick={() => void store.checkStory()}>
          <ScanSearch size={16} aria-hidden /> Check my story
        </Button>
        {check && (
          <Button variant="ghost" onClick={() => void store.clearCheck()}>
            <X size={14} aria-hidden /> Clear
          </Button>
        )}
        {check && <span className="text-xs text-faint">Checked {timeLabel(check.at)}</span>}
      </div>
      {stale && (
        <p role="status" className="text-[13px] text-warn-text">
          {stale}
        </p>
      )}
      {check && check.findings.length === 0 && <p className="text-[13px] text-body">Nothing found. No gaps or contradictions were spotted.</p>}
      {check && check.findings.length > 0 && (
        <ul className="space-y-2">
          {check.findings.map((f, i) => (
            <li key={i} className="flex items-start gap-3 rounded-lg border border-border bg-panel-2 px-3 py-2">
              <CircleAlert size={16} className="mt-0.5 shrink-0 text-faint" aria-hidden />
              <div className="min-w-0 flex-1 space-y-1">
                <div className="flex flex-wrap items-center gap-2">
                  <Badge tone={f.kind === 'contradiction' ? 'warn' : 'neutral'}>{f.kind === 'contradiction' ? 'Contradiction' : 'Gap'}</Badge>
                  {f.where && <span className="text-xs text-faint">{f.where}</span>}
                </div>
                <p className="text-[13px] text-body">{f.text}</p>
              </div>
              {f.open && (
                <Button size="sm" onClick={() => store.openTarget(f.open!)}>
                  Open
                </Button>
              )}
            </li>
          ))}
        </ul>
      )}
      {check && check.warnings.map((w, i) => (
        <p key={i} className="text-xs text-faint">
          {w}
        </p>
      ))}
    </section>
  )
}
