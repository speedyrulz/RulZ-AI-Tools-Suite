import { LoaderCircle, Save } from 'lucide-react'
import { useMemo } from 'react'
import { CANON_CHANGED_ELSEWHERE, CANON_HINT, CANON_PLACEHOLDER, canonView } from '../../../lib/guidedActsView'
import { useGuided } from '../../../stores/guided'
import { useGuidedActs } from '../../../stores/guidedActs'
import { useNovel } from '../../../stores/novel'
import { Button, Textarea } from '../../ui'

/** Canon rules: one rule per line. Every guided planning and writing request is asked to follow them. */
export function CanonRulesPane() {
  const setup = useGuided((s) => s.story?.setup)
  const blocked = useNovel((s) => !!s.state?.blocked)
  const draft = useGuidedActs((s) => s.canon)
  const saving = useGuidedActs((s) => s.canonSaving)
  const message = useGuidedActs((s) => s.canonMessage)
  const view = useMemo(() => canonView(draft, setup), [draft, setup])
  if (!setup) return null
  const store = useGuidedActs.getState()
  const off = blocked || saving
  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-3xl space-y-4 px-6 py-6">
        <div className="space-y-1">
          <h2 className="font-[family-name:var(--font-display)] text-lg font-semibold">Canon rules</h2>
          <p className="text-[13px] text-muted">{CANON_HINT}</p>
        </div>
        <div className="space-y-1.5">
          <label htmlFor="canon-rules" className="text-[13px] font-medium">
            Canon rules
          </label>
          <Textarea
            id="canon-rules"
            rows={10}
            value={view.text}
            disabled={off}
            placeholder={CANON_PLACEHOLDER}
            aria-invalid={view.problem ? true : undefined}
            onChange={(e) => store.typeCanon(e.target.value)}
          />
          {view.problem && (
            <p role="alert" className="text-xs text-danger-text">
              {view.problem}
            </p>
          )}
          {view.changedElsewhere && (
            <p role="status" className="flex flex-wrap items-center gap-2 text-xs text-warn-text">
              {CANON_CHANGED_ELSEWHERE}
              <Button size="sm" variant="ghost" onClick={() => store.useTheirCanon()}>
                Use these
              </Button>
            </p>
          )}
          {message && (
            <p role="alert" className="text-[13px] text-danger-text">
              {message}
            </p>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Button variant="primary" disabled={off || !view.dirty || !!view.problem} onClick={() => void store.saveCanon()}>
            {saving ? <LoaderCircle size={16} className="animate-spin" aria-hidden /> : <Save size={16} aria-hidden />} Save
          </Button>
          {view.dirty && (
            <Button variant="ghost" disabled={saving} onClick={() => store.discardCanon()}>
              Discard changes
            </Button>
          )}
          {blocked && <span className="text-xs text-faint">The project is read-only until its project file is fixed.</span>}
        </div>
      </div>
    </div>
  )
}
