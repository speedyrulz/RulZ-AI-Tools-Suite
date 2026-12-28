import { useState } from 'react'
import { GUIDED_ACTS_CANON_UNSUPPORTED_MESSAGE } from '@shared/guided'
import { canonDirty, canonProblem, canonWaiting, CANON_CHANGED_ELSEWHERE, CANON_HINT, CANON_PLACEHOLDER } from '../../lib/guidedCanon'
import { useGuided } from '../../stores/guided'
import { useGuidedPlan } from '../../stores/guidedPlan'
import { Button, Sheet, Spinner, Textarea } from '../ui'
import { Header, Notice, Row } from './parts'

/** Canon rules (0.59.0): one text area, one rule per line. Saved through the setup path with `canonRules` only. */
export function CanonRulesScreen() {
  const canon = useGuided((s) => s.canon)
  const saving = useGuided((s) => s.settingsSaving)
  const setText = useGuided((s) => s.setCanonText)
  const save = useGuided((s) => s.saveCanon)
  const close = useGuided((s) => s.closeCanon)
  const takeTheirs = useGuided((s) => s.useCanonTheirs)
  const keepMine = useGuided((s) => s.keepCanonMine)
  const actsCanon = useGuidedPlan((s) => s.actsCanon)
  const [leaving, setLeaving] = useState(false)

  if (!actsCanon) {
    return (
      <div className="flex h-full flex-col">
        <Header title="Canon rules" onBack={close} />
        <Notice>{GUIDED_ACTS_CANON_UNSUPPORTED_MESSAGE}</Notice>
      </div>
    )
  }
  if (!canon) return null
  const dirty = canonDirty(canon)
  const problem = canonProblem(canon)
  const waiting = canonWaiting(canon)
  const back = (): void => (dirty ? setLeaving(true) : close())

  return (
    <div className="flex h-full flex-col">
      <Header title="Canon rules" onBack={back} />
      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-lg space-y-4 px-4 py-4">
          <Row label="Rules" hint={CANON_HINT}>
            <Textarea aria-label="Canon rules" rows={10} placeholder={CANON_PLACEHOLDER} value={canon.text} onChange={(e) => setText(e.target.value)} />
          </Row>
          {problem && <p className="text-[14px] text-danger">{problem}</p>}
          {waiting && (
            <div className="space-y-2 rounded-xl border border-border bg-panel-2 p-3">
              <p className="text-[14px] text-warn-text">{CANON_CHANGED_ELSEWHERE}</p>
              <div className="flex gap-2">
                <Button onClick={takeTheirs}>Use these</Button>
                <Button onClick={keepMine}>Keep mine</Button>
              </div>
            </div>
          )}
        </div>
      </div>
      <div className="space-y-2 border-t border-border px-4 py-3">
        <Button variant="primary" className="w-full" disabled={saving || !dirty || problem !== null || waiting} onClick={() => void save()}>
          {saving && <Spinner />} Save
        </Button>
      </div>
      <Sheet
        open={leaving}
        onOpenChange={setLeaving}
        title="Discard your changes?"
        description="The rules have changes that are not saved."
        footer={
          <>
            <Button onClick={() => setLeaving(false)}>Keep editing</Button>
            <Button
              variant="danger"
              onClick={() => {
                setLeaving(false)
                close()
              }}
            >
              Discard
            </Button>
          </>
        }
      />
    </div>
  )
}
