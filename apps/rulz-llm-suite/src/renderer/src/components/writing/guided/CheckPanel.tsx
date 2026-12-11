import { useMemo } from 'react'
import { GUIDED_QUOTE_NOT_FOUND } from '@shared/guidedScene'
import { checkModel, shortTime, type CheckFindingRow } from '../../../lib/guidedSceneView'
import { useGuidedScene, useSceneCan } from '../../../stores/guidedScene'
import { Badge, Button } from '../../ui'
import { Section } from './SceneParts'

/**
 * The findings of Check (12.6) under the Review text: Open (selects the quote in the text), Fix (the paragraph goes to a note
 * box with the suggestion), Dismiss and Bring back. Approve stays possible with open findings, and says nothing about them.
 */
export function CheckPanel({ text, canFix, onOpen, onFix, fixing }: { text: string | null; canFix: boolean; onOpen: (range: { from: number; to: number }) => void; onFix: (row: CheckFindingRow) => void; fixing: string | null }) {
  const view = useGuidedScene((s) => s.view)
  const showDismissed = useGuidedScene((s) => s.showDismissed)
  const calling = useGuidedScene((s) => s.calling)
  const can = useSceneCan()
  const store = useGuidedScene.getState()
  // "Fix waiting" comes from the change file (findingKey), so it survives a reload.
  const model = useMemo(() => checkModel(view, text, showDismissed), [view, text, showDismissed])
  if (!model.check) return null
  const off = calling > 0
  return (
    <Section title="Check" hint={`Made ${shortTime(model.check.at)}. Approve stays possible.`}>
      {model.otherVersion && (
        <div className="flex flex-wrap items-center gap-2">
          <p role="status" className="text-[13px] text-warn-text">
            {model.otherVersion}
          </p>
          {can.check && (
            <Button size="sm" disabled={off} onClick={() => void store.checkScene()}>
              Check again
            </Button>
          )}
        </div>
      )}
      {model.warnings.map((w, i) => (
        <p key={i} className="text-xs text-warn-text">
          {w}
        </p>
      ))}
      {model.current && model.rows.length === 0 && <p className="text-[13px] text-muted">{model.hidden > 0 ? 'Every finding was dismissed.' : 'No problems found.'}</p>}
      {model.current && model.hidden > 0 && (
        <Button size="sm" variant="ghost" onClick={() => store.setShowDismissed(!showDismissed)}>
          {showDismissed ? 'Hide dismissed' : `Show dismissed (${model.hidden})`}
        </Button>
      )}
      {model.rows.length > 0 && (
        <ul className="space-y-2" aria-label="Findings">
          {model.rows.map((r) => (
            <li key={r.key} className="space-y-1.5 rounded-lg border border-border p-2.5">
              <div className="flex flex-wrap items-center gap-2">
                <Badge tone={r.dismissed ? 'neutral' : 'warn'}>{r.finding.type}</Badge>
                {r.dismissed && <Badge tone="neutral">Dismissed</Badge>}
                {(r.waiting || fixing === r.key) && <Badge tone="accent">{r.waiting ? 'Fix waiting' : 'Fixing'}</Badge>}
              </div>
              <blockquote className="border-l-2 border-border pl-2 text-[13px] break-words text-body">{r.finding.quote}</blockquote>
              <p className="text-[13px] break-words">{r.finding.problem}</p>
              {r.finding.conflictsWith.trim() !== '' && <p className="text-xs break-words text-muted">Conflicts with: {r.finding.conflictsWith}</p>}
              {r.finding.suggestion.trim() !== '' && <p className="text-xs break-words text-muted">Suggestion: {r.finding.suggestion}</p>}
              {r.range === null && <p className="text-xs text-faint">{GUIDED_QUOTE_NOT_FOUND}</p>}
              <div className="flex flex-wrap gap-2">
                {r.range !== null && (
                  <Button size="sm" onClick={() => onOpen(r.range as { from: number; to: number })}>
                    Open
                  </Button>
                )}
                {!r.dismissed && canFix && can.fix && (
                  <Button size="sm" disabled={off || text === null} onClick={() => onFix(r)}>
                    Fix
                  </Button>
                )}
                {can.dismiss && (
                  <Button size="sm" variant="ghost" disabled={off} onClick={() => void store.dismissFinding(r.finding, !r.dismissed)}>
                    {r.dismissed ? 'Bring back' : 'Dismiss'}
                  </Button>
                )}
              </div>
            </li>
          ))}
        </ul>
      )}
    </Section>
  )
}
