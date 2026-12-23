import { useEffect, useMemo, useState } from 'react'
import { GUIDED_CHECK_OTHER_VERSION_MESSAGE, GUIDED_QUOTE_NOT_FOUND } from '@shared/guidedScene'
import { GUIDED_PHONE_UPDATE_MESSAGE } from '@shared/guided'
import { checkFindings, checkIsCurrent, checkOf, dismissedCount, draftKey, findingParagraphs, fixNote } from '../../lib/guidedScene'
import { useGuidedScene } from '../../stores/guidedScene'
import { Badge, Button } from '../ui'
import { Card, ConflictNote, DraftArea, Line, useScene } from './SceneSheet'

/**
 * Check before approve (design 12.6, 12.9 "Phone"): the findings of the last check with Open, Fix and Dismiss. Approve
 * stays possible with open findings and shows no warning here. Nothing is offered that sceneActions refuses.
 */
export function CheckList() {
  const ctx = useScene()!
  const { view, can, live, job } = ctx
  const s4 = useGuidedScene((s) => s.s4)
  const folder = useGuidedScene((s) => s.folder) ?? ''
  const sceneId = useGuidedScene((s) => s.openId) ?? ''
  const texts = useGuidedScene((s) => s.texts)
  const showDismissed = useGuidedScene((s) => s.showDismissed)
  const setShowDismissed = useGuidedScene((s) => s.setShowDismissed)
  const check = useGuidedScene((s) => s.check)
  const dismissFinding = useGuidedScene((s) => s.dismissFinding)
  const setSelection = useGuidedScene((s) => s.setSelection)
  const setPicking = useGuidedScene((s) => s.setPicking)
  const setDraft = useGuidedScene((s) => s.setDraft)
  const removeDraft = useGuidedScene((s) => s.removeDraft)
  const fixFinding = useGuidedScene((s) => s.fixFinding)
  const drafts = useGuidedScene((s) => s.drafts)
  const selection = useGuidedScene((s) => s.selection)
  const [fixing, setFixing] = useState<string | null>(null)
  const [marked, setMarked] = useState<number | null>(null)

  const ix = view.index
  const result = checkOf(view)
  const current = checkIsCurrent(view)
  const text = ix?.activeVersion ? texts[ix.activeVersion] : undefined
  // Finding a quote goes through the whole scene, and every key typed in a box of this step draws the list again.
  const places = useMemo(() => new Map(result && current && text !== undefined ? result.findings.map((f) => [f.key, findingParagraphs(text, f.quote)]) : []), [result, current, text])
  const shown = checkFindings(view, showDismissed)
  const hidden = dismissedCount(view)
  const checking = job?.kind === 'check' && live
  // A fix note whose finding is gone (a newer check) goes with the panel.
  useEffect(() => {
    if (fixing && !result?.findings.some((f) => f.key === fixing)) setFixing(null)
  }, [fixing, result])

  if (!s4) {
    return (
      <Card>
        <h2 className="text-[15px] font-medium">Check</h2>
        <Line tone="faint">{GUIDED_PHONE_UPDATE_MESSAGE}</Line>
      </Card>
    )
  }
  if (!can('check') && !result && !checking) return null

  return (
    <Card>
      <div className="flex items-center gap-2">
        <h2 className="min-w-0 flex-1 text-[15px] font-medium">Check</h2>
        {result && current && <Badge tone={shown.length === 0 ? 'ok' : 'warn'}>{shown.length === 0 ? 'No findings' : `${shown.length} finding${shown.length === 1 ? '' : 's'}`}</Badge>}
      </div>
      {!result && <Line tone="faint">Reads this version against the story bible and the story so far. Approving does not need it.</Line>}
      {result && !current && (
        <>
          <Line tone="warn">{GUIDED_CHECK_OTHER_VERSION_MESSAGE}</Line>
        </>
      )}
      {can('check') && (
        <Button className="w-full" onClick={() => void check()}>
          {result ? 'Check again' : 'Check'}
        </Button>
      )}
      {result && result.warnings.map((w) => (
        <Line key={w} tone="faint">
          {w}
        </Line>
      ))}
      {result && current && shown.length === 0 && !checking && <Line>Nothing found in this version.</Line>}
      {result && current &&
        shown.map(({ finding: f, dismissed }, n) => {
          const index = result.findings.findIndex((x) => x.key === f.key)
          const found = places.get(f.key) ?? null
          const open = fixing === f.key
          const note = drafts[draftKey(folder, sceneId, 'fixNote', index)]
          return (
            <div key={f.key} className="space-y-2 border-t border-border pt-3">
              <div className="flex flex-wrap items-center gap-2">
                <Badge tone={dismissed ? 'neutral' : 'warn'}>{f.type}</Badge>
                {dismissed && <span className="text-[12.5px] text-faint">Dismissed</span>}
                {view.change?.findingKey === f.key && <Badge tone="accent">Fix waiting</Badge>}
              </div>
              <p className="text-[14.5px] break-words whitespace-pre-wrap italic">“{f.quote}”</p>
              <p className="text-[14.5px]">{f.problem}</p>
              {f.conflictsWith && <Line tone="faint">Conflicts with: {f.conflictsWith}</Line>}
              {f.suggestion && <Line tone="faint">Suggestion: {f.suggestion}</Line>}
              {marked === n && !found && text !== undefined && <Line tone="warn">{GUIDED_QUOTE_NOT_FOUND}</Line>}
              <div className="flex flex-wrap gap-2">
                <Button
                  size="sm"
                  onClick={() => {
                    setMarked(n)
                    // The paragraph that holds the quote is marked in the text; a quote that is not found says so.
                    setPicking(true)
                    setSelection(found)
                    // After the render: the paragraphs can only be found (and have their final height) once picking is on.
                    if (found) requestAnimationFrame(() => document.getElementById(`para-${found.first}`)?.scrollIntoView({ block: 'center' }))
                  }}
                  disabled={text === undefined}
                >
                  Open
                </Button>
                {can('fix') && !dismissed && (
                  <Button
                    size="sm"
                    variant={open ? 'primary' : 'secondary'}
                    onClick={() => {
                      if (open) {
                        setFixing(null)
                        return
                      }
                      setFixing(f.key)
                      // The quote's paragraphs are selected; a quote not found leaves the author to pick them.
                      setPicking(true)
                      setSelection(found)
                      if (!drafts[draftKey(folder, sceneId, 'fixNote', index)]) setDraft('fixNote', index, fixNote(f), { label: 'Your note for a fix', suggested: true })
                    }}
                  >
                    Fix
                  </Button>
                )}
                {dismissed ? (
                  <Button size="sm" variant="ghost" onClick={() => void dismissFinding(f.key, false)}>
                    Bring back
                  </Button>
                ) : (
                  <Button size="sm" variant="ghost" onClick={() => void dismissFinding(f.key, true)}>
                    Dismiss
                  </Button>
                )}
              </div>
              {open && (
                <div className="space-y-2 rounded-xl border border-border bg-panel p-2.5">
                  {note?.conflict && <ConflictNote field="fixNote" index={index} />}
                  <DraftArea field="fixNote" index={index} label="Your note for the fix" rows={3} seed={fixNote(f)} />
                  <Line tone="faint">
                    {selection
                      ? `${selection.last - selection.first + 1} paragraph${selection.last === selection.first ? '' : 's'} will be changed.`
                      : found === null && text !== undefined
                        ? `${GUIDED_QUOTE_NOT_FOUND}. Tap the first and the last paragraph of the part in the text above.`
                        : 'Tap the first and the last paragraph of the part in the text above.'}
                  </Line>
                  <div className="flex gap-2">
                    <Button
                      size="sm"
                      variant="primary"
                      disabled={!selection || !!note?.conflict || (note?.text ?? fixNote(f)).trim() === ''}
                      onClick={() => {
                        const body = note ? note.text : fixNote(f)
                        void fixFinding(f.key, index, body).then((ok) => {
                          if (ok) setFixing(null)
                        })
                      }}
                    >
                      Send the fix
                    </Button>
                    <Button
                      size="sm"
                      variant="ghost"
                      onClick={() => {
                        setFixing(null)
                        removeDraft('fixNote', index)
                      }}
                    >
                      Cancel
                    </Button>
                  </div>
                </div>
              )}
            </div>
          )
        })}
      {result && current && hidden > 0 && (
        <Button size="sm" variant="ghost" onClick={() => setShowDismissed(!showDismissed)}>
          {showDismissed ? 'Hide dismissed' : `Show dismissed (${hidden})`}
        </Button>
      )}
    </Card>
  )
}
