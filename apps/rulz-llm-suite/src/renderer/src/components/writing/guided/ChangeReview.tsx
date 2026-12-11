import { useEffect, useMemo, useState } from 'react'
import type { GuidedTrackedChange } from '@shared/guidedScene'
import { changeCards, changeFits, wordDiff, type ChangeCard } from '../../../lib/guidedSceneView'
import { cn } from '../../../lib/format'
import { useGuidedScene, useSceneCan } from '../../../stores/guidedScene'
import { Button } from '../../ui'
import { Section } from './SceneParts'

function Diff({ a, b }: { a: string; b: string }) {
  const runs = useMemo(() => wordDiff(a, b), [a, b])
  return (
    <p className="text-[13px] break-words whitespace-pre-wrap">
      {runs.map((r, i) =>
        r.kind === 'same' ? (
          <span key={i}>{r.text}</span>
        ) : r.kind === 'del' ? (
          <del key={i} className="bg-danger-bg text-danger-text">
            {r.text}
          </del>
        ) : (
          <ins key={i} className="bg-ok/15 no-underline">
            {r.text}
          </ins>
        )
      )}
    </p>
  )
}

/**
 * The tracked changes of an Ask for changes, one card per edited paragraph: the old text, the new text, a word diff,
 * Accept or Reject. Done sends the accepted indexes (a change that does not fit the version only offers Reject).
 */
export function ChangeReview({ change }: { change: GuidedTrackedChange }) {
  const calling = useGuidedScene((s) => s.calling)
  const active = useGuidedScene((s) => s.view?.index?.activeVersion ?? null)
  const can = useSceneCan()
  const [base, setBase] = useState<string | null | undefined>(undefined)
  const [accepted, setAccepted] = useState<ReadonlySet<number>>(new Set())
  const store = useGuidedScene.getState()
  useEffect(() => {
    let live = true
    setBase(undefined)
    setAccepted(new Set())
    void useGuidedScene.getState().versionText(change.baseVersionId).then((t) => live && setBase(t))
    return () => {
      live = false
    }
  }, [change.id, change.baseVersionId])
  const meta = useGuidedScene((s) => s.view?.index?.versions.find((v) => v.id === change.baseVersionId))
  const fits = base !== undefined && changeFits(base, meta?.textHash ?? null, change) && active === change.baseVersionId
  const cards: ChangeCard[] = base != null && fits ? changeCards(base, change) : []
  const off = calling > 0
  const toggle = (i: number, on: boolean): void => setAccepted((s) => (on ? new Set(s).add(i) : new Set([...s].filter((x) => x !== i))))
  return (
    <Section title="Changes to review" hint={change.note ? `Your note: ${change.note}` : undefined}>
      {change.warnings.map((w, i) => (
        <p key={i} className="text-xs text-warn-text">
          {w}
        </p>
      ))}
      {base === undefined && <p className="text-[13px] text-muted">Reading the text.</p>}
      {base !== undefined && !fits && <p className="text-[13px] text-warn-text">This change was made for a different text than the one shown, so it cannot be accepted. Reject it and ask again.</p>}
      <ul className="space-y-2">
        {cards.map((c) => {
          const on = accepted.has(c.index)
          return (
            <li key={c.index} className={cn('space-y-2 rounded-lg border p-3', on ? 'border-accent' : 'border-border')}>
              <p className="text-xs text-faint">Paragraph {c.paragraph + 1}</p>
              <Diff a={c.oldText} b={c.newText} />
              <div className="flex gap-2">
                <Button size="sm" variant={on ? 'primary' : 'secondary'} aria-pressed={on} onClick={() => toggle(c.index, true)}>
                  Accept
                </Button>
                <Button size="sm" variant={!on ? 'primary' : 'secondary'} aria-pressed={!on} onClick={() => toggle(c.index, false)}>
                  Reject
                </Button>
              </div>
            </li>
          )
        })}
      </ul>
      <div className="flex flex-wrap gap-2">
        {cards.length > 1 && (
          <>
            <Button size="sm" onClick={() => setAccepted(new Set(cards.map((c) => c.index)))}>
              Accept all
            </Button>
            <Button size="sm" onClick={() => setAccepted(new Set())}>
              Reject all
            </Button>
          </>
        )}
        <Button variant="primary" disabled={off || !can.decideChange} onClick={() => void store.decideChange(fits ? [...accepted].sort((a, b) => a - b) : [])}>
          {accepted.size === 0 || !fits ? 'Done: keep the text as it is' : `Done: apply ${accepted.size} ${accepted.size === 1 ? 'change' : 'changes'}`}
        </Button>
      </div>
    </Section>
  )
}
