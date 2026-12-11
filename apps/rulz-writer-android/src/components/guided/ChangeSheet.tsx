import { useEffect, useMemo, useState } from 'react'
import { acceptedIndexes, allDecided, changeRows, type ChangeChoice } from '../../lib/guidedScene'
import { wordDiff } from '../../lib/wordDiff'
import { cn } from '../../lib/format'
import { useGuidedScene } from '../../stores/guidedScene'
import { Button, Sheet } from '../ui'
import { Line } from './SceneSheet'

/** Tracked changes as a list of paragraphs, each with the old and the new text and Keep or Use new (design 11.7). */
export function ChangeSheet() {
  const open = useGuidedScene((s) => s.changeOpen)
  const setOpen = useGuidedScene((s) => s.setChangeOpen)
  const change = useGuidedScene((s) => s.view?.change ?? null)
  const activeVersion = useGuidedScene((s) => s.view?.index?.activeVersion ?? null)
  const texts = useGuidedScene((s) => s.texts)
  const loadText = useGuidedScene((s) => s.loadText)
  const decide = useGuidedScene((s) => s.decide)
  const busy = useGuidedScene((s) => s.busy)
  const [choices, setChoices] = useState<Record<number, ChangeChoice | undefined>>({})
  const changeId = change?.id ?? null
  useEffect(() => setChoices({}), [changeId])
  const baseId = change?.baseVersionId ?? null
  useEffect(() => {
    if (open && baseId && texts[baseId] === undefined) void loadText(baseId)
  }, [open, baseId, texts, loadText])
  const base = baseId ? texts[baseId] : undefined
  const rows = useMemo(() => (change && base !== undefined ? changeRows(change, base) : []), [change, base])
  const count = change?.edits.length ?? 0
  const sameBase = !!change && change.baseVersionId === activeVersion

  const set = (index: number, choice: ChangeChoice): void => setChoices((c) => ({ ...c, [index]: choice }))

  return (
    <Sheet
      open={open && change !== null}
      onOpenChange={setOpen}
      full
      title="Tracked changes"
      description={change ? `${count} change${count === 1 ? '' : 's'} to ${change.kind === 'part' ? 'the part you selected' : 'the scene'}` : undefined}
      footer={
        <>
          <Button disabled={busy || !sameBase} onClick={() => void decide([])}>
            Reject all
          </Button>
          <Button disabled={busy || !sameBase} onClick={() => void decide(Array.from({ length: count }, (_, i) => i))}>
            Accept all
          </Button>
          <Button variant="primary" disabled={busy || !sameBase || !allDecided(choices, count)} onClick={() => void decide(acceptedIndexes(choices, count))}>
            Done
          </Button>
        </>
      }
    >
      <div className="mx-auto max-w-lg space-y-3 px-4 pb-6">
        {change?.note && <Line tone="faint">You asked: {change.note}</Line>}
        {change?.warnings.map((w) => (
          <Line key={w} tone="warn">
            {w}
          </Line>
        ))}
        {!sameBase && <Line tone="warn">These changes were made for another version of the scene. Reject them, or show that version first.</Line>}
        {base === undefined && <Line>Loading the scene…</Line>}
        {base !== undefined && count === 0 && <Line>The AI found nothing to change.</Line>}
        {rows.map((r) => {
          const choice = choices[r.index]
          const parts = wordDiff(r.old, r.next)
          return (
            <section key={r.index} className={cn('space-y-2 rounded-2xl border bg-panel-2 p-3', choice === 'new' ? 'border-ok/50' : choice === 'keep' ? 'border-border-strong' : 'border-border')}>
              <p className="text-[12.5px] text-faint">Paragraph {r.paragraph + 1}</p>
              <p className="text-[14.5px] leading-relaxed whitespace-pre-wrap">
                {parts.map((p, i) =>
                  p.kind === 'same' ? (
                    <span key={i}>{p.text}</span>
                  ) : p.kind === 'add' ? (
                    <ins key={i} className="rounded bg-ok/15 text-ok no-underline">
                      {p.text}
                    </ins>
                  ) : (
                    <del key={i} className="rounded bg-danger/10 text-danger">
                      {p.text}
                    </del>
                  )
                )}
              </p>
              <div className="grid grid-cols-2 gap-2">
                <Button size="sm" variant={choice === 'keep' ? 'primary' : 'secondary'} aria-pressed={choice === 'keep'} onClick={() => set(r.index, 'keep')}>
                  Keep
                </Button>
                <Button size="sm" variant={choice === 'new' ? 'primary' : 'secondary'} aria-pressed={choice === 'new'} onClick={() => set(r.index, 'new')}>
                  Use new
                </Button>
              </div>
            </section>
          )
        })}
      </div>
    </Sheet>
  )
}
