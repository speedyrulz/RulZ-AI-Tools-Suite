import { ArrowDown, ArrowUp, LoaderCircle, X } from 'lucide-react'
import type { GuidedChaptersProposal } from '@shared/guided'
import { activeJobOf, activePlanJobOf, useGuided } from '../../../stores/guided'
import { useGuidedPlan } from '../../../stores/guidedPlan'
import { Button, Field, IconButton, Input, Textarea } from '../../ui'
import { timeLabel } from '../common'

/** Shared bottom of every proposal card: what happened on Accept, the warnings, the buttons. */
export function CardNotes({ id, warnings }: { id: string; warnings: string[] }) {
  const note = useGuidedPlan((s) => s.notes[id])
  return (
    <>
      {warnings.map((w, i) => (
        <p key={i} className="text-xs text-faint">
          {w}
        </p>
      ))}
      {note && (
        <p role={note.tone === 'danger' ? 'alert' : 'status'} className={note.tone === 'danger' ? 'text-[13px] text-danger-text' : note.tone === 'warn' ? 'text-[13px] text-warn-text' : 'text-[13px] text-body'}>
          {note.text}
        </p>
      )}
    </>
  )
}

/** The Plan chapters result: a list of cards, each editable, that can be moved and removed; one Add these chapters. */
export function ChaptersProposal({ proposal }: { proposal: GuidedChaptersProposal }) {
  const e = useGuidedPlan((s) => s.edits[proposal.id])
  const applying = useGuidedPlan((s) => !!s.applying[proposal.id])
  const busy = useGuided((s) => activeJobOf(s.jobs, s.folder) !== null || activePlanJobOf(s.planJobs, s.folder) !== null)
  const damaged = useGuided((s) => !!s.planDamaged)
  const store = useGuidedPlan.getState()
  const items = e && e.kind === 'chapters' ? e.items : proposal.chapters
  const off = applying || damaged
  return (
    <section className="space-y-3 rounded-xl border border-dashed border-border-strong bg-panel p-4" aria-label="Planned chapters">
      <div className="space-y-0.5">
        <h3 className="text-[13px] font-semibold">Planned chapters</h3>
        <p className="text-xs text-faint">
          Made {timeLabel(proposal.at)}. Change, move or remove any card, then add them. Nothing is in your story until you press Add these chapters.
        </p>
        {proposal.note && <p className="text-xs text-faint">Your note: {proposal.note}</p>}
      </div>
      {items.length === 0 && <p className="text-[13px] text-muted">Every card was removed. Reject the plan, or press Try again.</p>}
      <ol className="space-y-2">
        {items.map((c, i) => (
          <li key={c.key} className="space-y-2 rounded-lg border border-border bg-panel-2 p-3">
            <div className="flex items-center gap-1">
              <span className="shrink-0 text-xs text-faint tabular-nums">{i + 1}.</span>
              <Input aria-label={`Title of planned chapter ${i + 1}`} value={c.title} disabled={off} onChange={(ev) => store.editChapter(proposal, c.key, { title: ev.target.value })} />
              <Input aria-label={`Act of planned chapter ${i + 1}`} className="max-w-40" placeholder="Act I" value={c.act} disabled={off} onChange={(ev) => store.editChapter(proposal, c.key, { act: ev.target.value })} />
              <IconButton size="sm" label="Move up" disabled={off || i === 0} onClick={() => store.moveCard(proposal, i, -1)}>
                <ArrowUp size={14} />
              </IconButton>
              <IconButton size="sm" label="Move down" disabled={off || i === items.length - 1} onClick={() => store.moveCard(proposal, i, 1)}>
                <ArrowDown size={14} />
              </IconButton>
              <IconButton size="sm" label="Remove" disabled={off} onClick={() => store.removeCard(proposal, i)}>
                <X size={14} />
              </IconButton>
            </div>
            <Field label="Synopsis">
              <Textarea aria-label={`Synopsis of planned chapter ${i + 1}`} rows={3} value={c.summary} disabled={off} onChange={(ev) => store.editChapter(proposal, c.key, { summary: ev.target.value })} />
            </Field>
          </li>
        ))}
      </ol>
      <CardNotes id={proposal.id} warnings={proposal.warnings} />
      <div className="flex flex-wrap gap-2">
        <Button variant="primary" disabled={off || items.length === 0} onClick={() => void store.apply(proposal)}>
          {applying && <LoaderCircle size={16} className="animate-spin" aria-hidden />} Add these chapters
        </Button>
        <Button disabled={off} onClick={() => void store.reject(proposal)}>
          Reject
        </Button>
        <Button variant="ghost" disabled={off || busy} onClick={() => void store.tryAgain(proposal)}>
          Try again
        </Button>
      </div>
    </section>
  )
}
