import { LoaderCircle } from 'lucide-react'
import type { GuidedRedoProposal } from '@shared/guided'
import type { NovelChapter } from '@shared/novel'
import { activeJobOf, activePlanJobOf, useGuided } from '../../../stores/guided'
import { useGuidedPlan } from '../../../stores/guidedPlan'
import { Button, Field, Input, Textarea } from '../../ui'
import { timeLabel } from '../common'
import { CardNotes } from './ChaptersProposal'

function Current({ label, text }: { label: string; text: string }) {
  return (
    <div className="space-y-0.5">
      <div className="text-xs font-medium text-muted">{label}</div>
      <div className="text-[13px] whitespace-pre-wrap text-faint">{text.trim() ? text : '(empty)'}</div>
    </div>
  )
}

/** A new title, act and synopsis for one chapter, shown against the current ones. Use this applies only those three. */
export function RedoCard({ proposal, chapter, chapterNo }: { proposal: GuidedRedoProposal; chapter: NovelChapter; chapterNo: number }) {
  const e = useGuidedPlan((s) => s.edits[proposal.id])
  const applying = useGuidedPlan((s) => !!s.applying[proposal.id])
  const busy = useGuided((s) => activeJobOf(s.jobs, s.folder) !== null || activePlanJobOf(s.planJobs, s.folder) !== null)
  const damaged = useGuided((s) => !!s.planDamaged)
  const store = useGuidedPlan.getState()
  const text = e && e.kind === 'redo' ? e.chapter : proposal.chapter
  const off = applying || damaged
  return (
    <section className="space-y-3 rounded-xl border border-dashed border-border-strong bg-panel p-4" aria-label={`New text for chapter ${chapterNo}`}>
      <div className="space-y-0.5">
        <h3 className="text-[13px] font-semibold">New text for chapter {chapterNo}</h3>
        <p className="text-xs text-faint">Made {timeLabel(proposal.at)}. Only the title, act and synopsis change. Its scenes stay as they are.</p>
        {proposal.note && <p className="text-xs text-faint">Your note: {proposal.note}</p>}
      </div>
      <div className="grid grid-cols-2 gap-4">
        <div className="space-y-2">
          <h4 className="text-[11px] font-semibold tracking-wide text-faint uppercase">Now</h4>
          <Current label="Title" text={chapter.title} />
          <Current label="Act" text={chapter.act} />
          <Current label="Synopsis" text={chapter.summary} />
        </div>
        <div className="space-y-2">
          <h4 className="text-[11px] font-semibold tracking-wide text-faint uppercase">New</h4>
          <Field label="Title">
            <Input aria-label="New title" value={text.title} disabled={off} onChange={(ev) => store.setRedoText(proposal, { title: ev.target.value })} />
          </Field>
          <Field label="Act">
            <Input aria-label="New act" value={text.act} disabled={off} onChange={(ev) => store.setRedoText(proposal, { act: ev.target.value })} />
          </Field>
          <Field label="Synopsis">
            <Textarea aria-label="New synopsis" rows={4} value={text.summary} disabled={off} onChange={(ev) => store.setRedoText(proposal, { summary: ev.target.value })} />
          </Field>
        </div>
      </div>
      <CardNotes id={proposal.id} warnings={proposal.warnings} />
      <div className="flex flex-wrap gap-2">
        <Button variant="primary" disabled={off} onClick={() => void store.apply(proposal)}>
          {applying && <LoaderCircle size={16} className="animate-spin" aria-hidden />} Use this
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
