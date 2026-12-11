import { LoaderCircle, Save, Sparkles, TriangleAlert } from 'lucide-react'
import { useMemo, useState } from 'react'
import { GUIDED_PLAN_LIMITS } from '@shared/guided'
import { actGuideOf, actProposalOf, storySize } from '@shared/guidedPlan'
import { ACT_TEXT, GUIDE_CHANGED_ELSEWHERE, editorCheck, guideSaveProblem, guideView, suggestionView } from '../../../lib/guidedActsView'
import { activeJobOf, activePlanJobOf, useGuided } from '../../../stores/guided'
import { redoProblem, useGuidedActs } from '../../../stores/guidedActs'
import { useGuidedPlan } from '../../../stores/guidedPlan'
import { useNovel } from '../../../stores/novel'
import { Button, Textarea } from '../../ui'
import { ConfirmDialog, timeLabel } from '../common'
import { ActEditorForm, type ActEditorActions } from './ActEditorForm'
import { PlanJobPanel } from './ChapterGuide'
import { JobStrip } from './JobStrip'

function Note({ note }: { note: { tone: 'danger' | 'warn' | 'info'; text: string } | null }) {
  if (!note) return null
  return (
    <p role={note.tone === 'danger' ? 'alert' : 'status'} className={note.tone === 'danger' ? 'text-[13px] text-danger-text' : note.tone === 'warn' ? 'text-[13px] text-warn-text' : 'text-[13px] text-body'}>
      {note.text}
    </p>
  )
}

/** "Suggested acts": the latest suggestion, editable, with Accept, Redo with a note and Discard. */
function SuggestionCard({ off }: { off: boolean }) {
  const plan = useGuided((s) => s.plan)
  const setup = useGuided((s) => s.story?.setup)
  const draft = useGuidedActs((s) => s.proposalDraft)
  const busy = useGuidedActs((s) => s.busy)
  const note = useGuidedActs((s) => s.proposalNote)
  const jobBusy = useGuided((s) => activeJobOf(s.jobs, s.folder) !== null || activePlanJobOf(s.planJobs, s.folder) !== null)
  const starting = useGuidedPlan((s) => s.starting)
  const proposal = useMemo(() => actProposalOf(plan), [plan])
  const view = useMemo(() => suggestionView(plan, draft, proposal), [plan, draft, proposal])
  const [redoOpen, setRedoOpen] = useState(false)
  const [redoNote, setRedoNote] = useState('')
  if (!proposal || !view || !setup) return null
  const store = useGuidedActs.getState()
  const chapters = storySize(setup).chapters
  const check = editorCheck(view.editor, chapters)
  const accepting = busy === 'accept'
  const disabled = off || busy !== null
  const noteProblem = redoOpen ? redoProblem(redoNote) : null
  const actions: ActEditorActions = {
    onAdd: store.addProposalAct,
    onRemove: store.removeProposalAct,
    onMove: store.moveProposalAct,
    onEdit: store.editProposalAct,
    onSplit: store.setProposalSplit
  }
  const redo = async (): Promise<void> => {
    if (noteProblem) return
    const ok = await store.suggest(redoNote)
    if (ok) {
      setRedoOpen(false)
      setRedoNote('')
    }
  }
  return (
    <section className="space-y-3 rounded-xl border border-dashed border-border-strong bg-panel p-4" aria-label={ACT_TEXT.suggested}>
      <div className="space-y-0.5">
        <h3 className="text-[13px] font-semibold">{ACT_TEXT.suggested}</h3>
        <p className="text-xs text-faint">Made {timeLabel(proposal.at)}. Change, move or remove any act, then accept. Nothing is in your story until you press Accept.</p>
        {proposal.note && <p className="text-xs text-faint">Your note: {proposal.note}</p>}
      </div>
      <ActEditorForm editor={view.editor} storyChapters={chapters} disabled={disabled} idPrefix="suggested" actions={actions} />
      {proposal.warnings.map((w, i) => (
        <p key={i} className="text-xs text-faint">
          {w}
        </p>
      ))}
      <Note note={note} />
      {redoOpen && (
        <div className="space-y-1.5">
          <label htmlFor="acts-redo-note" className="text-[13px] font-medium">
            {ACT_TEXT.redoQuestion}
          </label>
          <Textarea id="acts-redo-note" rows={3} value={redoNote} aria-invalid={noteProblem && redoNote !== '' ? true : undefined} onChange={(e) => setRedoNote(e.target.value)} />
          {noteProblem && redoNote !== '' && <p className="text-xs text-danger-text">{noteProblem}</p>}
          <div className="flex gap-2">
            <Button variant="primary" disabled={!!noteProblem || off || jobBusy || starting} onClick={() => void redo()}>
              <Sparkles size={16} aria-hidden /> Redo
            </Button>
            <Button variant="ghost" onClick={() => setRedoOpen(false)}>
              Cancel
            </Button>
          </div>
        </div>
      )}
      <div className="flex flex-wrap gap-2">
        <Button variant="primary" disabled={disabled || !!check.problem} onClick={() => void store.acceptProposal()}>
          {accepting && <LoaderCircle size={16} className="animate-spin" aria-hidden />} {ACT_TEXT.accept}
        </Button>
        <Button disabled={disabled || jobBusy || starting} onClick={() => setRedoOpen((o) => !o)}>
          {ACT_TEXT.redo}
        </Button>
        <Button variant="ghost" disabled={disabled} onClick={() => void store.discardProposal()}>
          {ACT_TEXT.discard}
        </Button>
      </div>
    </section>
  )
}

/** The accepted guide, as the same editor, with Save and Remove the act guide. */
function GuideCard({ off }: { off: boolean }) {
  const plan = useGuided((s) => s.plan)
  const setup = useGuided((s) => s.story?.setup)
  const draft = useGuidedActs((s) => s.guideDraft)
  const busy = useGuidedActs((s) => s.busy)
  const note = useGuidedActs((s) => s.guideNote)
  const view = useMemo(() => guideView(plan, draft), [plan, draft])
  const [removing, setRemoving] = useState(false)
  if (!view || !setup) return null
  const store = useGuidedActs.getState()
  const chapters = storySize(setup).chapters
  const check = editorCheck(view.editor, chapters)
  const swap = check.problem ? null : guideSaveProblem(view.basis, view.editor)
  const disabled = off || busy !== null
  const actions: ActEditorActions = {
    onAdd: store.addGuideAct,
    onRemove: store.removeGuideAct,
    onMove: store.moveGuideAct,
    onEdit: store.editGuideAct,
    onSplit: store.setGuideSplit
  }
  return (
    <section className="space-y-3 rounded-xl border border-border bg-panel p-4" aria-label="Act guide">
      <div className="space-y-0.5">
        <h3 className="text-[13px] font-semibold">The acts of your story</h3>
        <p className="text-xs text-faint">Plan chapters plans inside these acts. Renaming an act renames the act label of the chapters in it.</p>
      </div>
      <ActEditorForm editor={view.editor} storyChapters={chapters} disabled={disabled} idPrefix="guide" actions={actions} />
      {swap && (
        <p role="alert" className="text-xs text-danger-text">
          {swap}
        </p>
      )}
      {view.changedElsewhere && (
        <p role="status" className="flex flex-wrap items-center gap-2 text-[13px] text-warn-text">
          {GUIDE_CHANGED_ELSEWHERE}
          <Button size="sm" onClick={() => store.loadLatestGuide()}>
            Load the latest guide
          </Button>
          <Button size="sm" onClick={() => store.rebaseGuide()}>
            Use my edits on the latest guide
          </Button>
        </p>
      )}
      <Note note={note} />
      <div className="flex flex-wrap gap-2">
        <Button variant="primary" disabled={disabled || !view.dirty || !!check.problem || !!swap || view.changedElsewhere} onClick={() => void store.saveGuide()}>
          {busy === 'save' ? <LoaderCircle size={16} className="animate-spin" aria-hidden /> : <Save size={16} aria-hidden />} Save
        </Button>
        {view.dirty && (
          <Button variant="ghost" disabled={disabled} onClick={() => store.loadLatestGuide()}>
            Discard changes
          </Button>
        )}
        <Button variant="ghost" disabled={disabled} onClick={() => setRemoving(true)}>
          {ACT_TEXT.remove}
        </Button>
      </div>
      <ConfirmDialog
        open={removing}
        onOpenChange={setRemoving}
        title="Remove the act guide?"
        body={<p>Chapters keep their act labels. Planning chapters goes back to working without acts. You can suggest acts again later.</p>}
        confirm="Remove"
        onConfirm={() => void store.removeGuide()}
      />
    </section>
  )
}

/** The Act guide pane: optional. Suggest acts, then accept, edit or redo them; the accepted guide is edited here too. */
export function ActGuidePane() {
  const plan = useGuided((s) => s.plan)
  const planDamaged = useGuided((s) => s.planDamaged)
  const folder = useGuided((s) => s.folder)
  const blocked = useNovel((s) => !!s.state?.blocked)
  const jobBusy = useGuided((s) => activeJobOf(s.jobs, s.folder) !== null || activePlanJobOf(s.planJobs, s.folder) !== null)
  const starting = useGuidedPlan((s) => s.starting)
  const paneNote = useGuidedActs((s) => s.paneNote)
  const [note, setNote] = useState('')
  const guide = useMemo(() => actGuideOf(plan), [plan])
  const proposal = useMemo(() => actProposalOf(plan), [plan])
  if (!folder) return null
  const off = blocked || !!planDamaged
  const noteTooLong = note.length > GUIDED_PLAN_LIMITS.note
  const suggest = async (): Promise<void> => {
    if (noteTooLong) return
    const ok = await useGuidedActs.getState().suggest(note)
    if (ok) setNote('')
  }
  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-3xl space-y-4 px-6 py-6">
        <div className="space-y-1">
          <h2 className="font-[family-name:var(--font-display)] text-lg font-semibold">Act guide</h2>
          <p className="text-[13px] text-muted">{ACT_TEXT.emptyGuide}</p>
        </div>

        {planDamaged && (
          <div role="alert" className="flex items-start gap-2 rounded-xl border border-danger-border bg-danger-bg p-3 text-[13px] text-danger-text">
            <TriangleAlert size={16} className="mt-0.5 shrink-0" aria-hidden />
            <span>The plan file is damaged. {planDamaged} Nothing was changed or reset; the act guide is off until the file is fixed or removed.</span>
          </div>
        )}

        <Note note={paneNote} />
        {!proposal && (
          <div className="space-y-2">
            <label htmlFor="acts-note" className="text-[13px] font-medium">
              Note (optional)
            </label>
            <Textarea id="acts-note" rows={2} value={note} aria-invalid={noteTooLong ? true : undefined} onChange={(e) => setNote(e.target.value)} placeholder="Anything the acts should keep in mind" />
            {noteTooLong && <p className="text-xs text-danger-text">The note is longer than {GUIDED_PLAN_LIMITS.note.toLocaleString('en-US')} characters.</p>}
          </div>
        )}
        <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Planning">
          {!proposal && (
            <Button variant={guide ? 'secondary' : 'primary'} disabled={off || jobBusy || starting || noteTooLong} onClick={() => void suggest()}>
              <Sparkles size={16} aria-hidden /> {ACT_TEXT.suggest}
            </Button>
          )}
        </div>
        <JobStrip />
        <PlanJobPanel />

        {!guide && !proposal && <div className="rounded-xl border border-dashed border-border bg-panel px-4 py-6 text-center text-[13px] text-muted">{ACT_TEXT.none}</div>}
        <SuggestionCard off={off} />
        <GuideCard off={off} />
      </div>
    </div>
  )
}
