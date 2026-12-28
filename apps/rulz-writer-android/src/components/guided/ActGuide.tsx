import { ArrowDown, ArrowUp, Plus, Sparkles, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { GUIDED_ACTS_CANON_UNSUPPORTED_MESSAGE, GUIDED_ACT_LIMITS, guidedActSumMessage, type GuidedActGuide, type GuidedActProposal } from '@shared/guided'
import { actGuideOf, actProposalOf } from '@shared/guidedPlan'
import {
  ACT_SPLIT_CHOICES,
  actDraftOfGuide,
  actDraftOfProposal,
  actDraftSumNote,
  actGuideOfDraft,
  addActItem,
  isActDraftEdited,
  moveItem,
  newActDraft,
  patchItem,
  planActsRequest,
  PLAN_UPDATE_MESSAGE,
  planDefaults,
  rebaseActDraft,
  removeItem,
  type ActDraft
} from '../../lib/guidedPlan'
import { cn } from '../../lib/format'
import { useGuided } from '../../stores/guided'
import { planBusy, useGuidedPlan } from '../../stores/guidedPlan'
import { EditSheet } from '../EditSheet'
import { Button, Field, IconButton, Input, Sheet, Spinner, Textarea } from '../ui'
import { JobStrip } from './JobStrip'
import { Header, Notice } from './parts'
import { CardShell, Warnings } from './Proposals'

/** The acts as cards: name, what happens, and (author split) the chapters; add, remove, move; and the split choice. */
function ActListEditor({ draft, set, storyChapters }: { draft: ActDraft; set: (fn: (d: ActDraft) => ActDraft) => void; storyChapters: number }) {
  const sumNote = actDraftSumNote(draft, storyChapters, guidedActSumMessage)
  const built = actGuideOfDraft(draft)
  const author = draft.split === 'author'
  return (
    <div className="space-y-3">
      {draft.list.map((a, i) => (
        <div key={a.id || `new-${i}`} className="space-y-2 rounded-xl border border-border bg-panel p-2.5">
          <div className="flex items-center gap-1">
            <span className="shrink-0 text-[12.5px] text-faint">Act {i + 1}</span>
            <span className="flex-1" />
            <IconButton label="Move up" disabled={i === 0} onClick={() => set((d) => ({ ...d, list: moveItem(d.list, i, -1) }))}>
              <ArrowUp size={17} />
            </IconButton>
            <IconButton label="Move down" disabled={i === draft.list.length - 1} onClick={() => set((d) => ({ ...d, list: moveItem(d.list, i, 1) }))}>
              <ArrowDown size={17} />
            </IconButton>
            <IconButton label={`Remove ${a.name || 'act'}`} onClick={() => set((d) => ({ ...d, list: removeItem(d.list, i) }))}>
              <Trash2 size={17} />
            </IconButton>
          </div>
          <Input aria-label="Act name" placeholder="Act name" value={a.name} onChange={(e) => set((d) => ({ ...d, list: patchItem(d.list, i, { name: e.target.value }) }))} />
          <Textarea aria-label="What happens" rows={3} placeholder="What happens" value={a.summary} onChange={(e) => set((d) => ({ ...d, list: patchItem(d.list, i, { summary: e.target.value }) }))} />
          {author && (
            <div className="flex items-center gap-2">
              <label className="min-w-0 flex-1 text-[14px]" htmlFor={`act-chapters-${i}`}>
                Chapters
              </label>
              <Input
                id={`act-chapters-${i}`}
                className="w-24 text-right"
                type="text"
                inputMode="numeric"
                value={a.chapters}
                onChange={(e) => set((d) => ({ ...d, list: patchItem(d.list, i, { chapters: e.target.value }) }))}
              />
            </div>
          )}
        </div>
      ))}
      <Button disabled={draft.list.length >= GUIDED_ACT_LIMITS.acts} onClick={() => set(addActItem)}>
        <Plus size={16} /> Add act
      </Button>
      <Field label="Chapters per act">
        <div className="space-y-1.5" role="radiogroup" aria-label="Chapters per act">
          {ACT_SPLIT_CHOICES.map((c) => {
            const on = draft.split === c.value
            return (
              <button
                key={c.value}
                type="button"
                role="radio"
                aria-checked={on}
                className={cn('block w-full rounded-xl border px-3 py-2 text-left', on ? 'border-accent/70 bg-accent-soft' : 'border-border active:bg-hover')}
                onClick={() => set((d) => ({ ...d, split: c.value }))}
              >
                <span className="block text-[14.5px] font-medium">{c.label}</span>
                <span className="block text-[12px] text-faint">{c.hint}</span>
              </button>
            )
          })}
        </div>
      </Field>
      {sumNote && <p className="text-[12.5px] text-warn">{sumNote}</p>}
      {'problem' in built && <p className="text-[12.5px] text-warn">{built.problem}</p>}
    </div>
  )
}

/** A sheet with a note: Suggest acts (optional note) and Redo with a note (required). */
function NoteSheet({
  open,
  title,
  description,
  hint,
  required,
  submit,
  onSubmit,
  onClose
}: {
  open: boolean
  title: string
  description: string
  hint: string
  required: boolean
  submit: string
  /** Resolves false when the request was refused (busy, an older computer): the note and the sheet stay. */
  onSubmit: (note: string) => Promise<boolean>
  onClose: () => void
}) {
  const [note, setNote] = useState('')
  const [sending, setSending] = useState(false)
  const busy = useGuidedPlan(planBusy)
  return (
    <Sheet
      open={open}
      onOpenChange={(o) => !o && onClose()}
      title={title}
      description={description}
      footer={
        <>
          <Button onClick={onClose}>Cancel</Button>
          <Button
            variant="primary"
            disabled={busy || sending || (required && note.trim() === '')}
            onClick={async () => {
              setSending(true)
              const ok = await onSubmit(note)
              setSending(false)
              if (!ok) return
              setNote('')
              onClose()
            }}
          >
            {submit}
          </Button>
        </>
      }
    >
      <div className="space-y-4 px-4 pb-4">
        <Field label="Note" hint={hint}>
          <Textarea rows={3} value={note} disabled={sending} onChange={(e) => setNote(e.target.value)} />
        </Field>
      </div>
    </Sheet>
  )
}

/** "Suggested acts": what the AI proposed waits here, editable, until Accept. */
function ActsProposalCard({ proposal }: { proposal: GuidedActProposal }) {
  const folder = useGuided((s) => s.folder)
  const story = useGuided((s) => s.story)
  const stored = useGuidedPlan((s) => s.actDrafts[proposal.id])
  const edit = useGuidedPlan((s) => s.editActs)
  const accept = useGuidedPlan((s) => s.acceptActs)
  const reject = useGuidedPlan((s) => s.reject)
  const start = useGuidedPlan((s) => s.start)
  const busy = useGuidedPlan(planBusy)
  const anyApplying = useGuidedPlan((s) => s.applying !== null)
  const applying = useGuidedPlan((s) => s.applying === proposal.id)
  const conflict = useGuidedPlan((s) => s.conflicts[proposal.id])
  const [redo, setRedo] = useState(false)
  const draft = stored ?? actDraftOfProposal(proposal)
  const built = actGuideOfDraft(draft)

  return (
    <CardShell title="Suggested acts" note="Edit the acts, choose how the chapters are split, then accept. Nothing changes until you accept.">
      <Warnings list={proposal.warnings} />
      {/* No typing while Accept is on its way: what is typed then would be dropped with the draft. */}
      <fieldset disabled={applying} className="m-0 min-w-0 border-0 p-0">
        <ActListEditor draft={draft} set={(fn) => edit(proposal.id, fn)} storyChapters={planDefaults(story).chapters} />
      </fieldset>
      {conflict && (
        <div className="rounded-xl border border-danger-border bg-danger-bg p-2.5">
          <p className="text-[13.5px] text-danger-text">{conflict.message}</p>
        </div>
      )}
      <div className="grid grid-cols-2 gap-2">
        <Button variant="primary" className="col-span-2" disabled={anyApplying || 'problem' in built} onClick={() => void accept(proposal.id)}>
          {applying && <Spinner />} Accept
        </Button>
        <Button disabled={busy || !folder} onClick={() => setRedo(true)}>
          Redo with a note
        </Button>
        <Button disabled={anyApplying} onClick={() => void reject(proposal.id)}>
          Discard
        </Button>
      </div>
      <NoteSheet
        open={redo}
        title="Redo the suggestion"
        description="The old suggestion stays until the new one is ready."
        hint="Required. Say what to change, for example “make it four acts”."
        required
        submit="Ask the AI"
        onSubmit={async (note) => !!folder && (await start(planActsRequest(folder, note))) !== null}
        onClose={() => setRedo(false)}
      />
    </CardShell>
  )
}

/**
 * Edit the accepted guide: the same list editor, saved with the guide it started from as its basis. `guide` null: it was
 * removed on another screen (or the plan file is damaged) while the sheet was open, and the typed text must not go with it.
 */
function ActGuideEditSheet({ guide, onClose }: { guide: GuidedActGuide | null; onClose: () => void }) {
  const story = useGuided((s) => s.story)
  const save = useGuidedPlan((s) => s.saveActGuide)
  const damaged = useGuidedPlan((s) => s.damaged)
  // `guide` is the guide as it is now; `basis` is the one the edits started from (it moves only when the author chooses).
  const [basis, setBasis] = useState(guide)
  const [draft, setDraft] = useState<ActDraft>(() => (guide ? actDraftOfGuide(guide) : { split: 'model', list: [] }))
  const [saving, setSaving] = useState(false)
  const [message, setMessage] = useState('')
  const [conflict, setConflict] = useState(false)
  const built = actGuideOfDraft(draft)
  const changed = basis !== null && isActDraftEdited(draft, actDraftOfGuide(basis))

  const submit = async (from: GuidedActGuide | null, next: GuidedActGuide): Promise<void> => {
    setSaving(true)
    setMessage('')
    const res = await save(from, next)
    setSaving(false)
    if (res.ok) onClose()
    else {
      setMessage(res.message)
      setConflict(res.conflict === true)
    }
  }
  const send = async (): Promise<void> => {
    if ('problem' in built || !changed || conflict || !guide) return
    await submit(basis, built.guide)
  }
  const saveAsNew = async (): Promise<void> => {
    const fresh = actGuideOfDraft(newActDraft(draft))
    if (!('problem' in fresh)) await submit(null, fresh.guide)
  }
  const reload = (): void => {
    if (!guide) return
    setBasis(guide)
    setDraft(actDraftOfGuide(guide))
    setConflict(false)
    setMessage('')
  }
  const keepMine = (): void => {
    if (!guide || !basis) return
    setBasis(guide)
    setDraft((d) => rebaseActDraft(d, basis, guide))
    setConflict(false)
    setMessage('')
  }

  return (
    <EditSheet
      full
      changed={changed}
      busy={saving}
      onClose={onClose}
      title="Edit the acts"
      description="Renaming an act renames its chapters' act label too."
      footer={(close) => (
        <>
          <Button disabled={saving} onClick={close}>
            Cancel
          </Button>
          <Button variant="primary" disabled={saving || 'problem' in built || !changed || conflict || !guide} onClick={() => void send()}>
            {saving && <Spinner />} Save
          </Button>
        </>
      )}
    >
      <div className="space-y-3 px-4 pb-4">
        {/* No typing while Save is on its way: the sheet closes when it succeeds and the text would be lost. */}
        <fieldset disabled={saving} className="m-0 min-w-0 border-0 p-0">
          <ActListEditor draft={draft} set={(fn) => setDraft((d) => fn(d))} storyChapters={planDefaults(story).chapters} />
        </fieldset>
        {message && <p className="text-[13.5px] text-danger">{message}</p>}
        {!guide && !saving && (
          <div className="space-y-2">
            <p className="text-[13.5px] text-warn">
              {damaged ? 'The plan file is damaged. Your text is kept here; it can be saved when the file is fixed on the computer.' : 'The act guide was removed on another screen.'}
            </p>
            <div className="flex flex-wrap gap-2">
              <Button disabled={damaged !== null || 'problem' in built} onClick={() => void saveAsNew()}>
                Save my acts as a new guide
              </Button>
              <Button onClick={onClose}>Discard</Button>
            </div>
          </div>
        )}
        {conflict && guide && (
          <div className="flex flex-wrap gap-2">
            <Button onClick={reload}>Load the latest guide</Button>
            <Button onClick={keepMine}>Use my edits on the latest guide</Button>
          </div>
        )}
      </div>
    </EditSheet>
  )
}

/** The Act guide (0.59.0): the story's acts, planned before the chapters. Optional. */
export function ActGuideScreen() {
  const folder = useGuided((s) => s.folder)
  const showChecklist = useGuided((s) => s.showChecklist)
  const actsCanon = useGuidedPlan((s) => s.actsCanon)
  const supported = useGuidedPlan((s) => s.supported)
  const damaged = useGuidedPlan((s) => s.damaged)
  const plan = useGuidedPlan((s) => s.plan)
  const busy = useGuidedPlan(planBusy)
  const start = useGuidedPlan((s) => s.start)
  const save = useGuidedPlan((s) => s.saveActGuide)
  const [suggest, setSuggest] = useState(false)
  const [editing, setEditing] = useState(false)
  const [removing, setRemoving] = useState(false)
  const [removeMessage, setRemoveMessage] = useState('')
  const guide = actGuideOf(plan)
  const proposal = actProposalOf(plan)
  const planning = supported && !damaged

  if (!actsCanon) {
    return (
      <div className="flex h-full flex-col">
        <Header title="Act guide" onBack={showChecklist} />
        <Notice>{GUIDED_ACTS_CANON_UNSUPPORTED_MESSAGE}</Notice>
      </div>
    )
  }

  const remove = async (): Promise<void> => {
    if (!guide) return
    const res = await save(guide, null)
    if (res.ok) setRemoving(false)
    else setRemoveMessage(res.message)
  }

  return (
    <div className="flex h-full flex-col">
      <Header title="Act guide" onBack={showChecklist} />
      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-lg space-y-4 px-4 py-4">
          {!supported && <p className="rounded-xl border border-border bg-panel-2 p-3 text-[14px] text-muted">{PLAN_UPDATE_MESSAGE}</p>}
          {supported && damaged && (
            <p className="rounded-xl border border-danger-border bg-danger-bg p-3 text-[14px] text-danger-text">
              The plan file is damaged ({damaged}) Planning, Accept and Reject are off until it is fixed on the computer.
            </p>
          )}
          {!guide && <p className="text-[14px] text-muted">Optional. Plan the story’s major acts before planning chapters.</p>}
          <Button variant={guide ? 'secondary' : 'primary'} disabled={!planning || busy || !folder} onClick={() => setSuggest(true)}>
            <Sparkles size={16} /> Suggest acts
          </Button>
          <JobStrip />
          {proposal ? <ActsProposalCard proposal={proposal} /> : !guide && <p className="py-2 text-center text-[14px] text-faint">No act suggestion yet.</p>}
          {guide && (
            <section className="space-y-3 rounded-2xl border border-border bg-panel p-3">
              <h2 className="text-[15px] font-medium">Acts ({guide.list.length})</h2>
              {guide.list.map((a, i) => (
                <div key={a.id} className="space-y-0.5">
                  <div className="text-[15px] font-medium">
                    {i + 1}. {a.name}
                  </div>
                  <p className="text-[13.5px] whitespace-pre-wrap text-muted">{a.summary}</p>
                  {guide.split === 'author' && a.chapters !== null && <p className="text-[12.5px] text-faint">{`${a.chapters} chapter${a.chapters === 1 ? '' : 's'}`}</p>}
                </div>
              ))}
              <p className="text-[12.5px] text-faint">{guide.split === 'author' ? 'You set the chapters per act.' : 'The model divides the story’s chapters among the acts.'}</p>
              <div className="grid grid-cols-2 gap-2">
                <Button disabled={!planning} onClick={() => setEditing(true)}>
                  Edit the acts
                </Button>
                <Button
                  variant="danger"
                  disabled={!planning}
                  onClick={() => {
                    setRemoveMessage('')
                    setRemoving(true)
                  }}
                >
                  Remove the act guide
                </Button>
              </div>
            </section>
          )}
        </div>
      </div>
      <NoteSheet
        open={suggest}
        title="Suggest acts"
        description="The acts wait here for your approval. Nothing changes until you accept them."
        hint="Optional. Say what you want, for example “three acts, the twist at the end of the second”."
        required={false}
        submit="Ask the AI"
        onSubmit={async (note) => !!folder && (await start(planActsRequest(folder, note))) !== null}
        onClose={() => setSuggest(false)}
      />
      {editing && <ActGuideEditSheet guide={guide} onClose={() => setEditing(false)} />}
      <Sheet
        open={removing}
        onOpenChange={setRemoving}
        title="Remove the act guide?"
        description="Your chapters keep their act names. Planning chapters will no longer be split into acts."
        footer={
          <>
            <Button onClick={() => setRemoving(false)}>Cancel</Button>
            <Button variant="danger" onClick={() => void remove()}>
              Remove the act guide
            </Button>
          </>
        }
      >
        {removeMessage && <p className="px-4 pb-4 text-[13.5px] text-danger">{removeMessage}</p>}
      </Sheet>
    </div>
  )
}
