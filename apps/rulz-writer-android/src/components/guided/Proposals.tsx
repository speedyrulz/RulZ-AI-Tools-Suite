import { ArrowDown, ArrowUp, Plus, Trash2 } from 'lucide-react'
import { memo } from 'react'
import type { BibleEntry } from '@shared/novel'
import type { GuidedChaptersProposal, GuidedPlannedChapter, GuidedPlannedScene, GuidedRedoProposal, GuidedScenesProposal } from '@shared/guided'
import { moveItem, missingNames, patchItem, removeItem, repeatRequest, sceneListNotes, scenesRetryRequest, togglePresent, characterOptions, writtenNote, type ChapterInfo } from '../../lib/guidedPlan'
import { useGuided } from '../../stores/guided'
import { planBusy, useGuidedPlan } from '../../stores/guidedPlan'
import { useProject } from '../../stores/project'
import { Badge, Button, IconButton, Input, Select, Spinner, Textarea } from '../ui'
import { PresentChips } from './parts'

// Proposal cards of the chapter guide (design 10.4): what the AI planned waits here for the author's Accept. Edits stay
// on the phone until Accept; the plan keeps the proposal as the model wrote it.

export function CardShell({ title, note, children }: { title: string; note?: string; children: React.ReactNode }) {
  return (
    <section className="space-y-3 rounded-2xl border border-dashed border-border-strong bg-panel-2 p-3">
      <div className="flex items-start gap-2">
        <h3 className="min-w-0 flex-1 text-[15px] font-medium">{title}</h3>
        <Badge tone="accent">Waiting</Badge>
      </div>
      {note && <p className="text-[12.5px] text-faint">{note}</p>}
      {children}
    </section>
  )
}

export function Warnings({ list }: { list: string[] }) {
  return (
    <>
      {[...new Set(list)].map((w) => (
        <p key={w} className="text-[12.5px] text-warn-text">
          {w}
        </p>
      ))}
    </>
  )
}

/** A "Try again" button: the same job with the same count and note. */
function TryAgain({ proposal }: { proposal: GuidedChaptersProposal | GuidedRedoProposal | GuidedScenesProposal }) {
  const folder = useGuided((s) => s.folder)
  const busy = useGuidedPlan(planBusy)
  const start = useGuidedPlan((s) => s.start)
  const sceneRanges = useGuidedPlan((s) => s.sceneRanges)
  const req = folder ? repeatRequest(folder, proposal, sceneRanges) : null
  return (
    <Button disabled={busy || !req} onClick={() => req && void start(req)}>
      Try again
    </Button>
  )
}

function useApplying(id: string): boolean {
  return useGuidedPlan((s) => s.applying === id)
}

// ---------------------------------------------------------------------------------------------
// Plan chapters
// ---------------------------------------------------------------------------------------------

export function ChaptersProposalCard({ proposal }: { proposal: GuidedChaptersProposal }) {
  const edit = useGuidedPlan((s) => s.edits[proposal.id])
  const editChapters = useGuidedPlan((s) => s.editChapters)
  const accept = useGuidedPlan((s) => s.accept)
  const reject = useGuidedPlan((s) => s.reject)
  const anyApplying = useGuidedPlan((s) => s.applying !== null)
  const applying = useApplying(proposal.id)
  const conflict = useGuidedPlan((s) => s.conflicts[proposal.id])
  const list: GuidedPlannedChapter[] = edit?.kind === 'chapters' ? edit.chapters : proposal.chapters
  const set = (fn: (l: GuidedPlannedChapter[]) => GuidedPlannedChapter[]): void => editChapters(proposal.id, fn)

  return (
    <CardShell title={`Planned chapters (${list.length})`} note="Edit, move or remove a chapter, then add them. Nothing changes until you add them.">
      <Warnings list={proposal.warnings} />
      {/* No typing while Accept is on its way: what is typed then would be dropped with the card. */}
      <fieldset disabled={applying} className="m-0 min-w-0 space-y-3 border-0 p-0">
      {list.map((c, i) => (
        <div key={c.key} className="space-y-2 rounded-xl border border-border bg-panel p-2.5">
          <div className="flex items-center gap-1">
            <span className="shrink-0 text-[12.5px] text-faint">New chapter {i + 1}</span>
            <span className="flex-1" />
            <IconButton label="Move up" disabled={i === 0} onClick={() => set((l) => moveItem(l, i, -1))}>
              <ArrowUp size={17} />
            </IconButton>
            <IconButton label="Move down" disabled={i === list.length - 1} onClick={() => set((l) => moveItem(l, i, 1))}>
              <ArrowDown size={17} />
            </IconButton>
            <IconButton label={`Remove ${c.title || 'chapter'}`} onClick={() => set((l) => removeItem(l, i))}>
              <Trash2 size={17} />
            </IconButton>
          </div>
          <Input aria-label="Chapter title" placeholder="Title" value={c.title} onChange={(e) => set((l) => patchItem(l, i, { title: e.target.value }))} />
          <Input aria-label="Act" placeholder="Act (optional)" value={c.act} onChange={(e) => set((l) => patchItem(l, i, { act: e.target.value }))} />
          <Textarea aria-label="Synopsis" rows={3} placeholder="What happens in this chapter" value={c.summary} onChange={(e) => set((l) => patchItem(l, i, { summary: e.target.value }))} />
        </div>
      ))}
      </fieldset>
      {list.length === 0 && <p className="text-[14px] text-muted">Every chapter was removed. Reject the plan, or try again.</p>}
      {conflict && (
        <div className="space-y-2 rounded-xl border border-danger-border bg-danger-bg p-2.5">
          <p className="text-[13.5px] text-danger-text">{conflict.message}</p>
          {conflict.canForce && (
            <Button variant="danger" className="w-full" disabled={anyApplying} onClick={() => void accept(proposal.id, true)}>
              Replace anyway
            </Button>
          )}
        </div>
      )}
      <div className="grid grid-cols-2 gap-2">
        <Button variant="primary" className="col-span-2" disabled={anyApplying || list.length === 0} onClick={() => void accept(proposal.id)}>
          {applying && <Spinner />} Add these chapters
        </Button>
        <Button disabled={anyApplying} onClick={() => void reject(proposal.id)}>
          Reject
        </Button>
        <TryAgain proposal={proposal} />
      </div>
    </CardShell>
  )
}

// ---------------------------------------------------------------------------------------------
// Plan scenes
// ---------------------------------------------------------------------------------------------

function SceneCard({
  scene,
  index,
  total,
  bible,
  set
}: {
  scene: GuidedPlannedScene
  index: number
  total: number
  bible: readonly BibleEntry[]
  set: (fn: (l: GuidedPlannedScene[]) => GuidedPlannedScene[]) => void
}) {
  const addCharacter = useGuided((s) => s.addCharacter)
  const people = characterOptions(bible)
  const nameOf = (id: string): string => bible.find((e) => e.id === id)?.name ?? id
  const missing = missingNames(scene)
  const patch = (p: Partial<GuidedPlannedScene>): void => set((l) => patchItem(l, index, p))
  // A point of view that is not a character (or is gone) still shows, so it is not changed by accident.
  const povKnown = scene.pov === null || people.some((p) => p.id === scene.pov)
  const present = [...new Map([...people, ...scene.present.map((id) => ({ id, name: nameOf(id) }))].map((p) => [p.id, p])).values()]

  return (
    <div className="space-y-2 rounded-xl border border-border bg-panel p-2.5">
      <div className="flex items-center gap-1">
        <span className="shrink-0 text-[12.5px] text-faint">Scene {index + 1}</span>
        <span className="flex-1" />
        <IconButton label="Move up" disabled={index === 0} onClick={() => set((l) => moveItem(l, index, -1))}>
          <ArrowUp size={17} />
        </IconButton>
        <IconButton label="Move down" disabled={index === total - 1} onClick={() => set((l) => moveItem(l, index, 1))}>
          <ArrowDown size={17} />
        </IconButton>
        <IconButton label={`Remove ${scene.title || 'scene'}`} onClick={() => set((l) => removeItem(l, index))}>
          <Trash2 size={17} />
        </IconButton>
      </div>
      <Input aria-label="Scene title" placeholder="Title" value={scene.title} onChange={(e) => patch({ title: e.target.value })} />
      <Textarea aria-label="Beats" rows={4} placeholder="What happens in this scene" value={scene.beats} onChange={(e) => patch({ beats: e.target.value })} />
      <div className="space-y-1">
        <div className="text-[12.5px] text-faint">Point of view</div>
        <Select aria-label="Point of view" value={scene.pov ?? ''} onChange={(e) => patch({ pov: e.target.value || null })}>
          <option value="">None chosen</option>
          {!povKnown && scene.pov && <option value={scene.pov}>{nameOf(scene.pov)}</option>}
          {people.map((p) => (
            <option key={p.id} value={p.id}>
              {p.name}
            </option>
          ))}
        </Select>
      </div>
      {present.length > 0 && (
        <div className="space-y-1">
          <div className="text-[12.5px] text-faint">Who is present</div>
          <PresentChips people={present} present={scene.present} onToggle={(id) => patch({ present: togglePresent(scene.present, id) })} />
        </div>
      )}
      {missing.length > 0 && (
        <div className="space-y-1">
          <div className="text-[12.5px] text-warn">Not in the story bible: {missing.join(', ')}</div>
          <div className="flex flex-wrap gap-1.5">
            {missing.map((name) => (
              <button key={name} type="button" className="inline-flex h-9 items-center gap-1 rounded-full border border-dashed border-border-strong px-3 text-[13px] text-link active:bg-hover" onClick={() => addCharacter(name)}>
                <Plus size={13} /> Add character {name}
              </button>
            ))}
          </div>
        </div>
      )}
      {scene.targetWords !== null && <div className="text-[12.5px] text-faint">Target length: {scene.targetWords.toLocaleString('en-US')} words (follows the story size when you accept)</div>}
    </div>
  )
}

export const ScenesProposalCard = memo(function ScenesProposalCard({ proposal, info }: { proposal: GuidedScenesProposal; info: ChapterInfo }) {
  const bible = useProject((s) => s.state?.bible ?? [])
  const outline = useProject((s) => s.state?.outline)
  const edit = useGuidedPlan((s) => s.edits[proposal.id])
  const conflict = useGuidedPlan((s) => s.conflicts[proposal.id])
  const editScenes = useGuidedPlan((s) => s.editScenes)
  const accept = useGuidedPlan((s) => s.accept)
  const reject = useGuidedPlan((s) => s.reject)
  const start = useGuidedPlan((s) => s.start)
  const busy = useGuidedPlan(planBusy)
  const anyApplying = useGuidedPlan((s) => s.applying !== null)
  const applying = useApplying(proposal.id)
  const list: GuidedPlannedScene[] = edit?.kind === 'scenes' ? edit.scenes : proposal.scenes
  const set = (fn: (l: GuidedPlannedScene[]) => GuidedPlannedScene[]): void => editScenes(proposal.id, fn)
  const notes = outline ? sceneListNotes(proposal, outline) : { replaces: null, changed: false, stale: null }
  const written = info.state === 'written'
  const folder = useGuided((s) => s.folder)
  const sceneRanges = useGuidedPlan((s) => s.sceneRanges)

  return (
    <CardShell title={`Planned scenes (${list.length})`} note={notes.replaces ?? undefined}>
      <Warnings list={proposal.warnings} />
      {notes.changed && <p className="text-[12.5px] text-warn-text">The chapter changed after this list was made.</p>}
      {notes.stale && (
        <div className="space-y-2">
          <p className="text-[12.5px] text-warn-text">{notes.stale}</p>
          <Button
            disabled={busy || !folder}
            onClick={() => folder && void start(scenesRetryRequest(folder, proposal, sceneRanges, list.length))}
          >
            Plan again
          </Button>
        </div>
      )}
      {written && <p className="text-[13px] text-danger-text">{writtenNote(info)}</p>}
      {/* No typing while Accept is on its way: what is typed then would be dropped with the card. */}
      <fieldset disabled={applying} className="m-0 min-w-0 space-y-3 border-0 p-0">
        {list.map((s, i) => (
          <SceneCard key={s.key} scene={s} index={i} total={list.length} bible={bible} set={set} />
        ))}
      </fieldset>
      {list.length === 0 && <p className="text-[14px] text-muted">Every scene was removed. Reject the list, or try again.</p>}
      {conflict && (
        <div className="space-y-2 rounded-xl border border-danger-border bg-danger-bg p-2.5">
          <p className="text-[13.5px] text-danger-text">{conflict.message}</p>
          {conflict.canForce && (
            <Button variant="danger" className="w-full" disabled={anyApplying} onClick={() => void accept(proposal.id, true)}>
              Replace anyway
            </Button>
          )}
        </div>
      )}
      <div className="grid grid-cols-2 gap-2">
        <Button variant="primary" className="col-span-2" disabled={anyApplying || list.length === 0 || written} onClick={() => void accept(proposal.id)}>
          {applying && <Spinner />} Accept
        </Button>
        <Button disabled={anyApplying} onClick={() => void reject(proposal.id)}>
          Reject
        </Button>
        <TryAgain proposal={proposal} />
      </div>
    </CardShell>
  )
})

// ---------------------------------------------------------------------------------------------
// Redo one chapter
// ---------------------------------------------------------------------------------------------

function Compare({ label, now, next }: { label: string; now: string; next: string }) {
  return (
    <div className="space-y-0.5">
      <div className="text-[12.5px] text-faint">{label}</div>
      {now !== next && now.trim() !== '' && <p className="text-[13.5px] whitespace-pre-wrap text-muted line-through decoration-faint">{now}</p>}
      <p className="text-[14px] whitespace-pre-wrap">{next || <span className="text-faint">Empty</span>}</p>
    </div>
  )
}

export const RedoCard = memo(function RedoCard({ proposal, info }: { proposal: GuidedRedoProposal; info: ChapterInfo }) {
  const accept = useGuidedPlan((s) => s.accept)
  const reject = useGuidedPlan((s) => s.reject)
  const conflict = useGuidedPlan((s) => s.conflicts[proposal.id])
  const anyApplying = useGuidedPlan((s) => s.applying !== null)
  const applying = useApplying(proposal.id)
  const now = info.chapter

  return (
    <CardShell title="New version of this chapter">
      <Warnings list={proposal.warnings} />
      <Compare label="Title" now={now.title} next={proposal.chapter.title} />
      <Compare label="Act" now={now.act} next={proposal.chapter.act} />
      <Compare label="Synopsis" now={now.summary} next={proposal.chapter.summary} />
      {conflict && <p className="text-[13.5px] text-danger-text">{conflict.message}</p>}
      <div className="grid grid-cols-2 gap-2">
        <Button variant="primary" className="col-span-2" disabled={anyApplying || info.state === 'written'} onClick={() => void accept(proposal.id)}>
          {applying && <Spinner />} Use this
        </Button>
        <Button disabled={anyApplying} onClick={() => void reject(proposal.id)}>
          Reject
        </Button>
        <TryAgain proposal={proposal} />
      </div>
    </CardShell>
  )
})
