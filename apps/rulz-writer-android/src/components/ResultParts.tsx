import { Copy, Trash2 } from 'lucide-react'
import { useMemo, useState, type ReactNode } from 'react'
import type { WritingJob } from '@shared/phone'
import { findScene } from '@shared/novelOutline'
import type { AcceptEnv } from '../lib/accept'
import { isDirty } from '../lib/autosave'
import { stampOf } from '../lib/capture'
import { copyText } from '../lib/clipboard'
import { cn } from '../lib/format'
import { scenePath, stickyOps } from '../lib/outlineOps'
import { breakChange, type Split } from '../lib/partial'
import { trimContext, wordDiff } from '../lib/wordDiff'
import { useScene } from '../stores/editor'
import { useJobs } from '../stores/jobs'
import { useProject } from '../stores/project'
import { keptFor, pickComputer, pickKey, useResultPicks, type KeptText } from '../stores/resultPicks'
import { DiffText } from './DiffText'
import { Button } from './ui'

// Choosing the good parts of an AI result, and the texts typed over results that are gone.

/** The scene a job was written for, when its project is open and it is still in the outline. */
function sceneOf(job: Pick<WritingJob, 'folder' | 'request'>) {
  const project = useProject.getState().state
  return project && project.folder === job.folder && job.request.sceneId ? findScene(project.outline, job.request.sceneId)?.scene : undefined
}

/** Accepting (lib/accept.ts) with the app's stores, read at the moment they are asked. */
export const acceptEnv: AcceptEnv = {
  job: (id) => useJobs.getState().jobs[id],
  memo: (id) => useJobs.getState().memos[id] ?? null,
  pick: (id, alt) => useResultPicks.getState().picks[pickKey(pickComputer(), id, alt)],
  buffer: () => {
    const b = useScene.getState().buffer
    return b && { folder: b.folder, path: b.path, text: b.text, baseHash: b.baseHash, dirty: isDirty(b) }
  },
  scenePath: (job) => {
    const scene = sceneOf(job)
    return scene ? scenePath(scene) : null
  },
  // The buffer is the text the result was written for, so it is saved on the base it already has.
  applyText: (text) => useScene.getState().applyText(text),
  keepSticky: async (job, ids) => {
    // (Not when another project was opened while the scene was being saved.)
    const project = useProject.getState().state
    if (!project || project.folder !== job.folder || !job.request.sceneId) return
    const ops = stickyOps(project.outline, job.request.sceneId, ids)
    if (ops) await useProject.getState().patchOutline(ops)
  },
  accepted: (id, alt, typed) => useResultPicks.getState().accepted(id, alt, typed),
  dismiss: (id) => useJobs.getState().dismiss(id)
}

/** What the scene of a job is called now, for the texts kept from it. */
export function placeOf(job: WritingJob): { projectId?: string; sceneTitle?: string } {
  const project = useProject.getState().state
  if (!project || project.folder !== job.folder) return {}
  return { projectId: project.project.id, sceneTitle: sceneOf(job)?.title }
}

const boxClass = 'mt-0.5 size-5 shrink-0 accent-accent'

function Tick({ checked, disabled, onChange, children }: { checked: boolean; disabled: boolean; onChange: () => void; children: ReactNode }) {
  return (
    <label className={cn('flex min-h-11 items-start gap-3 rounded-lg border px-3 py-2.5 active:bg-hover', checked ? 'border-border-strong bg-panel-2 text-body' : 'border-border text-faint')}>
      <input type="checkbox" className={boxClass} checked={checked} disabled={disabled} onChange={onChange} />
      <span className="min-w-0 flex-1 break-words whitespace-pre-wrap">{children}</span>
    </label>
  )
}

/** A change in a passage, with what it takes out and puts in. */
function Change({ before, after }: { before: string; after: string }) {
  const parts = useMemo(() => wordDiff(before.trim(), after.trim()), [before, after])
  const breaks = breakChange(before, after)
  return (
    <>
      <DiffText parts={parts} />
      {breaks && <span className="mt-1 block text-[12px] text-muted">{breaks}</span>}
    </>
  )
}

/** The parts of a result, each with a tick. */
export function PartsList({ split, ticks, disabled, onChange }: { split: Split; ticks: boolean[]; disabled: boolean; onChange: (ticks: boolean[]) => void }) {
  const toggle = (i: number): void => onChange(ticks.map((t, j) => (j === i ? !t : t)))
  const count = ticks.filter(Boolean).length
  const all = count === ticks.length
  const context = split.kind === 'sentences' ? trimContext(split.stretches.map((s) => ({ kind: 'same', text: s.old.trim() })), 80) : []
  const what = split.kind === 'paragraphs' ? 'paragraphs' : 'changes'
  return (
    <div className="space-y-2">
      <div className="flex items-center gap-2">
        <p className="min-w-0 flex-1 text-[13px] text-muted">
          {count} of {ticks.length} {what} ticked
        </p>
        <Button size="sm" variant="ghost" className="h-11" disabled={disabled} onClick={() => onChange(ticks.map(() => !all))}>
          {all ? 'Untick all' : 'Tick all'}
        </Button>
      </div>
      <div role="group" aria-label={split.kind === 'paragraphs' ? 'Paragraphs to keep' : 'Changes to keep'} className="space-y-1.5 text-[14px] leading-relaxed">
        {split.kind === 'paragraphs'
          ? split.paragraphs.map((p, i) => (
              <Tick key={i} checked={ticks[i]} disabled={disabled} onChange={() => toggle(i)}>
                {p.text}
              </Tick>
            ))
          : split.stretches.map((s, i) =>
              s.part === null ? (
                <p key={i} className="px-3 text-[13px] break-words whitespace-pre-wrap text-faint">
                  {context[i].text}
                </p>
              ) : (
                <Tick key={i} checked={ticks[s.part]} disabled={disabled} onChange={() => toggle(s.part!)}>
                  <Change before={s.old} after={s.new} />
                </Tick>
              )
            )}
      </div>
      <p className="text-[12.5px] text-faint">{split.kind === 'paragraphs' ? 'What you leave out is dropped with this result.' : 'Where you take a tick away, your own text stays. The new text there is dropped with this result.'}</p>
    </div>
  )
}

/** A question in the card, before text typed by hand is lost. */
export function AskFirst({ question, no, yes, onNo, onYes }: { question: string; no: string; yes: string; onNo: () => void; onYes: () => void }) {
  return (
    <div role="group" aria-label={question} className="space-y-2">
      <p className="text-[13.5px] text-muted">{question}</p>
      <div className="flex flex-wrap justify-end gap-2">
        <Button onClick={onNo}>{no}</Button>
        <Button variant="danger" onClick={onYes}>
          {yes}
        </Button>
      </div>
    </div>
  )
}

/** The kept texts of the open project (also without the computer). */
export function useKeptTexts(): KeptText[] {
  const kept = useResultPicks((s) => s.kept)
  const folder = useProject((s) => s.state?.folder)
  const projectId = useProject((s) => s.state?.project.id)
  return useMemo(() => keptFor(kept, pickComputer(), folder, projectId), [kept, folder, projectId])
}

function KeptCard({ kept }: { kept: KeptText }) {
  const [asking, setAsking] = useState(false)
  const outline = useProject((s) => s.state?.outline)
  const title = kept.sceneTitle || (outline && kept.sceneId && findScene(outline, kept.sceneId)?.scene.title) || 'A scene'
  return (
    <li className="space-y-2 rounded-2xl border border-border bg-panel p-3.5">
      <div>
        <p className="text-[14px] font-medium break-words">{title}</p>
        <p className="text-[12px] text-faint">
          {kept.label} · written {stampOf(kept.at)}
        </p>
      </div>
      <div className="max-h-72 overflow-y-auto rounded-lg bg-panel-2 p-2.5 text-[14px] leading-relaxed break-words whitespace-pre-wrap text-body">{kept.text}</div>
      {asking ? (
        <AskFirst question="Delete this text? It is kept nowhere else." no="Keep it" yes="Delete" onNo={() => setAsking(false)} onYes={() => useResultPicks.getState().deleteKept(kept.id)} />
      ) : (
        <div className="flex flex-wrap justify-end gap-2">
          <Button variant="ghost" onClick={() => setAsking(true)}>
            <Trash2 size={15} /> Delete
          </Button>
          <Button onClick={() => copyText(kept.text)}>
            <Copy size={15} /> Copy
          </Button>
        </div>
      )}
    </li>
  )
}

/** "Your kept text": what the owner typed over results that are gone. Nothing shows when there is none. */
export function KeptTexts({ list }: { list: KeptText[] }) {
  if (list.length === 0) return null
  return (
    <section aria-label="Your kept text" className="space-y-2">
      <div>
        <h3 className="text-[14px] font-medium">Your kept text</h3>
        <p className="text-[12.5px] text-faint">What you typed for AI results that are gone. Copy what you still need.</p>
      </div>
      <ul className="space-y-2">
        {list.map((k) => (
          <KeptCard key={k.id} kept={k} />
        ))}
      </ul>
    </section>
  )
}
