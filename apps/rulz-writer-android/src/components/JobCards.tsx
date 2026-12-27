import { Check, Copy, Pencil, RotateCcw, Square, X } from 'lucide-react'
import { useMemo, useState, type ReactNode } from 'react'
import { toast } from 'sonner'
import type { WritingJob } from '@shared/phone'
import { acceptResult, checkNow, emptyReason, originalFor, pickAlt, STALE_MESSAGE } from '../lib/accept'
import { copyText } from '../lib/clipboard'
import { cn } from '../lib/format'
import { isRunning, jobLine } from '../lib/jobs'
import { proposalOps, resolveSceneRefs } from '../lib/outlineOps'
import { choose, partsOf } from '../lib/partial'
import { actionOf, retryBlock, retryJob, retryNeed, takesNote, type Passage, type RetryEnv } from '../lib/retry'
import { onlyAdditions, trimContext, wordDiff } from '../lib/wordDiff'
import { sceneText } from '../stores/actions'
import { useScene } from '../stores/editor'
import { anyJobRunning, useJobs, useProjectJobs } from '../stores/jobs'
import { useLink } from '../stores/link'
import { useProject } from '../stores/project'
import { link } from '../lib/remote'
import { useSavedNotes } from '../stores/savedNotes'
import { retryKey } from '../lib/savedNotes'
import { pickComputer, pickKey, typedText, useResultPicks } from '../stores/resultPicks'
import { useUi } from '../stores/ui'
import { NoteChips } from './NoteChips'
import { acceptEnv, AskFirst, KeptTexts, PartsList, placeOf, useKeptTexts } from './ResultParts'
import { Badge, Button, Field, Sheet, Spinner, Textarea } from './ui'

/** Actions whose results are handled in the Writing sheet (state, checks and interviews have their own pages). */
const SHEET_ACTIONS = ['continue', 'rewrite', 'expand', 'condense', 'dialogue', 'draftScene', 'summarizeScene', 'summarizeChapter', 'outlineChapters', 'outlineScenes']

export function inSheet(job: WritingJob): boolean {
  return SHEET_ACTIONS.includes(job.request.action)
}

/** What a stopped job left. */
function stoppedLine(job: WritingJob): string {
  const written = job.result?.kind === 'prose' ? job.result.alts.length : 0
  if (written > 0 && job.of > 1) return `Stopped with ${written} of ${job.of} written. The last one may end early.`
  return 'Stopped before it was finished, so the end may be missing.'
}

/**
 * The frame of a job card: its title line with Stop while it runs, and what to show while it runs or failed.
 * `hasResult`: the children show its result and how to get rid of it, so there is no Close.
 */
export function JobShell({ job, hasResult = false, children, footer }: { job: WritingJob; hasResult?: boolean; children?: ReactNode; footer?: ReactNode }) {
  const abort = useJobs((s) => s.abort)
  const dismiss = useJobs((s) => s.dismiss)
  const running = isRunning(job)
  return (
    <section data-job={job.id} className="space-y-3 rounded-2xl border border-border bg-panel p-3.5">
      <div className="flex items-center gap-2">
        {running && <Spinner className="text-accent" />}
        <div className="min-w-0 flex-1 text-[14px] font-medium">{jobLine(job)}</div>
        {running ? (
          <Button size="sm" onClick={() => void abort(job.id)}>
            <Square size={13} /> Stop
          </Button>
        ) : (
          job.status !== 'done' && !hasResult && (
            <Button size="sm" variant="ghost" onClick={() => void dismiss(job.id)}>
              <X size={15} /> Close
            </Button>
          )
        )}
      </div>
      {running && job.progress !== null && job.status === 'waiting' && (
        <div className="h-1.5 overflow-hidden rounded-full bg-track">
          <div className="h-full bg-accent transition-[width]" style={{ width: `${Math.round(job.progress * 100)}%` }} />
        </div>
      )}
      {running && job.partial && <div className="max-h-48 overflow-y-auto rounded-lg bg-panel-2 p-2.5 text-[14px] leading-relaxed whitespace-pre-wrap text-body">{job.partial}</div>}
      {job.status === 'error' && <p className="text-[14px] text-danger">{job.error ?? 'Something went wrong on the computer.'}</p>}
      {job.status === 'stopped' && <p className="text-[14px] text-muted">{hasResult ? stoppedLine(job) : 'Stopped.'}</p>}
      {job.warnings.length > 0 && !running && (
        <ul className="space-y-1 text-[12.5px] text-warn">
          {job.warnings.map((w, i) => (
            <li key={i}>{w}</li>
          ))}
        </ul>
      )}
      {children}
      {footer}
    </section>
  )
}

/** Retrying (lib/retry.ts) with the app's stores, read at the moment they are asked. */
export const retryEnv: RetryEnv = {
  job: (id) => useJobs.getState().jobs[id],
  busy: () => anyJobRunning(useJobs.getState().jobs),
  online: () => link.connected && !useProject.getState().fromCopy,
  original: (job) => {
    const memo = useJobs.getState().memos[job.id]
    // (Every choice made from the job holds the same text.)
    const pick = Object.values(useResultPicks.getState().picks).find((p) => p.computerId === pickComputer() && p.jobId === job.id)
    return originalFor(memo, pick)
  },
  buffer: () => {
    const b = useScene.getState().buffer
    return b && { folder: b.folder, path: b.path, text: b.text, baseHash: b.baseHash, readOnly: b.readOnly }
  },
  scenePath: (job) => acceptEnv.scenePath(job),
  chapterThere: (job) => {
    const project = useProject.getState().state
    return !!project && project.folder === job.folder && project.outline.chapters.some((c) => c.id === job.request.chapterId)
  },
  sceneText,
  run: (req) => useJobs.getState().run(req)
}

/** The note goes with the job: accepted, rejected or closed. */
useJobs.subscribe((now, before) => {
  if (now.removedAt === before.removedAt) return
  for (const id of Object.keys(now.removedAt)) if (now.removedAt[id] !== before.removedAt[id]) useSavedNotes.getState().dropRetry(pickComputer(), id)
})

/** Follows everything `retryBlock` and `retryNeed` look at. */
function useRetryState(job: WritingJob): void {
  useJobs((s) => anyJobRunning(s.jobs))
  useJobs((s) => s.memos[job.id])
  useLink((s) => s.state?.kind)
  useProject((s) => s.fromCopy)
  useProject((s) => s.state)
  useScene((s) => s.buffer)
}

/** The passage for a retry, chosen in the scene's text as it is now. */
function ChoosePassage({ text, selection, passage, onChoose }: { text: string; selection: boolean; passage: Passage | null; onChoose: (p: Passage) => void }) {
  const read = (el: HTMLTextAreaElement): void => {
    const { selectionStart: from, selectionEnd: to } = el
    // A tap that only drops the selection keeps the passage chosen before.
    if (!selection || to > from) onChoose({ text, from, to })
  }
  const cut = (s: string): string => (s.length > 90 ? `${s.slice(0, 44)} … ${s.slice(-44)}` : s)
  const chosen = passage && (selection ? `Chosen: “${cut(text.slice(passage.from, passage.to))}”` : passage.to === text.length ? 'At the end of the scene.' : `After “${text.slice(Math.max(0, passage.to - 40), passage.to).trim()}”`)
  return (
    <div className="space-y-1.5">
      <p className="text-[13.5px] text-warn">The scene changed since this was written. {selection ? 'Select the passage again.' : 'Tap where the new text should go.'}</p>
      <Textarea
        rows={7}
        readOnly
        aria-label={selection ? 'Scene text: select the passage' : 'Scene text: tap where to write'}
        value={text}
        onSelect={(e) => read(e.currentTarget)}
        onClick={(e) => read(e.currentTarget)}
      />
      <div className="flex items-center gap-2">
        <p className="min-w-0 flex-1 text-[12.5px] break-words text-muted">{chosen ?? (selection ? 'Nothing selected.' : 'No place chosen.')}</p>
        {!selection && (
          <Button size="sm" className="h-11" onClick={() => onChoose({ text, from: text.length, to: text.length })}>
            At the end
          </Button>
        )}
      </div>
    </div>
  )
}

function RetrySheet({ job, onClose }: { job: WritingJob; onClose: () => void }) {
  useRetryState(job)
  const key = retryKey(pickComputer(), job)
  const draft = useSavedNotes((s) => s.drafts[key])
  const note = draft ?? job.request.note
  const text = useScene((s) => s.buffer?.text ?? '')
  const setScene = useUi((s) => s.setScene)
  const [passage, setPassage] = useState<Passage | null>(null)
  const [busy, setBusy] = useState(false)
  const [problem, setProblem] = useState('')
  const need = retryNeed(retryEnv, job)
  const blocked = busy ? null : retryBlock(retryEnv, job)
  const def = actionOf(job.request)
  const withNote = takesNote(job.request)
  const chosen = passage && passage.text === text ? passage : null
  const missing = def?.needsNote && !note.trim() ? 'Write a note first.' : ''
  const incomplete = need.kind === 'elsewhere' || (need.kind === 'passage' && (!chosen || (need.selection && chosen.to <= chosen.from)))
  const change = (next: string): void => {
    setProblem('')
    useSavedNotes.getState().setDraft(key, next === job.request.note ? undefined : next)
  }
  const send = async (): Promise<void> => {
    setBusy(true)
    setProblem('')
    try {
      const done = await retryJob(retryEnv, job.id, note, chosen ?? undefined)
      if (done?.ok) {
        onClose()
        // The new card is at the top of the Writing sheet.
        setTimeout(() => document.querySelector(`[data-job="${done.id}"]`)?.scrollIntoView({ block: 'nearest' }), 50)
      } else if (done) setProblem(done.reason)
    } finally {
      setBusy(false)
    }
  }
  return (
    <Sheet
      open
      onOpenChange={(o) => !o && onClose()}
      title={`Retry: ${job.label}`}
      description="The result you have stays until you accept or reject it."
      footer={
        <>
          <Button onClick={onClose}>Cancel</Button>
          {need.kind === 'elsewhere' ? (
            <Button variant="primary" onClick={() => job.request.sceneId && setScene(job.request.sceneId)}>
              Open that scene
            </Button>
          ) : (
            <Button variant="primary" disabled={busy || !!blocked || !!missing || incomplete} onClick={() => void send()}>
              {busy ? <Spinner /> : <RotateCcw size={16} />} Retry
            </Button>
          )}
        </>
      }
    >
      <div className="space-y-3 px-4 pb-4">
        {need.kind === 'elsewhere' && <p className="text-[13.5px] text-warn">This was written for another scene.</p>}
        {need.kind === 'passage' && <ChoosePassage key={text} text={text} selection={need.selection} passage={chosen} onChoose={setPassage} />}
        {need.kind === 'draft' && <p className="text-[13.5px] text-warn">The scene changed since this was written. The draft is written for the scene as it is now.</p>}
        {need.kind === 'summary' && <p className="text-[13.5px] text-muted">It reads the scene as it is now.</p>}
        {withNote ? (
          <>
            <Field label="Note" hint={def?.needsNote ? 'Needed for this one.' : 'Optional. Tell the AI what to do differently.'}>
              <Textarea rows={3} value={note} disabled={busy} onChange={(e) => change(e.target.value)} />
            </Field>
            <NoteChips note={note} onChange={change} />
          </>
        ) : (
          <p className="text-[13.5px] text-muted">Summaries take no note. Retry writes a new one.</p>
        )}
        {(blocked || missing || problem) && (
          <p role="alert" className="text-[13.5px] text-warn">
            {blocked || problem || missing}
          </p>
        )}
      </div>
    </Sheet>
  )
}

/** The Retry button of a card, and the sheet it opens. `reason` shows under the card's other text why it is off. */
function useRetry(job: WritingJob, disabled = false): { button: ReactNode; reason: ReactNode } {
  useRetryState(job)
  const [open, setOpen] = useState(false)
  const blocked = retryBlock(retryEnv, job)
  return {
    button: (
      <>
        <Button className="px-2.5" disabled={disabled || !!blocked} onClick={() => setOpen(true)}>
          <RotateCcw size={15} /> Retry
        </Button>
        {open && <RetrySheet job={job} onClose={() => setOpen(false)} />}
      </>
    ),
    reason: blocked && <p className="text-[12.5px] text-faint">{blocked}</p>
  }
}

/** Retry for a card without a result (failed, or stopped with nothing). */
function RetryRow({ job }: { job: WritingJob }) {
  const retry = useRetry(job)
  if (isRunning(job)) return null
  return (
    <>
      {retry.reason}
      <div className="flex justify-end">{retry.button}</div>
    </>
  )
}

/** A card with no result to show. */
function PlainCard({ job }: { job: WritingJob }) {
  return (
    <JobShell job={job}>
      <RetryRow job={job} />
    </JobShell>
  )
}

function DiffView({ before, after }: { before: string; after: string }) {
  const parts = useMemo(() => wordDiff(before, after), [before, after])
  const added = onlyAdditions(parts)
  const shown = useMemo(() => trimContext(parts), [parts])
  return (
    <div className="max-h-72 overflow-y-auto rounded-lg bg-panel-2 p-2.5 text-[14px] leading-relaxed whitespace-pre-wrap text-body">
      {shown.map((p, i) =>
        p.kind === 'same' ? (
          <span key={i} className={cn(added && 'text-muted')}>
            {p.text}
          </span>
        ) : p.kind === 'add' ? (
          <span key={i} className="rounded-sm bg-ok/20 text-text">
            {p.text}
          </span>
        ) : (
          <span key={i} className="rounded-sm bg-danger/15 text-danger-text line-through decoration-1">
            {p.text}
          </span>
        )
      )}
    </div>
  )
}

/** A prose result: choose an alternative and the parts of it to keep, or change it by hand, then accept or reject. */
function ProseCard({ job }: { job: WritingJob }) {
  const result = job.result?.kind === 'prose' ? job.result : null
  const picks = useResultPicks((s) => s.picks)
  const pickAt = (i: number) => picks[pickKey(pickComputer(), job.id, i)]
  // Opens on the alternative that was being changed by hand.
  const [chosen, setChosen] = useState(() => Math.max(0, result?.alts.findIndex((_, i) => pickAt(i)?.edit !== undefined) ?? 0))
  const [view, setView] = useState<'changes' | 'text' | null>(null)
  /** The alternative whose text box is open though nothing was typed in it yet. */
  const [opened, setOpened] = useState<number | null>(null)
  const [asking, setAsking] = useState<'reject' | 'parts' | null>(null)
  const [busy, setBusy] = useState(false)
  const [problem, setProblem] = useState('')
  const memo = useJobs((s) => s.memos[job.id])
  const dismiss = useJobs((s) => s.dismiss)
  const sceneId = useUi((s) => s.sceneId)
  const setScene = useUi((s) => s.setScene)
  const buffer = useScene((s) => s.buffer)
  const applying = useScene((s) => s.applying)
  const project = useProject((s) => s.state)
  const retry = useRetry(job, busy || applying)
  const index = Math.min(chosen, (result?.alts.length ?? 1) - 1)
  const alt = pickAlt(job, index)
  const pick = pickAt(index)
  const original = originalFor(memo, pick)
  const parts = useMemo(() => alt && partsOf(job.request, alt, original), [job.request, alt, original])
  const choice = useMemo(() => parts && choose(parts, pick), [parts, pick])
  if (!result || !alt || !parts || !choice) return <PlainCard job={job} />

  const other = job.request.sceneId !== null && job.request.sceneId !== sceneId
  const { split } = parts
  const editing = parts.region !== null && (choice.edited || opened === index)
  const shown = view ?? (split || editing ? 'text' : 'changes')
  // Only what stays true until the scene changes back; the rest is said when Accept is tapped.
  // Also when the sheet was closed and opened again while the scene is being saved.
  const working = busy || applying
  // (While a result is being saved the scene is that result already.)
  const check = !other && buffer && !working ? checkNow(acceptEnv, job, original) : null
  const stale = check && !check.ok && check.reason === STALE_MESSAGE ? check.reason : ''
  const empty = emptyReason(choice)
  const typedAnywhere = result.alts.some((_, i) => typedText(pickAt(i)))
  const sceneGone = !!project && job.request.sceneId !== null && acceptEnv.scenePath(job) === null
  const problemLine = sceneGone ? 'The scene this was written for is not in the project any more.' : stale || problem

  const show = (i: number): void => {
    setChosen(i)
    setAsking(null)
    setProblem('')
    setOpened(null)
  }
  const closeEdit = (): void => {
    if (original !== null) useResultPicks.getState().setEdit(job, index, original, undefined, placeOf(job))
    setOpened(null)
    setAsking(null)
    setView(null)
  }
  const type = (text: string): void => {
    setProblem('')
    // Typed back to what it was: there is nothing to keep.
    if (original !== null) useResultPicks.getState().setEdit(job, index, original, text === choice.ticked ? undefined : text, placeOf(job))
    setOpened(index)
  }
  const accept = async (): Promise<void> => {
    setBusy(true)
    setProblem('')
    try {
      const done = await acceptResult(acceptEnv, job.id, index)
      if (done?.ok) toast.success('Added to the scene.')
      else if (done) setProblem(done.reason)
    } finally {
      setBusy(false)
    }
  }

  const tab = (name: 'changes' | 'text', label: string): ReactNode => (
    <button key={name} aria-pressed={shown === name} className={cn('h-9 rounded-md px-2.5', shown === name ? 'bg-hover text-text' : 'text-muted')} onClick={() => setView(name)}>
      {label}
    </button>
  )
  const textTab = tab('text', editing ? 'Your text' : split ? 'Choose parts' : 'New text')
  const changesTab = tab('changes', 'Changes')

  return (
    <JobShell job={job} hasResult>
      {result.alts.length > 1 && (
        <div className="flex gap-1.5" role="tablist" aria-label="Alternatives">
          {result.alts.map((_, i) => (
            <button
              key={i}
              role="tab"
              aria-selected={i === index}
              aria-label={`Alternative ${i + 1}${typedText(pickAt(i)) ? ', changed by you' : ''}`}
              disabled={working}
              className={cn('inline-flex h-9 min-w-9 items-center justify-center gap-1 rounded-lg border px-3 text-[14px]', i === index ? 'border-accent bg-accent-soft text-text' : 'border-border text-muted active:bg-hover')}
              onClick={() => show(i)}
            >
              {i + 1}
              {typedText(pickAt(i)) && <Pencil size={12} aria-hidden />}
            </button>
          ))}
        </div>
      )}
      <div className="flex gap-1.5 text-[13px]">{split || editing ? [textTab, changesTab] : [changesTab, textTab]}</div>
      {shown === 'changes' && original !== null ? (
        choice.unchanged ? (
          <p className="rounded-lg bg-panel-2 p-2.5 text-[14px] text-muted">Your scene stays as it is.</p>
        ) : (
          <DiffView before={original} after={choice.text} />
        )
      ) : editing ? (
        <Textarea rows={10} aria-label="Your text" autoFocus={!choice.edited} disabled={working} value={choice.part} onChange={(e) => type(e.target.value)} />
      ) : split ? (
        <PartsList
          split={split}
          ticks={choice.ticks}
          disabled={working}
          onChange={(ticks) => {
            setProblem('')
            useResultPicks.getState().setOff(job, index, original!, ticks.flatMap((t, i) => (t ? [] : [i])), split.count, placeOf(job))
          }}
        />
      ) : (
        <div className="max-h-72 overflow-y-auto rounded-lg bg-panel-2 p-2.5 text-[14px] leading-relaxed whitespace-pre-wrap text-body">{alt.generated}</div>
      )}
      {editing && !asking && (
        <div className="flex items-center gap-2">
          <p className="min-w-0 flex-1 text-[12.5px] text-faint">Kept on this phone until you accept or reject it.{choice.ticks.includes(false) && ' Parts you left out are dropped with this result.'}</p>
          <Button size="sm" variant="ghost" className="h-11" disabled={working} onClick={() => (typedText(pick) ? setAsking('parts') : closeEdit())}>
            {split ? 'Back to the parts' : 'Stop editing'}
          </Button>
        </div>
      )}
      {result.newSticky.length > 0 && <p className="text-[12.5px] text-muted">Keeps {result.newSticky.length} more story bible {result.newSticky.length === 1 ? 'entry' : 'entries'} in view for this scene.</p>}
      {empty && !problemLine && !other && <p className="text-[13.5px] text-muted">{empty}</p>}
      {problemLine && (
        <div className="flex flex-wrap items-center gap-2">
          <p role="alert" className="min-w-40 flex-1 text-[13.5px] text-danger">
            {problemLine}
          </p>
          {choice.part.trim() && (
            <Button size="sm" className="h-11" onClick={() => copyText(choice.part)}>
              <Copy size={14} /> Copy my text
            </Button>
          )}
        </div>
      )}
      {other && !sceneGone && <p className="text-[13.5px] text-warn">This was written for another scene.</p>}
      {!asking && retry.reason}
      {asking === 'parts' ? (
        <AskFirst question={split ? 'Go back to the parts? What you typed is lost.' : 'Go back to the AI’s text? What you typed is lost.'} no="Keep my text" yes="Go back" onNo={() => setAsking(null)} onYes={closeEdit} />
      ) : asking === 'reject' ? (
        <AskFirst question="Reject this result? The text you changed by hand is lost." no="Keep it" yes="Reject" onNo={() => setAsking(null)} onYes={() => void dismiss(job.id)} />
      ) : (
        <div className="flex flex-wrap justify-end gap-1.5">
          <Button variant="ghost" className="px-2.5" disabled={working} onClick={() => (typedAnywhere ? setAsking('reject') : void dismiss(job.id))}>
            Reject
          </Button>
          {retry.button}
          {parts.region && !editing && (
            <Button
              className="px-2.5"
              disabled={working}
              onClick={() => {
                setOpened(index)
                setView('text')
              }}
            >
              <Pencil size={15} /> Edit
            </Button>
          )}
          {sceneGone ? null : other ? (
            <Button variant="primary" onClick={() => job.request.sceneId && setScene(job.request.sceneId)}>
              Open that scene
            </Button>
          ) : (
            <Button variant="primary" className="px-2.5" disabled={working || !buffer || !!stale || !!empty} onClick={() => void accept()}>
              {working ? <Spinner /> : <Check size={16} />} Accept
            </Button>
          )}
        </div>
      )}
    </JobShell>
  )
}

/** A finished summary or outline proposal. */
function ProposalCard({ job }: { job: WritingJob }) {
  const result = job.result
  const dismiss = useJobs((s) => s.dismiss)
  const state = useProject((s) => s.state)
  const [busy, setBusy] = useState(false)
  const written = result?.kind === 'summary' ? result.reply.summary : ''
  // A summary changed by hand is kept on the phone like text typed over a prose result, also when the sheet is closed.
  const typed = useResultPicks((s) => s.picks[pickKey(pickComputer(), job.id, 0)])?.edit
  const summary = typed ?? written
  const setSummary = (text: string): void => useResultPicks.getState().setEdit(job, 0, written, text === written ? undefined : text, placeOf(job))
  const [asking, setAsking] = useState(false)
  const retry = useRetry(job, busy)
  if (!result || !state || (result.kind !== 'summary' && result.kind !== 'chapters' && result.kind !== 'scenes')) return <PlainCard job={job} />

  const accept = async (): Promise<void> => {
    setBusy(true)
    try {
      const edited = result.kind === 'summary' ? { ...result, reply: { summary } } : result
      const ops = proposalOps(edited, state.bible)
      if (!ops.length) return void (await dismiss(job.id))
      if (await useProject.getState().patchOutline(ops)) {
        await dismiss(job.id)
        toast.success('Added to the outline.')
      }
    } finally {
      setBusy(false)
    }
  }

  const name = (id: string): string => state.bible.find((e) => e.id === id)?.name ?? id
  const refs = result.kind === 'scenes' ? resolveSceneRefs(state.bible, result.reply.scenes).scenes : []
  return (
    <JobShell job={job} hasResult>
      {result.kind === 'summary' && <Textarea rows={6} aria-label="Summary" value={summary} disabled={busy} onChange={(e) => setSummary(e.target.value)} />}
      {result.kind === 'chapters' && (
        <ol className="space-y-2">
          {result.reply.chapters.map((c, i) => (
            <li key={i} className="rounded-lg border border-border bg-panel-2 p-2.5 text-[14px]">
              <div className="font-medium">
                {i + 1}. {c.title} {c.act && <span className="text-[12px] font-normal text-faint">{c.act}</span>}
              </div>
              <div className="mt-0.5 text-[13px] text-muted">{c.summary}</div>
            </li>
          ))}
        </ol>
      )}
      {result.kind === 'scenes' && (
        <ol className="space-y-2">
          {result.reply.scenes.map((sc, i) => (
            <li key={i} className="rounded-lg border border-border bg-panel-2 p-2.5 text-[14px]">
              <div className="font-medium">
                {i + 1}. {sc.title}
              </div>
              <div className="mt-0.5 text-[13px] whitespace-pre-wrap text-muted">{sc.beats}</div>
              {(refs[i]?.pov || refs[i]?.present.length > 0) && (
                <div className="mt-1 text-[12px] text-faint">
                  {refs[i].pov && <>POV: {name(refs[i].pov!)}. </>}
                  {refs[i].present.length > 0 && <>Present: {refs[i].present.map(name).join(', ')}.</>}
                </div>
              )}
            </li>
          ))}
        </ol>
      )}
      {(result.kind === 'chapters' || result.kind === 'scenes') && result.unresolved.length > 0 && (
        <p className="text-[12.5px] text-warn">Not in the story bible: {result.unresolved.join(', ')}. They are left out.</p>
      )}
      {!asking && retry.reason}
      {asking ? (
        <AskFirst question="Reject this result? The text you changed by hand is lost." no="Keep it" yes="Reject" onNo={() => setAsking(false)} onYes={() => void dismiss(job.id)} />
      ) : (
        <div className="flex flex-wrap justify-end gap-2">
          <Button variant="ghost" disabled={busy} onClick={() => (typed?.trim() ? setAsking(true) : void dismiss(job.id))}>
            Reject
          </Button>
          {retry.button}
          <Button variant="primary" disabled={busy || (result.kind === 'summary' && !summary.trim())} onClick={() => void accept()}>
            {busy ? <Spinner /> : <Check size={16} />} Accept
          </Button>
        </div>
      )}
    </JobShell>
  )
}

/** Any job of the Writing sheet: running, failed or finished. One that was stopped can have a result too. */
export function JobCard({ job }: { job: WritingJob }) {
  const kind = isRunning(job) ? undefined : job.result?.kind
  if (kind === 'prose') return <ProseCard key={job.id} job={job} />
  if (kind === 'summary' || kind === 'chapters' || kind === 'scenes') return <ProposalCard key={job.id} job={job} />
  return <PlainCard key={job.id} job={job} />
}

/** The results of the Writing actions, in a sheet that opens by itself when something is started or ready. */
export function JobsSheet() {
  const open = useUi((s) => s.jobsOpen)
  const setOpen = useUi((s) => s.setJobsOpen)
  const folder = useProject((s) => s.state?.folder)
  const jobs = useProjectJobs(folder).filter(inSheet)
  const kept = useKeptTexts()
  return (
    <Sheet open={open} onOpenChange={setOpen} title="Writing" description="Results from your computer. Nothing changes in your story until you accept it.">
      <div className="space-y-3 px-4 pb-4">
        {jobs.length === 0 && kept.length === 0 && <p className="py-6 text-center text-[14px] text-faint">Nothing here. Start an action from the scene.</p>}
        {jobs.map((job) => (
          <JobCard key={job.id} job={job} />
        ))}
        <KeptTexts list={kept} />
      </div>
    </Sheet>
  )
}

/** A small badge on the editor: results waiting, a job running, or text kept from a result that is gone. */
export function JobsPill() {
  const folder = useProject((s) => s.state?.folder)
  const jobs = useProjectJobs(folder).filter(inSheet)
  const open = useUi((s) => s.jobsOpen)
  const setOpen = useUi((s) => s.setJobsOpen)
  const kept = useKeptTexts()
  if (open || jobs.length + kept.length === 0) return null
  const running = jobs.some(isRunning)
  return (
    <button className="flex w-full items-center gap-2 border-t border-border bg-panel px-4 py-2.5 text-left text-[14px] active:bg-hover" onClick={() => setOpen(true)}>
      {running ? <Spinner className="text-accent" /> : <Badge tone="accent">{jobs.length || kept.length}</Badge>}
      <span className="min-w-0 flex-1 truncate">{running ? jobLine(jobs.find(isRunning)!) : jobs.length === 0 ? 'Your kept text' : jobs.length === 1 ? 'A result is ready' : `${jobs.length} results are ready`}</span>
      <span className="text-[13px] text-link">Show</span>
    </button>
  )
}
