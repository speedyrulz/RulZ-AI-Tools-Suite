import { useEffect, useRef, useState } from 'react'
import { GUIDED_PHONE_UPDATE_MESSAGE, guidedSizeProblem } from '@shared/guided'
import { actGuideOf, matchActCounts } from '@shared/guidedPlan'
import {
  chaptersPlanView,
  startedIds,
  planAllRangeLine,
  planAllRequest,
  planChaptersRequest,
  planCountFromText,
  planDefaults,
  planFix,
  planScenesFromFields,
  planScenesRequest,
  redoRequest
} from '../../lib/guidedPlan'
import { useGuided } from '../../stores/guided'
import { planBusy, useGuidedPlan } from '../../stores/guidedPlan'
import { useGuidedScene } from '../../stores/guidedScene'
import { useProject } from '../../stores/project'
import { Button, Field, Input, Sheet, Textarea } from '../ui'

/**
 * What the Plan sheet is asking for. `count` starts at the story size; changing it is for this one run only. A scenes
 * ask with `from` and `to` (a computer with scene ranges) plans with that range instead of a count.
 */
export type PlanAsk =
  | { kind: 'chapters'; count: number; note: string }
  | { kind: 'scenes'; chapterId: string; chapterTitle: string; count: number; from?: string; to?: string; note: string }
  | { kind: 'all'; remaining: number; note: string }
  | { kind: 'redo'; chapterId: string; chapterTitle: string; note: string }

/** The sheet for Plan chapters, Plan scenes, Plan all remaining and Redo with a note. */
export function PlanSheet({ ask, setAsk }: { ask: PlanAsk | null; setAsk: (ask: PlanAsk | null) => void }) {
  const folder = useGuided((s) => s.folder)
  const story = useGuided((s) => s.story)
  const busy = useGuidedPlan(planBusy)
  const start = useGuidedPlan((s) => s.start)
  const sceneRanges = useGuidedPlan((s) => s.sceneRanges)
  // 0.59.0: with an act guide, Plan chapters plans inside the acts.
  const actsCanon = useGuidedPlan((s) => s.actsCanon)
  const damaged = useGuidedPlan((s) => s.damaged)
  const plan = useGuidedPlan((s) => s.plan)
  const saveActGuide = useGuidedPlan((s) => s.saveActGuide)
  const saveSettings = useGuided((s) => s.saveSettings)
  const outline = useProject((s) => s.state?.outline ?? null)
  const words = useProject((s) => s.state?.words ?? null)
  const sceneList = useGuidedScene((s) => s.list)
  const [fixing, setFixing] = useState(false)
  const [sending, setSending] = useState(false)
  const latestAsk = useRef(ask)
  latestAsk.current = ask
  const guide = ask?.kind === 'chapters' && actsCanon && !damaged ? actGuideOf(plan) : null
  const view = guide && outline && words ? chaptersPlanView(guide, outline, words, planDefaults(story).chapters, startedIds(sceneList)) : null
  const authorView = view?.kind === 'author' ? view : null
  const fix = view ? planFix(view) : null
  const fixProblem = fix?.kind === 'sum' ? guidedSizeProblem('chapters', fix.sum) : null
  const applyFix = async (): Promise<void> => {
    if (!fix || !guide || !outline || !words) return
    setFixing(true)
    try {
      if (fix.kind === 'sum') await saveSettings({ chapters: fix.sum })
      else await saveActGuide(guide, matchActCounts(guide, outline, words, startedIds(sceneList)))
    } finally {
      setFixing(false)
    }
  }
  const title =
    ask?.kind === 'chapters'
      ? 'Plan chapters'
      : ask?.kind === 'scenes'
        ? `Plan scenes for “${ask.chapterTitle}”`
        : ask?.kind === 'all'
          ? 'Plan all remaining'
          : ask?.kind === 'redo'
            ? `Redo “${ask.chapterTitle}”`
            : ''
  const needNote = ask?.kind === 'redo' && ask.note.trim() === ''
  // The count is free text while typing; a number out of range is refused with its sentence (never clamped).
  const [text, setText] = useState('')
  const askKey = ask === null ? null : `${ask.kind}:${'chapterId' in ask ? ask.chapterId : ''}`
  useEffect(() => {
    if (ask && 'count' in ask) setText(String(ask.count))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [askKey])
  const rangeMode = ask?.kind === 'scenes' && sceneRanges && ask.from !== undefined
  const counted = (ask?.kind === 'chapters' && !authorView) || (ask?.kind === 'scenes' && !rangeMode)
  const typed = counted ? planCountFromText(ask?.kind === 'chapters' ? 'chapters' : 'scenesPerChapter', text) : null
  const rangeRequest = ask?.kind === 'scenes' && rangeMode && folder ? planScenesFromFields(folder, ask.chapterId, ask.from ?? '', ask.to ?? '', ask.note) : null
  const problem = typed && 'problem' in typed ? typed.problem : rangeRequest && 'problem' in rangeRequest ? rangeRequest.problem : null

  const blocked = authorView?.problem != null

  const submit = async (): Promise<void> => {
    if (!ask || !folder || problem || blocked) return
    const req =
      ask.kind === 'chapters'
        ? planChaptersRequest(folder, authorView ? authorView.total : typed && 'count' in typed ? typed.count : ask.count, ask.note)
        : ask.kind === 'scenes'
          ? rangeMode
            ? rangeRequest && !('problem' in rangeRequest)
              ? rangeRequest
              : null
            : planScenesRequest(folder, ask.chapterId, typed && 'count' in typed ? typed.count : ask.count, ask.note)
          : ask.kind === 'all'
            ? planAllRequest(folder, ask.note)
            : redoRequest(folder, ask.chapterId, ask.note)
    if (!req) return
    // A refusal (busy, no connection) keeps the sheet and the note. The author may have cancelled, or opened another ask,
    // while the answer was on its way: only the ask that was sent is closed.
    setSending(true)
    const job = await start(req)
    setSending(false)
    if (job && latestAsk.current === ask) setAsk(null)
  }

  return (
    <Sheet
      open={ask !== null}
      onOpenChange={(o) => !o && setAsk(null)}
      title={title}
      description={ask?.kind === 'all' ? `Plans ${ask.remaining} chapter${ask.remaining === 1 ? '' : 's'}, one at a time. Each scene list waits for your Accept.` : 'The result waits for your approval. Nothing changes until you accept it.'}
      footer={
        <>
          <Button onClick={() => setAsk(null)}>Cancel</Button>
          <Button variant="primary" disabled={busy || sending || needNote || !folder || problem !== null || blocked} onClick={() => void submit()}>
            Ask the AI
          </Button>
        </>
      }
    >
      <div className="space-y-4 px-4 pb-4">
        {ask && ((ask.kind === 'chapters' && !authorView) || (ask.kind === 'scenes' && !rangeMode)) && (
          <Field label={ask.kind === 'chapters' ? 'How many chapters' : 'How many scenes'} hint="Starts at your story size. Changing it here is for this run only.">
            <Input type="text" inputMode="numeric" value={text} disabled={sending} onChange={(e) => setText(e.target.value)} />
            {problem && <p className="text-[12.5px] text-warn">{problem}</p>}
            {ask.kind === 'scenes' && !sceneRanges && <p className="text-[12px] text-faint">{GUIDED_PHONE_UPDATE_MESSAGE}</p>}
            {view?.kind === 'model' && <p className="text-[12px] text-faint">{`The model splits them over the story's ${view.acts} act${view.acts === 1 ? '' : 's'}.`}</p>}
          </Field>
        )}
        {authorView && (
          <Field label="Chapters per act" hint="Each act's count minus the chapters it already has. Change the counts in the Act guide.">
            <div className="space-y-1 rounded-xl border border-border bg-panel-2 p-2.5">
              {authorView.rows.map((r) => (
                <div key={r.id} className="flex items-center gap-2 text-[14px]">
                  <span className="min-w-0 flex-1 truncate">{r.name}</span>
                  <span className="shrink-0 text-faint">{`${r.remaining} to plan (${r.have} of ${r.count})`}</span>
                </div>
              ))}
              <div className="flex items-center gap-2 border-t border-border pt-1 text-[14px] font-medium">
                <span className="min-w-0 flex-1">Total</span>
                <span className="shrink-0">{authorView.total}</span>
              </div>
            </div>
            {authorView.problem && (
              <div className="space-y-2">
                <p className="text-[12.5px] text-warn">{authorView.problem.message}</p>
                {fix && (
                  <Button disabled={fixing || fixProblem !== null} onClick={() => void applyFix()}>
                    {fix.label}
                  </Button>
                )}
                {fixProblem && <p className="text-[12.5px] text-warn">{fixProblem}</p>}
              </div>
            )}
          </Field>
        )}
        {ask && ask.kind === 'scenes' && rangeMode && (
          <Field label="How many scenes" hint="From and To start at this chapter’s range. Changing them here is for this run only. One number means exactly that many.">
            <div className="flex items-center gap-2">
              <label className="text-[12.5px] text-faint" htmlFor="plan-scenes-from">
                From
              </label>
              <Input id="plan-scenes-from" className="w-20 text-right" type="text" inputMode="numeric" value={ask.from ?? ''} disabled={sending} onChange={(e) => setAsk({ ...ask, from: e.target.value })} />
              <label className="text-[12.5px] text-faint" htmlFor="plan-scenes-to">
                To
              </label>
              <Input id="plan-scenes-to" className="w-20 text-right" type="text" inputMode="numeric" value={ask.to ?? ''} disabled={sending} onChange={(e) => setAsk({ ...ask, to: e.target.value })} />
            </div>
            {problem && <p className="text-[12.5px] text-warn">{problem}</p>}
            <p className="text-[12px] text-faint">To keep a range for this chapter, set it in the chapter’s menu.</p>
          </Field>
        )}
        {ask?.kind === 'all' && sceneRanges && <p className="text-[12.5px] text-faint">{planAllRangeLine(story)}</p>}
        {ask && (
          <Field
            label="Note"
            hint={ask.kind === 'redo' ? 'Required. Say what to change, for example “make it darker”.' : 'Optional. Say what you want, for example “end on a cliffhanger”.'}
          >
            <Textarea rows={3} value={ask.note} disabled={sending} onChange={(e) => setAsk({ ...ask, note: e.target.value })} />
          </Field>
        )}
      </div>
    </Sheet>
  )
}
