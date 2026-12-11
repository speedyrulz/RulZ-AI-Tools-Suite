import { useEffect, useState } from 'react'
import { GUIDED_PHONE_UPDATE_MESSAGE } from '@shared/guided'
import { planAllRangeLine, planAllRequest, planChaptersRequest, planCountFromText, planScenesFromFields, planScenesRequest, redoRequest } from '../../lib/guidedPlan'
import { useGuided } from '../../stores/guided'
import { planBusy, useGuidedPlan } from '../../stores/guidedPlan'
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
  const counted = ask?.kind === 'chapters' || (ask?.kind === 'scenes' && !rangeMode)
  const typed = counted ? planCountFromText(ask?.kind === 'chapters' ? 'chapters' : 'scenesPerChapter', text) : null
  const rangeRequest = ask?.kind === 'scenes' && rangeMode && folder ? planScenesFromFields(folder, ask.chapterId, ask.from ?? '', ask.to ?? '', ask.note) : null
  const problem = typed && 'problem' in typed ? typed.problem : rangeRequest && 'problem' in rangeRequest ? rangeRequest.problem : null

  const submit = async (): Promise<void> => {
    if (!ask || !folder || problem) return
    const req =
      ask.kind === 'chapters'
        ? planChaptersRequest(folder, typed && 'count' in typed ? typed.count : ask.count, ask.note)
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
    setAsk(null)
    await start(req)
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
          <Button variant="primary" disabled={busy || needNote || !folder || problem !== null} onClick={() => void submit()}>
            Ask the AI
          </Button>
        </>
      }
    >
      <div className="space-y-4 px-4 pb-4">
        {ask && (ask.kind === 'chapters' || (ask.kind === 'scenes' && !rangeMode)) && (
          <Field label={ask.kind === 'chapters' ? 'How many chapters' : 'How many scenes'} hint="Starts at your story size. Changing it here is for this run only.">
            <Input type="text" inputMode="numeric" value={text} onChange={(e) => setText(e.target.value)} />
            {problem && <p className="text-[12.5px] text-warn">{problem}</p>}
            {ask.kind === 'scenes' && !sceneRanges && <p className="text-[12px] text-faint">{GUIDED_PHONE_UPDATE_MESSAGE}</p>}
          </Field>
        )}
        {ask && ask.kind === 'scenes' && rangeMode && (
          <Field label="How many scenes" hint="From and To start at this chapter’s range. Changing them here is for this run only. One number means exactly that many.">
            <div className="flex items-center gap-2">
              <label className="text-[12.5px] text-faint" htmlFor="plan-scenes-from">
                From
              </label>
              <Input id="plan-scenes-from" className="w-20 text-right" type="text" inputMode="numeric" value={ask.from ?? ''} onChange={(e) => setAsk({ ...ask, from: e.target.value })} />
              <label className="text-[12.5px] text-faint" htmlFor="plan-scenes-to">
                To
              </label>
              <Input id="plan-scenes-to" className="w-20 text-right" type="text" inputMode="numeric" value={ask.to ?? ''} onChange={(e) => setAsk({ ...ask, to: e.target.value })} />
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
            <Textarea rows={3} value={ask.note} onChange={(e) => setAsk({ ...ask, note: e.target.value })} />
          </Field>
        )}
      </div>
    </Sheet>
  )
}
