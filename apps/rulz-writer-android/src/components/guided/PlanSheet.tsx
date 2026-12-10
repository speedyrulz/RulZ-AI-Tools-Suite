import { useEffect, useState } from 'react'
import { GUIDED_PLAN_LIMITS } from '@shared/guided'
import { planAllRequest, planChaptersRequest, planScenesRequest, redoRequest } from '../../lib/guidedPlan'
import { useGuided } from '../../stores/guided'
import { planBusy, useGuidedPlan } from '../../stores/guidedPlan'
import { Button, Field, Input, Sheet, Textarea } from '../ui'

/** What the Plan sheet is asking for. `count` starts at the story size; changing it is for this one run only. */
export type PlanAsk =
  | { kind: 'chapters'; count: number; note: string }
  | { kind: 'scenes'; chapterId: string; chapterTitle: string; count: number; note: string }
  | { kind: 'all'; remaining: number; note: string }
  | { kind: 'redo'; chapterId: string; chapterTitle: string; note: string }

const clamp = (n: number, max: number): number => Math.max(1, Math.min(max, Math.round(n) || 1))

/** The sheet for Plan chapters, Plan scenes, Plan all remaining and Redo with a note. */
export function PlanSheet({ ask, setAsk }: { ask: PlanAsk | null; setAsk: (ask: PlanAsk | null) => void }) {
  const folder = useGuided((s) => s.folder)
  const busy = useGuidedPlan(planBusy)
  const start = useGuidedPlan((s) => s.start)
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
  // The count is free text while typing; it is clamped on blur and on Start.
  const [text, setText] = useState('')
  const askKey = ask === null ? null : `${ask.kind}:${'chapterId' in ask ? ask.chapterId : ''}`
  useEffect(() => {
    if (ask && 'count' in ask) setText(String(ask.count))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [askKey])
  const max = ask?.kind === 'scenes' ? GUIDED_PLAN_LIMITS.scenes : GUIDED_PLAN_LIMITS.chapters
  const typed = clamp(Number(text), max)

  const submit = async (): Promise<void> => {
    if (!ask || !folder) return
    const req =
      ask.kind === 'chapters'
        ? planChaptersRequest(folder, typed, ask.note)
        : ask.kind === 'scenes'
          ? planScenesRequest(folder, ask.chapterId, typed, ask.note)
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
          <Button variant="primary" disabled={busy || needNote || !folder} onClick={() => void submit()}>
            Ask the AI
          </Button>
        </>
      }
    >
      <div className="space-y-4 px-4 pb-4">
        {ask && (ask.kind === 'chapters' || ask.kind === 'scenes') && (
          <Field label={ask.kind === 'chapters' ? 'How many chapters' : 'How many scenes'} hint="Starts at your story size. Changing it here is for this run only.">
            <Input
              type="text"
              inputMode="numeric"
              value={text}
              onChange={(e) => setText(e.target.value.replace(/[^0-9]/g, ''))}
              onBlur={() => {
                setText(String(typed))
                setAsk({ ...ask, count: typed })
              }}
            />
          </Field>
        )}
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
