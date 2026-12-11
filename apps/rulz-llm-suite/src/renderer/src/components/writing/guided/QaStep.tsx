import { ChevronRight, RotateCcw } from 'lucide-react'
import type { GuidedRound } from '@shared/guidedScene'
import { cn } from '../../../lib/format'
import { answerText, emptySheet, lastRound, parseSheet, retryChoice, serializeSheet, sheetHasText, staleLine, type AnswerSheet } from '../../../lib/guidedSceneView'
import { useGuidedScene, useSceneCan } from '../../../stores/guidedScene'
import { Button, Textarea } from '../../ui'
import { Section, TypedNotice } from './SceneParts'

/** A round that was answered, read-only: each question and what was answered. */
function SentRound({ round }: { round: GuidedRound }) {
  return (
    <div className="space-y-2">
      {round.recap && <p className="text-xs text-muted">{round.recap}</p>}
      <ol className="space-y-1.5 text-[13px]">
        {round.questions.map((q, i) => (
          <li key={i}>
            <p className="font-medium">{q.question}</p>
            <p className="text-muted">{answerText(round.answers?.[i])}</p>
          </li>
        ))}
      </ol>
      {round.extra.trim() && (
        <p className="text-[13px]">
          <span className="font-medium">Anything else: </span>
          <span className="text-muted">{round.extra}</span>
        </p>
      )}
    </div>
  )
}

/** The active round: recap, each question with its suggestions, You decide and a text box, Anything else. */
function AnswerForm({ round }: { round: GuidedRound }) {
  useGuidedScene((s) => s.tick)
  const store = useGuidedScene.getState()
  const text = store.typed('answers', round.id)
  const sheet: AnswerSheet = text === '' ? emptySheet(round.questions.length) : parseSheet(text, round.questions.length)
  const write = (next: AnswerSheet): void => store.setTyped('answers', round.id, serializeSheet(next))
  const setBox = (i: number, patch: Partial<AnswerSheet['boxes'][number]>): void => write({ ...sheet, boxes: sheet.boxes.map((b, j) => (j === i ? { ...b, ...patch } : b)) })
  return (
    <div className="space-y-4">
      {round.recap && (
        <div className="space-y-0.5">
          <p className="text-[11px] font-semibold tracking-wide text-faint uppercase">Here is what I plan for this scene</p>
          <p className="text-[13px]">{round.recap}</p>
        </div>
      )}
      {round.warnings.map((w, i) => (
        <p key={i} className="text-xs text-warn-text">
          {w}
        </p>
      ))}
      <ol className="space-y-4">
        {round.questions.map((q, i) => {
          const box = sheet.boxes[i]
          return (
            <li key={i} className="space-y-1.5">
              <p className="text-[13px] font-medium">
                {i + 1}. {q.question}
              </p>
              {q.suggestions.length > 0 && (
                <div className="flex flex-wrap gap-1.5" role="group" aria-label={`Suggestions for question ${i + 1}`}>
                  {q.suggestions.map((s, k) => (
                    <button
                      key={k}
                      type="button"
                      className={cn('rounded-full border px-2.5 py-1 text-xs hover:bg-hover', !box.decide && box.text === s ? 'border-accent bg-accent-soft text-text' : 'border-border text-muted')}
                      onClick={() => setBox(i, { text: s, decide: false })}
                    >
                      {s}
                    </button>
                  ))}
                  <button
                    type="button"
                    aria-pressed={box.decide}
                    className={cn('rounded-full border px-2.5 py-1 text-xs hover:bg-hover', box.decide ? 'border-accent bg-accent-soft text-text' : 'border-border text-muted')}
                    onClick={() => setBox(i, { decide: !box.decide })}
                  >
                    You decide
                  </button>
                </div>
              )}
              <Textarea aria-label={`Answer to question ${i + 1}`} rows={2} disabled={box.decide} placeholder={box.decide ? 'You decide: the model chooses.' : 'Your answer (optional)'} value={box.decide ? '' : box.text} onChange={(e) => setBox(i, { text: e.target.value, decide: false })} />
            </li>
          )
        })}
      </ol>
      <div className="space-y-1.5">
        <label htmlFor={`extra-${round.id}`} className="text-[13px] font-medium">
          Anything else for this scene?
        </label>
        <Textarea id={`extra-${round.id}`} rows={2} value={sheet.extra} placeholder="Optional" onChange={(e) => write({ ...sheet, extra: e.target.value })} />
      </div>
      <TypedNotice kind="answers" id={round.id} />
    </div>
  )
}

/** Step 1: the questions and the answers. */
export function QaStep() {
  const view = useGuidedScene((s) => s.view)
  const job = useGuidedScene((s) => s.job)
  const lastKind = useGuidedScene((s) => s.lastKind)
  const calling = useGuidedScene((s) => s.calling)
  useGuidedScene((s) => s.tick)
  const can = useSceneCan()
  const store = useGuidedScene.getState()
  if (!view?.index) return null
  const last = lastRound(view)
  const round = last ? view.rounds.find((r) => r.id === last.id) : undefined
  const earlier = view.rounds.filter((r) => r.id !== last?.id && r.answers !== null)
  const stale = staleLine(view)
  const typed = round ? store.typed('answers', round.id) : ''
  const mineHasText = !!round && typed !== '' && sheetHasText(parseSheet(typed, round.questions.length))
  const off = calling > 0
  const choice = retryChoice(job, lastKind, round?.submittedFor)
  const damagedRound = !!last && view.damagedParts.includes(last.id)
  return (
    <div className="space-y-4">
      {stale && (
        <div role="status" className="flex flex-wrap items-center gap-2 rounded-xl border border-warn/30 bg-warn/10 px-3 py-2 text-[13px] text-warn-text">
          <span className="min-w-0 flex-1">{stale}</span>
          {can.redo && (
            <Button size="sm" disabled={off} onClick={() => void store.redo()}>
              <RotateCcw size={14} aria-hidden /> Redo with the change
            </Button>
          )}
        </div>
      )}

      {earlier.length > 0 && (
        <div className="space-y-1.5">
          {earlier.map((r, i) => (
            <details key={r.id} className="group rounded-xl border border-border bg-panel">
              <summary className="flex cursor-pointer items-center gap-1.5 px-3 py-2 text-[13px] text-muted select-none">
                <ChevronRight size={13} className="transition-transform group-open:rotate-90" aria-hidden /> Earlier questions {earlier.length > 1 ? i + 1 : ''}
              </summary>
              <div className="border-t border-border px-3 py-3">
                <SentRound round={r} />
              </div>
            </details>
          ))}
        </div>
      )}

      {damagedRound && <p className="text-[13px] text-danger-text">This round could not be read. Skip the questions or change the plan.</p>}

      {round && !round.answers && !last?.submitted && (
        <Section title="Questions for this scene" hint="Answer what you like. Anything you leave blank is up to the model.">
          <AnswerForm round={round} />
          <div className="flex flex-wrap gap-2">
            <Button variant="primary" disabled={off || !can.showPlan} onClick={() => void store.submitAnswers('plan')}>
              Show the scene plan
            </Button>
            <Button disabled={off || !can.askMore} onClick={() => void store.submitAnswers('more')}>
              Ask me more
            </Button>
            <Button variant="ghost" disabled={off || !can.skipQuestions} onClick={() => void store.skipQuestions()}>
              Skip questions
            </Button>
          </div>
        </Section>
      )}

      {round && last?.submitted && (
        <Section title={mineHasText ? 'Answered on another screen' : 'Your answers were sent'} hint={mineHasText ? 'The first answers sent win. Yours are kept below.' : 'Nothing came back yet.'}>
          <SentRound round={round} />
          {mineHasText && (
            <div className="space-y-2 border-t border-border pt-3">
              <p className="text-[13px] font-medium">What you typed</p>
              <AnswerForm round={round} />
              <div className="flex flex-wrap gap-2">
                <Button disabled={off || !can.useMyAnswers} onClick={() => void store.submitAnswers('plan')}>
                  Use my answers: show the scene plan
                </Button>
                <Button disabled={off || !can.useMyAnswers} onClick={() => void store.submitAnswers('more')}>
                  Use my answers: ask me more
                </Button>
                <Button variant="ghost" onClick={() => store.useTheirs('answers', round.id)}>
                  Use theirs
                </Button>
              </div>
            </div>
          )}
          {can.retry && (
            <div className="flex flex-wrap gap-2">
              {choice !== 'questions' && (
                <Button variant="primary" disabled={off} onClick={() => void store.retry('plan')}>
                  Retry: show the scene plan
                </Button>
              )}
              {choice !== 'plan' && (
                <Button disabled={off} onClick={() => void store.retry('questions')}>
                  Retry: ask me more
                </Button>
              )}
              {can.skipQuestions && (
                <Button variant="ghost" disabled={off} onClick={() => void store.skipQuestions()}>
                  Skip questions
                </Button>
              )}
            </div>
          )}
        </Section>
      )}

      {!round && !damagedRound && (
        <Section title="No questions yet">
          <div className="flex flex-wrap gap-2">
            <Button disabled={off || !can.skipQuestions} onClick={() => void store.skipQuestions()}>
              Skip questions
            </Button>
          </div>
        </Section>
      )}
    </div>
  )
}
