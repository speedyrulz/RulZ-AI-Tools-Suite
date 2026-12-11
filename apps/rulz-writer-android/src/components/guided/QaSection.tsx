import { useState } from 'react'
import type { GuidedAnswer, GuidedRound } from '@shared/guidedScene'
import { activeRound, answerText, askKey, draftKey, roundSubmitted } from '../../lib/guidedScene'
import { cn } from '../../lib/format'
import { useGuidedScene } from '../../stores/guidedScene'
import { Button } from '../ui'
import { Card, CopyButton, DraftArea, Line, useScene } from './SceneSheet'

/** The questions step: recap, questions with suggestions, "You decide", answers kept while typing, earlier rounds folded. */
export function QaSection() {
  const ctx = useScene()!
  const { view, can, live } = ctx
  const round = activeRound(view)
  const startQuestions = useGuidedScene((s) => s.startQuestions)
  const skipQuestions = useGuidedScene((s) => s.skipQuestions)
  const redo = useGuidedScene((s) => s.redo)
  const folded = view.rounds.slice(0, -1)

  return (
    <div className="space-y-4">
      {view.staleBasis.length > 0 && (
        <Card>
          <Line tone="warn">Saved details changed since these questions were written: {view.staleBasis.map((b) => b.label).join(', ')}.</Line>
          {can('redo') && (
            <Button size="sm" onClick={() => void redo()}>
              Redo with the change
            </Button>
          )}
        </Card>
      )}
      {!round ? (
        <Card>
          <Line>No questions yet.</Line>
          <Button variant="primary" className="w-full" disabled={!can('startQuestions')} onClick={() => void startQuestions()}>
            Start questions
          </Button>
          <Button className="w-full" disabled={!can('skipQuestions')} onClick={() => void skipQuestions()}>
            Skip questions
          </Button>
        </Card>
      ) : roundSubmitted(round) ? (
        <Sent round={round} running={live} />
      ) : (
        <Form round={round} />
      )}
      {round && !roundSubmitted(round) && (
        <div className="space-y-2">
          <Button className="w-full" variant="ghost" disabled={!can('skipQuestions')} onClick={() => void skipQuestions()}>
            Skip questions
          </Button>
        </div>
      )}
      {folded.length > 0 && (
        <details className="rounded-xl border border-border bg-panel p-3">
          <summary className="text-[14px] font-medium">Earlier questions ({folded.length})</summary>
          <div className="mt-2 space-y-3">
            {folded.map((r) => (
              <Earlier key={r.id} round={r} />
            ))}
          </div>
        </details>
      )}
    </div>
  )
}

function Earlier({ round }: { round: GuidedRound }) {
  return (
    <div className="space-y-1 border-t border-border pt-2">
      <p className="text-[13px] text-faint">{new Date(round.at).toLocaleString()}</p>
      <Answers round={round} />
    </div>
  )
}

/** A round's questions with the answers it was sent with (read only). */
function Answers({ round }: { round: GuidedRound }) {
  return (
    <div className="space-y-2">
      {round.recap && <p className="text-[14px] whitespace-pre-wrap text-muted">{round.recap}</p>}
      {round.questions.map((q, i) => (
        <div key={i}>
          <p className="text-[14px] font-medium">{q.question}</p>
          <p className="text-[14px] whitespace-pre-wrap text-muted">{round.answers ? answerText(round.answers[i] as GuidedAnswer | undefined) || 'No answer' : '—'}</p>
        </div>
      ))}
      {round.extra.trim() && (
        <div>
          <p className="text-[14px] font-medium">Anything else for this scene?</p>
          <p className="text-[14px] whitespace-pre-wrap text-muted">{round.extra}</p>
        </div>
      )}
    </div>
  )
}

function Form({ round }: { round: GuidedRound }) {
  const ctx = useScene()!
  const { can } = ctx
  const folder = useGuidedScene((s) => s.folder) ?? ''
  const sceneId = useGuidedScene((s) => s.openId) ?? ''
  const drafts = useGuidedScene((s) => s.drafts)
  const setDraft = useGuidedScene((s) => s.setDraft)
  const submit = useGuidedScene((s) => s.submit)
  const get = (i: number) => drafts[draftKey(folder, sceneId, 'answer', i)]
  const typedAny = round.questions.some((_, i) => !!get(i)) || !!drafts[draftKey(folder, sceneId, 'extra', 0)]

  return (
    <div className="space-y-4">
      {round.recap && (
        <Card>
          <p className="text-[13px] font-medium tracking-wide text-faint uppercase">Here is what I plan for this scene</p>
          <p className="text-[14.5px] whitespace-pre-wrap">{round.recap}</p>
        </Card>
      )}
      {round.warnings.map((w) => (
        <Line key={w} tone="warn">
          {w}
        </Line>
      ))}
      {round.questions.map((q, i) => {
        const d = get(i)
        return (
          <Card key={i}>
            <p className="text-[15px] font-medium">{q.question}</p>
            {q.suggestions.length > 0 && (
              <div className="flex flex-wrap gap-1.5">
                {q.suggestions.map((s) => (
                  <button
                    key={s}
                    type="button"
                    className="max-w-full rounded-full border border-border px-3 py-1.5 text-left text-[13.5px] text-muted active:bg-hover"
                    onClick={() => setDraft('answer', i, s, { youDecide: false, label: `Your answer to question ${i + 1}` })}
                  >
                    {s}
                  </button>
                ))}
              </div>
            )}
            <button
              type="button"
              aria-pressed={!!d?.youDecide}
              className={cn('inline-flex h-9 items-center rounded-full border px-3 text-[13px]', d?.youDecide ? 'border-accent/70 bg-accent-soft text-text' : 'border-border text-muted active:bg-hover')}
              onClick={() => setDraft('answer', i, d?.text ?? '', { youDecide: !d?.youDecide, label: `Your answer to question ${i + 1}` })}
            >
              You decide
            </button>
            <DraftArea field="answer" index={i} label={`Your answer to question ${i + 1}`} rows={3} placeholder="Type your answer, or tap a suggestion" disabled={!!d?.youDecide} />
          </Card>
        )
      })}
      <Card>
        <p className="text-[15px] font-medium">Anything else for this scene?</p>
        <DraftArea field="extra" label="Anything else for this scene" rows={3} placeholder="Optional" />
      </Card>
      <div className="space-y-2">
        <Button variant="primary" className="w-full" disabled={!can('showPlan')} onClick={() => void submit('plan')}>
          Show the scene plan
        </Button>
        <Button className="w-full" disabled={!can('askMore')} onClick={() => void submit('more')}>
          Ask me more
        </Button>
        {typedAny && <Line tone="faint">What you type is kept on the phone until it is sent.</Line>}
      </div>
    </div>
  )
}

/** The round was answered: by another screen, or by this one with nothing coming back. */
function Sent({ round, running }: { round: GuidedRound; running: boolean }) {
  const ctx = useScene()!
  const { can } = ctx
  const folder = useGuidedScene((s) => s.folder) ?? ''
  const sceneId = useGuidedScene((s) => s.openId) ?? ''
  const drafts = useGuidedScene((s) => s.drafts)
  const askedHere = useGuidedScene((s) => s.asked[askKey(folder, sceneId, round.id)])
  // The round says what it was sent for; the in-memory note is only the fallback for an older computer.
  const asked = round.submittedFor ?? askedHere
  const retryAsk = useGuidedScene((s) => s.retryAsk)
  const submit = useGuidedScene((s) => s.submit)
  const useTheirs = useGuidedScene((s) => s.useTheirs)
  const [open, setOpen] = useState(true)
  const mine = round.questions
    .map((q, i) => ({ q, i, d: drafts[draftKey(folder, sceneId, 'answer', i)] }))
    .filter((x) => !!x.d)
  const extra = drafts[draftKey(folder, sceneId, 'extra', 0)]
  const hasMine = mine.length > 0 || !!extra

  return (
    <div className="space-y-4">
      <Card>
        <p className="text-[15px] font-medium">{hasMine ? 'Answered on another screen' : running ? 'Your answers were sent' : 'Your answers were sent; nothing came back'}</p>
        <Answers round={round} />
        {!hasMine && !running && (
          <div className="space-y-2">
            {(asked === 'questions' || !asked) && (
              <Button variant="primary" className="w-full" disabled={!can('retry')} onClick={() => void retryAsk('questions')}>
                Retry: ask me more
              </Button>
            )}
            {(asked === 'plan' || !asked) && (
              <Button variant={asked ? 'primary' : 'secondary'} className="w-full" disabled={!can('retry')} onClick={() => void retryAsk('plan')}>
                Retry: show the scene plan
              </Button>
            )}
            <Line tone="faint">Retry does not send your answers again; the computer has them.</Line>
          </div>
        )}
      </Card>
      {hasMine && (
        <Card>
          <p className="text-[15px] font-medium">What you typed</p>
          <Line tone="warn">Another screen answered this round. What you typed is kept here.</Line>
          <button type="button" className="text-[13px] text-link" onClick={() => setOpen(!open)}>
            {open ? 'Hide' : 'Show'} your answers
          </button>
          {open && (
            <div className="space-y-3">
              {mine.map(({ q, i }) => (
                <div key={i} className="space-y-1.5">
                  <p className="text-[14px] font-medium">{q.question}</p>
                  <DraftArea field="answer" index={i} label={`Your answer to question ${i + 1}`} rows={3} />
                </div>
              ))}
              {extra && (
                <div className="space-y-1.5">
                  <p className="text-[14px] font-medium">Anything else for this scene?</p>
                  <DraftArea field="extra" label="Anything else for this scene" rows={3} />
                </div>
              )}
            </div>
          )}
          <div className="space-y-2">
            <Button variant="primary" className="w-full" disabled={!can('useMyAnswers')} onClick={() => void submit('plan', true)}>
              Use my answers, then show the plan
            </Button>
            <Button className="w-full" disabled={!can('useMyAnswers')} onClick={() => void submit('more', true)}>
              Use my answers, then ask me more
            </Button>
            <Button className="w-full" variant="ghost" onClick={() => useTheirs('answer')}>
              Use theirs
            </Button>
            <CopyButton text={[...mine.map(({ q, d }) => `${q.question}\n${d!.youDecide ? 'You decide' : d!.text}`), extra ? `Anything else for this scene?\n${extra.text}` : ''].filter(Boolean).join('\n\n')} label="Copy my answers" />
          </div>
        </Card>
      )}
    </div>
  )
}
