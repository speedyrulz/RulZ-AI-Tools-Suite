import { ArrowRight, Check, Equal, LoaderCircle, SkipForward, Square } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { allRevealed, columnsOf, shownError, turnRevealed, voteAsColumn, type CompareReply, type CompareSession, type CompareSlot, type CompareTurn } from '@shared/compare'
import type { BenchVote } from '@shared/writingBench'
import { cn } from '../../lib/format'
import { useCompare } from '../../stores/compare'
import { compareJudgeItems } from '../../lib/judgeItems'
import { Markdown } from '../chat/Markdown'
import { JudgeBar, JudgeVerdictLine } from '../judge/JudgeBar'
import { Badge, Button, Kbd, Textarea } from '../ui'

const VOTE_WORDS: Record<BenchVote, string> = { a: 'You chose A.', b: 'You chose B.', tie: 'You called it a tie.', skip: 'You skipped this turn.' }

const settled = (r: CompareReply): boolean => r.status !== 'pending' && r.status !== 'running'

function Column({ letter, reply, error, name, note, chosen, live }: { letter: 'A' | 'B'; reply: CompareReply; error: string | null; name: string | null; note: string | undefined; chosen: boolean; live: boolean }) {
  // A blind turn's speed stays hidden with the names (name === null): it could be matched to a row on the scoreboard.
  const speed = name === null ? null : reply.tokensPerSecond
  return (
    <section className={cn('flex min-h-48 min-w-0 flex-col rounded-lg border bg-panel', chosen ? 'border-ok/50' : 'border-border')} aria-label={`Reply ${letter}`}>
      <header className="flex flex-wrap items-center gap-2 border-b border-border px-3 py-1.5">
        <span className="text-[13px] font-semibold">{letter}</span>
        {name !== null && <span className="min-w-0 truncate text-[12.5px] text-muted">{name}</span>}
        <span className="ml-auto flex items-center gap-1.5">
          {chosen && (
            <Badge tone="ok">
              <Check size={12} aria-hidden /> Your pick
            </Badge>
          )}
          {reply.status === 'running' && (
            <Badge tone="accent">
              <LoaderCircle size={12} className="animate-spin" aria-hidden /> Writing
            </Badge>
          )}
          {reply.status === 'failed' && <Badge tone="danger">Failed</Badge>}
          {reply.status === 'stopped' && <Badge tone="warn">Stopped</Badge>}
          {reply.finish === 'length' && <Badge tone="warn">Cut off at the token limit</Badge>}
          {speed !== null && <Badge>{speed.toFixed(1)} tok/s</Badge>}
        </span>
      </header>
      <div className="max-h-[32rem] flex-1 overflow-y-auto px-3 py-2.5 text-sm leading-relaxed text-body">
        {reply.reasoning.trim() && (
          <details className="mb-2 text-[12.5px] text-muted">
            <summary className="cursor-pointer">Thinking</summary>
            <div className="mt-1 whitespace-pre-wrap">{reply.reasoning.trim()}</div>
          </details>
        )}
        {reply.text.trim() ? <Markdown text={reply.text} live={live} /> : note && reply.status === 'pending' ? null : reply.status === 'running' ? <span className="text-faint">Waiting for the first words…</span> : reply.status === 'failed' ? null : <span className="text-faint">(empty)</span>}
        {error && <p className="mt-2 text-[12.5px] text-danger-text">{error}</p>}
        {note && !settled(reply) && <p className="mt-2 text-[12px] text-faint">{note}</p>}
      </div>
      {reply.ms !== null && settled(reply) && (
        <footer className="border-t border-border px-3 py-1 text-[11px] text-faint tabular-nums">
          {reply.tokens !== null ? `${reply.tokens} tokens · ` : ''}
          {(reply.ms / 1000).toFixed(1)} s
        </footer>
      )}
    </section>
  )
}

function TurnView({ session, turn, last, notes }: { session: CompareSession; turn: CompareTurn; last: boolean; notes: Partial<Record<CompareSlot, string>> }) {
  const vote = useCompare((s) => s.vote)
  // Only the session being answered shows live text and notes.
  const running = useCompare((s) => s.runningId === session.id)
  const cols = columnsOf(turn)
  const revealed = turnRevealed(session, turn)
  const asked = voteAsColumn(turn)
  const bothSettled = settled(turn.a) && settled(turn.b)
  const canVote = turn.vote === null && bothSettled
  useEffect(() => {
    if (!canVote || !last) return
    const onKey = (e: KeyboardEvent): void => {
      if (e.ctrlKey || e.metaKey || e.altKey) return
      const el = e.target as HTMLElement | null
      if (el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT' || el.isContentEditable)) return
      const k = e.key.toLowerCase()
      const v: BenchVote | null = k === '1' ? 'a' : k === '2' ? 'b' : k === '3' ? 'tie' : k === 's' ? 'skip' : null
      if (v) {
        e.preventDefault()
        vote(turn.id, v)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [canVote, last, vote, turn.id])
  const nameOf = (slot: CompareSlot): string | null => (revealed ? session[slot].label : null)
  // A blind turn that is being answered shows no per-column state at all (see the store): one neutral line for both.
  const hidden = session.blind && running && last && turn.vote === null
  return (
    <div className="space-y-2">
      <div className="rounded-lg border border-border bg-panel-2/50 px-3 py-2">
        <div className="text-[11px] font-semibold text-faint">You</div>
        <p className="mt-0.5 text-[13px] whitespace-pre-wrap text-body">{turn.prompt}</p>
      </div>
      {hidden ? (
        <div className="flex items-center gap-2 rounded-lg border border-border bg-panel px-3 py-6 text-[13px] text-muted" role="status">
          <LoaderCircle size={14} className="animate-spin" aria-hidden /> Both sides are answering; replies appear when both are done.
        </div>
      ) : (
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
        <Column letter="A" reply={turn[cols.A]} error={shownError(session, turn, turn[cols.A])} name={nameOf(cols.A)} note={notes[cols.A]} chosen={asked === 'a'} live={running && last} />
        <Column letter="B" reply={turn[cols.B]} error={shownError(session, turn, turn[cols.B])} name={nameOf(cols.B)} note={notes[cols.B]} chosen={asked === 'b'} live={running && last} />
      </div>
      )}
      {canVote && (
        <div className="flex flex-wrap items-center gap-2">
          <Button onClick={() => vote(turn.id, 'a')}>
            A is better {last && <Kbd>1</Kbd>}
          </Button>
          <Button onClick={() => vote(turn.id, 'b')}>
            B is better {last && <Kbd>2</Kbd>}
          </Button>
          <Button onClick={() => vote(turn.id, 'tie')}>
            <Equal size={16} aria-hidden /> Tie {last && <Kbd>3</Kbd>}
          </Button>
          <Button variant="ghost" onClick={() => vote(turn.id, 'skip')}>
            <SkipForward size={16} aria-hidden /> Skip {last && <Kbd>S</Kbd>}
          </Button>
          {session.blind && <span className="text-[12px] text-faint">You see which candidate wrote what after you vote.</span>}
        </div>
      )}
      {turn.vote !== null && <p className="text-[13px] text-muted">{VOTE_WORDS[asked ?? 'skip']}</p>}
      {turn.judge &&
        (revealed ? (
          <JudgeVerdictLine verdict={turn.judge} winnerLabel={turn.judge.winner === 'tie' ? 'a tie' : `${turn.judge.winner === cols.A ? 'A' : 'B'} is better`} />
        ) : (
          <p className="text-[12px] text-faint">The judge has decided this turn; you see its verdict after you vote.</p>
        ))}
    </div>
  )
}

/** One compare session: the turns with both columns, the vote buttons, Continue with A / B, and the box for the next prompt. */
export function SessionView({ session }: { session: CompareSession }) {
  const stoppingLoad = useCompare((s) => s.stoppingLoad)
  const runningHere = useCompare((s) => s.runningId === session.id)
  const runningElsewhere = useCompare((s) => s.running && s.runningId !== session.id)
  const running = runningHere || runningElsewhere
  const storeNotes = useCompare((s) => s.notes)
  const notes = runningHere ? storeNotes : {}
  const send = useCompare((s) => s.send)
  const stop = useCompare((s) => s.stop)
  const continueWith = useCompare((s) => s.continueWith)
  const continuing = useCompare((s) => s.continuing)
  const [text, setText] = useState('')
  const end = useRef<HTMLDivElement>(null)
  const lastTurn = session.turns.at(-1)
  // A blind session shows who is who turn by turn; Continue (which names the candidates) waits until every turn is voted or skipped.
  const everyRevealed = allRevealed(session)
  const mayContinue = !running && everyRevealed
  useEffect(() => {
    // In braces: newer Chromium answers with a promise, which React would take for a clean-up and crash on.
    end.current?.scrollIntoView({ block: 'nearest' })
  }, [session.turns.length])
  const submit = (): void => {
    if (!text.trim() || running) return
    // The text goes only when the turn ran; any refusal (the model is busy, a blind compare needs its models loaded) keeps it.
    // Only the text that was sent is cleared: whatever was typed meanwhile stays.
    const sent = text
    void send(sent).then((ran) => ran && setText((now) => (now === sent ? '' : now)))
  }
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-3">
        {session.blind && <Badge tone="accent">Blind: sides shuffled each turn</Badge>}
        <JudgeBar source="compare" sourceId={session.id} items={(again) => compareJudgeItems(session, again)} pairs={session.turns} />
      </div>
      {session.turns.map((t, i) => (
        <TurnView key={t.id} session={session} turn={t} last={i === session.turns.length - 1} notes={i === session.turns.length - 1 ? notes : {}} />
      ))}
      <div ref={end} />
      {lastTurn && !running && (
        <div className="flex flex-wrap items-center gap-2">
          {everyRevealed ? (
            <>
              <Button variant="outline" disabled={continuing} onClick={() => void continueWith('a')}>
                Continue with {session.blind ? session.a.label : 'A'} <ArrowRight size={15} aria-hidden />
              </Button>
              <Button variant="outline" disabled={continuing} onClick={() => void continueWith('b')}>
                Continue with {session.blind ? session.b.label : 'B'} <ArrowRight size={15} aria-hidden />
              </Button>
            </>
          ) : (
            <Button variant="outline" disabled>
              Continue <ArrowRight size={15} aria-hidden />
            </Button>
          )}
          <span className="text-[12px] text-faint">
            {mayContinue ? 'Turns that side as a normal chat: its model with exactly its adapters, its settings and its replies.' : 'Vote on or skip every turn first: the buttons name the candidates, which a blind session keeps hidden until then.'}
          </span>
        </div>
      )}
      <div className="space-y-2">
        <Textarea
          rows={3}
          value={text}
          disabled={running}
          placeholder={runningHere ? 'Both sides are answering…' : runningElsewhere ? 'Another compare is answering. Wait for it, or stop it there.' : 'Next prompt for both candidates (Ctrl+Enter to send)'}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
              e.preventDefault()
              submit()
            }
          }}
        />
        <div className="flex items-center gap-2">
          {runningHere ? (
            <Button variant="danger" onClick={stop}>
              <Square size={14} aria-hidden /> Stop both
            </Button>
          ) : (
            <Button variant="primary" disabled={!text.trim()} onClick={submit}>
              Send to both
            </Button>
          )}
          {runningHere && stoppingLoad && <span className="text-[12.5px] text-muted">Stopping: waiting for the model load to end…</span>}
        </div>
      </div>
    </div>
  )
}
