import { ArrowRight, Check, Equal, LoaderCircle, SkipForward, Square } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { columnsOf, turnRevealed, voteAsColumn, type CompareReply, type CompareSession, type CompareSlot, type CompareTurn } from '@shared/compare'
import type { BenchVote } from '@shared/writingBench'
import { cn } from '../../lib/format'
import { useCompare } from '../../stores/compare'
import { Markdown } from '../chat/Markdown'
import { Badge, Button, Kbd, Textarea } from '../ui'

const VOTE_WORDS: Record<BenchVote, string> = { a: 'You chose A.', b: 'You chose B.', tie: 'You called it a tie.', skip: 'You skipped this turn.' }

const settled = (r: CompareReply): boolean => r.status !== 'pending' && r.status !== 'running'

function Column({ letter, reply, name, note, chosen, live }: { letter: 'A' | 'B'; reply: CompareReply; name: string | null; note: string | undefined; chosen: boolean; live: boolean }) {
  const speed = reply.tokensPerSecond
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
        {reply.error && <p className="mt-2 text-[12.5px] text-danger-text">{reply.error}</p>}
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
  const running = useCompare((s) => s.running)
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
  return (
    <div className="space-y-2">
      <div className="rounded-lg border border-border bg-panel-2/50 px-3 py-2">
        <div className="text-[11px] font-semibold tracking-wide text-faint uppercase">You</div>
        <p className="mt-0.5 text-[13px] whitespace-pre-wrap text-body">{turn.prompt}</p>
      </div>
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
        <Column letter="A" reply={turn[cols.A]} name={nameOf(cols.A)} note={notes[cols.A]} chosen={asked === 'a'} live={running && last} />
        <Column letter="B" reply={turn[cols.B]} name={nameOf(cols.B)} note={notes[cols.B]} chosen={asked === 'b'} live={running && last} />
      </div>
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
    </div>
  )
}

/** One compare session: the turns with both columns, the vote buttons, Continue with A / B, and the box for the next prompt. */
export function SessionView({ session }: { session: CompareSession }) {
  const running = useCompare((s) => s.running)
  const notes = useCompare((s) => s.notes)
  const send = useCompare((s) => s.send)
  const stop = useCompare((s) => s.stop)
  const continueWith = useCompare((s) => s.continueWith)
  const [text, setText] = useState('')
  const end = useRef<HTMLDivElement>(null)
  const lastTurn = session.turns.at(-1)
  const lastRevealed = !!lastTurn && turnRevealed(session, lastTurn)
  // The blind session shows who is who only once the newest turn is voted; Continue is offered then.
  const mayContinue = !running && (!session.blind || lastRevealed)
  useEffect(() => end.current?.scrollIntoView({ block: 'nearest' }), [session.turns.length])
  const submit = (): void => {
    if (!text.trim() || running) return
    void send(text)
    setText('')
  }
  return (
    <div className="space-y-5">
      {session.blind && <Badge tone="accent">Blind: sides shuffled each turn</Badge>}
      {session.turns.map((t, i) => (
        <TurnView key={t.id} session={session} turn={t} last={i === session.turns.length - 1} notes={i === session.turns.length - 1 ? notes : {}} />
      ))}
      <div ref={end} />
      {mayContinue && lastTurn && (
        <div className="flex flex-wrap items-center gap-2">
          <Button variant="outline" onClick={() => void continueWith('a')}>
            Continue with {session.blind ? session.a.label : 'A'} <ArrowRight size={15} aria-hidden />
          </Button>
          <Button variant="outline" onClick={() => void continueWith('b')}>
            Continue with {session.blind ? session.b.label : 'B'} <ArrowRight size={15} aria-hidden />
          </Button>
          <span className="text-[12px] text-faint">Turns that side as a normal chat: its model, settings and replies.</span>
        </div>
      )}
      <div className="space-y-2">
        <Textarea
          rows={3}
          value={text}
          disabled={running}
          placeholder={running ? 'Both sides are answering…' : 'Next prompt for both candidates (Ctrl+Enter to send)'}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
              e.preventDefault()
              submit()
            }
          }}
        />
        <div className="flex items-center gap-2">
          {running ? (
            <Button variant="danger" onClick={stop}>
              <Square size={14} aria-hidden /> Stop both
            </Button>
          ) : (
            <Button variant="primary" disabled={!text.trim()} onClick={submit}>
              Send to both
            </Button>
          )}
        </div>
      </div>
    </div>
  )
}
