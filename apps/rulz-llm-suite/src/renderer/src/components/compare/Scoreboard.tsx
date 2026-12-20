import { useMemo, useState } from 'react'
import { compareScores } from '@shared/compare'
import { sessionsOf, useCompare } from '../../stores/compare'
import { ScoreSource } from '../judge/ScoreSource'

/** Candidates by Elo rating over the votes of every compare session. */
export function Scoreboard() {
  const entries = useCompare((s) => s.entries)
  const [by, setBy] = useState<'you' | 'judge'>('you')
  const sessions = useMemo(() => sessionsOf(entries), [entries])
  const judged = sessions.some((s) => s.turns.some((t) => t.judge))
  const rows = useMemo(() => compareScores(sessions, judged ? by : 'you'), [sessions, by, judged])
  const rate = (v: number | null): string => (v === null ? '—' : v.toFixed(1))
  if (rows.length === 0) return <p className="text-[13px] text-faint">No compare sessions yet. Vote in a compare and the candidates show up here.</p>
  return (
    <div className="space-y-2">
    {judged && <ScoreSource by={by} onChange={setBy} />}
    <div className="overflow-hidden rounded-lg border border-border">
      <table className="w-full text-[13px]">
        <thead className="bg-panel-2 text-[11px] tracking-wide text-faint uppercase">
          <tr>
            <th className="px-3 py-1.5 text-left font-medium">Candidate</th>
            <th className="w-20 px-2 py-1.5 text-right font-medium">Rating</th>
            <th className="w-16 px-2 py-1.5 text-right font-medium">Wins</th>
            <th className="w-16 px-2 py-1.5 text-right font-medium">Losses</th>
            <th className="w-16 px-2 py-1.5 text-right font-medium">Ties</th>
            <th className="w-20 px-2 py-1.5 text-right font-medium">Tokens/s</th>
            <th className="w-20 px-2 py-1.5 text-right font-medium">Sessions</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.key} className="border-t border-border/60">
              <td className="max-w-0 truncate px-3 py-1.5" title={r.modelName}>
                {r.label}
              </td>
              <td className="px-2 py-1.5 text-right font-medium tabular-nums">{Math.round(r.rating)}</td>
              <td className="px-2 py-1.5 text-right tabular-nums">{r.wins}</td>
              <td className="px-2 py-1.5 text-right tabular-nums">{r.losses}</td>
              <td className="px-2 py-1.5 text-right tabular-nums">{r.ties}</td>
              <td className="px-2 py-1.5 text-right tabular-nums">{rate(r.tokensPerSecond)}</td>
              <td className="px-2 py-1.5 text-right tabular-nums">{r.sessions}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="border-t border-border/60 px-3 py-1.5 text-[11.5px] text-faint">
        {by === 'judge' && judged
          ? "Ratings from the judge model's verdicts, in the order they came (a blind turn counts once you have voted on it). "
          : 'Ratings start at 1000 and move with each vote, in the order you cast them, across all sessions. '}
        A candidate is one model with one set of sampling, system prompt and adapter strengths. Skipped turns do not count.
      </p>
    </div>
    </div>
  )
}
