import { useMemo, useState } from 'react'
import { scores, speedByCandidate, type WritingBenchRun } from '@shared/writingBench'
import { ScoreSource } from '../judge/ScoreSource'

/** Candidates by rating (Elo from the run's votes in vote order). */
export function Scoreboard({ run }: { run: WritingBenchRun }) {
  const judged = run.pairs.some((p) => p.judge)
  const voted = run.pairs.some((p) => p.vote !== null && p.vote !== 'skip')
  const [pick, setBy] = useState<'you' | 'judge'>(voted ? 'you' : 'judge')
  const by = judged ? pick : 'you'
  const rows = useMemo(() => {
    const speeds = new Map(speedByCandidate(run).map((s) => [s.candidateId, s]))
    return [...scores(run, by)].sort((a, b) => b.rating - a.rating).map((s) => ({ ...s, label: run.candidates.find((c) => c.id === s.candidateId)?.label ?? 'Unknown', speed: speeds.get(s.candidateId) }))
  }, [run, by])
  const rate = (v: number | null | undefined): string => (v === null || v === undefined ? '—' : v.toFixed(1))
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
            <th className="w-24 px-2 py-1.5 text-right font-medium">Prompt t/s</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.candidateId} className="border-t border-border/60">
              <td className="max-w-0 truncate px-3 py-1.5">{r.label}</td>
              <td className="px-2 py-1.5 text-right font-medium tabular-nums">{Math.round(r.rating)}</td>
              <td className="px-2 py-1.5 text-right tabular-nums">{r.wins}</td>
              <td className="px-2 py-1.5 text-right tabular-nums">{r.losses}</td>
              <td className="px-2 py-1.5 text-right tabular-nums">{r.ties}</td>
              <td className="px-2 py-1.5 text-right tabular-nums">{rate(r.speed?.tokensPerSecond)}</td>
              <td className="px-2 py-1.5 text-right tabular-nums">{rate(r.speed?.promptTokensPerSecond)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="border-t border-border/60 px-3 py-1.5 text-[11.5px] text-faint">
        {by === 'judge'
          ? "Ratings from the judge model's verdicts in this run, in the order they came."
          : 'Ratings start at 1000 and move with each vote. Skipped pairs do not count. Only your votes in this run are used.'}
      </p>
    </div>
    </div>
  )
}
