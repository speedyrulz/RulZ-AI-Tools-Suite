import { useMemo } from 'react'
import type { GridCellRef, GridJob } from '@shared/grid'
import type { ScoreEntry } from '@shared/scores'
import { cellIndexMap, cellScoreText, choiceReference, entryFor } from '../../lib/scores'
import { useScores } from '../../stores/scores'

/** The scores that are shown for a grid now: the saved entry of the chosen reference, or null. */
export function useShownEntry(job: GridJob): { entry: ScoreEntry | null; map: Map<string, number> } {
  const scores = useScores((s) => s.byGrid[job.id])
  const choice = useScores((s) => s.chosen[job.id])
  const entry = useMemo(() => entryFor(scores, choiceReference(job, choice)), [scores, job, choice])
  const map = useMemo(() => cellIndexMap(job), [job])
  return { entry, map }
}

/** "SSIM 0.952 · LPIPS 0.075" under a cell, "Reference" for the reference column's own cells, nothing without scores. */
export function ScoreLine({ job, cell, className }: { job: GridJob; cell: GridCellRef; className?: string }) {
  const { entry, map } = useShownEntry(job)
  const text = cellScoreText(entry, map, cell)
  if (text === null) return null
  return <p className={className ?? 'mt-1 text-xs text-muted tabular-nums'}>{text}</p>
}
