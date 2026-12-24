// Scores that no longer say anything about the images a sweep has now. "Finish missing images" makes images after the scores
// were saved; scores.json stays as it is, and the numbers that are out of date are left out when it is read.
import type { GridCell, GridJob } from '@shared/grid'
import type { ScoreEntry } from '@shared/scores'

const madeAfter = (c: GridCell, time: number): boolean => typeof c.madeAt === 'number' && c.madeAt > time

/** The entry without the values of cells that have no image, or that were made (or whose reference was made) after it. */
export function freshScores(job: Pick<GridJob, 'cells'>, entry: ScoreEntry): ScoreEntry {
  const ref = entry.reference
  const inRow = new Map(ref.kind === 'column' ? job.cells.filter((c) => c.col === ref.col).map((c) => [c.row, c]) : [])
  const counts = (c: GridCell): boolean => {
    const own = c.status === 'done' && !madeAfter(c, entry.createdAt)
    const other = inRow.get(c.row)
    return own && (!other || (other.status === 'done' && !madeAfter(other, entry.createdAt)))
  }
  const keep = (values: Array<number | null>): Array<number | null> => values.map((v, i) => (job.cells[i] && counts(job.cells[i]) ? v : null))
  return { ...entry, ssim: keep(entry.ssim), lpips: keep(entry.lpips) }
}
