import { useMemo } from 'react'
import type { GridCellRef, GridJob } from '@shared/grid'
import { counted } from '@shared/likeness'
import { pictureText } from '../../lib/likeness'
import { useLikeness } from '../../stores/likeness'

/** "Overall 73.9 · Face 71.2 · Body 80.1" under an image, nothing for a grid without likeness scores. */
export function LikenessLine({ job, cell }: { job: GridJob; cell: GridCellRef }) {
  const view = useLikeness((s) => s.views[job.id])
  const shown = useMemo(() => (view?.meta ? counted(job, view.cells, view.groups) : null), [job, view])
  if (!view?.meta || !shown) return null
  const at = job.cells.findIndex((c) => c.col === cell.col && c.row === cell.row)
  if (job.cells[at]?.status !== 'done') return null
  const score = shown.cells[at]
  return <p className="mt-1 text-xs break-words text-muted tabular-nums">{score ? pictureText(score, view.meta, shown.facesOnly) : 'No current likeness score'}</p>
}
