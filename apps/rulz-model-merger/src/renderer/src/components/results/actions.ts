import { toast } from 'sonner'
import { recipeForCell, type GridCellRef, type GridJob } from '@shared/grid'
import { errText, invoke } from '../../lib/api'
import { cellListText, clampPage, doneCellsMissing, doneImageKeys, gridImageName, imageKey, pageCells } from '../../lib/grid'
import { cellImageName } from '../../lib/results'
import { useApp } from '../../stores/app'
import { protectImages, useGrid } from '../../stores/grid'
import { useMerge } from '../../stores/merge'
import { composeGridPng } from '../grid/compose'

/**
 * Sends the merge of a cell to the Merge page (keeps the output name there). Nothing is merged yet. The merge has the
 * value of the cell's column and, with a second setting, the value of its row: both are sent, never only the first.
 */
export function saveMix(job: GridJob, cell: GridCellRef): void {
  if (job.request.axis.values[cell.col] === undefined) return
  const current = useMerge.getState().recipe
  const next = { ...recipeForCell(job.request, cell), outputName: current.outputName }
  useMerge.getState().replaceRecipe(next)
  toast.success('Mix sent to the Merge page. Nothing is saved until you merge there.')
  useApp.getState().setPage('merge')
}

/** Composes the grid (the page shown, with a second setting) as one labelled PNG and saves it through a save dialog. */
export async function saveGridImage(job: GridJob, page = 0): Promise<void> {
  const shown = clampPage(job.request, page)
  // The whole page has to be in the cache at once, also when the user looks at another page meanwhile.
  const release = protectImages(doneImageKeys(job, pageCells(job.request, shown)))
  try {
    // Images load in the background; fetch any finished cell of this page that is not cached before drawing. The other
    // pages are not fetched.
    const missing = doneCellsMissing(job, useGrid.getState().images, pageCells(job.request, shown))
    const results = await Promise.all(missing.map((m) => useGrid.getState().fetchImageNow(job.id, m.file)))
    const failed = missing.filter((_, i) => !results[i])
    if (failed.length > 0) {
      toast.error(`Not saved. These images could not be loaded: ${cellListText(failed, job.request)}. Try again.`)
      return
    }
    const dataUrl = await composeGridPng(job, useGrid.getState().images, shown)
    const path = await invoke('grid:saveImage', dataUrl, gridImageName(job, shown))
    if (path) toast.success('Grid image saved')
  } catch (e) {
    toast.error(errText(e))
  } finally {
    release()
  }
}

/** Saves one cell's picture as it was rendered. */
export async function saveCellImage(job: GridJob, cell: GridCellRef): Promise<void> {
  const release = protectImages(doneImageKeys(job, [cell]))
  try {
    const data = job.cells.find((c) => c.col === cell.col && c.row === cell.row)
    if (!data || data.status !== 'done' || !data.file) {
      toast.error('This cell has no image to save.')
      return
    }
    const ok = await useGrid.getState().fetchImageNow(job.id, data.file)
    const url = ok ? useGrid.getState().images[imageKey(job.id, data.file)] : undefined
    if (!url) {
      toast.error('The image could not be loaded. Try again.')
      return
    }
    const path = await invoke('grid:saveImage', url, cellImageName(job, cell))
    if (path) toast.success('Image saved')
  } catch (e) {
    toast.error(errText(e))
  } finally {
    release()
  }
}
