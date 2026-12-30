import { FolderOpen, Image as ImageIcon, Images, Loader2, RefreshCw, Save } from 'lucide-react'
import { useEffect, useState } from 'react'
import { axisLabel, gridRowLabel, recipeForCell, recipeForValue, type GridCell, type GridCellRef, type GridJob } from '@shared/grid'
import { call } from '../../lib/api'
import { cn, runningPercent } from '../../lib/format'
import { GRID_STATUS, cellAt, cellPlaceText, cellsToFetch, clampPage, columnValueUnavailable, cellFraction, cellsDone, doneImageKeys, formatDate, gridDims, gridDimsText, hasFailedImages, imageKey, loraFilesNote, missingImages, pageCells, pageForGrid, pickShownGrid, promptHeader, seedText } from '../../lib/grid'
import { pageRows, yRowLabel } from '../../lib/results'
import { saveGridImage } from '../results/actions'
import { useApp } from '../../stores/app'
import { protectImages, useGrid } from '../../stores/grid'
import { useMerge } from '../../stores/merge'
import { Button, CancelButton, Card, StatusChip, Tooltip } from '../ui'
import { progressOfRow, rowCardText } from '../../lib/twoGpu'
import { FinishMissingButton } from './FinishMissing'
import { LanesPanel } from './LanesPanel'
import { PageSwitch } from './PageSwitch'
import { SweepWarnings } from './SweepWarnings'

function CellView({ job, cell }: { job: GridJob; cell: GridCell | undefined }) {
  const url = useGrid((s) => (cell?.file ? s.images[imageKey(job.id, cell.file)] : undefined))
  if (!cell) return <span className="text-xs text-faint">No data</span>
  if (cell.status === 'done') {
    return url ? (
      <img src={url} alt={`Image at ${cellPlaceText(job.request, cell)}`} className="block h-auto w-full rounded-md" />
    ) : (
      <span className="inline-flex items-center gap-1.5 text-xs text-muted">
        <Loader2 size={14} className="animate-spin" />
        Loading image
      </span>
    )
  }
  if (cell.status === 'running') {
    // On two cards the running image belongs to the card of its page: its own progress, not the first card's.
    const progress = progressOfRow(job, cell.row)
    const frac = cellFraction(progress)
    return (
      <div className="w-full space-y-1.5">
        <StatusChip tone="warn" label="Running" busy />
        <div
          className="h-1.5 overflow-hidden rounded-full bg-border"
          role="progressbar"
          aria-label="Image progress"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={frac === null ? undefined : runningPercent(frac)}
        >
          <div className={cn('h-full bg-accent transition-[width]', frac === null && 'w-1/3 animate-pulse')} style={frac === null ? undefined : { width: `${frac * 100}%` }} />
        </div>
        {progress && progress.max > 0 && (
          <p className="text-xs text-faint tabular-nums">
            {progress.value} / {progress.max}
          </p>
        )}
      </div>
    )
  }
  if (cell.status === 'error') return <p className="text-xs break-words text-danger-text">{cell.error ?? 'This image failed.'}</p>
  if (cell.status === 'cancelled') return <StatusChip tone="idle" label="Cancelled" />
  return <StatusChip tone="idle" label="Pending" />
}

/** Files of the page shown that are done and not yet cached (what Retry images asks for again). */
function missingFiles(job: GridJob, page: number): string[] {
  return missingImages(job, useGrid.getState().images, pageCells(job.request, page))
}

export function GridResultCard() {
  const grids = useGrid((s) => s.grids)
  const selectedId = useGrid((s) => s.selectedId)
  const images = useGrid((s) => s.images)
  const cancel = useGrid((s) => s.cancel)
  const ensureImage = useGrid((s) => s.ensureImage)
  const failedImages = useGrid((s) => s.failedImages)
  const retryImages = useGrid((s) => s.retryImages)
  const setPage = useApp((s) => s.setPage)
  const [saving, setSaving] = useState(false)
  // The page belongs to the grid it was picked for: another sweep starts on its first page from the first draw.
  const [pageWanted, setPageWanted] = useState<{ id: string | null; page: number }>({ id: null, page: 0 })
  const job = pickShownGrid(grids, selectedId)
  const jobId = job?.id
  const page = job ? clampPage(job.request, pageForGrid(pageWanted, jobId)) : 0

  // The images of the page shown stay in the cache while it is shown.
  useEffect(() => {
    if (job) return protectImages(doneImageKeys(job, pageCells(job.request, page)))
  }, [job, page])

  // Fetch the images of the page shown as they appear (the other pages are fetched when they are opened). Images still
  // waiting for a turn when the page or the sweep changes are dropped, and asked for again when their page is shown again.
  useEffect(() => {
    if (!job) return
    let live = true
    for (const f of missingImages(job, images, cellsToFetch(job.request, { page }))) void ensureImage(job.id, f, () => live)
    return () => {
      live = false
    }
  }, [job, images, ensureImage, page])

  if (!job) {
    return (
      <Card title="Result">
        <p className="flex items-center gap-2 text-[13px] text-muted">
          <ImageIcon size={16} />
          No sweep yet. Set it up above and press Start sweep.
        </p>
      </Card>
    )
  }

  const { cols } = gridDims(job)
  const rowNumbers = pageRows(job, page)
  const twoSettings = !!job.request.axisY
  const st = GRID_STATUS[job.status]
  const running = job.status === 'running'
  const total = job.cells.length

  const noUse = columnValueUnavailable(job)
  // One setting: the button under a column sets the merge to that column. Two settings: a column alone is not a merge, so
  // each cell has its own button, which sends both of its values.
  const applyValue = (value: number): void => {
    const current = useMerge.getState().recipe
    const next = { ...recipeForValue(job.request.recipe, job.request.axis, value), outputName: current.outputName }
    useMerge.getState().replaceRecipe(next)
    setPage('merge')
  }
  const applyCell = (cell: GridCellRef): void => {
    const current = useMerge.getState().recipe
    useMerge.getState().replaceRecipe({ ...recipeForCell(job.request, cell), outputName: current.outputName })
    setPage('merge')
  }

  return (
    <Card
      title="Result"
      description={`${job.templateName}, ${formatDate(job.createdAt)}, ${seedText(job.request)}${twoSettings ? `, ${gridDimsText(job.request)}` : ''}${loraFilesNote(job.request)}`}
      actions={
        <div className="flex flex-wrap items-center justify-end gap-2">
          <StatusChip tone={st.tone} label={st.label} busy={st.busy} />
          <span className="text-xs text-faint tabular-nums">
            {cellsDone(job)} / {total}
          </span>
          {running && (
            <CancelButton onCancel={() => cancel(job.id)} />
          )}
          <FinishMissingButton job={job} />
          {hasFailedImages(failedImages, job.id) && (
            <Button size="sm" onClick={() => retryImages(job.id, missingFiles(job, page))}>
              <RefreshCw size={14} />
              Retry images
            </Button>
          )}
          <Button
            size="sm"
            disabled={saving || cellsDone(job) === 0}
            onClick={() => {
              setSaving(true)
              void saveGridImage(job, page).finally(() => setSaving(false))
            }}
          >
            {saving ? <Loader2 size={14} className="animate-spin" /> : <Save size={14} />}
            Save grid image
          </Button>
          <Button size="sm" onClick={() => void call('grid:openFolder', job.id)}>
            <FolderOpen size={14} />
            Open folder
          </Button>
          <Tooltip content={running ? 'Results lists finished sweeps. Wait for this one to finish or cancel it.' : 'Open this sweep in Results'}>
            <span tabIndex={running ? 0 : undefined} className="inline-flex">
              <Button
                size="sm"
                disabled={running}
                onClick={() => {
                  useGrid.getState().select(job.id)
                  setPage('results')
                }}
              >
                <Images size={14} />
                Open in Results
              </Button>
            </span>
          </Tooltip>
        </div>
      }
    >
      {job.error && <p className="mb-3 text-[13px] break-words text-danger-text">{job.error}</p>}
      <SweepWarnings job={job} className="mb-3" />
      <LanesPanel job={job} />
      <PageSwitch job={job} page={page} onPage={(p) => setPageWanted({ id: job.id, page: p })} />
      <div className="overflow-x-auto">
        <table className="w-full table-fixed border-separate border-spacing-2 text-[13px]" style={{ minWidth: 150 + cols * 170 }}>
          <colgroup>
            <col style={{ width: 150 }} />
            {job.request.axis.values.map((_, c) => (
              <col key={c} />
            ))}
          </colgroup>
          <thead>
            <tr>
              <th />
              {job.request.axis.values.map((v, c) => (
                <th key={c} className="px-1 pb-1 text-left align-bottom font-medium">
                  <div className="break-words tabular-nums">{axisLabel(job.request.axis, job.request.recipe, v)}</div>
                  {!noUse && !twoSettings && (
                    <Button size="sm" className="mt-1.5" onClick={() => applyValue(v)}>
                      Use this value
                    </Button>
                  )}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rowNumbers.map((r) => {
              const rowText = twoSettings ? yRowLabel(job, r) : gridRowLabel(job.request, r)
              return (
                <tr key={r}>
                  <th className="pr-2 text-left align-top text-xs font-normal text-muted" title={rowText}>
                    {promptHeader(rowText)}
                    {rowCardText(job, r) && <span className="mt-0.5 block text-[11px] text-faint">{rowCardText(job, r)}</span>}
                  </th>
                  {Array.from({ length: cols }, (_, c) => {
                    const cell = cellAt(job, c, r)
                    return (
                      <td key={c} className="rounded-lg border border-border bg-panel-2 p-1.5 align-top">
                        <CellView job={job} cell={cell} />
                        {twoSettings && !noUse && cell?.status === 'done' && (
                          <Button size="sm" className="mt-1.5" title={`Use the merge of ${cellPlaceText(job.request, { col: c, row: r })}`} onClick={() => applyCell({ col: c, row: r })}>
                            Use this mix
                          </Button>
                        )}
                      </td>
                    )
                  })}
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      <p className="mt-3 text-xs text-faint">
        {noUse ??
          (twoSettings
            ? 'Use this mix sets the merge on the Merge page to that image, with both of its settings. Nothing is saved until you merge there.'
            : 'Use this value sets the merge on the Merge page to that column. Nothing is saved until you merge there.')}
      </p>
    </Card>
  )
}
