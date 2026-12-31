import { FolderOpen, Image as ImageIcon, Loader2, RefreshCw, Save, Star } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { call } from '../lib/api'
import { GRID_STATUS, cellsDone, cellsToFetch, clampPage, columnValueUnavailable, doneImageKeys, formatDate, gridDims, gridDimsText, hasFailedImages, loraFilesNote, missingImages, pageForGrid, seedText } from '../lib/grid'
import { viewableVerifications } from '../lib/quantVerify'
import { addedText } from '../lib/addTo'
import { addOffReason } from '../lib/addTo'
import { blindPlan } from '../lib/blind'
import { ZOOM_PICK, zoomOffReason } from '../lib/zoom'
import { offNotes, pickerLabel, saveGridImageReason, starredCells, validSelection, viewableGrids } from '../lib/results'
import { saveGridImage, saveMix } from '../components/results/actions'
import { shownGridId } from '../lib/blind'
import { FinishMissingButton } from '../components/grid/FinishMissing'
import { LanesPanel } from '../components/grid/LanesPanel'
import { PageSwitch } from '../components/grid/PageSwitch'
import { SweepWarnings } from '../components/grid/SweepWarnings'
import { BlindPick } from '../components/results/BlindPick'
import { CompareView } from '../components/results/CompareView'
import { FullSizeOverlay } from '../components/results/FullSizeOverlay'
import { LikenessCard } from '../components/results/LikenessCard'
import { ResultsGrid } from '../components/results/ResultsGrid'
import { ScoreCard } from '../components/results/ScoreCard'
import { ScoreCharts } from '../components/results/ScoreCharts'
import { AddToSweepButton } from '../components/results/AddToSweep'
import { ZoomInButton } from '../components/results/ZoomIn'
import { useScores } from '../stores/scores'
import { VerifyResults } from '../components/results/VerifyResults'
import { Button, Card, Checkbox, Field, PageTitle, SELECT_CLASS, Segmented, StatusChip } from '../components/ui'
import { useApp } from '../stores/app'
import { useBlind } from '../stores/blind'
import { protectImages, useGrid } from '../stores/grid'
import { useVerify } from '../stores/quantVerify'
import { usePendingStars, useResults, type ResultsKind } from '../stores/results'

/** The Results page: sweep grids and quantization verifications, one list at a time. */
export function ResultsPage() {
  const grids = useGrid((s) => s.grids)
  const verifications = useVerify((s) => s.jobs)
  const kind = useResults((s) => s.kind)
  const setKind = useResults((s) => s.setKind)
  useEffect(() => {
    void useGrid.getState().loadList()
  }, [])
  const haveGrids = viewableGrids(grids).length > 0
  const haveVerify = viewableVerifications(verifications).length > 0
  // The chosen list, or the other one when the chosen one is empty.
  const shown: ResultsKind = kind === 'verifications' ? (haveVerify || !haveGrids ? 'verifications' : 'grids') : haveGrids || !haveVerify ? 'grids' : 'verifications'
  return (
    <div className="space-y-5">
      {haveGrids && haveVerify && (
        <Segmented
          label="Results of"
          value={shown}
          options={[
            { value: 'grids' as const, label: 'Sweeps' },
            { value: 'verifications' as const, label: 'Verifications' }
          ]}
          onChange={setKind}
        />
      )}
      {shown === 'verifications' ? <VerifyResults /> : <GridResults />}
    </div>
  )
}

/** Full viewer for a finished or stopped grid: labelled cells, stars, full size, A/B flip and synced side by side. */
function GridResults() {
  const grids = useGrid((s) => s.grids)
  const selectedId = useGrid((s) => s.selectedId)
  const failedImages = useGrid((s) => s.failedImages)
  const retryImages = useGrid((s) => s.retryImages)
  const select = useGrid((s) => s.select)
  const setPage = useApp((s) => s.setPage)
  const selection = useResults((s) => s.selection)
  const starredOnly = useResults((s) => s.starredOnly)
  const setStarredOnly = useResults((s) => s.setStarredOnly)
  const open = useResults((s) => s.open)
  const setGridPage = useResults((s) => s.setGridPage)
  const pendingStars = usePendingStars((s) => s.pending)
  const [saving, setSaving] = useState(false)

  const pinned = useBlind((s) => s.pinned)
  const shownId = shownGridId(grids, selectedId, pinned)
  // Leaving the list of grids ends the pin of Blind pick.
  useEffect(() => () => useBlind.getState().pin(null), [])
  // The page belongs to the grid it was picked for: another grid starts on its first page from the first draw.
  const gridPage = useResults((s) => pageForGrid({ id: s.gridPageId, page: s.gridPage }, shownId))
  const job = grids.find((g) => g.id === shownId) ?? null
  const page = job ? clampPage(job.request, gridPage) : 0
  const starCells = job ? starredCells(job, pendingStars[job.id] ?? job.favourites) : []

  // The saved scores of the grid shown (read again when it ends a scoring job, and when its missing images were made).
  const endedAt = job?.finishedAt
  useEffect(() => {
    if (shownId) void useScores.getState().load(shownId)
  }, [shownId, endedAt])

  // Another grid: forget the picks, the open cell and the zoom.
  useEffect(() => {
    useResults.getState().reset()
  }, [shownId])

  // The images the screen shows: the page (or the starred cells), the picked cells and the open one. A sweep can have 256
  // full-size images, kept in memory: the other pages are fetched when they are opened.
  const want = useMemo(() => {
    if (!job) return []
    const stars = starredCells(job, pendingStars[job.id] ?? job.favourites)
    return cellsToFetch(job.request, { page, starredOnly, stars, picks: selection, open })
  }, [job, page, starredOnly, selection, open, pendingStars])

  // They stay in the cache while they are shown. Keep this above the fetch: what arrives must already be protected.
  useEffect(() => {
    if (job) return protectImages(doneImageKeys(job, want))
  }, [job, want])

  // Fetch the ones that are missing. The images are read here, not subscribed to: each arrival would redraw the whole page.
  useEffect(() => {
    if (!job) return
    // Images still waiting for a turn when this screen changes (another page or grid) are dropped, and asked for again when
    // their page is shown again.
    let live = true
    for (const f of missingImages(job, useGrid.getState().images, want)) void useGrid.getState().ensureImage(job.id, f, () => live)
    return () => {
      live = false
    }
  }, [job, want])

  if (!job) {
    return (
      <div>
        <PageTitle title="Results" />
        <Card>
          <p className="flex flex-wrap items-center gap-3 text-[13px] text-muted">
            <ImageIcon size={16} />
            <span>No finished grid yet. Make one on the Sweep page.</span>
            <Button size="sm" onClick={() => setPage('sweep')}>
              Go to Sweep
            </Button>
          </p>
        </Card>
      </div>
    )
  }

  const { cols, rows } = gridDims(job)
  const st = GRID_STATUS[job.status]
  const picks = validSelection(selection, cols, rows)
  const stars = starCells.length
  const done = cellsDone(job)
  const list = viewableGrids(grids)
  const noMix = columnValueUnavailable(job)
  const noSave = saveGridImageReason(job, starredOnly)
  const added = addedText(job, grids)
  const blind = blindPlan(job, pendingStars[job.id] ?? job.favourites)
  const off = offNotes([
    ['Save grid image', done === 0 ? 'No image is ready yet' : noSave],
    ['Blind pick', blind.kind === 'off' ? blind.reason : null],
    ['Zoom in', zoomOffReason(grids, job, picks)],
    ['Add to this sweep', addOffReason(grids, job)],
    ['Save this mix', noMix ?? (picks.length === 1 ? null : ZOOM_PICK)]
  ])

  return (
    <div className="space-y-5">
      <PageTitle title="Results">Look closely at a finished grid: open a cell, flip between two, or put them side by side.</PageTitle>

      <Card
        title={job.templateName}
        description={`${formatDate(job.createdAt)}, ${seedText(job.request)}, ${gridDimsText(job.request)} = ${job.cells.length} cells${loraFilesNote(job.request)}`}
      >
        {/* A row of their own: beside the title they wrapped, and squeezed it. */}
        <div className="mb-4 flex flex-wrap items-center gap-2">
          <StatusChip tone={st.tone} label={st.label} busy={st.busy} />
          <span className="text-xs text-faint tabular-nums">
            {done} / {job.cells.length} images
          </span>
          <Button
            size="sm"
            disabled={saving || done === 0 || noSave !== null}
            title={noSave ?? undefined}
            onClick={() => {
              setSaving(true)
              void saveGridImage(job, page).finally(() => setSaving(false))
            }}
          >
            {saving ? <Loader2 size={14} className="animate-spin" /> : <Save size={14} />}
            Save grid image
          </Button>
          <BlindPick key={job.id} job={job} />
          <Button size="sm" onClick={() => void call('grid:openFolder', job.id)}>
            <FolderOpen size={14} />
            Open folder
          </Button>
          <ZoomInButton job={job} picks={picks} />
          <AddToSweepButton job={job} />
          <Button
            size="sm"
            variant="primary"
            disabled={picks.length !== 1 || noMix !== null}
            title={noMix ?? (picks.length === 1 ? 'Send this cell’s merge to the Merge page' : 'Pick exactly one cell (A/B button or Ctrl+click)')}
            onClick={() => saveMix(job, picks[0])}
          >
            Save this mix
          </Button>
          {/* Only after failed or missing images: a line of their own, or they push the last button onto one. */}
          <div className="flex basis-full flex-wrap gap-2 empty:hidden">
            <FinishMissingButton job={job} />
            {hasFailedImages(failedImages, job.id) && (
              <Button
                size="sm"
                onClick={() => retryImages(job.id, missingImages(job, useGrid.getState().images, want))}
              >
                <RefreshCw size={14} />
                Retry images
              </Button>
            )}
          </div>
        </div>
        <div className="flex flex-wrap items-end gap-4">
          <div className="min-w-[260px] flex-1">
            <Field label="Grid">
              <select
                aria-label="Grid to show"
                className={SELECT_CLASS}
                value={job.id}
                onChange={(e) => {
                  useBlind.getState().pin(null)
                  select(e.target.value)
                }}
              >
                {list.map((g) => (
                  <option key={g.id} value={g.id}>
                    {pickerLabel(g)}
                  </option>
                ))}
              </select>
            </Field>
          </div>
          <div className="pb-2">
            <Checkbox checked={starredOnly} onChange={setStarredOnly}>
              <span className="inline-flex items-center gap-1.5">
                <Star size={14} />
                Starred only ({stars})
              </span>
            </Checkbox>
          </div>
        </div>
        {job.error && <p className="mt-3 text-[13px] break-words text-danger-text">{job.error}</p>}
        {added && <p className="mt-3 text-[13px] text-muted">{added}</p>}
        {off.length > 0 && (
          <ul className="mt-3 space-y-0.5 text-xs text-muted">
            {off.map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ul>
        )}
        <SweepWarnings job={job} className="mt-3" />
        {job.lanes && (
          <div className="mt-3">
            <LanesPanel job={job} />
          </div>
        )}
      </Card>

      <ScoreCard job={job} />

      <LikenessCard job={job} />

      <Card
        title="Cells"
        description="Click a cell for full size. Use the A/B button (or Ctrl+click) on two cells to compare them. The star keeps a cell as a favourite."
      >
        {!starredOnly && <PageSwitch job={job} page={page} onPage={(p) => setGridPage(p, job.id)} />}
        <ResultsGrid job={job} starredOnly={starredOnly} page={page} />
      </Card>

      <ScoreCharts job={job} page={page} />

      {picks.length === 2 ? (
        <CompareView job={job} a={picks[0]} b={picks[1]} />
      ) : (
        <p className="text-xs text-faint">
          {picks.length === 1
            ? `One cell is picked. Pick a second one to compare${noMix ? '.' : ', or use Save this mix.'}`
            : 'Pick two cells to compare them here.'}
        </p>
      )}

      <FullSizeOverlay job={job} />
    </div>
  )
}
