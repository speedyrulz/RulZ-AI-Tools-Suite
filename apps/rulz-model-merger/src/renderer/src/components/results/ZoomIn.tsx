import { AlertTriangle, Info, Loader2, OctagonAlert, ZoomIn } from 'lucide-react'
import type { GridCellRef, GridJob } from '@shared/grid'
import { zoomRequest } from '@shared/zoom'
import { estimateSweep, estimateText } from '../../lib/grid'
import {
  ZOOM_ANEW_TEXT,
  ZOOM_CHANGED_TEXT,
  ZOOM_ONE_CARD_TEXT,
  zoomOffReason,
  zoomPickedText,
  zoomRowText,
  zoomRowsLabel,
  zoomStartReason,
  zoomValueLines
} from '../../lib/zoom'
import { useGrid } from '../../stores/grid'
import { useZoom } from '../../stores/zoom'
import { Button, Checkbox, Dialog } from '../ui'

/** "Zoom in" for the one picked cell. `onOpen` runs first (the full size view closes itself). */
export function ZoomInButton({ job, picks, noImage, onOpen }: { job: GridJob; picks: GridCellRef[]; noImage?: boolean; onOpen?: () => void }) {
  const reason = useGrid((s) => zoomOffReason(s.grids, job, picks, noImage))
  return (
    <Button
      size="sm"
      disabled={reason !== null}
      title={reason ?? 'Start a new sweep with values close around this cell'}
      onClick={() => {
        onOpen?.()
        useZoom.getState().open(job, picks[0])
      }}
    >
      <ZoomIn size={14} />
      Zoom in
    </Button>
  )
}

/** What the new sweep holds, before it starts. One for the whole app (see App.tsx). */
export function ZoomInDialog() {
  const s = useZoom()
  const grids = useGrid((g) => g.grids)
  const busy = useGrid((g) => g.starting)
  const { job, cell } = s
  const zoom = job && cell ? zoomRequest(job.request, cell, { keepY: s.keepY, allRows: s.allRows }) : null
  const reason = zoom ? zoomStartReason({ grids, zoom, starting: s.starting, busy }) : null
  const rows = job ? zoomRowsLabel(job) : null
  // Why every prompt or seed cannot be taken along, when the picked one alone can.
  const allOff = job && cell && rows && zoom?.problem === null ? zoomRequest(job.request, cell, { keepY: s.keepY, allRows: true }).problem : null
  const cells = zoom && zoom.problem === null ? zoom.cells : null
  // The old sweep has the same workflow, so its times fit best.
  const estimate = job && cells !== null ? (estimateSweep([job], cells) ?? estimateSweep(grids, cells)) : null

  return (
    <Dialog
      open={job !== null}
      onOpenChange={(o) => {
        if (!o) s.close()
      }}
      title="Zoom in"
      footer={
        <>
          <Button disabled={s.starting} title={s.starting ? 'The sweep is being started.' : undefined} onClick={s.close}>
            Cancel
          </Button>
          <Button variant="primary" disabled={reason !== null} title={reason ?? undefined} onClick={() => void s.start()}>
            {s.starting && <Loader2 size={14} className="animate-spin" />}
            Start
          </Button>
        </>
      }
    >
      {job && cell && zoom && (
        <div className="space-y-3 text-[13px]">
          <div className="break-words">
            <p>Picked: {zoomPickedText(job, cell)}</p>
            <p className="text-muted">{zoomRowText(job, cell)}</p>
          </div>
          {zoom.problem === null && (
            <dl className="space-y-1 tabular-nums">
              {zoomValueLines(job, zoom).map((l, i) => (
                <div key={i} className="break-words">
                  <dt className="inline text-muted">
                    {l.kept ? 'Kept values' : 'New values'} of {l.name}:{' '}
                  </dt>
                  <dd className="inline">{l.text}</dd>
                </div>
              ))}
            </dl>
          )}
          {job.request.axisY && (
            <Checkbox checked={s.keepY} onChange={s.setKeepY}>
              Keep the second setting&apos;s values
            </Checkbox>
          )}
          {rows &&
            (allOff ? (
              <p className="text-xs text-muted">
                {rows}: {allOff}
              </p>
            ) : (
              <Checkbox checked={s.allRows} onChange={s.setAllRows}>
                {rows}
              </Checkbox>
            ))}
          {cells !== null && (
            <p>
              This makes {cells} {cells === 1 ? 'image' : 'images'}. {estimate ? `${estimateText(estimate)}.` : 'There is no earlier sweep to estimate the time from.'}
            </p>
          )}
          <p className="flex items-start gap-2 text-xs text-muted">
            <Info size={14} className="mt-px shrink-0" />
            <span>
              {ZOOM_ANEW_TEXT}
              {job.request.twoGpus ? ` ${ZOOM_ONE_CARD_TEXT}` : ''}
            </span>
          </p>
          {s.filesChanged && (
            <p className="flex items-start gap-1.5 text-warn-text">
              <AlertTriangle size={16} className="mt-px shrink-0" />
              <span className="min-w-0">{ZOOM_CHANGED_TEXT}</span>
            </p>
          )}
          {s.error && (
            <p className="flex items-start gap-1.5 break-words text-danger-text" role="alert">
              <OctagonAlert size={16} className="mt-px shrink-0" />
              <span className="min-w-0">{s.error}</span>
            </p>
          )}
          {reason && !s.starting && <p className="text-xs text-muted">{reason}</p>}
        </div>
      )}
    </Dialog>
  )
}
