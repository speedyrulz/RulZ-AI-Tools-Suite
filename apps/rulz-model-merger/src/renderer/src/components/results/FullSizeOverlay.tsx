import * as DialogPrimitive from '@radix-ui/react-dialog'
import { Save, X } from 'lucide-react'
import type { ReactNode } from 'react'
import type { GridCellRef, GridJob } from '@shared/grid'
import { cellAt, columnValueUnavailable, gridDims } from '../../lib/grid'
import { cn } from '../../lib/format'
import { zoomOffReason } from '../../lib/zoom'
import { cellWhereText, columnLabel, keyDirection, neighbour, neighbourOnPage, rowLabel, sameCell, slotOf, type Direction } from '../../lib/results'
import { useGrid } from '../../stores/grid'
import { useResults } from '../../stores/results'
import { Badge, Button, DialogMark, useReturnFocus } from '../ui'
import { saveCellImage, saveMix } from './actions'
import { useClips } from './ClipPlayer'
import { CellImage, StarButton } from './parts'
import { ScoreLine } from './ScoreLine'
import { ZoomInButton } from './ZoomIn'

/** The open cell large. Arrow keys move along the row and column (within the page, with a second setting), Esc closes;
 *  focus stays inside and returns to the cell it was opened from. */
export function FullSizeOverlay({ job }: { job: GridJob }) {
  const open = useResults((s) => s.open)
  const setOpen = useResults((s) => s.setOpen)
  const { cols, rows } = gridDims(job)
  const done = open ? cellAt(job, open.col, open.row)?.status === 'done' : false
  const noMix = columnValueUnavailable(job)
  const clip = useClips(job, [open, null])
  // Why Zoom in is off, in words too. A Model file sweep has its note already, and a missing image shows itself.
  const noZoom = useGrid((s) => (open && done && !noMix ? zoomOffReason(s.grids, job, [open]) : null))

  return (
    <FullSizeFrame
      cols={cols}
      rows={rows}
      move={(from, dir) => neighbourOnPage(job, from, dir)}
      where={open ? cellWhereText(job, open) : undefined}
      title={open ? columnLabel(job, open.col) : ''}
      description={open ? rowLabel(job, open.row, 200) : ''}
      done={done}
      headerExtra={open ? <StarButton job={job} cell={open} /> : null}
      image={
        open ? (
          <div className="text-center">
            <div className="relative mx-auto w-fit">
              <CellImage job={job} cell={open} className={cn('mx-auto w-auto max-w-full object-contain', clip.controls ? 'max-h-[calc(100vh-270px)]' : 'max-h-[calc(100vh-220px)]')} />
              {clip.layers[0]({ className: 'rounded-md' })}
            </div>
            {clip.controls}
            <ScoreLine job={job} cell={open} className="mt-2 text-[13px] text-muted tabular-nums" />
          </div>
        ) : null
      }
      footerExtra={
        open ? (
          <>
            <Button size="sm" disabled={!done} onClick={() => void saveCellImage(job, open)}>
              <Save size={14} />
              Save image
            </Button>
            <Button
              size="sm"
              disabled={!done || noMix !== null}
              title={noMix ?? undefined}
              onClick={() => {
                setOpen(null)
                saveMix(job, open)
              }}
            >
              Save this mix
            </Button>
            <ZoomInButton job={job} picks={[open]} noImage={!done} onOpen={() => setOpen(null)} />
          </>
        ) : null
      }
      footerNote={noMix ?? (noZoom ? `Zoom in: ${noZoom}` : null)}
    />
  )
}

/** The open cell large, for any source of pictures. Arrow keys move along the row and column, Esc closes. */
export function FullSizeFrame({
  cols,
  rows,
  title,
  description,
  done,
  headerExtra,
  image,
  footerExtra,
  footerNote,
  move,
  where
}: {
  cols: number
  rows: number
  title: string
  description: string
  /** The open cell has its picture (it can be picked for comparing). */
  done: boolean
  headerExtra?: ReactNode
  image: ReactNode
  footerExtra?: ReactNode
  footerNote?: string | null
  /** The cell an arrow key leads to. Default: the neighbour in a cols x rows grid. */
  move?: (from: GridCellRef, dir: Direction) => GridCellRef
  /** Where the cell is, in words. Default: "Column 2 of 4, row 1 of 3". */
  where?: string
}) {
  const open: GridCellRef | null = useResults((s) => s.open)
  const setOpen = useResults((s) => s.setOpen)
  const selection = useResults((s) => s.selection)
  const assign = useResults((s) => s.assign)
  const slot = open ? slotOf(selection, open) : null
  const giveBack = useReturnFocus(open !== null)

  return (
    <DialogPrimitive.Root open={open !== null} onOpenChange={(o) => !o && setOpen(null)}>
      <DialogPrimitive.Portal>
        <DialogPrimitive.Overlay className="fixed inset-0 z-40 bg-scrim backdrop-blur-[2px]" />
        <DialogPrimitive.Content
          onCloseAutoFocus={giveBack}
          className="fixed inset-4 z-50 flex flex-col rounded-xl border border-border bg-panel focus:outline-none"
          onKeyDown={(e) => {
            const dir = keyDirection(e.key)
            if (!dir || !open || e.ctrlKey || e.metaKey || e.altKey) return
            e.preventDefault()
            const next = move ? move(open, dir) : neighbour(cols, rows, open, dir)
            if (!sameCell(next, open)) setOpen(next)
          }}
        >
          <DialogMark />
          {open && (
            <>
              <div className="flex items-start justify-between gap-4 border-b border-border px-5 py-3">
                <div className="min-w-0">
                  <DialogPrimitive.Title className="font-[family-name:var(--font-display)] text-base font-semibold tabular-nums">
                    {title}
                  </DialogPrimitive.Title>
                  <DialogPrimitive.Description className="mt-0.5 text-[13px] break-words text-muted">
                    {description}
                  </DialogPrimitive.Description>
                </div>
                <div className="flex shrink-0 items-center gap-2">
                  {slot && <Badge tone="accent">Picked as {slot}</Badge>}
                  <span className="text-xs text-faint tabular-nums">
                    {where ?? `Column ${open.col + 1} of ${cols}, row ${open.row + 1} of ${rows}`}
                  </span>
                  {headerExtra}
                  <DialogPrimitive.Close className="rounded-md p-1.5 text-muted hover:bg-hover hover:text-text" aria-label="Close">
                    <X size={16} />
                  </DialogPrimitive.Close>
                </div>
              </div>
              <div className="flex min-h-0 flex-1 items-center justify-center overflow-auto p-4">
                {image}
              </div>
              <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border px-5 py-3">
                <p className="text-xs text-faint">Arrow keys move to the next cell{where?.startsWith('Page') ? ' on this page' : ''}. Esc closes.{footerNote ? ` ${footerNote}` : ''}</p>
                <div className="flex flex-wrap items-center gap-2">
                  <Button size="sm" disabled={!done} aria-pressed={slot === 'A'} onClick={() => assign('A', open)}>
                    Set as A
                  </Button>
                  <Button
                    size="sm"
                    disabled={!done || selection.length === 0 || sameCell(selection[0], open)}
                    aria-pressed={slot === 'B'}
                    onClick={() => assign('B', open)}
                  >
                    Set as B
                  </Button>
                  {footerExtra}
                </div>
              </div>
            </>
          )}
        </DialogPrimitive.Content>
      </DialogPrimitive.Portal>
    </DialogPrimitive.Root>
  )
}
