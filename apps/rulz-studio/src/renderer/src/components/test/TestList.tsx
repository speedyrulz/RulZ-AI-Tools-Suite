import type { TestStatus } from '@shared/types'
import { FlaskConical, Grid2x2Plus, Images, LayoutGrid, Puzzle, RefreshCw, RotateCcw, Trash2, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { api } from '../../lib/api'
import { cn, formatDateTime } from '../../lib/format'
import { testProgress } from '../../lib/test-spec'
import { openPicture } from '../../stores/events'
import { useGallery } from '../../stores/gallery'
import { useTests } from '../../stores/tests'
import { Badge, Button, Card, ConfirmDialog, EmptyState, ProgressBar } from '../ui'
import { LikenessRow } from './LikenessRow'
import { UseColumn } from './UseColumn'

function TestRow({ status, focused }: { status: TestStatus; focused: boolean }) {
  const cancel = useTests((s) => s.cancel)
  const remove = useTests((s) => s.remove)
  const redraw = useTests((s) => s.redrawGrid)
  const gridError = useTests((s) => s.gridErrors[status.run.id])
  const drawing = useTests((s) => !!s.gridDrawing[status.run.id])
  const showPictures = useGallery((s) => s.showTest)
  const setUpAgain = useTests((s) => s.setUpAgain)
  const extend = useTests((s) => s.extend)
  const [confirm, setConfirm] = useState(false)
  const ref = useRef<HTMLLIElement>(null)
  const p = testProgress(status)
  const run = status.run
  const finished = p.active === 0
  const settled = p.done + p.failed + p.lost

  useEffect(() => {
    if (focused) ref.current?.scrollIntoView?.({ block: 'nearest', behavior: 'smooth' })
  }, [focused])

  return (
    <li
      ref={ref}
      data-testid={`test-${run.id}`}
      className={cn('flex gap-4 rounded-lg border bg-panel-2 p-3', focused ? 'border-accent' : 'border-border')}
    >
      <div className="flex size-24 shrink-0 items-center justify-center overflow-hidden rounded-md bg-media">
        {run.gridItemId ? (
          <button type="button" aria-label={`Open the grid of ${run.spec.name}`} className="size-full" onClick={() => openPicture(run.gridItemId!)}>
            <img src={api().library.mediaUrl(run.gridItemId, true)} alt="" className="size-full object-contain" />
          </button>
        ) : (
          <LayoutGrid size={22} className="text-faint" aria-hidden />
        )}
      </div>
      <div className="min-w-0 flex-1 space-y-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="min-w-0 truncate text-[13px] font-semibold" title={run.spec.name}>
            {run.spec.name}
          </span>
          {status.needsGrid && !gridError && <Badge tone="accent">Drawing the grid</Badge>}
          {status.needsGrid && gridError && <Badge tone="danger">Grid not saved</Badge>}
          {finished && !status.needsGrid && !run.gridItemId && <Badge>No grid picture</Badge>}
          {p.failed > 0 && <Badge tone="danger">{p.failed} failed</Badge>}
        </div>
        <div className="text-xs text-faint">
          {formatDateTime(run.createdAt)} - {run.cols.length} x {run.rows.length}
        </div>
        <div className="flex items-center gap-3">
          <ProgressBar value={p.total ? settled / p.total : 0} label={`Progress of ${run.spec.name}`} className="max-w-64" />
          <span className="text-xs text-muted tabular-nums">
            {p.done} / {p.total} done{p.lost > 0 ? `, ${p.lost} cancelled or gone` : ''}
          </span>
        </div>
        <LikenessRow status={status} />
        {status.needsGrid && gridError && (
          <p role="alert" className="text-xs text-danger-text">
            The grid picture could not be saved: {gridError}
          </p>
        )}
        <div className="flex flex-wrap gap-2">
          {status.needsGrid && gridError && (
            <Button size="sm" disabled={drawing} onClick={() => void redraw(run.id)}>
              <RefreshCw size={14} />
              Draw grid again
            </Button>
          )}
          {run.gridItemId && (
            <Button size="sm" onClick={() => openPicture(run.gridItemId!)}>
              <LayoutGrid size={14} />
              Open grid
            </Button>
          )}
          <Button size="sm" onClick={() => showPictures(run.id)}>
            <Images size={14} />
            Show pictures
          </Button>
          <UseColumn status={status} />
          <Button size="sm" onClick={() => void setUpAgain(status)}>
            <RotateCcw size={14} />
            Set up again
          </Button>
          {finished && p.done > 0 && (
            <Button size="sm" onClick={() => void extend(run.id)}>
              <Grid2x2Plus size={14} />
              Extend
            </Button>
          )}
          {finished && p.failed + p.lost > 0 && (
            <Button size="sm" onClick={() => void extend(run.id)}>
              <Puzzle size={14} />
              Fill the gaps
            </Button>
          )}
          {p.active > 0 && (
            <Button size="sm" onClick={() => void cancel(run.id)}>
              <X size={14} />
              Cancel
            </Button>
          )}
          <Button size="sm" variant="danger" onClick={() => setConfirm(true)}>
            <Trash2 size={14} />
            Remove
          </Button>
        </div>
      </div>
      <ConfirmDialog
        open={confirm}
        onOpenChange={setConfirm}
        title="Remove this test"
        confirmLabel="Remove"
        danger
        onConfirm={() => remove(run.id)}
      >
        The test &quot;{run.spec.name}&quot; is taken off this list{p.active > 0 ? ' and its unfinished pictures are cancelled' : ''}. The pictures it made stay in the Gallery.
      </ConfirmDialog>
    </li>
  )
}

/** Tests that ran or are running, newest first. */
export function TestList() {
  const tests = useTests((s) => s.tests)
  const focus = useTests((s) => s.focusTestId)
  return (
    <Card title="Tests">
      {tests.length === 0 ? (
        <EmptyState icon={<FlaskConical size={28} />} title="No tests yet">
          A test is one picture with a column for each thing you compare. It shows up here while it runs.
        </EmptyState>
      ) : (
        <ul className="space-y-2">
          {tests.map((t) => (
            <TestRow key={t.run.id} status={t} focused={focus === t.run.id} />
          ))}
        </ul>
      )}
    </Card>
  )
}
