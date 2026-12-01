import { Image as ImageIcon, Loader2, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { QuantVerifyJob } from '@shared/quant'
import { cn } from '../../lib/format'
import { slotOf, validSelection } from '../../lib/results'
import {
  VERIFY_JOB_STATUS,
  defaultVerifyId,
  seedsText,
  verifyCellTitle,
  verifyColumns,
  verifyDate,
  verifyImageKey,
  verifyMissingFiles,
  verifyPickerLabel,
  verifyRowLabel,
  verifySampleFile,
  verifySampleScores,
  verifyScoresLine,
  viewableVerifications
} from '../../lib/quantVerify'
import { useApp } from '../../stores/app'
import { useVerify } from '../../stores/quantVerify'
import { useResults } from '../../stores/results'
import { VerifySummaryTable } from '../quant/VerifySummary'
import { Button, Card, Dialog, Field, PageTitle, StatusChip } from '../ui'
import { CompareFrame } from './CompareView'
import { FullSizeFrame } from './FullSizeOverlay'

const SELECT_CLASS =
  'h-9 w-full rounded-lg border border-border bg-panel px-3 text-[13px] focus:border-accent focus:outline-none disabled:cursor-not-allowed disabled:opacity-45'

/** The picture of one verification cell: the cached image, or a short word while it loads. */
function VerifyImage({ job, file, title, className }: { job: QuantVerifyJob; file: string | null; title: string; className?: string }) {
  const url = useVerify((s) => (file ? s.images[verifyImageKey(job.id, file)] : undefined))
  if (!file) return <span className="text-xs text-muted">No image</span>
  return url ? (
    <img src={url} alt={title} draggable={false} className={cn('block h-auto w-full rounded-md', className)} />
  ) : (
    <span className="inline-flex items-center gap-1.5 text-xs text-muted">
      <Loader2 size={14} className="animate-spin" />
      Loading image
    </span>
  )
}

function useUrl(job: QuantVerifyJob, col: number | undefined, row: number | undefined): string | undefined {
  const cols = verifyColumns(job.result)
  const file = col === undefined || row === undefined ? null : verifySampleFile(job.result?.samples[row], cols[col]?.key ?? 'original')
  return useVerify((s) => (file ? s.images[verifyImageKey(job.id, file)] : undefined))
}

/** One cell: the picture opens large, the A/B button picks it for comparing; the scores sit under it. */
function Tile({ job, col, row }: { job: QuantVerifyJob; col: number; row: number }) {
  const selection = useResults((s) => s.selection)
  const toggleSelect = useResults((s) => s.toggleSelect)
  const setOpen = useResults((s) => s.setOpen)
  const result = job.result
  if (!result) return null
  const key = verifyColumns(result)[col]?.key ?? 'original'
  const sample = result.samples[row]
  const file = verifySampleFile(sample, key)
  const slot = slotOf(selection, { col, row })
  const title = verifyCellTitle(result, col, row)
  const scores = verifyScoresLine(verifySampleScores(sample, key))
  return (
    <div className={cn('relative rounded-lg border bg-panel-2 p-1.5', slot ? 'border-accent' : 'border-border')}>
      <button
        type="button"
        disabled={!file}
        aria-label={`Open ${title} full size`}
        title="Click to open full size. Ctrl+click picks it for comparing."
        onClick={(e) => (e.ctrlKey || e.metaKey ? toggleSelect({ col, row }) : setOpen({ col, row }))}
        className="block w-full rounded-md text-left disabled:cursor-default"
      >
        <VerifyImage job={job} file={file} title={title} />
      </button>
      <div className="absolute top-2.5 left-2.5">
        <button
          type="button"
          aria-pressed={slot !== null}
          aria-label={slot ? `${title} is picked as ${slot}. Remove the pick.` : `Pick ${title} for comparing`}
          title={slot ? `Picked as ${slot}` : 'Pick for comparing (A or B)'}
          disabled={!file}
          onClick={() => toggleSelect({ col, row })}
          className={cn(
            'inline-flex h-7 min-w-7 items-center justify-center rounded-md border px-1.5 text-xs font-semibold transition-colors disabled:opacity-45',
            slot ? 'border-accent bg-accent text-accent-fg' : 'border-border bg-panel/90 text-muted hover:bg-hover hover:text-text'
          )}
        >
          {slot ?? 'A/B'}
        </button>
      </div>
      {scores && <p className="mt-1 text-xs text-muted tabular-nums">{scores}</p>}
    </div>
  )
}

function VerifyGrid({ job }: { job: QuantVerifyJob }) {
  const result = job.result
  if (!result) return null
  const cols = verifyColumns(result)
  return (
    <div className="overflow-x-auto">
      <table className="w-full table-fixed border-separate border-spacing-2 text-[13px]" style={{ minWidth: 150 + cols.length * 200 }}>
        <colgroup>
          <col style={{ width: 150 }} />
          {cols.map((c) => (
            <col key={c.key} />
          ))}
        </colgroup>
        <thead>
          <tr>
            <th />
            {cols.map((c) => (
              <th key={c.key} scope="col" className="px-1 pb-1 text-left align-bottom font-medium">
                {c.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {result.samples.map((s, r) => (
            <tr key={`${s.seed}-${r}`}>
              <th scope="row" className="pr-2 text-left align-top text-xs font-normal break-words text-muted">
                {verifyRowLabel(s)}
              </th>
              {cols.map((c, ci) => (
                <td key={c.key} className="align-top">
                  <Tile job={job} col={ci} row={r} />
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function VerifyCompare({ job }: { job: QuantVerifyJob }) {
  const selection = useResults((s) => s.selection)
  const result = job.result
  const picks = result ? validSelection(selection, verifyColumns(result).length, result.samples.length) : []
  const urlA = useUrl(job, picks[0]?.col, picks[0]?.row)
  const urlB = useUrl(job, picks[1]?.col, picks[1]?.row)
  if (!result) return null
  if (picks.length !== 2) {
    return <p className="text-xs text-faint">{picks.length === 1 ? 'One image is picked. Pick a second one to compare.' : 'Pick two images to compare them here.'}</p>
  }
  return <CompareFrame urlA={urlA} urlB={urlB} titleA={verifyCellTitle(result, picks[0].col, picks[0].row, 200)} titleB={verifyCellTitle(result, picks[1].col, picks[1].row, 200)} />
}

function VerifyOverlay({ job }: { job: QuantVerifyJob }) {
  const open = useResults((s) => s.open)
  const result = job.result
  const cols = verifyColumns(result)
  const rows = result?.samples.length ?? 0
  const key = open ? (cols[open.col]?.key ?? 'original') : 'original'
  const sample = open ? result?.samples[open.row] : undefined
  const file = verifySampleFile(sample, key)
  const scores = verifyScoresLine(verifySampleScores(sample, key))
  const title = open && result ? verifyCellTitle(result, open.col, open.row, 200) : ''
  return (
    <FullSizeFrame
      cols={cols.length}
      rows={rows}
      title={open ? (cols[open.col]?.label ?? '') : ''}
      description={open ? [verifyRowLabel(sample, 200), scores].filter(Boolean).join('. ') : ''}
      done={file !== null}
      image={open ? <VerifyImage job={job} file={file} title={title} className="mx-auto max-h-[calc(100vh-190px)] w-auto max-w-full object-contain" /> : null}
    />
  )
}

/** Viewer for a finished verification: summary numbers, an image table by seed, full size, A/B flip and side by side. */
export function VerifyResults() {
  const jobs = useVerify((s) => s.jobs)
  const images = useVerify((s) => s.images)
  const verifyId = useResults((s) => s.verifyId)
  const select = useResults((s) => s.selectVerification)
  const setPage = useApp((s) => s.setPage)
  const [confirm, setConfirm] = useState(false)
  const [deleting, setDeleting] = useState(false)
  const shownId = defaultVerifyId(jobs, verifyId)
  const job = jobs.find((j) => j.id === shownId) ?? null
  const list = viewableVerifications(jobs)

  // Another verification: forget the picks, the open image and the zoom.
  useEffect(() => {
    useResults.getState().reset()
  }, [shownId])

  // Fetch the images of the shown verification.
  useEffect(() => {
    if (!job) return
    for (const f of verifyMissingFiles(job, images)) void useVerify.getState().ensureImage(job.id, f)
  }, [job, images])

  if (!job || !job.result) {
    return (
      <div>
        <PageTitle title="Results" />
        <Card>
          <p className="flex flex-wrap items-center gap-3 text-[13px] text-muted">
            <ImageIcon size={16} />
            <span>No finished verification yet. Verify a quantized file on the Quantize page.</span>
            <Button size="sm" onClick={() => setPage('quantize')}>
              Go to Quantize
            </Button>
          </p>
        </Card>
      </div>
    )
  }

  const st = VERIFY_JOB_STATUS[job.status]
  const result = job.result
  return (
    <div className="space-y-5">
      <PageTitle title="Results">Look closely at a verification: every seed rendered by the original and the quantized file, with the scores under each image.</PageTitle>

      <Card
        title={job.targetLabel ? `${job.request.target} (${job.targetLabel})` : job.request.target}
        description={`${verifyDate(job.createdAt)}, ${seedsText(result.samples.length)}, ${job.request.steps} steps${job.source ? `, original ${job.source}` : ''}`}
        actions={
          <div className="flex flex-wrap items-center justify-end gap-2">
            <StatusChip tone={st.tone} label={st.label} busy={st.busy} />
            <Button size="sm" variant="ghost" disabled={deleting} onClick={() => setConfirm(true)}>
              <Trash2 size={14} />
              Delete verification
            </Button>
          </div>
        }
      >
        <div className="space-y-4">
          <Field label="Verification">
            <select aria-label="Verification to show" className={SELECT_CLASS} value={job.id} onChange={(e) => select(e.target.value)}>
              {list.map((j) => (
                <option key={j.id} value={j.id}>
                  {verifyPickerLabel(j)}
                </option>
              ))}
            </select>
          </Field>
          <VerifySummaryTable result={result} />
        </div>
      </Card>

      <Card title="Images" description="Click an image for full size. Use the A/B button (or Ctrl+click) on two images to compare them.">
        <VerifyGrid job={job} />
      </Card>

      <VerifyCompare job={job} />
      <VerifyOverlay job={job} />

      <Dialog
        open={confirm}
        onOpenChange={setConfirm}
        title="Delete this verification?"
        footer={
          <>
            <Button onClick={() => setConfirm(false)}>Keep it</Button>
            <Button
              variant="danger"
              onClick={() => {
                setConfirm(false)
                setDeleting(true)
                void useVerify
                  .getState()
                  .deleteVerification(job.id)
                  .finally(() => setDeleting(false))
              }}
            >
              <Trash2 size={14} />
              Delete verification
            </Button>
          </>
        }
      >
        <p className="text-[13px] text-muted">The images and numbers of this verification are removed. The quantized file stays.</p>
      </Dialog>
    </div>
  )
}
