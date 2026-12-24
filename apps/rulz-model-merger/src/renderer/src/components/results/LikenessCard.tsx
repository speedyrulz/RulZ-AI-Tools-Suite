import { Download, Images, Loader2, ScanFace } from 'lucide-react'
import { useEffect, useMemo } from 'react'
import type { GridJob } from '@shared/grid'
import { counted, type LikenessView } from '@shared/likeness'
import {
  answerText,
  blockedReason,
  downloadLabel,
  groupLabel,
  missingPhotosText,
  otherPhotosText,
  OVERCOOK_NOTE,
  PHOTO_HELP,
  photosText,
  referencesText,
  scoreWords,
  zeroPointText
} from '../../lib/likeness'
import { cellsDone, gridIsActive } from '../../lib/grid'
import { useGrid } from '../../stores/grid'
import { useLikeness } from '../../stores/likeness'
import { useScores } from '../../stores/scores'
import { Button, CancelButton, Card, StatusChip } from '../ui'

/** The table of the scores per setting, with the answer above it. */
function Scores({ job, view }: { job: GridJob; view: LikenessView }) {
  const answer = useMemo(() => answerText(job, view), [job, view])
  const shown = useMemo(() => counted(job, view.cells, view.groups), [job, view])
  const meta = view.meta
  if (!meta) return null
  return (
    <div className="mt-4 space-y-2">
      {view.otherPhotos && <p className="text-xs break-words text-warn-text">{otherPhotosText(view.otherPhotos)}</p>}
      <p className="text-[13px] font-medium" aria-live="polite">
        {answer.line}
      </p>
      {[answer.bodyOnly, answer.weak, answer.why, answer.left, answer.facesOnly, answer.warning].map((t) => t && <p key={t} className="text-xs text-warn-text">{t}</p>)}
      {shown.groups.length > 0 && (
        <div className="overflow-x-auto">
          <table className="w-full max-w-3xl text-left text-xs tabular-nums">
            <thead className="text-muted">
              <tr>
                {['Setting', 'Overall', 'Face', 'Body', 'With a face score'].map((h) => (
                  <th key={h} scope="col" className="border-b border-border py-1 pr-4 font-medium">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {shown.groups.map((g) => {
                const w = scoreWords(g, meta, shown.facesOnly)
                return (
                  <tr key={g.key}>
                    <th scope="row" className="border-b border-border py-1 pr-4 font-normal">
                      {groupLabel(job, g.col, g.yi)}
                      {g.baseline && <span className="text-faint"> (LoRA at 0, not ranked)</span>}
                    </th>
                    <td className="border-b border-border py-1 pr-4 font-medium">{w.overall}</td>
                    <td className="border-b border-border py-1 pr-4">{w.face}</td>
                    <td className="border-b border-border py-1 pr-4">{w.body}</td>
                    <td className="border-b border-border py-1 pr-4">
                      {g.withFace} of {g.pictures}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
      <div className="space-y-1 text-xs text-muted">
        <p>{zeroPointText(meta)}</p>
        <p>{referencesText(meta, shown.facesOnly)}</p>
        {meta.notes.length > 0 && <p className="break-words">{meta.notes.join(' ')}</p>}
        <p>{OVERCOOK_NOTE}</p>
      </div>
    </div>
  )
}

/** "Likeness": how much each image of a sweep looks like a person, from reference photos. */
export function LikenessCard({ job }: { job: GridJob }) {
  const status = useLikeness((s) => s.status)
  const view = useLikeness((s) => s.views[job.id])
  const run = useLikeness((s) => s.job)
  const calling = useLikeness((s) => s.calling)
  const sweepRunning = useGrid((s) => s.grids.some((g) => gridIsActive(g.status)))
  const scoresRunning = useScores((s) => s.job?.status === 'running')
  const done = cellsDone(job)

  useEffect(() => {
    const off = useLikeness.getState().init()
    void useLikeness.getState().loadStatus()
    return off
  }, [])
  // Read again when the grid has other images than before.
  useEffect(() => {
    void useLikeness.getState().load(job.id)
  }, [job.id, done, job.finishedAt])

  const { pickPhotos, start, cancel, download } = useLikeness.getState()
  const photos = status?.photos ?? []
  const reason = blockedReason({ job, scorer: status?.scorer ?? null, photos, view, run, sweepRunning, scoresRunning })
  const running = run?.status === 'running' ? run : null
  const ended = !running && run && (run.gridId === job.id || run.kind === 'download') ? run : null
  const models = downloadLabel(status?.scorer ?? null)
  const missing = missingPhotosText(photos)

  return (
    <Card title="Likeness" description="How much each image looks like a person, compared with photos of them that you choose. It runs on the processor.">
      <div className="flex flex-wrap items-center gap-2">
        <Button onClick={() => void pickPhotos()}>
          <Images size={14} />
          Choose reference photos
        </Button>
        <Button disabled={reason !== null || calling} title={reason ?? undefined} onClick={() => void start(job.id)}>
          {calling ? <Loader2 size={14} className="animate-spin" /> : <ScanFace size={14} />}
          {view?.meta ? 'Score likeness again' : 'Score likeness'}
        </Button>
        {models && (
          <Button disabled={!!running || calling} title={running ? 'Wait for the running job to finish first.' : undefined} onClick={() => void download()}>
            <Download size={14} />
            {models}
          </Button>
        )}
      </div>

      <div className="mt-3 space-y-1 text-xs text-muted">
        <p className="break-words" title={photos.map((p) => p.path).join('\n')}>
          {photosText(photos)}
        </p>
        {missing && <p className="break-words text-warn-text">{missing}</p>}
        <p>{PHOTO_HELP}</p>
        {models && status?.scorer.state === 'ready' && <p>The second face scorer is not downloaded. Scoring works without it.</p>}
        {reason && !running && <p>{reason}</p>}
      </div>

      {running && (
        <div className="mt-4 space-y-2" aria-live="polite">
          <div className="flex flex-wrap items-center gap-3">
            <StatusChip tone="warn" label={running.total !== null ? `${running.step} (${running.done} of ${running.total})` : running.step} busy />
            <CancelButton onCancel={cancel} />
          </div>
          {running.total !== null && (
            <div className="h-1.5 w-full max-w-md overflow-hidden rounded-full bg-track" role="progressbar" aria-label="Progress" aria-valuemin={0} aria-valuemax={running.total} aria-valuenow={running.done ?? 0}>
              <div className="h-full bg-accent transition-[width]" style={{ width: `${Math.round(((running.done ?? 0) / running.total) * 100)}%` }} />
            </div>
          )}
          {running.gridId !== null && running.gridId !== job.id && <p className="text-xs text-muted">Another grid is being scored.</p>}
        </div>
      )}

      {ended?.status === 'error' && (
        <p className="mt-3 flex items-start gap-1.5 text-[13px] break-words text-danger-text">
          <StatusChip tone="danger" label="Failed" />
          <span>{ended.error}</span>
        </p>
      )}
      {ended?.status === 'cancelled' && (
        <p className="mt-3">
          <StatusChip tone="idle" label={ended.kind === 'download' ? 'Download cancelled.' : 'Cancelled. Scores saved before are kept.'} />
        </p>
      )}

      {view?.meta && <Scores job={job} view={view} />}
    </Card>
  )
}
