import type { Job } from '@shared/types'
import { FreeMemoryButton } from '../FreeMemoryButton'
import { ImageIcon } from 'lucide-react'
import { useRef } from 'react'
import { api } from '../../lib/api'
import { cn } from '../../lib/format'
import { STATE_LABELS, jobFraction, previewJob, stateTone } from '../../lib/jobs'
import { sameData } from '../../lib/sameData'
import { useCreate, batchResults } from '../../stores/create'
import { openPicture } from '../../stores/events'
import { useJobs } from '../../stores/jobs'
import { useServers } from '../../stores/servers'
import { Badge, EmptyState, ProgressBar } from '../ui'

/** Two jobs with the same content. The main process sends fresh copies of every job on each update, so reference
 *  equality never holds; content equality lets a row or a pane skip a render when its own job did not change. It
 *  compares every field (the fields that change most first, so a changed job stops early), never a JSON string:
 *  that cost about 44 ms per update at 4000 jobs. */
export function sameJob(a: Job, b: Job): boolean {
  if (a === b) return true
  return (
    a.state === b.state &&
    a.index === b.index &&
    a.error === b.error &&
    a.waitReason === b.waitReason &&
    sameData(a.progress, b.progress) &&
    sameData(a.sampling, b.sampling) &&
    sameData(a.resultIds, b.resultIds) &&
    sameData(a, b)
  )
}

/** What a preview pane shows of one batch: the job it follows, how many jobs the batch has, and that job's latest
 *  preview frame. Each is selected on its own (a job that did not change keeps its reference, the others are
 *  primitives), so the pane does not render for every other job's progress or preview. */
export function useBatchPreview(batchId: string | null): { job: Job | undefined; batchCount: number; frame: string | undefined } {
  const last = useRef<Job | undefined>(undefined)
  const job = useJobs((s) => {
    const next = previewJob(s.jobs, batchId)
    if (next && last.current && sameJob(last.current, next)) return last.current
    last.current = next
    return next
  })
  const batchCount = useJobs((s) => (batchId ? s.jobs.reduce((n, j) => (j.batchId === batchId ? n + 1 : n), 0) : 0))
  const frame = useJobs((s) => (job ? s.previews[job.id] : undefined))
  return { job, batchCount, frame }
}

/** The "Live preview" part of the Create, Edit and Workflows page: the job of the batch that renders now, with its
 *  latest frame and its progress. `noun` is what the page calls one job of a batch. */
export function LivePreview({ batchId, noun = 'Picture', maxHeight = 'max-h-[52vh]' }: { batchId: string; noun?: string; maxHeight?: string }) {
  const servers = useServers((s) => s.servers)
  const { job, batchCount, frame } = useBatchPreview(batchId)
  const serverName = servers.find((s) => s.id === job?.serverId)?.name
  return (
    <section className="space-y-3">
      <div className="flex flex-wrap items-center gap-3">
        <h2 className="font-[family-name:var(--font-display)] text-[15px] font-semibold">Live preview</h2>
        {job && <Badge tone={stateTone(job.state)}>{STATE_LABELS[job.state]}</Badge>}
        {job && batchCount > 1 && (
          <span className="text-xs text-faint tabular-nums">
            {noun} {job.index + 1} of {batchCount}
          </span>
        )}
        {serverName && <span className="text-xs text-faint">{serverName}</span>}
      </div>
      <div className={cn('flex aspect-[4/3] w-full items-center justify-center overflow-hidden rounded-xl border border-border bg-media', maxHeight)}>
        {frame ? (
          <img src={frame} alt="Preview of the picture being made" className="size-full object-contain" />
        ) : (
          <span className="text-[13px] text-faint">{job?.waitReason ?? 'No preview yet'}</span>
        )}
      </div>
      {job && (
        <div className="space-y-1.5">
          <ProgressBar value={jobFraction(job)} label={`${noun} ${job.index + 1} progress`} />
          <FreeMemoryButton job={job} />
          <div className="flex justify-between gap-3 text-xs text-faint tabular-nums">
            <span>{job.progress ? `Step ${job.progress.value} of ${job.progress.max}` : (job.waitReason ?? '')}</span>
            {job.error && <span className="text-danger-text">{job.error}</span>}
          </div>
        </div>
      )}
    </section>
  )
}

export function PreviewPane() {
  const batchId = useCreate((s) => s.batchId)
  const recent = useCreate((s) => s.recent)
  const results = batchResults(recent, batchId)

  if (!batchId) {
    return (
      <div className="p-6">
        <EmptyState icon={<ImageIcon size={28} />} title="Nothing rendering yet">
          Press Generate. The live preview and the pictures of this batch appear here.
        </EmptyState>
      </div>
    )
  }

  return (
    <div className="space-y-5 p-6">
      <LivePreview batchId={batchId} />
      <section className="space-y-3">
        <h2 className="font-[family-name:var(--font-display)] text-[15px] font-semibold">
          Pictures of this batch <span className="font-normal text-faint tabular-nums">({results.length})</span>
        </h2>
        {results.length === 0 ? (
          <p className="text-[13px] text-muted">Finished pictures appear here.</p>
        ) : (
          <ul className="grid grid-cols-[repeat(auto-fill,minmax(150px,1fr))] gap-3">
            {results.map((item) => (
              <li key={item.id}>
                <button
                  onClick={() => openPicture(item.id)}
                  aria-label={`Open picture ${item.id} in the Gallery`}
                  className="block aspect-square w-full overflow-hidden rounded-lg border border-border bg-media transition-colors hover:border-border-strong"
                >
                  <img src={api().library.mediaUrl(item.id, true)} alt="" loading="lazy" className="size-full object-contain" />
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  )
}
