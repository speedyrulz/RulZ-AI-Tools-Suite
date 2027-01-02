import type { Job, ServerConfig, ServerStatus } from '@shared/types'
import { isVideoTask } from '@shared/video'
import { AlertTriangle, Film, ListOrdered, Trash2, X } from 'lucide-react'
import { memo, useEffect, useRef, useState } from 'react'
import { videoTimeLeft } from '../lib/video'
import { useCatalog } from '../stores/catalog'
import { FreeMemoryButton } from '../components/FreeMemoryButton'
import { sameJob } from '../components/create/PreviewPane'
import { JobError, RetryActions, RetryDialog } from '../components/queue/Retry'
import { UpscalingClips } from '../components/queue/UpscalingClips'
import { Badge, Button, Card, ConfirmDialog, EmptyState, PageTitle, ProgressBar, StatusChip } from '../components/ui'
import { api } from '../lib/api'
import { isRentalServer, serverLabel } from '../lib/create'
import { formatGiB, formatMiB } from '../lib/format'
import { STATE_LABELS, batchRetry, batchTitle, groupBatches, isActive, isFinished, isRetryable, jobFraction, stateTone, type BatchGroup } from '../lib/jobs'
import { focusLost } from '../lib/pageKeys'
import { isRentalId, perHour, rentalName } from '../lib/rental'
import { useJobs } from '../stores/jobs'
import { useRental } from '../stores/rental'
import { useServers } from '../stores/servers'

/** The usual height in a batch card, in px: the title with a line of the prompt, and one row with the space above it. */
const CARD_HEAD = 52
const ROW = 82

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <div className="text-xs text-faint">{label}</div>
      <div className="text-[13px] font-medium tabular-nums">{value}</div>
    </div>
  )
}

function ServerCard({ server, status }: { server: ServerConfig; status: ServerStatus | undefined }) {
  const online = status?.online ?? false
  const live = useRental((s) => s.state?.rental ?? null)
  const rental = isRentalServer(server) ? live : null
  return (
    <Card className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="font-[family-name:var(--font-display)] text-[15px] font-semibold">{serverLabel(server, status)}</h3>
          {/* a rental's address is a tunnel on this PC: it says nothing */}
          <div className="text-xs text-faint tabular-nums">{rental ? `Rented on vast.ai, ${perHour(rental.runningDollarsPerHour)} per hour` : server.url}</div>
        </div>
        <StatusChip tone={online ? 'ok' : 'danger'} label={online ? 'Online' : 'Offline'} />
      </div>
      {online && status ? (
        <>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <Stat label="RAM free / total" value={`${formatGiB(status.ramFreeGiB)} / ${formatGiB(status.ramTotalGiB)}`} />
            <Stat label="VRAM free" value={formatMiB(status.vramFreeMiB)} />
            <Stat label="RulZ Render running / pending" value={`${status.studioRunning} / ${status.studioPending}`} />
            <Stat label="GPU" value={status.gpuName ?? '-'} />
          </div>
          {status.otherJobs > 0 && (
            <p className="text-xs text-muted">
              {status.otherJobs} job{status.otherJobs === 1 ? '' : 's'} from other programs (not touched)
            </p>
          )}
        </>
      ) : (
        <p className="text-xs text-muted">{status?.error ?? 'This server did not answer.'}</p>
      )}
    </Card>
  )
}

/** One row of the queue. Memoised on the job's content (the main process sends new copies of every job on each update),
 *  so a progress step of one job does not re-render the other rows. */
export const JobRow = memo(function JobRow({ job, serverName }: { job: Job; serverName: string | undefined }) {
  const preview = useJobs((s) => s.previews[job.id])
  const cancel = useJobs((s) => s.cancel)
  const video = useCatalog((s) => isVideoTask(s.recipes.find((r) => r.id === job.settings.recipeId)?.task))
  const [now, setNow] = useState(() => Date.now())
  // A workflow's first file may be a video, which has no thumbnail: the tile then shows a film icon.
  const [thumbFailed, setThumbFailed] = useState(false)
  const workflow = job.settings.workflow
  const running = video && job.state === 'running'
  useEffect(() => {
    if (!running) return
    const t = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(t)
  }, [running])
  const left = video ? videoTimeLeft(job, now) : null
  const active = isActive(job)
  // Cancel goes away with the job's end: the focus goes on to Retry, which takes its place.
  const row = useRef<HTMLLIElement>(null)
  const cancelled = useRef(false)
  useEffect(() => {
    if (active || !cancelled.current) return
    cancelled.current = false
    if (focusLost()) row.current?.querySelectorAll('button')[0]?.focus()
  }, [active])
  // A finished clip has no thumbnail file: the tile shows a film icon instead.
  const thumb = preview ?? (!video && !thumbFailed && job.state === 'done' && job.resultIds[0] ? api().library.mediaUrl(job.resultIds[0], true) : undefined)
  return (
    <li ref={row} className="flex items-center gap-3 rounded-lg border border-border bg-panel-2 p-2">
      <div className="flex size-14 shrink-0 items-center justify-center overflow-hidden rounded-md bg-media">
        {thumb ? (
          <img src={thumb} alt="" loading="lazy" decoding="async" onError={() => setThumbFailed(true)} className="size-full object-contain" />
        ) : (
          (video || workflow) && <Film size={20} className="text-faint" />
        )}
      </div>
      <div className="min-w-0 flex-1 space-y-1.5">
        <div className="flex flex-wrap items-center gap-2">
          <Badge tone={stateTone(job.state)}>{STATE_LABELS[job.state]}</Badge>
          {workflow ? (
            <>
              <Badge>Workflow</Badge>
              <span className="min-w-0 truncate text-xs font-medium text-body" title={workflow.name}>
                {workflow.name}
              </span>
              <span className="text-xs text-faint tabular-nums">Run {job.index + 1}</span>
            </>
          ) : (
            <span className="text-xs text-faint tabular-nums">
              {video ? 'Clip' : 'Picture'} {job.index + 1}
            </span>
          )}
          {serverName && <span className="text-xs text-faint">{serverName}</span>}
          {left && <span className="text-xs text-muted tabular-nums">{left}</span>}
        </div>
        {active && job.state !== 'waiting' && (
          <ProgressBar value={jobFraction(job)} label={`${workflow ? 'Run' : video ? 'Clip' : 'Picture'} ${job.index + 1} progress`} />
        )}
        {job.waitReason && job.state === 'waiting' && (
          <p className="flex items-center gap-1.5 text-xs text-warn-text">
            <AlertTriangle size={12} className="shrink-0" />
            {job.waitReason}
          </p>
        )}
        <FreeMemoryButton job={job} />
        {job.error && <JobError text={job.error} />}
      </div>
      {active && (
        <Button
          size="sm"
          variant="ghost"
          aria-label={`Cancel ${workflow ? 'run' : 'picture'} ${job.index + 1}`}
          onClick={() => {
            cancelled.current = true
            void cancel(job.id)
          }}
        >
          <X size={14} />
          Cancel
        </Button>
      )}
      {isRetryable(job) && <RetryActions jobs={[job]} label="Retry" what={`${workflow ? 'run' : video ? 'clip' : 'picture'} ${job.index + 1}`} />}
    </li>
  )
}, (a, b) => a.serverName === b.serverName && sameJob(a.job, b.job))

function BatchActions({ group, onCancel }: { group: BatchGroup; onCancel: (batchId: string) => Promise<void> }) {
  const again = batchRetry(group.jobs)
  const actions = useRef<HTMLDivElement>(null)
  const cancelled = useRef(false)
  const active = group.active > 0
  useEffect(() => {
    if (active || !cancelled.current) return
    cancelled.current = false
    if (!focusLost()) return
    // the batch's own Retry, or (a batch of one has none) the first button of its card
    const next = actions.current?.querySelectorAll('button')[0] ?? actions.current?.closest('section')?.querySelectorAll('button')[0]
    next?.focus()
  }, [active])
  return (
    <div ref={actions} className="flex shrink-0 flex-wrap items-center justify-end gap-2">
      {again && <RetryActions jobs={again.jobs} label={again.label} what="jobs of this batch" />}
      {active && (
        <Button
          size="sm"
          onClick={() => {
            cancelled.current = true
            void onCancel(group.batchId)
          }}
        >
          Cancel batch
        </Button>
      )}
    </div>
  )
}

export function QueuePage() {
  const servers = useServers((s) => s.servers)
  const statuses = useServers((s) => s.statuses)
  const jobs = useJobs((s) => s.jobs)
  const cancelBatch = useJobs((s) => s.cancelBatch)
  const cancelAll = useJobs((s) => s.cancelAll)
  const clearFinished = useJobs((s) => s.clearFinished)
  const [confirmAll, setConfirmAll] = useState(false)
  // Clear finished and Cancel all switch themselves off: the focus goes to the heading of the jobs.
  const heading = useRef<HTMLHeadingElement>(null)
  const asked = useRef({ clear: false, all: false })
  const hasFinished = jobs.some(isFinished)
  const hasActive = jobs.some(isActive)
  useEffect(() => {
    const done = (asked.current.clear && !hasFinished) || (asked.current.all && !hasActive)
    if (!done) return
    asked.current = { clear: false, all: false }
    if (focusLost()) heading.current?.focus()
  }, [hasFinished, hasActive])
  const recipes = useCatalog((s) => s.recipes)
  const groups = groupBatches(jobs)
  const rentalView = useRental((s) => s.state?.rental ?? null)
  const nameOf = (id: string | undefined): string | undefined => {
    const s = servers.find((x) => x.id === id)
    if (s) return serverLabel(s, statuses.find((t) => t.id === s.id))
    // a job pinned to a rental that is not in the list (coming up, or gone) still names it
    return isRentalId(id) ? rentalName(rentalView, id) : undefined
  }

  return (
    <div className="mx-auto max-w-5xl space-y-6 p-8">
      <PageTitle title="Queue">RulZ Render&apos;s own jobs on each server. Jobs from other programs are never touched.</PageTitle>
      <div className="grid gap-4 lg:grid-cols-2">
        {servers
          .filter((s) => s.enabled)
          .map((s) => (
            <ServerCard key={s.id} server={s} status={statuses.find((t) => t.id === s.id)} />
          ))}
      </div>
      <UpscalingClips after={heading} />
      <div className="flex items-center justify-between gap-3">
        <h2 ref={heading} tabIndex={-1} className="rounded-md font-[family-name:var(--font-display)] text-lg font-semibold">
          RulZ Render&apos;s jobs
        </h2>
        <div className="flex gap-2">
          <Button
            size="sm"
            disabled={!hasFinished}
            onClick={() => {
              asked.current.clear = true
              void clearFinished()
            }}
          >
            <Trash2 size={14} />
            Clear finished
          </Button>
          <Button size="sm" variant="danger" disabled={!hasActive} onClick={() => setConfirmAll(true)}>
            Cancel all
          </Button>
        </div>
      </div>
      {groups.length === 0 ? (
        <EmptyState icon={<ListOrdered size={28} />} title="No jobs">
          Jobs you start from Create show up here while they wait and run.
        </EmptyState>
      ) : (
        <div className="space-y-4">
          {groups.map((g) => (
            <Card
              key={g.batchId}
              // cards out of sight are not laid out or painted; until then a card counts with its usual height
              className="[content-visibility:auto]"
              style={{ containIntrinsicHeight: `auto ${CARD_HEAD + g.jobs.length * ROW}px` }}
              title={
                g.jobs[0].settings.workflow
                  ? `${g.jobs[0].settings.workflow.name}: ${g.jobs.length} ${g.jobs.length === 1 ? 'run' : 'runs'}`
                  : batchTitle(g.jobs.length, isVideoTask(recipes.find((r) => r.id === g.jobs[0].settings.recipeId)?.task))
              }
              description={
                String(g.jobs[0].settings.values.prompt ?? '').slice(0, 120) ||
                `${g.done} done, ${g.active} active${g.failed ? `, ${g.failed} failed` : ''}`
              }
              actions={<BatchActions group={g} onCancel={cancelBatch} />}
            >
              <ul className="space-y-2">
                {g.jobs.map((j) => (
                  <JobRow key={j.id} job={j} serverName={nameOf(j.serverId ?? j.pinnedServerId)} />
                ))}
              </ul>
            </Card>
          ))}
        </div>
      )}
      <RetryDialog />
      <ConfirmDialog
        open={confirmAll}
        onOpenChange={setConfirmAll}
        title="Cancel all jobs"
        confirmLabel="Cancel all jobs"
        cancelLabel="Keep them"
        danger
        onConfirm={() => {
          asked.current.all = true
          return cancelAll()
        }}
      >
        Every waiting and running job of RulZ Render is cancelled. Jobs of other programs are not touched.
      </ConfirmDialog>
    </div>
  )
}
