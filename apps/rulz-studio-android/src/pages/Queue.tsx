import { ListOrdered, X } from 'lucide-react'
import { useLayoutEffect, useMemo, useRef, useState } from 'react'
import { isVideoRecipe, recipeLabelOf } from '../lib/video'
import type { PhoneJob } from '@shared/phone'
import { EmptyState, ProgressBar } from '../components/controls'
import { Thumb } from '../components/Pictures'
import { TabPage } from '../components/TabPage'
import { Badge, Button, IconButton, Sheet } from '../components/ui'
import { STATE_LABELS, batchTitle, groupBatches, isActive, jobFraction, progressLine, stateTone, type BatchGroup } from '../lib/jobs'
import { relativeTime } from '../lib/format'
import { useCatalog } from '../stores/catalog'
import { useJobs } from '../stores/jobs'
import { useUi } from '../stores/ui'

function JobRow({ job, serverName, video, onCancel }: { job: PhoneJob; serverName?: string; video: boolean; onCancel: () => void }) {
  const openDetail = useUi((s) => s.openDetail)
  const active = isActive(job)
  const picture = job.resultIds[0]
  return (
    <li className="space-y-1.5 rounded-xl border border-border bg-panel-2 p-3">
      <div className="flex items-center gap-2">
        {job.state === 'done' && picture && (
          <button type="button" className="size-12 shrink-0 overflow-hidden rounded-lg active:opacity-80" onClick={() => openDetail(picture)} aria-label={`Open the result of job #${job.index + 1}`}>
            <Thumb id={picture} className="size-full" video={video} />
          </button>
        )}
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-1.5">
            <Badge tone={stateTone(job.state)}>{STATE_LABELS[job.state]}</Badge>
            <span className="text-[12px] text-faint tabular-nums">#{job.index + 1}</span>
            {serverName && <span className="truncate text-[12px] text-faint">{serverName}</span>}
            {job.seed !== undefined && <span className="text-[12px] text-faint tabular-nums">seed {job.seed}</span>}
          </div>
        </div>
        {active && (
          <IconButton label={`Cancel job #${job.index + 1}`} data-cancel={job.batchId} data-job={job.index} className="-my-1 -mr-1 size-10" onClick={onCancel}>
            <X size={18} />
          </IconButton>
        )}
      </div>
      {(job.state === 'running' || job.state === 'collecting') && <ProgressBar value={jobFraction(job)} label={`Progress of job #${job.index + 1}`} />}
      {active && job.state !== 'waiting' && progressLine(job) && <p className="text-[12px] text-muted tabular-nums">{progressLine(job)}</p>}
      {job.state === 'waiting' && job.waitReason && <p className="text-[12px] text-warn-text">{job.waitReason}</p>}
      {job.error && <p className="text-[12px] break-words text-danger-text">{job.error}</p>}
    </li>
  )
}

function BatchCard({ group, recipeLabel, video, serverNames, onCancelJob, onCancelBatch }: { group: BatchGroup; recipeLabel: string; video: boolean; serverNames: Record<string, string>; onCancelJob: (id: string) => void; onCancelBatch: () => void }) {
  const [open, setOpen] = useState(group.active > 0 || group.jobs.length <= 4)
  const prompt = group.jobs[0]?.prompt ?? ''
  const test = group.jobs.some((j) => j.test)
  return (
    <section data-batch={group.batchId} className="space-y-3 rounded-2xl border border-border bg-panel p-4">
      <div className="flex items-start gap-2">
        <button type="button" className="min-w-0 flex-1 text-left" onClick={() => setOpen((o) => !o)} aria-expanded={open}>
          <h2 className="font-[family-name:var(--font-display)] text-[15px] font-semibold">{test ? `LoRA test, ${group.jobs.length} pictures` : batchTitle(group.jobs.length, video)}</h2>
          <p className="text-[12px] text-faint">
            {recipeLabel} · {relativeTime(group.createdAt)} · {group.done} done{group.active > 0 ? `, ${group.active} to go` : ''}
            {group.failed > 0 ? `, ${group.failed} failed` : ''}
            {group.cancelled > 0 ? `, ${group.cancelled} cancelled` : ''}
          </p>
          {prompt && <p className="mt-1 line-clamp-2 text-[13px] text-muted">{prompt}</p>}
        </button>
        {group.active > 0 && (
          <Button size="sm" variant="danger" data-cancel={group.batchId} onClick={onCancelBatch} aria-label={`Cancel batch, ${recipeLabel}`}>
            Cancel batch
          </Button>
        )}
      </div>
      {open && (
        <ul className="space-y-2">
          {group.jobs.map((j) => (
            <JobRow key={j.id} job={j} serverName={j.serverId ? serverNames[j.serverId] : undefined} video={video} onCancel={() => onCancelJob(j.id)} />
          ))}
        </ul>
      )}
    </section>
  )
}

export function Queue() {
  const jobs = useJobs((s) => s.jobs)
  const loaded = useJobs((s) => s.loaded)
  const error = useJobs((s) => s.error)
  const cancel = useJobs((s) => s.cancel)
  const cancelBatch = useJobs((s) => s.cancelBatch)
  const recipes = useCatalog((s) => s.recipes)
  const servers = useCatalog((s) => s.servers)
  const [confirmId, setConfirmId] = useState<string | null>(null)
  const [problem, setProblem] = useState('')
  const [confirmJobId, setConfirmJobId] = useState<string | null>(null)
  const groups = useMemo(() => groupBatches(jobs), [jobs])
  // The batch from the live list, so the count in the question follows the jobs finishing while it is open.
  const confirm = groups.find((g) => g.batchId === confirmId) ?? null
  const serverNames = useMemo(() => Object.fromEntries(servers.map((s) => [s.id, s.name])), [servers])
  const recipeOf = (id: string) => recipes.find((r) => r.id === id)
  // Only work that has begun is asked about; the question goes when the job finishes by itself.
  const begun = (j: PhoneJob): boolean => j.state === 'running' || j.state === 'collecting'
  const confirmJob = jobs.find((j) => j.id === confirmJobId && begun(j)) ?? null
  const cancelJob = (id: string): void => void cancel(id).then((m) => setProblem(m ?? ''))
  // A cancel button goes when the computer's next list shows its job or batch as finished. The one with the keyboard is
  // read here, while it is still on the screen: the focus goes on to the batch's next job, or to the batch's heading.
  const page = useRef<HTMLDivElement>(null)
  const held = document.activeElement as HTMLElement | null
  useLayoutEffect(() => {
    const batch = held?.dataset?.cancel
    // still there, or the focus is somewhere else by now: it stays where it is
    if (!batch || held.isConnected || (document.activeElement && document.activeElement !== document.body) || !page.current) return
    const card = Array.from(page.current.querySelectorAll<HTMLElement>('[data-batch]')).find((c) => c.dataset.batch === batch)
    const later = Array.from(card?.querySelectorAll<HTMLElement>('[data-job]') ?? []).find((b) => Number(b.dataset.job) > Number(held.dataset.job))
    const next = later ?? (card ?? page.current).querySelector<HTMLElement>('[aria-expanded]')
    // a tap leaves no focus ring, and then the screen must not jump either
    next?.focus({ preventScroll: true })
    if (next?.matches(':focus-visible')) next.scrollIntoView({ block: 'nearest' })
  }, [jobs])

  return (
    <TabPage title="Queue">
      <div ref={page} className="mx-auto max-w-lg space-y-3 p-4">
        {problem && <p role="alert" className="rounded-lg border border-danger-border bg-danger-bg p-3 text-[13px] text-danger-text">{problem}</p>}
        {error && !loaded && <p className="text-[13px] text-danger-text">{error}</p>}
        {groups.length === 0 ? (
          <EmptyState icon={<ListOrdered size={28} />} title={loaded ? 'Nothing in the queue' : 'Reading the queue…'}>
            {loaded ? 'Start a batch on Create or Video. Jobs started on the computer show here too.' : undefined}
          </EmptyState>
        ) : (
          <>
            <p className="px-1 text-[12px] text-faint">Jobs started on the computer are listed here too, and you can cancel them from here.</p>
            {groups.map((g) => {
              const recipe = recipeOf(g.jobs[0].recipeId)
              return (
                <BatchCard
                  key={g.batchId}
                  group={g}
                  recipeLabel={recipeLabelOf(recipe, g.jobs[0].recipeId)}
                  video={isVideoRecipe(recipe, g.jobs[0].recipeId)}
                  serverNames={serverNames}
                  onCancelJob={(id) => (jobs.some((j) => j.id === id && begun(j)) ? setConfirmJobId(id) : cancelJob(id))}
                  onCancelBatch={() => setConfirmId(g.batchId)}
                />
              )
            })}
          </>
        )}
      </div>
      <Sheet
        open={!!confirmJob}
        onOpenChange={(o) => !o && setConfirmJobId(null)}
        title="Cancel this job?"
        footer={
          <>
            <Button onClick={() => setConfirmJobId(null)}>Keep it</Button>
            <Button
              variant="danger"
              onClick={() => {
                const id = confirmJob?.id
                setConfirmJobId(null)
                if (id) cancelJob(id)
              }}
            >
              Cancel job
            </Button>
          </>
        }
      >
        <p className="px-4 pb-4 text-[15px] text-muted">Job #{(confirmJob?.index ?? 0) + 1} has started. The work done on it so far is lost. Finished jobs are kept.</p>
      </Sheet>
      <Sheet
        open={!!confirm}
        onOpenChange={(o) => !o && setConfirmId(null)}
        title="Cancel the whole batch?"
        footer={
          <>
            <Button onClick={() => setConfirmId(null)}>Keep it</Button>
            <Button
              variant="danger"
              onClick={() => {
                const id = confirm?.batchId
                setConfirmId(null)
                if (id) void cancelBatch(id).then((m) => setProblem(m ?? ''))
              }}
            >
              Cancel batch
            </Button>
          </>
        }
      >
        <p className="px-4 pb-4 text-[15px] text-muted">
          {confirm?.active} unfinished {confirm?.active === 1 ? 'job' : 'jobs'} will be cancelled. Pictures already made are kept.
        </p>
      </Sheet>
    </TabPage>
  )
}
