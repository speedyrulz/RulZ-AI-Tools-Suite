import { AlertTriangle, ImageIcon, Loader2, Workflow } from 'lucide-react'
import { FreeMemoryButton } from '../FreeMemoryButton'
import { useMemo } from 'react'
import { api } from '../../lib/api'
import { STATE_LABELS, jobFraction, stateTone } from '../../lib/jobs'
import { effectiveWorkflowGpu, missingNodeLines, okServerIds } from '../../lib/workflows'
import { openPicture } from '../../stores/events'
import { selectOnlineIds, useServers } from '../../stores/servers'
import { useWorkflows } from '../../stores/workflows'
import { useBatchPreview } from '../create/PreviewPane'
import { VideoTile } from '../gallery/Grid'
import { Badge, Button, EmptyState, ProgressBar } from '../ui'

/** The one red button of the page, with what stops a server from running the workflow. */
export function WorkflowBar() {
  const form = useWorkflows((s) => s.open?.form)
  const gpu = useWorkflows((s) => s.gpu)
  const submitting = useWorkflows((s) => s.submitting)
  const generate = useWorkflows((s) => s.generate)
  const arranging = useWorkflows((s) => s.arranging)
  const servers = useServers((s) => s.servers)
  const statuses = useServers((s) => s.statuses)
  const online = selectOnlineIds({ servers, statuses })
  const lines = useMemo(() => (form ? missingNodeLines(form, servers, statuses) : []), [form, servers, statuses])
  if (!form) return null
  const ok = okServerIds(form, online)
  const effective = effectiveWorkflowGpu(gpu, ok)
  const allowed = ok.length > 0 && (effective === 'both' || ok.includes(effective))
  return (
    <div className="space-y-2 border-t border-border bg-panel p-4">
      {lines.length > 0 && (
        <div className="space-y-1 text-xs text-warn-text">
          {lines.map((l) => (
            <p key={l} className="flex items-start gap-1.5">
              <AlertTriangle size={14} className="mt-px shrink-0" />
              {l}
            </p>
          ))}
          <p className="text-faint">Install the missing nodes with RulZFlow&apos;s Missing nodes window.</p>
        </div>
      )}
      {online.length === 0 && (
        <p className="flex items-center gap-1.5 text-xs text-danger-text">
          <AlertTriangle size={14} />
          No server is running. Start one with RulZ ComfyUI Launcher.
        </p>
      )}
      <Button variant="primary" size="lg" className="w-full" disabled={!allowed || submitting || arranging} onClick={() => void generate()}>
        {submitting ? <Loader2 size={16} className="animate-spin" /> : <Workflow size={16} />}
        Generate
      </Button>
      <p className="text-center text-xs text-faint">{arranging ? 'Press Done arranging first' : 'Ctrl+Enter'}</p>
    </div>
  )
}

/** The live preview of the batch this page sent, and what it made so far (newest first). */
export function WorkflowPreview() {
  const batchId = useWorkflows((s) => s.batchId)
  const recent = useWorkflows((s) => s.recent)
  const servers = useServers((s) => s.servers)
  const { job, batchCount, frame } = useBatchPreview(batchId)
  const results = useMemo(
    () => (batchId ? recent.filter((i) => i.batchId === batchId).sort((a, b) => b.createdAt - a.createdAt || (a.id < b.id ? 1 : -1)) : []),
    [recent, batchId]
  )
  const serverName = servers.find((s) => s.id === job?.serverId)?.name

  if (!batchId) {
    return (
      <div className="p-6">
        <EmptyState icon={<ImageIcon size={28} />} title="Nothing rendering yet">
          Press Generate. The live preview and the files of this batch appear here.
        </EmptyState>
      </div>
    )
  }

  return (
    <div className="space-y-5 p-6">
      <section className="space-y-3">
        <div className="flex flex-wrap items-center gap-3">
          <h2 className="font-[family-name:var(--font-display)] text-[15px] font-semibold">Live preview</h2>
          {job && <Badge tone={stateTone(job.state)}>{STATE_LABELS[job.state]}</Badge>}
          {job && batchCount > 1 && (
            <span className="text-xs text-faint tabular-nums">
              Run {job.index + 1} of {batchCount}
            </span>
          )}
          {serverName && <span className="text-xs text-faint">{serverName}</span>}
        </div>
        <div className="flex aspect-[4/3] max-h-[52vh] w-full items-center justify-center overflow-hidden rounded-xl border border-border bg-media">
          {frame ? (
            <img src={frame} alt="Preview of the picture being made" className="size-full object-contain" />
          ) : (
            <span className="text-[13px] text-faint">{job?.waitReason ?? 'No preview yet'}</span>
          )}
        </div>
        {job && (
          <div className="space-y-1.5">
            <ProgressBar value={jobFraction(job)} />
            <FreeMemoryButton job={job} />
            <div className="flex justify-between gap-3 text-xs text-faint tabular-nums">
              <span>{job.progress ? `Step ${job.progress.value} of ${job.progress.max}` : (job.waitReason ?? '')}</span>
              {job.error && <span className="text-danger-text">{job.error}</span>}
            </div>
          </div>
        )}
      </section>
      <section className="space-y-3">
        <h2 className="font-[family-name:var(--font-display)] text-[15px] font-semibold">
          Files of this batch <span className="font-normal text-faint tabular-nums">({results.length})</span>
        </h2>
        {results.length === 0 ? (
          <p className="text-[13px] text-muted">Finished pictures and videos appear here.</p>
        ) : (
          <ul className="grid grid-cols-[repeat(auto-fill,minmax(150px,1fr))] gap-3">
            {results.map((item, n) => (
              <li key={item.id}>
                <button
                  onClick={() => openPicture(item.id)}
                  aria-label={`Open ${item.kind === 'video' ? 'video' : 'picture'} ${n + 1} of this batch in the Gallery`}
                  className="block aspect-square w-full overflow-hidden rounded-lg border border-border bg-media transition-colors hover:border-border-strong"
                >
                  {item.kind === 'video' ? (
                    <VideoTile item={item} />
                  ) : (
                    <img src={api().library.mediaUrl(item.id, true)} alt="" loading="lazy" className="size-full object-contain" />
                  )}
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  )
}
