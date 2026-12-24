import type { LibraryItem } from '@shared/types'
import { Columns2, ImageIcon } from 'lucide-react'
import { useState } from 'react'
import { FreeMemoryButton } from '../FreeMemoryButton'
import { api } from '../../lib/api'
import { STATE_LABELS, jobFraction, stateTone } from '../../lib/jobs'
import { batchResults, useCreate } from '../../stores/create'
import { useEdit } from '../../stores/edit'
import { openPicture } from '../../stores/events'
import { useBatchPreview } from '../create/PreviewPane'
import { useServers } from '../../stores/servers'
import { TAB_ACTIONS } from '../../lib/edit'
import { Compare } from '../gallery/Compare'
import { NO_ORIGINAL, useOriginal } from '../gallery/original'
import { Badge, Button, Dialog, EmptyState, ProgressBar, Tooltip } from '../ui'

/** Compare under a result: the same wipe as in the Gallery, in its own window. */
function CompareResult({ item }: { item: LibraryItem }) {
  const original = useOriginal(item)
  const [open, setOpen] = useState(false)
  if (!original) return null
  const button = (
    <Button size="sm" className="w-full" disabled={!original.before} onClick={() => setOpen(true)}>
      <Columns2 size={14} />
      Compare
    </Button>
  )
  if (!original.before)
    return (
      <Tooltip content={NO_ORIGINAL}>
        <span tabIndex={0}>{button}</span>
      </Tooltip>
    )
  return (
    <>
      {button}
      <Dialog open={open} onOpenChange={setOpen} title="Before and after" size="xl">
        <Compare before={original.before} after={api().library.mediaUrl(item.id)} width={item.width} height={item.height} />
      </Dialog>
    </>
  )
}

/** The live preview and the pictures of the edit batch (the Create page's preview, for the edit's own batch). */
export function EditPreview() {
  const batchId = useEdit((s) => s.batchId)
  const tab = useEdit((s) => s.tab)
  const recent = useCreate((s) => s.recent)
  const servers = useServers((s) => s.servers)
  const { job, batchCount, frame } = useBatchPreview(batchId)
  const results = batchResults(recent, batchId)
  const serverName = servers.find((s) => s.id === job?.serverId)?.name

  if (!batchId) {
    return (
      <EmptyState icon={<ImageIcon size={28} />} title="Nothing rendering yet">
        Press {TAB_ACTIONS[tab]}. The live preview and the pictures of this batch appear here.
      </EmptyState>
    )
  }

  return (
    <div className="space-y-5">
      <section className="space-y-3">
        <div className="flex flex-wrap items-center gap-3">
          <h2 className="font-[family-name:var(--font-display)] text-[15px] font-semibold">Live preview</h2>
          {job && <Badge tone={stateTone(job.state)}>{STATE_LABELS[job.state]}</Badge>}
          {job && batchCount > 1 && (
            <span className="text-xs text-faint tabular-nums">
              Picture {job.index + 1} of {batchCount}
            </span>
          )}
          {serverName && <span className="text-xs text-faint">{serverName}</span>}
        </div>
        <div className="flex aspect-[4/3] max-h-[40vh] w-full items-center justify-center overflow-hidden rounded-xl border border-border bg-media">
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
            <div className="flex justify-between text-xs text-faint tabular-nums">
              <span>{job.progress ? `Step ${job.progress.value} of ${job.progress.max}` : (job.waitReason ?? '')}</span>
              {job.error && <span className="text-danger-text">{job.error}</span>}
            </div>
          </div>
        )}
      </section>
      <section className="space-y-3">
        <h2 className="font-[family-name:var(--font-display)] text-[15px] font-semibold">
          Pictures of this batch <span className="font-normal text-faint tabular-nums">({results.length})</span>
        </h2>
        {results.length === 0 ? (
          <p className="text-[13px] text-muted">Finished pictures appear here.</p>
        ) : (
          <ul className="grid grid-cols-[repeat(auto-fill,minmax(150px,1fr))] gap-3">
            {results.map((item) => (
              <li key={item.id} className="space-y-2">
                <button
                  onClick={() => openPicture(item.id)}
                  aria-label={`Open picture ${item.id} in the Gallery`}
                  className="block aspect-square w-full overflow-hidden rounded-lg border border-border bg-media transition-colors hover:border-border-strong"
                >
                  <img src={api().library.mediaUrl(item.id, true)} alt="" loading="lazy" className="size-full object-contain" />
                </button>
                <CompareResult item={item} />
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  )
}
