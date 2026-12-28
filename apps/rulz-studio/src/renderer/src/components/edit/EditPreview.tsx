import type { WindowItem } from '@shared/ipc'
import { Columns2, ImageIcon } from 'lucide-react'
import { useState } from 'react'
import { api } from '../../lib/api'
import { batchResults, useCreate } from '../../stores/create'
import { useEdit } from '../../stores/edit'
import { openPicture } from '../../stores/events'
import { LivePreview } from '../create/PreviewPane'
import { TAB_ACTIONS } from '../../lib/edit'
import { Compare } from '../gallery/Compare'
import { NO_ORIGINAL, useOriginal } from '../gallery/original'
import { Button, Dialog, EmptyState, Tooltip } from '../ui'

/** Compare under a result: the same wipe as in the Gallery, in its own window. */
function CompareResult({ item }: { item: WindowItem }) {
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
  const results = batchResults(recent, batchId)

  if (!batchId) {
    return (
      <EmptyState icon={<ImageIcon size={28} />} title="Nothing rendering yet">
        Press {TAB_ACTIONS[tab]}. The live preview and the pictures of this batch appear here.
      </EmptyState>
    )
  }

  return (
    <div className="space-y-5">
      <LivePreview batchId={batchId} maxHeight="max-h-[40vh]" />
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
