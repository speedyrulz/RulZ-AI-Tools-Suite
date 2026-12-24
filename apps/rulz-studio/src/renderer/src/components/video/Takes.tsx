import type { LibraryItem } from '@shared/types'
import { AlertTriangle } from 'lucide-react'
import { useRef, useState } from 'react'
import { api } from '../../lib/api'
import type { Take } from '../../lib/takes'
import { openPicture } from '../../stores/events'
import { useVideo } from '../../stores/video'
import { Badge, Button, ConfirmDialog } from '../ui'

/** The clips of a batch side by side. `ended`: no clip of it can still arrive, so one may be chosen over the others. */
export function TakeStrip({ takes, ended }: { takes: Take[]; ended: boolean }) {
  const keepOnly = useVideo((s) => s.keepOnly)
  const keeping = useVideo((s) => s.keeping)
  const [asked, setAsked] = useState<{ keep: string; others: string[] } | null>(null)
  const strip = useRef<HTMLUListElement>(null)
  const clips = takes.flatMap((t) => (t.kind === 'clip' ? [t.item] : []))
  const single = takes.length === 1
  const choose = ended && clips.length > 1
  // One clip with sound at a time.
  const pauseOthers = (playing: HTMLVideoElement): void => {
    strip.current?.querySelectorAll('video').forEach((v) => {
      if (v !== playing) v.pause()
    })
  }
  const ask = (keep: LibraryItem): void => setAsked({ keep: keep.id, others: clips.filter((c) => c.id !== keep.id).map((c) => c.id) })
  const n = asked?.others.length ?? 0
  return (
    <>
      <ul ref={strip} aria-label="Clips of this batch" className={single ? 'space-y-3' : 'grid grid-cols-[repeat(auto-fill,minmax(260px,1fr))] gap-4'}>
        {takes.map((t) => (
          <li key={t.key} className="min-w-0 space-y-2">
            <div className={`flex aspect-video w-full items-center justify-center overflow-hidden rounded-xl border border-border bg-media ${single ? 'max-h-[60vh]' : ''}`}>
              {t.kind === 'clip' ? (
                <video
                  src={api().library.mediaUrl(t.item.id)}
                  controls
                  preload="metadata"
                  className="size-full object-contain"
                  aria-label={single ? 'The finished clip' : `Finished clip, ${t.label}`}
                  onPlay={(e) => pauseOthers(e.currentTarget)}
                />
              ) : (
                <div className="space-y-2 p-3 text-center">
                  <Badge tone={t.state === 'failed' ? 'danger' : 'neutral'}>
                    {t.state === 'failed' && <AlertTriangle size={12} />}
                    {t.state === 'failed' ? 'Failed' : 'Cancelled'}
                  </Badge>
                  <p className="line-clamp-4 text-xs break-words text-muted" title={t.reason}>
                    {t.reason}
                  </p>
                </div>
              )}
            </div>
            <p className="line-clamp-2 text-xs break-words text-faint tabular-nums" title={t.label}>
              {t.label}
            </p>
            {t.kind === 'clip' && (
              <div className="flex flex-wrap gap-2">
                <Button size="sm" onClick={() => openPicture(t.item.id)}>
                  Open in the Gallery
                </Button>
                {choose && (
                  <Button size="sm" disabled={keeping} onClick={() => ask(t.item)}>
                    Keep only this one
                  </Button>
                )}
              </div>
            )}
          </li>
        ))}
      </ul>
      <ConfirmDialog
        open={asked !== null}
        onOpenChange={(open) => {
          if (!open) setAsked(null)
        }}
        title="Keep only this clip?"
        confirmLabel="Move to the Recycle Bin"
        danger
        onConfirm={() => (asked ? keepOnly(asked.keep, asked.others) : undefined)}
      >
        {n === 1 ? 'The other clip of this batch goes' : `The other ${n} clips of this batch go`} to the Recycle Bin.
      </ConfirmDialog>
    </>
  )
}
