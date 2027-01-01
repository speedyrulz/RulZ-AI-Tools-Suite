import type { ClipUpscale } from '@shared/clipUpscale'
import { ArrowUpRight, Maximize2, RotateCcw, Trash2, X } from 'lucide-react'
import { useEffect, useRef, type RefObject } from 'react'
import { howText, upscaleActive } from '../../lib/clipUpscale'
import { useHadFocus } from '../../lib/hadFocus'
import { focusLost } from '../../lib/pageKeys'
import { useClipUpscale } from '../../stores/clipUpscale'
import { openPicture } from '../../stores/events'
import { UpscaleProgress } from '../upscale/ClipUpscale'
import { Button, Card } from '../ui'

function UpscaleRow({ entry }: { entry: ClipUpscale }) {
  const cancel = useClipUpscale((s) => s.cancel)
  const retry = useClipUpscale((s) => s.retry)
  const active = upscaleActive(entry)
  const name = entry.title || 'Clip without a prompt'
  // Cancel and Try again take each other's place: the focus goes on to the one that is there.
  const row = useRef<HTMLLIElement>(null)
  const pressed = useRef(false)
  // An upscale also ends by itself.
  const { ref: cancelRef, had } = useHadFocus()
  useEffect(() => {
    if (!pressed.current && !had.current) return
    pressed.current = false
    had.current = false
    if (focusLost()) row.current?.querySelectorAll('button')[0]?.focus()
  }, [active, had])
  const press = (run: (id: string) => Promise<void>): void => {
    pressed.current = true
    void run(entry.id)
  }
  return (
    <li ref={row} className="flex flex-wrap items-center gap-3 rounded-lg border border-border bg-panel-2 p-3">
      <div className="min-w-64 flex-1 space-y-1.5">
        <div className="truncate text-[13px] font-medium" title={name}>
          {name}
        </div>
        <div className="text-xs text-faint">
          {howText(entry.how)}
          {entry.auto && ', added by itself'}
        </div>
        <UpscaleProgress entry={entry} />
        {entry.error && <p className="text-xs break-words text-danger-text">{entry.error}</p>}
      </div>
      <div className="flex shrink-0 flex-wrap gap-2">
        {active && (
          <Button ref={cancelRef} size="sm" variant="ghost" aria-label={`Cancel the upscale: ${name}`} onClick={() => press(cancel)}>
            <X size={14} />
            Cancel
          </Button>
        )}
        {(entry.state === 'failed' || entry.state === 'cancelled') && (
          <Button size="sm" aria-label={`Try again: ${name}`} onClick={() => press(retry)}>
            <RotateCcw size={14} />
            Try again
          </Button>
        )}
        <Button size="sm" variant={entry.resultId ? 'secondary' : 'ghost'} aria-label={`Open in the Gallery: ${name}`} onClick={() => openPicture(entry.resultId ?? entry.itemId)}>
          <ArrowUpRight size={14} />
          Open in the Gallery
        </Button>
      </div>
    </li>
  )
}

/** The clips RulZ Video Upscaler works on; not there when there are none. `after` gets the focus when the card goes away. */
export function UpscalingClips({ after }: { after: RefObject<HTMLElement | null> }) {
  const list = useClipUpscale((s) => s.list)
  const clear = useClipUpscale((s) => s.clearFinished)
  const title = useRef<HTMLSpanElement>(null)
  const cleared = useRef(false)
  const hasFinished = list.some((u) => !upscaleActive(u))
  useEffect(() => {
    if (!cleared.current || hasFinished) return
    cleared.current = false
    if (focusLost()) (title.current ?? after.current)?.focus()
  }, [hasFinished, after])
  if (list.length === 0) return null
  return (
    <Card
      title={
        <span ref={title} tabIndex={-1} className="flex items-center gap-2 rounded-md">
          <Maximize2 size={16} className="text-muted" />
          Upscaling clips
        </span>
      }
      description="RulZ Video Upscaler does one clip at a time. Jobs for this PC wait while it works."
      actions={
        <Button
          size="sm"
          className="shrink-0"
          aria-label="Clear finished upscales"
          disabled={!hasFinished}
          onClick={() => {
            cleared.current = true
            void clear()
          }}
        >
          <Trash2 size={14} />
          Clear finished
        </Button>
      }
    >
      <ul aria-label="Upscaling clips" className="space-y-2">
        {list.map((u) => (
          <UpscaleRow key={u.id} entry={u} />
        ))}
      </ul>
    </Card>
  )
}
