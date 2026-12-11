import type { LibraryItem } from '@shared/types'
import { Check, Film } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { api } from '../../lib/api'
import { cn } from '../../lib/format'
import { itemTitle } from '../../lib/gallery'
import { useGallery } from '../../stores/gallery'
import { Badge } from '../ui'

/**
 * A video tile: no thumbnail file exists (the app has no decoder), so the tile mounts a muted `<video>` that shows
 * the first frame, only when it scrolls into view, with a film badge and the length.
 */
export function VideoTile({ item }: { item: LibraryItem }) {
  const ref = useRef<HTMLDivElement>(null)
  const [visible, setVisible] = useState(typeof IntersectionObserver === 'undefined')
  useEffect(() => {
    const el = ref.current
    if (!el || visible || typeof IntersectionObserver === 'undefined') return
    const io = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) {
        setVisible(true)
        io.disconnect()
      }
    })
    io.observe(el)
    return () => io.disconnect()
  }, [visible])
  return (
    <div ref={ref} className="relative size-full">
      {visible && (
        <video src={`${api().library.mediaUrl(item.id)}#t=0.1`} muted preload="metadata" playsInline tabIndex={-1} className="size-full object-contain" />
      )}
      <span className="absolute bottom-2 left-2 flex items-center gap-1 rounded-full bg-scrim px-2 py-0.5 text-[11px] text-white tabular-nums">
        <Film size={11} />
        {item.video ? `${item.video.durationS.toFixed(1)} s` : 'Video'}
      </span>
    </div>
  )
}

export function Grid() {
  const items = useGallery((s) => s.items)
  const total = useGallery((s) => s.total)
  const selected = useGallery((s) => s.selected)
  const click = useGallery((s) => s.click)
  const loadMore = useGallery((s) => s.loadMore)
  const sentinel = useRef<HTMLDivElement>(null)

  // Page in the next 200 when the end of the grid scrolls into view.
  useEffect(() => {
    const el = sentinel.current
    if (!el || typeof IntersectionObserver === 'undefined') return
    const io = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) void loadMore()
    })
    io.observe(el)
    return () => io.disconnect()
  }, [loadMore, items.length])

  return (
    <div className="p-6">
      <ul className="grid grid-cols-[repeat(auto-fill,minmax(168px,1fr))] gap-3">
        {items.map((item) => {
          const isSelected = selected.includes(item.id)
          return (
            <li key={item.id}>
              <button
                aria-label={`Picture: ${itemTitle(item)}`}
                aria-pressed={isSelected}
                title={itemTitle(item)}
                onClick={(e) => click(item.id, { ctrl: e.ctrlKey || e.metaKey, shift: e.shiftKey })}
                className={cn(
                  'group relative block aspect-square w-full overflow-hidden rounded-lg border bg-media transition-colors',
                  isSelected ? 'border-accent' : 'border-border hover:border-border-strong'
                )}
              >
                {item.kind === 'video' ? (
                  <VideoTile item={item} />
                ) : (
                  <img src={api().library.mediaUrl(item.id, true)} alt="" loading="lazy" className="size-full object-contain" />
                )}
                {item.kind === 'grid' && (
                  <span className="absolute top-2 right-2">
                    <Badge tone="accent">Grid</Badge>
                  </span>
                )}
                {isSelected && (
                  <span className="absolute top-2 left-2 flex size-5 items-center justify-center rounded-full bg-accent text-accent-fg">
                    <Check size={12} />
                  </span>
                )}
                {item.rating > 0 && (
                  <span className="absolute right-2 bottom-2 rounded-full bg-scrim px-2 py-0.5 text-[11px] text-white tabular-nums">
                    {item.rating} / 5
                  </span>
                )}
              </button>
            </li>
          )
        })}
      </ul>
      {items.length < total && <div ref={sentinel} className="h-10" aria-hidden />}
    </div>
  )
}
