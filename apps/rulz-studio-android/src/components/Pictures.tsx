import { Clapperboard, ImageOff, Star } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import type { PhoneItem } from '@shared/phone'
import { cn } from '../lib/format'
import { link } from '../lib/remote'
import { PictureCache } from '../lib/thumbs'
import type { GalleryStore } from '../stores/gallery'
import { useLink } from '../stores/link'
import { Spinner } from './ui'

export const thumbs = new PictureCache((id) => link.invoke('phone.thumb', id), 500, 4)
/** The screen-size previews of the detail view: few are kept, they are big. */
export const previews = new PictureCache((id) => link.invoke('phone.preview', id), 6, 2)

/** A picture loaded from the cache when it scrolls into view. */
export function CachedPicture({ id, cache, className, alt = '', eager, video }: { id: string; cache: PictureCache; className?: string; alt?: string; eager?: boolean; video?: boolean }) {
  const ref = useRef<HTMLDivElement>(null)
  const [src, setSrc] = useState<string | null | undefined>(() => cache.peek(id))
  const [visible, setVisible] = useState(!!eager)
  const [failed, setFailed] = useState(false)
  // A new connection: a picture that failed to load, or that the computer said was gone, is asked for again.
  const epoch = useLink((s) => s.connectEpoch)

  useEffect(() => {
    setSrc(cache.peek(id))
    setFailed(false)
  }, [id, cache, epoch])

  useEffect(() => {
    if (visible || !ref.current) return
    const io = new IntersectionObserver((entries) => entries.some((e) => e.isIntersecting) && setVisible(true), { rootMargin: '300px' })
    io.observe(ref.current)
    return () => io.disconnect()
  }, [visible])

  useEffect(() => {
    if (!visible || src !== undefined) return
    let live = true
    cache.load(id).then(
      (u) => live && setSrc(u),
      () => live && setFailed(true)
    )
    return () => {
      live = false
    }
  }, [visible, src, id, cache, epoch])

  return (
    <div ref={ref} className={cn('flex items-center justify-center overflow-hidden bg-panel-2', className)}>
      {src ? <img src={src} alt={alt} draggable={false} className="size-full object-cover" /> : src === null || failed ? (video ? <Clapperboard size={22} className="text-faint" /> : <ImageOff size={20} className="text-faint" />) : <Spinner className="text-faint" />}
    </div>
  )
}

/** `video`: the computer may have no picture for a clip that still exists (null); that shows a clip tile, not a gone picture. */
export function Thumb({ id, className, alt, video }: { id: string; className?: string; alt?: string; video?: boolean }) {
  return <CachedPicture id={id} cache={thumbs} className={className} alt={alt} video={video} />
}

/** A grid of thumbnails with endless scrolling. The store decides what is listed. */
export function GalleryGrid({ store, onOpen }: { store: GalleryStore; onOpen: (item: PhoneItem) => void }) {
  const items = store((s) => s.items)
  const loading = store((s) => s.loading)
  const done = store((s) => s.done)
  const error = store((s) => s.error)
  const loadMore = store((s) => s.loadMore)
  const reload = store((s) => s.reload)
  const sentinel = useRef<HTMLDivElement>(null)

  // The next page when the end of the list scrolls into view.
  useEffect(() => {
    const el = sentinel.current
    if (!el) return
    const io = new IntersectionObserver((entries) => entries.some((e) => e.isIntersecting) && void loadMore(), { rootMargin: '600px' })
    io.observe(el)
    return () => io.disconnect()
  }, [loadMore, items.length, done, loading])

  return (
    <div>
      <div className="grid grid-cols-3 gap-1 p-1">
        {items.map((item) => (
          <button key={item.id} type="button" className="relative aspect-square overflow-hidden rounded-md bg-panel-2 active:opacity-80" onClick={() => onOpen(item)} aria-label={`Open ${item.recipeLabel}`}>
            <Thumb id={item.id} className="size-full" video={item.kind === 'video'} />
            {item.kind === 'video' && (
              <span className="absolute bottom-1 left-1 inline-flex items-center gap-1 rounded bg-black/65 px-1.5 py-0.5 text-[11px] text-white">
                <Clapperboard size={12} />
                {item.video ? `${item.video.durationS.toFixed(0)} s` : ''}
              </span>
            )}
            {item.rating > 0 && (
              <span className="absolute right-1 bottom-1 inline-flex items-center gap-0.5 rounded bg-black/65 px-1.5 py-0.5 text-[11px] text-white">
                <Star size={11} className="fill-warn text-warn" />
                {item.rating}
              </span>
            )}
          </button>
        ))}
      </div>
      <div ref={sentinel} className="flex min-h-14 items-center justify-center py-3 text-[13px] text-faint">
        {loading ? (
          <Spinner className="text-accent" />
        ) : error ? (
          <button className="rounded-lg px-3 py-2 text-danger-text active:bg-hover" onClick={() => void (items.length ? loadMore() : reload())}>
            {error} Tap to try again.
          </button>
        ) : done && items.length > 0 ? (
          'That is everything.'
        ) : null}
      </div>
    </div>
  )
}
