import { Clapperboard, ImageOff, Play, Share2, Sparkles, Wand2 } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { isVideoTask } from '@shared/video'
import type { PhoneItem } from '@shared/phone'
import { downloadOriginal, shareFile, type Downloaded } from '../lib/files'
import { cn, errorMessage, formatBytes, splitFile } from '../lib/format'
import { EXTENDED_CLIP_NOTE, detailRows, isExtendedClip, shareFileName } from '../lib/gallery'
import { link } from '../lib/remote'
import { useCatalog } from '../stores/catalog'
import { useCreate } from '../stores/create'
import { useGallery } from '../stores/gallery'
import { useLink } from '../stores/link'
import { useUi } from '../stores/ui'
import { useVideo } from '../stores/video'
import { ProgressBar, Stars } from './controls'
import { previews } from './Pictures'
import { Button, Sheet, Spinner } from './ui'

type Load = { state: 'loading' } | { state: 'gone' } | { state: 'error'; message: string } | { state: 'ready'; item: PhoneItem }

/** The detail view of a gallery picture or clip: the picture, its settings, rating, share, and the buttons that carry its
 *  settings (or the picture itself) over to Create and Video. */
export function ItemSheet() {
  const id = useUi((s) => s.detailId)
  const open = useUi((s) => s.openDetail)
  return (
    <Sheet open={!!id} onOpenChange={(o) => !o && open(null)} title="Details" full>
      {id && <Detail key={id} id={id} close={() => open(null)} />}
    </Sheet>
  )
}

function Detail({ id, close }: { id: string; close: () => void }) {
  const [load, setLoad] = useState<Load>({ state: 'loading' })
  const setTab = useUi((s) => s.setTab)
  const recipes = useCatalog((s) => s.recipes)
  const replace = useGallery((s) => s.replace)
  const [busy, setBusy] = useState('')
  const [progress, setProgress] = useState<number | null>(null)
  const [error, setError] = useState('')
  const [clip, setClip] = useState<Downloaded | null>(null)
  const cancelled = useRef(false)
  const files = useRef<Downloaded[]>([])

  useEffect(() => {
    cancelled.current = false
    let live = true
    const cached = useGallery.getState().items.find((i) => i.id === id)
    if (cached) setLoad({ state: 'ready', item: cached })
    link.invoke('phone.item', id).then(
      (item) => live && setLoad(item ? { state: 'ready', item } : cached ? { state: 'ready', item: cached } : { state: 'gone' }),
      (e) => live && !cached && setLoad({ state: 'error', message: errorMessage(e) })
    )
    return () => {
      live = false
      // A download in progress stops, and what it left in the cache goes.
      cancelled.current = true
      for (const f of files.current) void f.remove()
    }
  }, [id])

  if (load.state === 'loading') return <p className="p-6 text-center text-[14px] text-muted">Loading…</p>
  if (load.state === 'gone') return <p className="p-6 text-center text-[14px] text-muted">That picture is not in the library any more.</p>
  if (load.state === 'error') return <p className="p-6 text-center text-[14px] text-danger-text">{load.message}</p>
  const item = load.item
  const isVideo = item.kind === 'video'
  const recipe = recipes.find((r) => r.id === item.settings.recipeId)
  // An extended clip is made on the computer: the phone has no extend recipe and cannot redo it.
  const extended = isExtendedClip(item)

  const download = async (): Promise<Downloaded> => {
    setProgress(0)
    try {
      const file = await downloadOriginal((offset) => link.invoke('phone.chunk', item.id, offset), shareFileName(item), (done, total) => setProgress(done / total), () => cancelled.current)
      // Closed while the last piece was on its way: nothing is left behind, and nothing is shared or played.
      if (cancelled.current) {
        void file.remove()
        throw new Error('Cancelled.')
      }
      files.current.push(file)
      return file
    } finally {
      setProgress(null)
    }
  }

  const rate = async (n: number): Promise<void> => {
    setError('')
    try {
      const updated = await link.invoke('library.setRating', item.id, n)
      setLoad({ state: 'ready', item: updated })
      replace(updated)
    } catch (e) {
      setError(errorMessage(e))
    }
  }

  const share = async (): Promise<void> => {
    setBusy('share')
    setError('')
    try {
      const file = await download()
      await shareFile(file, shareFileName(item), item.recipeLabel)
    } catch (e) {
      if (!cancelled.current) setError(`Couldn't share it: ${errorMessage(e)}`)
    } finally {
      setBusy('')
    }
  }

  const play = async (): Promise<void> => {
    setBusy('play')
    setError('')
    try {
      setClip(await download())
    } catch (e) {
      if (!cancelled.current) setError(`Couldn't load the clip: ${errorMessage(e)}`)
    } finally {
      setBusy('')
    }
  }

  const useSettings = (): void => {
    const ok = recipe && isVideoTask(recipe.task) ? useVideo.getState().applyItem(item) : useCreate.getState().applyItem(item)
    if (ok) {
      setTab(recipe && isVideoTask(recipe.task) ? 'video' : 'create')
      close()
    }
  }

  const useAsStart = async (): Promise<void> => {
    setBusy('start')
    const ok = await useVideo.getState().useGalleryPicture(item.id)
    setBusy('')
    if (ok) {
      setTab('video')
      close()
    }
  }

  const aspect = item.width > 0 && item.height > 0 ? `${item.width} / ${item.height}` : '1 / 1'
  const rows = detailRows(item, recipe && recipe.variants.length > 1 ? recipe.variants.find((v) => v.id === item.settings.variantId)?.label : undefined)
  // A model slot by the name Create gives it; when the recipe is gone, another recipe with the same slot names it.
  const slotName = (slot: string): string => [recipe, ...recipes].flatMap((r) => r?.modelSlots ?? []).find((m) => m.slot === slot)?.label ?? slot
  const models = Object.entries(item.settings.models)
  return (
    <div className="px-safe space-y-4 pb-6">
      <div className="mx-auto w-full max-w-lg overflow-hidden bg-black" style={{ aspectRatio: aspect, maxHeight: '62dvh' }}>
        {isVideo && clip ? (
          <video src={clip.src} controls autoPlay playsInline className="size-full object-contain" aria-label="The clip" />
        ) : (
          <div className="relative size-full">
            <PreviewImage id={item.id} video={isVideo} />
            {isVideo && (
              <button type="button" className="absolute inset-0 flex items-center justify-center bg-black/25 active:bg-black/40" onClick={() => void play()} disabled={busy !== ''} aria-label="Play the clip">
                <span className="flex size-16 items-center justify-center rounded-full bg-accent text-accent-fg">
                  <Play size={28} className="ml-1 fill-current" />
                </span>
              </button>
            )}
          </div>
        )}
      </div>

      <div className="mx-auto max-w-lg space-y-4 px-4">
        {progress !== null && (
          <div className="space-y-1">
            <ProgressBar value={progress} label="Download" />
            <p className="text-[12px] text-faint tabular-nums">
              Downloading {formatBytes(progress * item.bytes)} of {formatBytes(item.bytes)}
            </p>
          </div>
        )}
        {error && <p role="alert" className="rounded-lg border border-danger-border bg-danger-bg p-3 text-[13px] text-danger-text">{error}</p>}

        <div className="flex items-center justify-between gap-2">
          <Stars value={item.rating} onChange={(n) => void rate(n)} />
          <Button size="sm" onClick={() => void share()} disabled={busy !== ''}>
            <Share2 size={15} />
            Share
          </Button>
        </div>

        <div className="flex flex-wrap gap-2">
          <Button variant="outline" onClick={useSettings} disabled={busy !== '' || !recipe || extended}>
            <Wand2 size={16} />
            Use these settings
          </Button>
          {item.kind === 'image' && (
            <Button variant="outline" onClick={() => void useAsStart()} disabled={busy !== '' || !useCatalog.getState().recipes.some((r) => r.task === 'reference-to-video')}>
              <Clapperboard size={16} />
              Use as video start
            </Button>
          )}
        </div>
        {extended ? (
          <p className="text-[12px] text-faint">{EXTENDED_CLIP_NOTE}</p>
        ) : (
          !recipe && <p className="text-[12px] text-faint">The recipe of this picture is not on the computer any more, so its settings can't be used.</p>
        )}

        <dl className="space-y-2.5 rounded-2xl border border-border bg-panel p-4 text-[14px]">
          {rows.map((r) => (
            <div key={r.label} className="grid grid-cols-[6.5rem_1fr] gap-2">
              <dt className="text-faint">{r.label}</dt>
              <dd className={cn('min-w-0 break-words', r.label === 'Seed' && 'font-mono tabular-nums')}>{r.value}</dd>
            </div>
          ))}
          {models.length > 0 && (
            <div className="grid grid-cols-[6.5rem_1fr] gap-2">
              <dt className="text-faint">Models</dt>
              <dd className="min-w-0 space-y-0.5 break-words">
                {models.map(([slot, file]) => (
                  <div key={slot}>
                    <span className="text-faint">{slotName(slot)}: </span>
                    {splitFile(file).name}
                  </div>
                ))}
              </dd>
            </div>
          )}
          {item.settings.loras.length > 0 && (
            <div className="grid grid-cols-[6.5rem_1fr] gap-2">
              <dt className="text-faint">LoRAs</dt>
              <dd className="min-w-0 space-y-0.5 break-words">
                {item.settings.loras.map((l) => (
                  <div key={l.file}>
                    {splitFile(l.file).name} <span className="text-faint tabular-nums">at {l.strength}</span>
                  </div>
                ))}
              </dd>
            </div>
          )}
        </dl>
        <p className="flex items-center gap-1.5 text-[12px] text-faint">
          <Sparkles size={13} /> {formatBytes(item.bytes)} · {item.mime}
        </p>
      </div>
    </div>
  )
}

/** The screen-size preview (for a clip, its thumbnail), made by the computer. */
function PreviewImage({ id, video }: { id: string; video: boolean }) {
  const [src, setSrc] = useState<string | null | undefined>(() => previews.peek(id))
  const [error, setError] = useState('')
  // A new connection: a preview that failed, or that the computer said was gone, is asked for again.
  const epoch = useLink((s) => s.connectEpoch)
  useEffect(() => {
    let live = true
    setError('')
    setSrc(previews.peek(id))
    previews.load(id).then(
      (u) => live && setSrc(u),
      (e) => live && setError(errorMessage(e))
    )
    return () => {
      live = false
    }
  }, [id, epoch])
  if (src) return <img src={src} alt="The picture" className="size-full object-contain" />
  if (video && (src === null || error))
    return (
      <div className="flex size-full flex-col items-center justify-center gap-2 text-[13px] text-faint">
        <Clapperboard size={28} />
        No preview for this clip
      </div>
    )
  if (src === null || error)
    return (
      <div className="flex size-full flex-col items-center justify-center gap-2 text-[13px] text-faint">
        <ImageOff size={24} />
        {error || 'The computer no longer has this picture.'}
      </div>
    )
  return (
    <div className="flex size-full items-center justify-center">
      <Spinner className="text-faint" />
    </div>
  )
}
