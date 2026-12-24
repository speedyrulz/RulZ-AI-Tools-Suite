import * as DialogPrimitive from '@radix-ui/react-dialog'
import { Monitor, Smartphone, X, ZoomIn, ZoomOut } from 'lucide-react'
import { useEffect, useLayoutEffect, useRef, useState, type PointerEvent } from 'react'
import type { AppShotView } from '@shared/types'
import { createGesture, FIT, fitSize, MAX_ZOOM, takenLabel, toggleZoom, ZOOM_STEP, zoomAbout, type Box, type Picture, type Point, type Size, type Zoom } from '../lib/appShotLogic'
import { cn } from '../lib/format'
import { useAppShot } from '../stores/appShot'
import { Button, IconButton, Spinner } from './ui'

const VIEWS = [
  { view: 'phone', label: 'Phone', Icon: Smartphone },
  { view: 'computer', label: 'Computer', Icon: Monitor }
] as const

/**
 * "See my app": the whole screen for a picture of the owner's web page. A dialog of its own like the sheets (same
 * layer), so an approval that arrives meanwhile opens on top of it, and the back button (Escape) closes it.
 */
export function AppShotSheet() {
  const open = useAppShot((s) => s.open)
  const close = useAppShot((s) => s.close)
  // Leaving the App tab or the project: the pictures go with the screen.
  useEffect(() => close, [close])

  return (
    <DialogPrimitive.Root open={open} onOpenChange={(o) => !o && close()}>
      <DialogPrimitive.Portal>
        <DialogPrimitive.Content
          className="sheet pt-safe pb-safe px-safe fixed inset-0 z-50 flex flex-col bg-panel focus:outline-none"
          onInteractOutside={(e) => e.preventDefault()}
        >
          <Screen />
        </DialogPrimitive.Content>
      </DialogPrimitive.Portal>
    </DialogPrimitive.Root>
  )
}

function Screen() {
  const view = useAppShot((s) => s.view)
  const picture = useAppShot((s) => s.pictures[s.view])
  const error = useAppShot((s) => s.errors[s.view])
  const taking = useAppShot((s) => s.taking)
  const waiting = useAppShot((s) => s.wanted === s.view)
  const setView = useAppShot((s) => s.setView)
  const retake = useAppShot((s) => s.retake)

  const [stage, setStage] = useState<HTMLDivElement | null>(null)
  const [size, setSize] = useState<Size>({ width: 0, height: 0 })
  useLayoutEffect(() => {
    if (!stage) return
    const measure = (): void => setSize({ width: stage.clientWidth, height: stage.clientHeight })
    measure()
    const watch = new ResizeObserver(measure)
    watch.observe(stage)
    return () => watch.disconnect()
  }, [stage])

  const fit = picture ? fitSize(picture, size) : { width: 0, height: 0 }
  const box: Box = { stage: size, fit }
  // A zoom belongs to one picture on one size of screen: another picture, or a turned phone, starts fitted again.
  const key = `${view} ${picture?.takenAt ?? ''} ${size.width}x${size.height}`
  const [zoomed, setZoomed] = useState<{ key: string; zoom: Zoom }>({ key: '', zoom: FIT })
  const zoom = zoomed.key === key ? zoomed.zoom : FIT
  // Two moves can arrive before the next draw: each continues from the last one.
  const latest = useRef(zoom)
  latest.current = zoom
  const apply = (next: Zoom): void => {
    latest.current = next
    setZoomed({ key, zoom: next })
  }
  const [gesture] = useState(createGesture)

  const at = (e: PointerEvent): Point => {
    const r = e.currentTarget.getBoundingClientRect()
    return { x: e.clientX - r.left - r.width / 2, y: e.clientY - r.top - r.height / 2 }
  }

  // Asked for while the computer is still busy with an earlier one (the other width, or a screen closed since).
  const queued = waiting && !!taking
  const busy = waiting || taking === view
  const progress = queued ? 'Waiting for the last picture to finish…' : 'Taking a picture. This can take up to 30 seconds.'

  return (
    <>
      <div className="flex shrink-0 items-center gap-1 border-b border-border px-1.5 py-1">
        <DialogPrimitive.Close asChild>
          <IconButton label="Close">
            <X size={20} />
          </IconButton>
        </DialogPrimitive.Close>
        <div className="min-w-0 flex-1 pr-2">
          {/* The time sits beside the title, so the header is as high with a picture as without one. */}
          <div className="flex items-baseline justify-between gap-2">
            <DialogPrimitive.Title className="truncate font-[family-name:var(--font-display)] text-[17px] font-semibold">See my app</DialogPrimitive.Title>
            {picture && <span className="shrink-0 text-[12px] text-faint">{takenLabel(picture.takenAt)}</span>}
          </div>
          <DialogPrimitive.Description className="text-[12px] text-muted">A fresh visit: not signed in, first screen only.</DialogPrimitive.Description>
        </div>
      </div>

      <div className="flex min-h-0 flex-1 flex-col landscape:flex-row">
        <div className="relative min-h-0 min-w-0 flex-1 bg-bg">
          <div
            ref={setStage}
            data-testid="app-shot-stage"
            className={cn('absolute inset-0 overflow-hidden select-none', picture && 'touch-none')}
            onPointerDown={(e) => {
              e.currentTarget.setPointerCapture(e.pointerId)
              gesture.down(e.pointerId, at(e))
            }}
            onPointerMove={(e) => picture && apply(gesture.move(e.pointerId, at(e), latest.current, box))}
            onPointerUp={(e) => {
              const tapped = gesture.up(e.pointerId, e.timeStamp)
              if (tapped && picture) apply(toggleZoom(latest.current, tapped, box))
            }}
            onPointerCancel={(e) => gesture.cancel(e.pointerId)}
          >
            {picture && <Shown picture={picture} view={view} box={box} zoom={zoom} />}
          </div>
          {!picture && (
            <div role="status" className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center gap-3 px-6 text-center text-[15px]">
              {busy && <Spinner className="size-6 text-muted" />}
              <p className="max-w-sm">{busy ? progress : error}</p>
            </div>
          )}
          {picture && (busy || error) && (
            <div
              role="status"
              className="pointer-events-none absolute inset-x-3 bottom-3 flex items-center gap-2 rounded-xl border border-border-strong bg-panel px-3 py-2 text-[13px] shadow-lg"
            >
              {busy && <Spinner className="shrink-0 text-muted" />}
              <span className="min-w-0 flex-1">
                {busy ? (queued ? progress : 'Taking a new picture…') : error} The picture shown is older.
              </span>
            </div>
          )}
        </div>

        <div className="flex shrink-0 flex-col gap-2 border-t border-border px-3 py-2 landscape:w-64 landscape:justify-center landscape:border-t-0 landscape:border-l">
          <div className="flex flex-wrap items-center justify-center gap-2">
            <div role="group" aria-label="Width of the page" className="flex min-w-52 flex-1 gap-1 rounded-lg border border-border p-0.5">
              {VIEWS.map(({ view: v, label, Icon }) => (
                <button
                  key={v}
                  aria-pressed={view === v}
                  onClick={() => setView(v)}
                  className={cn(
                    'flex h-11 flex-1 items-center justify-center gap-1.5 rounded-md text-[14px]',
                    view === v ? 'bg-accent-soft font-medium text-accent-text' : 'text-muted active:bg-hover'
                  )}
                >
                  <Icon size={15} /> {label}
                </button>
              ))}
            </div>
            <div className="flex items-center">
              <IconButton label="Zoom out" disabled={!picture || zoom.scale <= 1} onClick={() => apply(zoomAbout(zoom, zoom.scale / ZOOM_STEP, { x: 0, y: 0 }, box))}>
                <ZoomOut size={20} />
              </IconButton>
              <IconButton label="Zoom in" disabled={!picture || zoom.scale >= MAX_ZOOM} onClick={() => apply(zoomAbout(zoom, zoom.scale * ZOOM_STEP, { x: 0, y: 0 }, box))}>
                <ZoomIn size={20} />
              </IconButton>
            </div>
          </div>
          <Button variant="primary" size="lg" className="w-full" disabled={busy} onClick={retake}>
            {error ? 'Try again' : 'Take a new picture'}
          </Button>
        </div>
      </div>
    </>
  )
}

function Shown({ picture, view, box, zoom }: { picture: Picture; view: AppShotView; box: Box; zoom: Zoom }) {
  const width = box.fit.width * zoom.scale
  const height = box.fit.height * zoom.scale
  if (!width) return null
  return (
    <img
      src={picture.url}
      alt={`Your app's first screen at ${view} width`}
      draggable={false}
      // Sized rather than scaled, so the zoomed picture stays sharp.
      // The outline shows where a white page ends on a white screen.
      className="pointer-events-none absolute top-0 left-0 max-w-none outline outline-border-strong"
      style={{ width, height, transform: `translate(${(box.stage.width - width) / 2 + zoom.x}px, ${(box.stage.height - height) / 2 + zoom.y}px)` }}
    />
  )
}
