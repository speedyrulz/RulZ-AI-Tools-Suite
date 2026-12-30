import { Eraser, FlipHorizontal, Paintbrush, Trash2, Undo2 } from 'lucide-react'
import { useCallback, useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import { api } from '../../lib/api'
import { notifyInfo } from '../../lib/notify'
import { dialogOpen } from '../../lib/pageKeys'
import { useEdit } from '../../stores/edit'
import { Button, Segmented } from '../ui'
import type { MaskBuffer } from './maskBuffer'
import { accentRgb, loadMaskFromUrl } from './maskExport'

/** The painted area is shown at this opacity (about 45%), in the accent colour. */
const OVERLAY_ALPHA = 115
/** The overlay canvas is at most this many pixels on its long side, whatever the picture's size. */
const OVERLAY_MAX_SIDE = 1024

type Tool = 'brush' | 'eraser'

function defaultBrush(width: number, height: number): number {
  return Math.max(8, Math.round(Math.max(width, height) / 25))
}

/** A rectangle in source pixels (may reach outside the picture; it is clamped). */
export interface DirtyRect {
  x0: number
  y0: number
  x1: number
  y1: number
}

/** The ImageData an overlay canvas keeps between redraws, so a stroke does not allocate a new full-size one per frame. */
export interface OverlayCache {
  image: ImageData | null
}

/**
 * Draws the buffer onto the overlay canvas (nearest pixel, scaled down). Without `dirty` the whole canvas is redrawn;
 * with it only the overlay pixels that the source rectangle can change are rewritten and put on the canvas. The ImageData
 * is kept in `cache` and reused while the canvas size stays the same.
 */
export function drawOverlay(canvas: HTMLCanvasElement, mask: MaskBuffer, rgb: [number, number, number], cache: OverlayCache, dirty?: DirtyRect): void {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  const dw = canvas.width
  const dh = canvas.height
  let image = cache.image
  let rect = dirty
  if (!image || image.width !== dw || image.height !== dh) {
    image = ctx.createImageData(dw, dh)
    cache.image = image
    rect = undefined // a new image has to be filled whole
  }
  // The overlay pixels to rewrite: the dirty source rectangle scaled to the overlay, one pixel wider on every side.
  let ox0 = 0
  let oy0 = 0
  let ox1 = dw
  let oy1 = dh
  if (rect) {
    ox0 = Math.max(0, Math.floor((Math.min(rect.x0, rect.x1) * dw) / mask.width) - 1)
    oy0 = Math.max(0, Math.floor((Math.min(rect.y0, rect.y1) * dh) / mask.height) - 1)
    ox1 = Math.min(dw, Math.ceil((Math.max(rect.x0, rect.x1) * dw) / mask.width) + 2)
    oy1 = Math.min(dh, Math.ceil((Math.max(rect.y0, rect.y1) * dh) / mask.height) + 2)
    if (ox1 <= ox0 || oy1 <= oy0) return
  }
  const out = image.data
  const xs = new Int32Array(ox1 - ox0)
  for (let x = ox0; x < ox1; x++) xs[x - ox0] = Math.min(mask.width - 1, Math.floor(((x + 0.5) * mask.width) / dw))
  for (let y = oy0; y < oy1; y++) {
    const row = Math.min(mask.height - 1, Math.floor(((y + 0.5) * mask.height) / dh)) * mask.width
    for (let x = ox0; x < ox1; x++) {
      const o = (y * dw + x) * 4
      if (mask.data[row + xs[x - ox0]] === 255) {
        out[o] = rgb[0]
        out[o + 1] = rgb[1]
        out[o + 2] = rgb[2]
        out[o + 3] = OVERLAY_ALPHA
      } else {
        out[o] = 0
        out[o + 1] = 0
        out[o + 2] = 0
        out[o + 3] = 0
      }
    }
  }
  if (rect) ctx.putImageData(image, 0, 0, ox0, oy0, ox1 - ox0, oy1 - oy0)
  else ctx.putImageData(image, 0, 0)
}

/** The source pixels a brush line from (x0, y0) to (x1, y1) can change, with a pixel to spare. */
export function dabRect(x0: number, y0: number, x1: number, y1: number, radius: number): DirtyRect {
  const r = Math.max(0.5, radius) + 1
  return { x0: Math.min(x0, x1) - r, y0: Math.min(y0, y1) - r, x1: Math.max(x0, x1) + r, y1: Math.max(y0, y1) + r }
}

function unionRect(a: DirtyRect | null, b: DirtyRect): DirtyRect {
  if (!a) return b
  return { x0: Math.min(a.x0, b.x0), y0: Math.min(a.y0, b.y0), x1: Math.max(a.x1, b.x1), y1: Math.max(a.y1, b.y1) }
}

/** The source picture with the mask painted over it. The mask itself lives in the edit store, at the source's own size. */
export function MaskPainter() {
  const source = useEdit((s) => s.source)
  const mask = useEdit((s) => s.mask)
  const pendingMask = useEdit((s) => s.pendingMask)
  const markMask = useEdit((s) => s.markMask)
  const submitting = useEdit((s) => s.submitting)
  const [tool, setTool] = useState<Tool>('brush')
  const [brush, setBrush] = useState(24)
  const [canUndo, setCanUndo] = useState(false)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  // The brush circle is moved through this ref (style), not through React state, so a pointer move does not render the painter.
  const cursorRef = useRef<HTMLSpanElement | null>(null)
  const frame = useRef(0)
  const last = useRef<{ x: number; y: number } | null>(null)
  const rgb = useRef<[number, number, number]>([237, 0, 13])
  const overlayCache = useRef<OverlayCache>({ image: null })
  // What changed since the last drawn frame: a rectangle in source pixels, or 'all' (undo, invert, clear, load, new mask).
  const dirty = useRef<DirtyRect | 'all' | null>(null)

  const redraw = useCallback(
    (rect?: DirtyRect) => {
      if (rect && dirty.current !== 'all') dirty.current = unionRect(dirty.current, rect)
      else if (!rect) dirty.current = 'all'
      cancelAnimationFrame(frame.current)
      frame.current = requestAnimationFrame(() => {
        const d = dirty.current
        dirty.current = null
        if (canvasRef.current && mask && d) drawOverlay(canvasRef.current, mask, rgb.current, overlayCache.current, d === 'all' ? undefined : d)
      })
    },
    [mask]
  )

  // A new source gets a fresh mask and a fitting brush.
  useEffect(() => {
    overlayCache.current = { image: null }
    rgb.current = accentRgb()
    if (source) setBrush(defaultBrush(source.width, source.height))
    setCanUndo(mask?.canUndo ?? false)
    redraw()
    return () => cancelAnimationFrame(frame.current)
  }, [mask, source, redraw])

  // A stored mask (reopening an inpaint) is loaded once the painter has its buffer.
  useEffect(() => {
    if (!pendingMask || !mask) return
    let stale = false
    loadMaskFromUrl(api().inputs.mediaUrl(pendingMask), mask)
      .then(() => {
        if (stale) return
        useEdit.setState({ pendingMask: null })
        markMask()
        useEdit.getState().keptMask()
        redraw()
      })
      .catch(() => {
        if (stale) return
        useEdit.setState({ pendingMask: null })
        notifyInfo('The mask of this edit could not be loaded. Paint it again.')
      })
    return () => {
      stale = true
    }
  }, [pendingMask, mask, markMask, redraw])

  const undo = useCallback(() => {
    if (!mask || submitting) return
    // The button may still be down: undo takes that stroke back, and the rest of the drag paints nothing.
    last.current = null
    mask.undo()
    setCanUndo(mask.canUndo)
    markMask()
    redraw()
  }, [mask, markMask, redraw, submitting])

  // Ctrl+Z, except while a text box has the keys.
  useEffect(() => {
    const onKey = (e: KeyboardEvent): void => {
      // behind a dialog the painter is out of sight: a stroke taken back there cannot be brought back
      if (!(e.ctrlKey && !e.shiftKey && e.key.toLowerCase() === 'z') || dialogOpen()) return
      const t = e.target as HTMLElement | null
      if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.isContentEditable)) return
      e.preventDefault()
      undo()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [undo])

  if (!source || !mask) return null
  const maxBrush = Math.max(64, Math.round(Math.max(source.width, source.height) / 2))
  const scale = Math.min(1, OVERLAY_MAX_SIDE / Math.max(source.width, source.height))
  const cw = Math.max(1, Math.round(source.width * scale))
  const ch = Math.max(1, Math.round(source.height * scale))

  /** Pointer position in source pixels, or null when the canvas has no size yet. */
  const toSource = (e: ReactPointerEvent): { x: number; y: number } | null => {
    const rect = canvasRef.current?.getBoundingClientRect()
    if (!rect || rect.width === 0) return null
    return { x: ((e.clientX - rect.left) / rect.width) * source.width, y: ((e.clientY - rect.top) / rect.height) * source.height }
  }
  const radius = brush / 2

  const down = (e: ReactPointerEvent<HTMLCanvasElement>): void => {
    if (e.button !== 0 || submitting) return
    const p = toSource(e)
    if (!p) return
    e.currentTarget.setPointerCapture(e.pointerId)
    mask.beginStroke()
    mask.line(p.x, p.y, p.x, p.y, radius, tool === 'eraser')
    last.current = p
    redraw(dabRect(p.x, p.y, p.x, p.y, radius))
  }
  const move = (e: ReactPointerEvent<HTMLCanvasElement>): void => {
    const rect = e.currentTarget.getBoundingClientRect()
    const dot = cursorRef.current
    if (dot) {
      dot.style.display = ''
      dot.style.left = `${e.clientX - rect.left}px`
      dot.style.top = `${e.clientY - rect.top}px`
    }
    if (!last.current || submitting) return
    const p = toSource(e)
    if (!p) return
    mask.line(last.current.x, last.current.y, p.x, p.y, radius, tool === 'eraser')
    redraw(dabRect(last.current.x, last.current.y, p.x, p.y, radius))
    last.current = p
  }
  const up = (): void => {
    if (!last.current) return
    last.current = null
    mask.endStroke()
    setCanUndo(mask.canUndo)
    markMask()
  }

  // The brush circle at the size it paints, as a share of the picture's width.
  const circle = `${(brush / source.width) * 100}%`

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-3">
        <Segmented
          label="Tool"
          value={tool}
          options={[
            { value: 'brush', label: 'Brush', icon: <Paintbrush size={14} /> },
            { value: 'eraser', label: 'Eraser', icon: <Eraser size={14} /> }
          ]}
          onChange={setTool}
        />
        <label className="flex items-center gap-2 text-[13px]">
          <span className="text-muted">Brush size</span>
          <input
            type="range"
            aria-label="Brush size"
            className="w-40"
            min={2}
            max={maxBrush}
            step={1}
            value={Math.min(brush, maxBrush)}
            onChange={(e) => setBrush(Number(e.target.value))}
          />
          <span className="w-14 text-xs text-faint tabular-nums">{brush} px</span>
        </label>
        <div className="ml-auto flex gap-2">
          <Button size="sm" disabled={!canUndo || submitting} onClick={undo}>
            <Undo2 size={14} />
            Undo
          </Button>
          <Button
            size="sm"
            disabled={submitting}
            onClick={() => {
              mask.invert()
              setCanUndo(mask.canUndo)
              markMask()
              redraw()
            }}
          >
            <FlipHorizontal size={14} />
            Invert
          </Button>
          <Button
            size="sm"
            disabled={submitting}
            onClick={() => {
              mask.clear()
              setCanUndo(mask.canUndo)
              markMask()
              redraw()
            }}
          >
            <Trash2 size={14} />
            Clear
          </Button>
        </div>
      </div>
      <div className="flex max-h-[68vh] items-center justify-center overflow-hidden rounded-xl border border-border bg-media">
        <div className="relative max-h-[68vh] max-w-full" style={{ aspectRatio: `${source.width} / ${source.height}`, width: `min(100%, calc(68vh * ${source.width / source.height}))` }}>
          <img src={api().inputs.mediaUrl(source.ref)} alt="The picture to change" className="absolute inset-0 size-full select-none" draggable={false} />
          <canvas
            ref={canvasRef}
            width={cw}
            height={ch}
            aria-label="Mask painter"
            className="absolute inset-0 size-full cursor-none touch-none"
            onPointerDown={down}
            onPointerMove={move}
            onPointerUp={up}
            onPointerCancel={up}
            onPointerLeave={() => {
              if (cursorRef.current) cursorRef.current.style.display = 'none'
              up()
            }}
          />
          <span
            ref={cursorRef}
            aria-hidden
            className="pointer-events-none absolute rounded-full border-2 border-white shadow-[0_0_0_1px_rgba(0,0,0,0.7)]"
            style={{ display: 'none', width: circle, aspectRatio: '1', transform: 'translate(-50%, -50%)' }}
          />
        </div>
      </div>
      <p className="text-xs text-faint">Paint where the picture should change. The red area is the part that is redrawn.</p>
    </div>
  )
}
