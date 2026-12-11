import { Eraser, FlipHorizontal, Paintbrush, Trash2, Undo2 } from 'lucide-react'
import { useCallback, useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import { api } from '../../lib/api'
import { notifyInfo } from '../../lib/notify'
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

/** Draws the buffer onto the overlay canvas (nearest pixel, scaled down). */
function drawOverlay(canvas: HTMLCanvasElement, mask: MaskBuffer, rgb: [number, number, number]): void {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  const dw = canvas.width
  const dh = canvas.height
  const image = ctx.createImageData(dw, dh)
  const out = image.data
  const xs = new Int32Array(dw)
  for (let x = 0; x < dw; x++) xs[x] = Math.min(mask.width - 1, Math.floor(((x + 0.5) * mask.width) / dw))
  for (let y = 0; y < dh; y++) {
    const row = Math.min(mask.height - 1, Math.floor(((y + 0.5) * mask.height) / dh)) * mask.width
    for (let x = 0; x < dw; x++) {
      if (mask.data[row + xs[x]] === 255) {
        const o = (y * dw + x) * 4
        out[o] = rgb[0]
        out[o + 1] = rgb[1]
        out[o + 2] = rgb[2]
        out[o + 3] = OVERLAY_ALPHA
      }
    }
  }
  ctx.putImageData(image, 0, 0)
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
  const [cursor, setCursor] = useState<{ x: number; y: number } | null>(null)
  const [canUndo, setCanUndo] = useState(false)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const frame = useRef(0)
  const last = useRef<{ x: number; y: number } | null>(null)
  const rgb = useRef<[number, number, number]>([237, 0, 13])

  const redraw = useCallback(() => {
    cancelAnimationFrame(frame.current)
    frame.current = requestAnimationFrame(() => {
      if (canvasRef.current && mask) drawOverlay(canvasRef.current, mask, rgb.current)
    })
  }, [mask])

  // A new source gets a fresh mask and a fitting brush.
  useEffect(() => {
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
    mask.undo()
    setCanUndo(mask.canUndo)
    markMask()
    redraw()
  }, [mask, markMask, redraw, submitting])

  // Ctrl+Z, except while a text box has the keys.
  useEffect(() => {
    const onKey = (e: KeyboardEvent): void => {
      if (!(e.ctrlKey && !e.shiftKey && e.key.toLowerCase() === 'z')) return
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
    redraw()
  }
  const move = (e: ReactPointerEvent<HTMLCanvasElement>): void => {
    const rect = e.currentTarget.getBoundingClientRect()
    setCursor({ x: e.clientX - rect.left, y: e.clientY - rect.top })
    if (!last.current || submitting) return
    const p = toSource(e)
    if (!p) return
    mask.line(last.current.x, last.current.y, p.x, p.y, radius, tool === 'eraser')
    last.current = p
    redraw()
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
              setCursor(null)
              up()
            }}
          />
          {cursor && (
            <span
              aria-hidden
              className="pointer-events-none absolute rounded-full border-2 border-white shadow-[0_0_0_1px_rgba(0,0,0,0.7)]"
              style={{ width: circle, aspectRatio: '1', left: cursor.x, top: cursor.y, transform: 'translate(-50%, -50%)' }}
            />
          )}
        </div>
      </div>
      <p className="text-xs text-faint">Paint where the picture should change. The red area is the part that is redrawn.</p>
    </div>
  )
}
