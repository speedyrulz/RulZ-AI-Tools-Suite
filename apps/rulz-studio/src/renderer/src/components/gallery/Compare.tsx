import { useState, type KeyboardEvent, type PointerEvent } from 'react'
import { cn } from '../../lib/format'
import { Badge, Segmented } from '../ui'

/** Where the divider goes on this key, in percent from the left; null when the key is not the slider's. */
export function sliderPosition(key: string, position: number, big: boolean): number | null {
  const step = big ? 10 : 2
  const next =
    key === 'ArrowLeft' || key === 'ArrowDown' ? position - step : key === 'ArrowRight' || key === 'ArrowUp' ? position + step : key === 'Home' ? 0 : key === 'End' ? 100 : null
  return next === null ? null : Math.min(100, Math.max(0, next))
}

/** The result and what it was made from in one frame, with a divider to wipe between them. Both are drawn into the
 *  result's box, so an upscale lines up with its smaller original. */
export function Compare({ before, after, width, height }: { before: string; after: string; width: number; height: number }) {
  const [position, setPosition] = useState(50)
  const [size, setSize] = useState<'fit' | 'full'>('fit')

  const onKeyDown = (e: KeyboardEvent): void => {
    if (e.ctrlKey || e.altKey || e.metaKey) return
    const next = sliderPosition(e.key, position, e.shiftKey)
    if (next === null) return
    // The arrows move the divider here, not to another picture.
    e.preventDefault()
    e.stopPropagation()
    setPosition(next)
  }
  const drag = (e: PointerEvent<HTMLDivElement>): void => {
    const box = e.currentTarget.getBoundingClientRect()
    if (box.width > 0) setPosition(Math.min(100, Math.max(0, Math.round(((e.clientX - box.left) / box.width) * 100))))
  }

  return (
    <div className="w-full space-y-2">
      <Segmented
        label="Size of the comparison"
        // Left and Right go to the next picture in the detail view.
        upDownOnly
        value={size}
        onChange={setSize}
        options={[
          { value: 'fit', label: 'Fit' },
          { value: 'full', label: '100%' }
        ]}
      />
      {/* At 100% the frame scrolls: by touch, and by the arrows once it has the focus. */}
      <div
        {...(size === 'full' ? { tabIndex: 0, role: 'region', 'aria-label': 'The comparison at full size', 'data-own-keys': '' } : {})}
        className="max-h-[60vh] overflow-auto rounded-xl border border-border bg-media focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
      >
        <div
          role="slider"
          tabIndex={0}
          aria-label="Divider between before and after"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={position}
          aria-valuetext={`${position}% before`}
          onKeyDown={onKeyDown}
          onPointerDown={(e) => {
            if (e.button !== 0) return
            e.currentTarget.setPointerCapture(e.pointerId)
            e.currentTarget.focus()
            drag(e)
          }}
          onPointerMove={(e) => {
            if (e.currentTarget.hasPointerCapture(e.pointerId)) drag(e)
          }}
          className={cn(
            'relative mx-auto cursor-ew-resize overflow-hidden select-none focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-accent',
            size === 'full' ? 'touch-auto' : 'touch-pan-y'
          )}
          style={size === 'full' ? { width, height } : { width: `min(100%, calc(60vh * ${width / height}))`, aspectRatio: `${width} / ${height}` }}
        >
          <img src={after} alt="After: the result" draggable={false} className="absolute inset-0 size-full object-cover" />
          <img
            src={before}
            alt="Before: the original"
            draggable={false}
            className="absolute inset-0 size-full object-cover"
            style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}
          />
          <div aria-hidden className="absolute inset-y-0 w-0.5 -translate-x-1/2 bg-accent" style={{ left: `${position}%` }} />
          <span className="absolute top-2 left-2">
            <Badge className="bg-panel">Before</Badge>
          </span>
          <span className="absolute top-2 right-2">
            <Badge className="bg-panel">After</Badge>
          </span>
        </div>
      </div>
    </div>
  )
}
