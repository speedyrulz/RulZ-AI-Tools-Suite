// The paint buffer of the mask painter: one byte per source pixel, 255 = painted (change), 0 = keep. Pure, no DOM, so it
// is tested directly. The painter shows it scaled and exports it at the source's own size.

export const MASK_UNDO_LIMIT = 50

type Op = { kind: 'flip'; indices: number[] } | { kind: 'invert' }

export class MaskBuffer {
  readonly width: number
  readonly height: number
  readonly data: Uint8Array
  /** Goes up on every change of the paint (stamp, undo, invert, clear, load): a snapshot can tell the mask moved on. */
  version = 0
  private undoStack: Op[] = []
  private stroke: number[] | null = null

  constructor(width: number, height: number) {
    if (!(width > 0) || !(height > 0)) throw new Error('A mask needs a size')
    this.width = Math.round(width)
    this.height = Math.round(height)
    this.data = new Uint8Array(this.width * this.height)
  }

  get canUndo(): boolean {
    return this.undoStack.length > 0
  }

  isEmpty(): boolean {
    return this.data.indexOf(255) < 0
  }

  /** Starts one brush stroke (one undo step). */
  beginStroke(): void {
    this.stroke = []
  }

  /** Ends the stroke; a stroke that changed nothing is not an undo step. */
  endStroke(): void {
    const changed = this.stroke
    this.stroke = null
    if (changed && changed.length > 0) this.push({ kind: 'flip', indices: changed })
  }

  /** A round dab. Paints (255) or erases (0). Pixels already in that state are left alone. */
  stamp(cx: number, cy: number, radius: number, erase: boolean): void {
    const value = erase ? 0 : 255
    const r = Math.max(0.5, radius)
    const y0 = Math.max(0, Math.ceil(cy - r))
    const y1 = Math.min(this.height - 1, Math.floor(cy + r))
    for (let y = y0; y <= y1; y++) {
      const dy = y - cy
      const half = Math.sqrt(Math.max(0, r * r - dy * dy))
      const x0 = Math.max(0, Math.ceil(cx - half))
      const x1 = Math.min(this.width - 1, Math.floor(cx + half))
      const row = y * this.width
      for (let x = x0; x <= x1; x++) {
        const i = row + x
        if (this.data[i] !== value) {
          this.data[i] = value
          this.version++
          this.stroke?.push(i)
        }
      }
    }
  }

  /** Dabs along a line so a fast stroke has no gaps. */
  line(x0: number, y0: number, x1: number, y1: number, radius: number, erase: boolean): void {
    const dist = Math.hypot(x1 - x0, y1 - y0)
    const spacing = Math.max(1, radius * 0.25)
    const n = Math.max(1, Math.ceil(dist / spacing))
    for (let i = 0; i <= n; i++) {
      const t = i / n
      this.stamp(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, radius, erase)
    }
  }

  invert(): void {
    for (let i = 0; i < this.data.length; i++) this.data[i] = 255 - this.data[i]
    this.version++
    this.push({ kind: 'invert' })
  }

  clear(): void {
    const painted: number[] = []
    for (let i = this.data.indexOf(255); i >= 0; i = this.data.indexOf(255, i + 1)) {
      painted.push(i)
      this.data[i] = 0
    }
    this.version++
    if (painted.length > 0) this.push({ kind: 'flip', indices: painted })
  }

  /** Takes back the last stroke, invert or clear. */
  undo(): boolean {
    const op = this.undoStack.pop()
    if (!op) return false
    this.version++
    if (op.kind === 'invert') {
      for (let i = 0; i < this.data.length; i++) this.data[i] = 255 - this.data[i]
    } else {
      for (const i of op.indices) this.data[i] = 255 - this.data[i]
    }
    return true
  }

  /** Replaces the paint with a stored mask (one byte per pixel; values from 128 up count as painted). Not undoable. */
  load(values: ArrayLike<number>): void {
    if (values.length !== this.data.length) throw new Error('The mask has another size than the picture')
    for (let i = 0; i < values.length; i++) this.data[i] = values[i] >= 128 ? 255 : 0
    this.version++
    this.undoStack = []
  }

  private push(op: Op): void {
    this.undoStack.push(op)
    if (this.undoStack.length > MASK_UNDO_LIMIT) this.undoStack.shift()
  }
}

/** The mask as opaque RGBA pixels: white where painted (change), black elsewhere (keep). Same size as the buffer. */
export function maskToRgba(data: Uint8Array): Uint8ClampedArray {
  const out = new Uint8ClampedArray(data.length * 4)
  for (let i = 0; i < data.length; i++) {
    const v = data[i] >= 128 ? 255 : 0
    const o = i * 4
    out[o] = v
    out[o + 1] = v
    out[o + 2] = v
    out[o + 3] = 255
  }
  return out
}
