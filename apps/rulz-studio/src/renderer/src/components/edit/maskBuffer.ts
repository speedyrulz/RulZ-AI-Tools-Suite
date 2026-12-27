// The paint buffer of the mask painter: one byte per source pixel, 255 = painted (change), 0 = keep. Pure, no DOM, so it
// is tested directly. The painter shows it scaled and exports it at the source's own size.

export const MASK_UNDO_LIMIT = 50

/**
 * The undo history may hold at most this many bytes. A step is the smaller of its changed indexes (4 bytes each) and a
 * byte copy of the mask (1 byte a pixel), so one step is at most 64 MiB at the largest mask (8192 x 8192). 256 MiB keeps
 * the last four full-size steps at that size and all 50 steps of a 2048 x 2048 mask (4 MiB each at most).
 */
export const MASK_UNDO_MAX_BYTES = 256 * 1024 * 1024

/**
 * One undo step. 'flip': the pixels at these indexes were changed (each is flipped back). 'snapshot': the whole mask as it
 * was before the step (used when that is smaller than the indexes). 'invert' needs no data.
 */
type Op = { kind: 'flip'; indices: Uint32Array } | { kind: 'snapshot'; data: Uint8Array } | { kind: 'invert' }

function opBytes(op: Op): number {
  return op.kind === 'flip' ? op.indices.byteLength : op.kind === 'snapshot' ? op.data.byteLength : 0
}

export class MaskBuffer {
  readonly width: number
  readonly height: number
  readonly data: Uint8Array
  /** Goes up on every change of the paint (stamp, undo, invert, clear, load): a snapshot can tell the mask moved on. */
  version = 0
  private undoStack: Op[] = []
  private undoSize = 0
  private readonly undoMaxBytes: number
  /** The pixels the running stroke changed: a growing Uint32Array, `strokeLen` of it in use. */
  private stroke: Uint32Array | null = null
  private strokeLen = 0

  constructor(width: number, height: number, undoMaxBytes: number = MASK_UNDO_MAX_BYTES) {
    if (!(width > 0) || !(height > 0)) throw new Error('A mask needs a size')
    this.width = Math.round(width)
    this.height = Math.round(height)
    this.data = new Uint8Array(this.width * this.height)
    this.undoMaxBytes = undoMaxBytes
  }

  /** Bytes the undo history holds right now (for the cap, and for tests). */
  get undoBytes(): number {
    return this.undoSize
  }

  get canUndo(): boolean {
    return this.undoStack.length > 0
  }

  isEmpty(): boolean {
    return this.data.indexOf(255) < 0
  }

  /** Starts one brush stroke (one undo step). */
  beginStroke(): void {
    this.stroke = new Uint32Array(1024)
    this.strokeLen = 0
  }

  /** Ends the stroke; a stroke that changed nothing is not an undo step. */
  endStroke(): void {
    const changed = this.stroke
    const n = this.strokeLen
    this.stroke = null
    this.strokeLen = 0
    if (!changed || n === 0) return
    if (n * 4 <= this.data.length) {
      this.push({ kind: 'flip', indices: changed.slice(0, n) })
    } else {
      // More changed pixels than a byte copy of the mask takes: keep the mask as it was before the stroke.
      const before = this.data.slice()
      for (let k = 0; k < n; k++) before[changed[k]] = 255 - before[changed[k]]
      this.push({ kind: 'snapshot', data: before })
    }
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
          this.recordChange(i)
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
    let count = 0
    for (let i = this.data.indexOf(255); i >= 0; i = this.data.indexOf(255, i + 1)) count++
    if (count > 0) {
      if (count * 4 <= this.data.length) {
        const painted = new Uint32Array(count)
        let k = 0
        for (let i = this.data.indexOf(255); i >= 0; i = this.data.indexOf(255, i + 1)) painted[k++] = i
        this.data.fill(0)
        this.version++
        this.push({ kind: 'flip', indices: painted })
      } else {
        const before = this.data.slice()
        this.data.fill(0)
        this.version++
        this.push({ kind: 'snapshot', data: before })
      }
    } else {
      this.version++
    }
  }

  /** Takes back the last stroke, invert or clear. A stroke that still runs ends here and is the one taken back: the step
   *  before it flips pixels, which is only right on the mask as that step left it. */
  undo(): boolean {
    this.endStroke()
    const op = this.undoStack.pop()
    if (!op) return false
    this.undoSize -= opBytes(op)
    this.version++
    if (op.kind === 'invert') {
      for (let i = 0; i < this.data.length; i++) this.data[i] = 255 - this.data[i]
    } else if (op.kind === 'snapshot') {
      this.data.set(op.data)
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
    this.undoSize = 0
  }

  private recordChange(i: number): void {
    const s = this.stroke
    if (!s) return
    if (this.strokeLen === s.length) {
      const bigger = new Uint32Array(s.length * 2)
      bigger.set(s)
      this.stroke = bigger
    }
    this.stroke![this.strokeLen++] = i
  }

  /** Adds a step; the oldest steps go when there are more than MASK_UNDO_LIMIT or more bytes than the cap (the newest stays). */
  private push(op: Op): void {
    this.undoStack.push(op)
    this.undoSize += opBytes(op)
    while (this.undoStack.length > MASK_UNDO_LIMIT || (this.undoSize > this.undoMaxBytes && this.undoStack.length > 1)) {
      this.undoSize -= opBytes(this.undoStack.shift()!)
    }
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
