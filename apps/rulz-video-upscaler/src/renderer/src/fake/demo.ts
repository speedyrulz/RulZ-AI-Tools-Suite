// Made-up pictures for a plain browser: three small scenes drawn on a canvas, coarse for "before" and clean for "after", and a
// WebM of them. Nothing here is a real picture.

export const DEMO = { width: 1280, height: 720, frames: 144, fps: 24, cuts: [0, 60, 108] }

const token = (name: string): string => getComputedStyle(document.documentElement).getPropertyValue(`--${name}`).trim()

type Draw = (g: CanvasRenderingContext2D, t: number) => void

/** A harbor at night. A boat goes from left to right. */
const harbor: Draw = (g, t) => {
  const sky = g.createLinearGradient(0, 0, 0, 460)
  sky.addColorStop(0, token('tint-violet-bg'))
  sky.addColorStop(1, token('tint-blue-bg'))
  g.fillStyle = sky
  g.fillRect(0, 0, 1280, 720)
  g.fillStyle = token('tint-violet-fg')
  for (let i = 0; i < 90; i++) g.fillRect((i * 397) % 1280, (i * 151) % 330, 2, 2)
  g.fillStyle = token('tint-amber-fg')
  g.beginPath()
  g.arc(1010, 150, 58, 0, 7)
  g.fill()
  g.fillStyle = token('tint-teal-bg')
  g.beginPath()
  g.moveTo(0, 460)
  for (let x = 0; x <= 1280; x += 20) g.lineTo(x, 400 - 70 * Math.sin(x / 210) - 18 * Math.sin(x / 47))
  g.lineTo(1280, 460)
  g.fill()
  g.fillStyle = token('tint-blue-bg')
  g.fillRect(0, 440, 1280, 280)
  g.strokeStyle = token('tint-blue-fg')
  g.lineWidth = 2
  for (let i = 0; i < 70; i++) {
    const x = ((i * 233 + t * 90) % 1400) - 60
    const y = 452 + ((i * 71) % 262)
    g.globalAlpha = 0.25 + ((i * 7) % 10) / 20
    g.beginPath()
    g.moveTo(x, y)
    g.quadraticCurveTo(x + 18, y - 5, x + 36, y)
    g.stroke()
  }
  g.globalAlpha = 1
  const bx = 200 + t * 560
  g.fillStyle = token('tint-orange-fg')
  g.beginPath()
  g.moveTo(bx - 110, 500)
  g.lineTo(bx + 120, 500)
  g.lineTo(bx + 84, 556)
  g.lineTo(bx - 80, 556)
  g.fill()
  g.fillStyle = token('tint-neutral-fg')
  g.fillRect(bx - 40, 446, 88, 54)
  g.fillStyle = token('tint-blue-bg')
  for (let i = 0; i < 3; i++) g.fillRect(bx - 30 + i * 26, 458, 16, 18)
  g.fillStyle = token('tint-orange-bg')
  g.font = '700 26px sans-serif'
  g.fillText('NORTH STAR', bx - 78, 537)
}

/** A shop front with a round sign. */
const shop: Draw = (g, t) => {
  g.fillStyle = token('tint-orange-bg')
  g.fillRect(0, 0, 1280, 720)
  g.strokeStyle = token('tint-amber-bg')
  g.lineWidth = 3
  for (let y = 0; y < 720; y += 36) for (let x = (y / 36) % 2 ? 0 : -45; x < 1280; x += 90) g.strokeRect(x, y, 90, 36)
  g.fillStyle = token('tint-teal-bg')
  g.fillRect(160, 250, 560, 470)
  g.fillStyle = token('tint-amber-fg')
  g.globalAlpha = 0.85
  g.fillRect(190, 290, 500, 300)
  g.globalAlpha = 1
  g.strokeStyle = token('tint-teal-bg')
  g.lineWidth = 14
  g.strokeRect(190, 290, 250, 300)
  g.strokeRect(440, 290, 250, 300)
  g.save()
  g.translate(930, 120)
  g.rotate(Math.sin(t * 5) * 0.05)
  g.fillStyle = token('tint-neutral-bg')
  g.fillRect(-4, -120, 8, 100)
  g.fillStyle = token('tint-teal-fg')
  g.beginPath()
  g.arc(0, 90, 112, 0, 7)
  g.fill()
  g.fillStyle = token('tint-teal-bg')
  g.beginPath()
  g.arc(0, 90, 98, 0, 7)
  g.fill()
  g.fillStyle = token('tint-teal-fg')
  g.textAlign = 'center'
  g.font = '700 58px sans-serif'
  g.fillText('OPEN', 0, 104)
  g.font = '600 20px sans-serif'
  g.fillText('EVERY DAY 8 TO 6', 0, 138)
  g.restore()
}

/** Balloons over hills. */
const balloons: Draw = (g, t) => {
  const sky = g.createLinearGradient(0, 0, 0, 720)
  sky.addColorStop(0, token('tint-blue-fg'))
  sky.addColorStop(1, token('tint-pink-fg'))
  g.fillStyle = sky
  g.fillRect(0, 0, 1280, 720)
  const one = (x: number, y: number, r: number, a: string, b: string): void => {
    for (let i = 0; i < 8; i++) {
      g.fillStyle = i % 2 ? a : b
      g.beginPath()
      g.ellipse(x, y, r * (1 - i / 8), r * 1.15, 0, 0, 7)
      g.fill()
    }
    g.strokeStyle = token('tint-neutral-bg')
    g.lineWidth = 2
    g.beginPath()
    for (const s of [-1, -0.4, 0.4, 1]) {
      g.moveTo(x + s * r * 0.42, y + r)
      g.lineTo(x + s * 16, y + r * 1.6)
    }
    g.stroke()
    g.fillStyle = token('tint-orange-bg')
    g.fillRect(x - 20, y + r * 1.6, 40, 28)
  }
  one(420, 320 - t * 60, 130, token('chart-2'), token('chart-5'))
  one(860, 230 - t * 30, 74, token('chart-4'), token('chart-3'))
  g.fillStyle = token('tint-teal-bg')
  g.beginPath()
  g.moveTo(0, 720)
  for (let x = 0; x <= 1280; x += 20) g.lineTo(x, 640 - 40 * Math.sin(x / 160 + 1))
  g.lineTo(1280, 720)
  g.fill()
}

const SCENES = [harbor, shop, balloons]

function draw(frame: number, g: CanvasRenderingContext2D, width: number): void {
  const at = DEMO.cuts.reduce((best, cut, i) => (frame >= cut ? i : best), 0)
  const start = DEMO.cuts[at] ?? 0
  const end = DEMO.cuts[at + 1] ?? DEMO.frames
  g.save()
  g.scale(width / DEMO.width, width / DEMO.width)
  ;(SCENES[at] as Draw)(g, (frame - start) / (end - start))
  g.restore()
}

/** One frame. coarse: as an old small video would have it. */
export function paint(frame: number, width: number, coarse: boolean): HTMLCanvasElement {
  const make = (w: number): [HTMLCanvasElement, CanvasRenderingContext2D] => {
    const c = document.createElement('canvas')
    c.width = w
    c.height = Math.round((w * 9) / 16)
    return [c, c.getContext('2d') as CanvasRenderingContext2D]
  }
  const [out, g] = make(width)
  if (!coarse) {
    draw(frame, g, width)
    return out
  }
  const [small, s] = make(Math.min(width, 288))
  draw(frame, s, small.width)
  g.imageSmoothingEnabled = true
  g.drawImage(small, 0, 0, out.width, out.height)
  return out
}

export const picture = (frame: number, width: number, coarse: boolean): string => paint(frame, width, coarse).toDataURL('image/jpeg', 0.85)

// ---------- the clip: the browser encodes the frames, and the few parts a WebM needs are written around them ----------

const bytesOf = (n: number, length: number): number[] => Array.from({ length }, (_v, i) => Math.floor(n / 2 ** (8 * (length - 1 - i))) % 256)
const idOf = (id: number): number[] => bytesOf(id, id > 0xffffff ? 4 : id > 0xffff ? 3 : id > 0xff ? 2 : 1)

function el(id: number, ...parts: (Uint8Array | number[] | string)[]): Uint8Array {
  const data = parts.map((p) => (typeof p === 'string' ? new TextEncoder().encode(p) : Uint8Array.from(p)))
  const size = data.reduce((sum, d) => sum + d.length, 0)
  const head = [...idOf(id), 1, ...bytesOf(size, 7)]
  const out = new Uint8Array(head.length + size)
  out.set(head)
  let at = head.length
  for (const d of data) {
    out.set(d, at)
    at += d.length
  }
  return out
}

/** The three scenes as a playable address, or null where the browser cannot encode. */
export async function clip(width: number, coarse: boolean): Promise<string | null> {
  if (typeof VideoEncoder === 'undefined') return null
  const height = Math.round((width * 9) / 16)
  const chunks: { ms: number; key: boolean; data: Uint8Array }[] = []
  const encoder = new VideoEncoder({
    output: (c) => {
      const data = new Uint8Array(c.byteLength)
      c.copyTo(data)
      chunks.push({ ms: Math.round(c.timestamp / 1000), key: c.type === 'key', data })
    },
    error: () => undefined
  })
  encoder.configure({ codec: 'vp8', width, height, bitrate: coarse ? 900_000 : 6_000_000, framerate: DEMO.fps, latencyMode: 'realtime' })
  for (let f = 0; f < DEMO.frames; f++) {
    const frame = new VideoFrame(paint(f, width, coarse), { timestamp: Math.round((f * 1e6) / DEMO.fps), duration: Math.round(1e6 / DEMO.fps) })
    encoder.encode(frame, { keyFrame: f % 12 === 0 })
    frame.close()
  }
  await encoder.flush()
  encoder.close()
  const groups: (typeof chunks)[] = []
  for (const c of chunks) {
    if (c.key || groups.length === 0) groups.push([])
    groups[groups.length - 1]?.push(c)
  }
  const clusters = groups.map((g) => {
    const start = g[0]?.ms ?? 0
    return { ms: start, data: el(0x1f43b675, el(0xe7, bytesOf(start, 4)), ...g.map((c) => el(0xa3, [0x81, ...bytesOf(c.ms - start, 2), c.key ? 0x80 : 0], c.data))) }
  })
  const seconds = new Uint8Array(new Float64Array([(DEMO.frames * 1000) / DEMO.fps]).buffer).reverse()
  const info = el(0x1549a966, el(0x2ad7b1, bytesOf(1_000_000, 4)), el(0x4489, seconds), el(0x4d80, 'demo'), el(0x5741, 'demo'))
  const tracks = el(0x1654ae6b, el(0xae, el(0xd7, [1]), el(0x73c5, [1]), el(0x83, [1]), el(0x86, 'V_VP8'), el(0xe0, el(0xb0, bytesOf(width, 2)), el(0xba, bytesOf(height, 2)))))
  const cues = (from: number): Uint8Array => {
    let at = from
    return el(0x1c53bb6b, ...clusters.map((c) => {
      const cue = el(0xbb, el(0xb3, bytesOf(c.ms, 4)), el(0xb7, el(0xf7, [1]), el(0xf1, bytesOf(at, 4))))
      at += c.data.length
      return cue
    }))
  }
  const index = cues(info.length + tracks.length + cues(0).length)
  const header = el(0x1a45dfa3, el(0x4286, [1]), el(0x42f7, [1]), el(0x42f2, [4]), el(0x42f3, [8]), el(0x4282, 'webm'), el(0x4287, [2]), el(0x4285, [2]))
  const file = [header, el(0x18538067, info, tracks, index, ...clusters.map((c) => c.data))]
  return URL.createObjectURL(new Blob(file as BlobPart[], { type: 'video/webm' }))
}

/** A drawn face, with dots for pores when it has its skin on. */
export function portrait(who: number, skin: boolean): string {
  const canvas = document.createElement('canvas')
  canvas.width = 1080
  canvas.height = 720
  const g = canvas.getContext('2d') as CanvasRenderingContext2D
  g.fillStyle = token('tint-teal-bg')
  g.fillRect(0, 0, 1080, 720)
  g.fillStyle = token(who ? 'tint-amber-fg' : 'tint-orange-fg')
  g.beginPath()
  g.ellipse(540, 370, 220, 290, 0, 0, 7)
  g.fill()
  g.fillStyle = token('tint-neutral-bg')
  if (skin) {
    g.globalAlpha = 0.35
    for (let i = 0; i < 2600; i++) {
      const [a, r] = [i * 2.4, Math.sqrt(i / 2600) * 0.97]
      g.fillRect(540 + Math.cos(a) * 220 * r, 370 + Math.sin(a) * 290 * r, 3, 3)
    }
    g.globalAlpha = 1
  }
  for (const x of [455, 625]) {
    g.beginPath()
    g.ellipse(x, 320, 34, 17, 0, 0, 7)
    g.fill()
  }
  g.fillRect(480, 510, 120, 14)
  return canvas.toDataURL()
}
