// The facts of an .mp4 file, read from its own index ('moov'): picture size, length, frames. VHS Video Combine and older
// save nodes tell the server nothing about their videos. Only box headers and the few numbers needed are read, every
// read stays inside the file, and a damaged file gives fewer facts, never wrong ones.
import { open } from 'node:fs/promises'

export interface VideoFacts {
  width?: number
  height?: number
  durationS?: number
  frames?: number
  fps?: number
}

interface Box {
  type: string
  /** First byte of the content, and the byte after the last one. */
  from: number
  to: number
}

/** More boxes than any real file has in one place: a damaged file cannot keep the app busy. */
const MAX_BOXES = 10_000

function boxes(v: DataView, from: number, to: number): Box[] {
  const out: Box[] = []
  let at = from
  while (at + 8 <= to && out.length < MAX_BOXES) {
    let size = v.getUint32(at)
    let head = 8
    if (size === 1) {
      if (at + 16 > to) break
      size = v.getUint32(at + 8) * 2 ** 32 + v.getUint32(at + 12)
      head = 16
    } else if (size === 0) size = to - at // up to the end
    if (size < head || at + size > to) break // cut off or damaged: what came before it still counts
    out.push({ type: String.fromCharCode(v.getUint8(at + 4), v.getUint8(at + 5), v.getUint8(at + 6), v.getUint8(at + 7)), from: at + head, to: at + size })
    at += size
  }
  return out
}

const child = (v: DataView, box: Box | undefined, type: string): Box | undefined => box && boxes(v, box.from, box.to).find((b) => b.type === type)

/** 'mvhd' and 'mdhd' begin alike: the time scale and the length in it. */
function seconds(v: DataView, box: Box | undefined): number | undefined {
  if (!box || box.from >= box.to) return undefined
  const long = v.getUint8(box.from) === 1
  if (box.to - box.from < (long ? 32 : 20)) return undefined
  const at = box.from + (long ? 20 : 12)
  const scale = v.getUint32(at)
  const length = long ? v.getUint32(at + 4) * 2 ** 32 + v.getUint32(at + 8) : v.getUint32(at + 4)
  // all ones stands for "not known"
  if (scale === 0 || length === 0 || (long ? length >= 2 ** 63 : length === 0xffffffff)) return undefined
  return length / scale
}

export function readMp4Facts(bytes: Uint8Array): VideoFacts {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const moov = boxes(v, 0, v.byteLength).find((b) => b.type === 'moov')
  if (!moov) return {}
  const out: VideoFacts = {}
  for (const trak of boxes(v, moov.from, moov.to).filter((b) => b.type === 'trak')) {
    const mdia = child(v, trak, 'mdia')
    const hdlr = child(v, mdia, 'hdlr')
    if (!hdlr || hdlr.to - hdlr.from < 12 || v.getUint32(hdlr.from + 8) !== 0x76696465) continue // 'vide'
    const tkhd = child(v, trak, 'tkhd')
    if (tkhd && tkhd.to - tkhd.from >= 84) {
      // the last eight bytes: width and height as 16.16 numbers
      const width = Math.round(v.getUint32(tkhd.to - 8) / 65536)
      const height = Math.round(v.getUint32(tkhd.to - 4) / 65536)
      if (width > 0 && height > 0) Object.assign(out, { width, height })
    }
    const length = seconds(v, child(v, mdia, 'mdhd'))
    const stsz = child(v, child(v, child(v, mdia, 'minf'), 'stbl'), 'stsz')
    const frames = stsz && stsz.to - stsz.from >= 12 ? v.getUint32(stsz.from + 8) : 0
    if (length !== undefined) out.durationS = length
    if (frames > 0) out.frames = frames
    if (length !== undefined && frames > 0) {
      const fps = Math.round((frames / length) * 1000) / 1000
      if (fps > 0 && fps <= 1000) out.fps = fps
    }
    break
  }
  out.durationS ??= seconds(v, child(v, moov, 'mvhd'))
  if (out.durationS === undefined) delete out.durationS
  return out
}

/** More than the index of any clip: a damaged file cannot fill the memory. */
const MAX_INDEX = 64 * 1024 * 1024

/** The same for a file on disk, of which only the index is read. No facts when its parts do not fill the file exactly: it was
 *  cut off, or is no .mp4. */
export async function readMp4FileFacts(path: string): Promise<VideoFacts> {
  const file = await open(path, 'r')
  try {
    const { size: end } = await file.stat()
    const head = Buffer.alloc(16)
    let moov: Buffer | undefined
    let at = 0
    for (let n = 0; at < end; n++) {
      const { bytesRead } = await file.read(head, 0, 16, at)
      if (bytesRead < 8 || n >= MAX_BOXES) return {}
      let size = head.readUInt32BE(0)
      if (size === 1 && bytesRead === 16) size = Number(head.readBigUInt64BE(8))
      else if (size === 0) size = end - at // up to the end
      const type = head.toString('latin1', 4, 8)
      if (size < 8 || at + size > end || (n === 0 && type !== 'ftyp')) return {}
      if (type === 'moov' && !moov) {
        if (size > MAX_INDEX) return {}
        moov = Buffer.alloc(size)
        if ((await file.read(moov, 0, size, at)).bytesRead !== size) return {}
      }
      at += size
    }
    return moov ? readMp4Facts(moov) : {}
  } finally {
    await file.close()
  }
}
