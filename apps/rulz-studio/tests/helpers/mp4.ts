// An .mp4 with an index ('moov') that readMp4Facts can read: the picture size, the frame count and the length. Nothing
// in it can be played; the tests only need the facts and a byte that tells two files apart.
function u32(...n: number[]): Buffer {
  const b = Buffer.alloc(n.length * 4)
  n.forEach((x, i) => b.writeUInt32BE(x, i * 4))
  return b
}

function box(type: string, ...parts: Uint8Array[]): Buffer {
  const body = Buffer.concat(parts)
  return Buffer.concat([u32(body.length + 8), Buffer.from(type, 'latin1'), body])
}

export interface FactsMp4 {
  width: number
  height: number
  frames: number
  /** The frame rate the index tells (default 24). A clip joined on the server reads 24.003. */
  fps?: number
  /** Written into the picture data, so that two files of the same facts differ (and hash differently). */
  marker?: number
}

/** The bytes of an .mp4 with one video track of the given size, frame count and rate. */
export function makeFactsMp4(o: FactsMp4): Uint8Array {
  const scale = 24000
  const fps = o.fps ?? 24
  const length = Math.round((o.frames / fps) * scale)
  const track = box(
    'trak',
    box('tkhd', u32(0, 0, 0, 1, 0, 0), Buffer.alloc(52), u32(o.width * 65536, o.height * 65536)),
    box(
      'mdia',
      box('mdhd', u32(0, 0, 0, scale, length, 0)),
      box('hdlr', u32(0, 0), Buffer.from('vide', 'latin1'), Buffer.alloc(12)),
      box('minf', box('stbl', box('stsz', u32(0, 0, o.frames))))
    )
  )
  return Uint8Array.from(
    Buffer.concat([box('ftyp', Buffer.from('isomxxxx', 'latin1')), box('mdat', Buffer.alloc(64, o.marker ?? 0)), box('moov', box('mvhd', u32(0, 0, 0, 1000, Math.round((length / scale) * 1000), 0)), track)])
  )
}
