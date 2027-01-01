// Takes the notes out of a photo before it goes into a project file: where and when it was taken, the camera, words, small
// previews and further pictures behind the first one. The picture itself is not encoded again. What stays is a list of what
// may stay, so a kind of note nobody thought of goes too. The one note that is written back is which way is up.
import { crc32 } from 'node:zlib'

const ascii = (data: Buffer, from: number, to: number): string => data.toString('latin1', from, to)

/** Which way is up, 1 to 8, from the TIFF block of an Exif note. 1, the normal one, when it does not say. */
function turnOf(tiff: Buffer): number {
  const order = ascii(tiff, 0, 2)
  if (tiff.length < 14 || (order !== 'II' && order !== 'MM')) return 1
  const [u16, u32] = order === 'II' ? [(at: number) => tiff.readUInt16LE(at), (at: number) => tiff.readUInt32LE(at)] : [(at: number) => tiff.readUInt16BE(at), (at: number) => tiff.readUInt32BE(at)]
  const start = u32(4)
  if (start + 2 > tiff.length) return 1
  for (let i = 0, at = start + 2; i < u16(start) && at + 12 <= tiff.length; i++, at += 12) {
    if (u16(at) === 0x0112) return u16(at + 8) >= 1 && u16(at + 8) <= 8 ? u16(at + 8) : 1
  }
  return 1
}

const EXIF = Buffer.from('Exif\0\0', 'latin1')
const withoutHead = (note: Buffer): Buffer => (note.subarray(0, 6).equals(EXIF) ? note.subarray(6) : note)

/** A TIFF block that says nothing but which way is up. */
const turnNote = (turn: number): Buffer => Buffer.from([0x4d, 0x4d, 0, 42, 0, 0, 0, 8, 0, 1, 0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, turn, 0, 0, 0, 0, 0, 0])

function jpeg(data: Buffer): Buffer | null {
  const out: Buffer[] = []
  let turn = 1
  const segment = (marker: number, body: Buffer): number => out.push(Buffer.from([0xff, marker, (body.length + 2) >> 8, (body.length + 2) & 255]), body)
  for (let at = 2; ; ) {
    if (data[at] !== 0xff) return null
    while (data[at + 1] === 0xff) at++ // fill bytes
    const marker = data[at + 1]
    if (marker === undefined) return null
    if (marker === 0xd9) break
    const end = at + 2 + (at + 4 <= data.length ? data.readUInt16BE(at + 2) : 0)
    if (end < at + 4 || end > data.length) return null
    const body = data.subarray(at + 4, end)
    const starts = (name: string): boolean => ascii(body, 0, name.length) === name
    at = end
    if (marker === 0xe1 && starts('Exif\0\0') && turn === 1) turn = turnOf(body.subarray(6))
    // JFIF can carry a small preview: only what comes before it is kept.
    else if (marker === 0xe0 && starts('JFIF\0') && body.length >= 14) segment(marker, Buffer.concat([body.subarray(0, 12), Buffer.alloc(2)]))
    else if ((marker === 0xe2 && starts('ICC_PROFILE\0')) || (marker === 0xee && starts('Adobe'))) segment(marker, body)
    else if (marker >= 0xc0 && marker < 0xe0) segment(marker, body)
    if (marker !== 0xda) continue
    // The picture's own numbers go on until a marker that is neither a byte 255 (FF 00) nor one to start over at (FF D0 to D7).
    let stop = end
    while (stop < data.length && !(data[stop] === 0xff && data[stop + 1] !== 0 && ((data[stop + 1] ?? 0) & 0xf8) !== 0xd0)) stop++
    out.push(data.subarray(end, stop))
    at = stop
  }
  if (turn !== 1) {
    const note = Buffer.concat([EXIF, turnNote(turn)])
    const jfif = out[0]?.[1] === 0xe0 ? 2 : 0
    out.splice(jfif, 0, Buffer.from([0xff, 0xe1, 0, note.length + 2]), note)
  }
  return Buffer.concat([Buffer.from([0xff, 0xd8]), ...out, Buffer.from([0xff, 0xd9])])
}

const PNG_STAYS = new Set(['IHDR', 'PLTE', 'IDAT', 'IEND', 'tRNS', 'iCCP', 'sRGB', 'gAMA', 'cHRM', 'sBIT', 'cICP', 'mDCV', 'cLLI', 'bKGD', 'pHYs'])

function png(data: Buffer): Buffer | null {
  const out = [data.subarray(0, 8)]
  let turn = 1
  for (let at = 8; at + 12 <= data.length; ) {
    const length = data.readUInt32BE(at)
    const name = ascii(data, at + 4, at + 8)
    const end = at + 12 + length
    if (end > data.length) return null
    const body = data.subarray(at + 8, end - 4)
    if (name === 'eXIf') turn = turnOf(withoutHead(body))
    else if (PNG_STAYS.has(name)) out.push(data.subarray(at, end))
    at = end
    if (name !== 'IEND') continue
    if (turn !== 1) {
      const note = Buffer.concat([Buffer.alloc(4), Buffer.from('eXIf', 'latin1'), turnNote(turn), Buffer.alloc(4)])
      note.writeUInt32BE(note.length - 12)
      note.writeUInt32BE(crc32(note.subarray(4, -4)), note.length - 4)
      out.splice(2, 0, note) // behind the head, before the picture
    }
    return Buffer.concat(out)
  }
  return null
}

const WEBP_STAYS = new Set(['VP8X', 'ICCP', 'ALPH', 'VP8 ', 'VP8L', 'ANIM', 'ANMF'])

function webp(data: Buffer): Buffer | null {
  const all = Math.min(data.length, 8 + data.readUInt32LE(4))
  const out: Buffer[] = []
  let turn = 1
  let head: Buffer | null = null
  const chunk = (name: string, body: Buffer): void => {
    const start = Buffer.alloc(8)
    start.write(name, 'latin1')
    start.writeUInt32LE(body.length, 4)
    out.push(start, body, Buffer.alloc(body.length % 2))
  }
  for (let at = 12; at + 8 <= all; ) {
    const length = data.readUInt32LE(at + 4)
    const name = ascii(data, at, at + 4)
    if (at + 8 + length > data.length) return null
    const body = Buffer.from(data.subarray(at + 8, at + 8 + length))
    if (name === 'EXIF') turn = turnOf(withoutHead(body))
    else if (WEBP_STAYS.has(name)) chunk(name, body)
    if (name === 'VP8X' && length >= 10) head = body
    at += 8 + length + (length % 2)
  }
  if (out.length === 0) return null
  if (head) {
    // What the head says about notes: bit 8 is Exif, bit 4 is XMP.
    head[0] = ((head[0] ?? 0) & ~0x0c) | (turn === 1 ? 0 : 8)
    if (turn !== 1) chunk('EXIF', turnNote(turn))
  }
  const body = Buffer.concat(out)
  const start = Buffer.from('RIFF\0\0\0\0WEBP', 'latin1')
  start.writeUInt32LE(body.length + 4, 4)
  return Buffer.concat([start, body])
}

/** Bytes that an uncompressed picture or its colours need, whatever the file says about its own size. What else the file holds is cut
 *  off behind the picture and overwritten with zeros before it. null for a head that is not understood. */
function bmp(data: Buffer): Buffer | null {
  if (data.length < 26) return null
  const [pixels, head] = [data.readUInt32LE(10), data.readUInt32LE(14)]
  const old = head === 12
  if ((!old && ![40, 52, 56, 108, 124].includes(head)) || data.length < 14 + head) return null
  const [width, height] = old ? [data.readUInt16LE(18), data.readUInt16LE(20)] : [data.readInt32LE(18), Math.abs(data.readInt32LE(22))]
  const bits = data.readUInt16LE(old ? 24 : 28)
  const packing = old ? 0 : data.readUInt32LE(30)
  if (width <= 0 || height <= 0 || ![1, 2, 4, 8, 16, 24, 32, 64].includes(bits)) return null
  let size: number
  if (packing === 0 || packing === 3 || packing === 6) size = Math.ceil((width * bits) / 32) * 4 * height
  else if (packing === 1 || packing === 2) size = data.readUInt32LE(34) // run lengths: only the file knows
  else return null // a JPG or PNG inside, with notes of its own
  let end = pixels + size
  const masks = head === 40 ? (packing === 3 ? 12 : packing === 6 ? 16 : 0) : 0
  const listed = old ? 0 : data.readUInt32LE(46)
  const colours = (listed || (bits <= 8 ? 2 ** bits : 0)) * (old ? 3 : 4)
  if (size === 0 || pixels < 14 + head || end > data.length) return null
  const out = Buffer.from(data)
  out.fill(0, Math.min(14 + head + masks + colours, pixels), pixels)
  const space = head >= 108 ? data.readUInt32LE(70) : 0
  if (space === 0x4c494e4b) return null // LINK: the colour profile is the path of a file
  if (space === 0x4d424544) { // MBED: it stands in the file
    if (head !== 124) return null
    const from = 14 + data.readUInt32LE(126)
    const to = from + data.readUInt32LE(130)
    if (from < end || to > data.length) return null
    out.fill(0, end, from)
    end = to
  }
  out.writeUInt32LE(end, 2)
  out.fill(0, 6, 10)
  return out.subarray(0, end)
}

/** The photo without its notes, or null when it could not be taken apart. Goes by the first bytes, not by the file's name. */
export function withoutNotes(data: Buffer): Buffer | null {
  if (data[0] === 0xff && data[1] === 0xd8) return jpeg(data)
  if (ascii(data, 0, 4) === '\x89PNG') return png(data)
  if (ascii(data, 0, 4) === 'RIFF' && data.length > 12) return webp(data)
  return ascii(data, 0, 2) === 'BM' ? bmp(data) : null
}
