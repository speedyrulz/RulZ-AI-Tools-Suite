import { crc32 } from 'node:zlib'
import { describe, expect, it } from 'vitest'
import { withoutNotes } from '../../src/main/photoNotes'

const u16 = (n: number): number[] => [n >> 8, n & 255]
const u32 = (n: number): number[] => [n >>> 24, (n >> 16) & 255, (n >> 8) & 255, n & 255]
const le32 = (n: number): number[] => u32(n).reverse()
const bytes = (...parts: (string | number[] | Buffer)[]): Buffer => Buffer.concat(parts.map((p) => (typeof p === 'string' ? Buffer.from(p, 'latin1') : Buffer.from(p))))

/** An Exif block that lies on its side and says where it was taken. */
const tiff = (turn: number): Buffer => bytes('II', [42, 0], le32(8), [2, 0], [0x0f, 0x01, 2, 0, 7, 0, 0, 0, 38, 0, 0, 0], [0x12, 0x01, 3, 0, 1, 0, 0, 0, turn, 0, 0, 0], [0, 0, 0, 0], 'SECRET GPS')
const seg = (marker: number, body: Buffer): Buffer => bytes([0xff, marker], u16(body.length + 2), body)
const SCAN = bytes([1, 2, 0xff, 0, 3, 0xff, 0xd0, 4, 0xff, 0xd7, 5])
const jfif = (preview = ''): Buffer => seg(0xe0, bytes('JFIF\0', [1, 1, 0, 0, 1, 0, 1, preview ? 1 : 0, preview ? 1 : 0], preview))
const jpeg = (...notes: Buffer[]): Buffer => bytes([0xff, 0xd8], jfif(), ...notes, seg(0xdb, bytes('tables')), seg(0xda, bytes('first')), SCAN, seg(0xc4, bytes('more')), seg(0xda, bytes('second')), SCAN, [0xff, 0xd9])
const colours = seg(0xe2, bytes('ICC_PROFILE\0', [1, 1], 'profile'))

const chunk = (name: string, body: Buffer): Buffer => bytes(u32(body.length), name, body, u32(crc32(bytes(name, body))))
const png = (...notes: Buffer[]): Buffer => bytes([0x89], 'PNG\r\n\x1a\n', chunk('IHDR', Buffer.alloc(13)), ...notes, chunk('IDAT', bytes('pixels')), chunk('IEND', Buffer.alloc(0)))
const part = (name: string, body: Buffer): Buffer => bytes(name, le32(body.length), body, body.length % 2 ? [0] : [])
const webp = (...parts: Buffer[]): Buffer => bytes('RIFF', le32(4 + bytes(...parts).length), 'WEBP', ...parts)

describe('the notes of a photo', () => {
  it('go out of a JPG, the picture and its colours stay as they are', () => {
    const notes = [seg(0xe1, bytes('http://ns.adobe.com/xap/1.0/\0SECRET')), seg(0xe2, bytes('MPF\0SECRET')), seg(0xed, bytes('Photoshop SECRET')), seg(0xfe, bytes('SECRET')), colours]
    expect(withoutNotes(jpeg(...notes))).toEqual(jpeg(colours))
  })

  it('leave only which way is up', () => {
    const clean = withoutNotes(jpeg(seg(0xe1, bytes('Exif\0\0', tiff(6)))))!
    expect(clean.includes('SECRET')).toBe(false)
    const turned = seg(0xe1, bytes('Exif\0\0MM', [0, 42], u32(8), u16(1), [0x01, 0x12, 0, 3], u32(1), [0, 6, 0, 0], u32(0)))
    expect(clean).toEqual(jpeg(turned))
    expect(withoutNotes(jpeg(seg(0xe1, bytes('Exif\0\0', tiff(1)))))).toEqual(jpeg())
    expect(withoutNotes(clean)).toEqual(clean)
  })

  it('include the small preview and whatever stands behind the picture', () => {
    const whole = jpeg()
    expect(withoutNotes(bytes(whole, whole, 'SECRET'))).toEqual(whole)
    const preview = bytes([0xff, 0xd8], jfif('SEC'), whole.subarray(2 + jfif().length))
    expect(withoutNotes(preview)).toEqual(whole)
  })

  it('go out of a PNG and a WEBP', () => {
    const text = ['tEXt', 'zTXt', 'iTXt', 'tIME', 'prVt'].map((name) => chunk(name, bytes('SECRET')))
    expect(withoutNotes(bytes(png(...text, chunk('iCCP', bytes('profile'))), 'SECRET'))).toEqual(png(chunk('iCCP', bytes('profile'))))
    const turned = withoutNotes(png(chunk('eXIf', tiff(8))))!
    expect(turned.includes('SECRET')).toBe(false)
    expect(withoutNotes(turned)).toEqual(turned)
    expect(turned[33 + 8 + 19]).toBe(8)

    const head = (flags: number): Buffer => part('VP8X', bytes([flags], Buffer.alloc(9)))
    const pixels = part('VP8 ', bytes('odd'))
    expect(withoutNotes(webp(head(0x2c), pixels, part('EXIF', tiff(1)), part('XMP ', bytes('SECRET')), part('odd1', bytes('SECRET'))))).toEqual(webp(head(0x20), pixels))
    const side = withoutNotes(webp(head(0x0c), pixels, part('EXIF', tiff(6)), part('XMP ', bytes('SECRET'))))!
    expect([side.includes('SECRET'), side.includes('EXIF'), side[20], side.readUInt32LE(4)]).toEqual([false, true, 8, side.length - 8])
  })

  /** 3 x 2 points with 24 bits: rows of 12 bytes. `more` stands between the head and the picture. */
  const bmp = (head: number, more = bytes(), behind = bytes(), change: (b: Buffer) => unknown = () => 0): Buffer => {
    const at = 14 + head + more.length
    const b = bytes('BM', le32(at + 24 + behind.length), le32(0), le32(at), le32(head), Buffer.alloc(head - 4), more, Buffer.alloc(24, 7), behind)
    if (head === 12) [3, 2, 1, 24].forEach((n, i) => b.writeUInt16LE(n, 18 + 2 * i))
    else {
      b.writeInt32LE(3, 18)
      b.writeInt32LE(-2, 22)
      b.writeUInt16LE(24, 28)
    }
    change(b)
    return b
  }
  const long = (at: number, n: number) => (b: Buffer) => b.writeUInt32LE(n, at)

  it('go out of a BMP with all that stands around the picture', () => {
    for (const head of [12, 40, 56, 108, 124]) {
      expect(withoutNotes(bmp(head)), `${head}`).toEqual(bmp(head))
      expect(withoutNotes(bmp(head, bytes(), bytes('SECRET'))), `${head}`).toEqual(bmp(head))
      expect(withoutNotes(bmp(head, bytes('SECRET'))), `${head}`).toEqual(bmp(head, Buffer.alloc(6)))
    }
    // Colours before the picture stay, and so does the length that only the file knows of a packed one.
    const colours = (b: Buffer): void => void (b.writeUInt16LE(1, 28), b.writeUInt32LE(24, 34), b.writeUInt32LE(2, 30), b.writeUInt16LE(4, 28), b.writeUInt32LE(2, 46))
    expect(withoutNotes(bmp(40, bytes('12345678SECRET'), bytes('SECRET'), colours))).toEqual(bmp(40, bytes('12345678', Buffer.alloc(6)), bytes(), colours))
    // A colour profile in the file stays, behind the picture.
    const profile = (b: Buffer): void => void (long(70, 0x4d424544)(b), long(126, 124 + 24 + 6)(b), long(130, 7)(b))
    const clean = withoutNotes(bmp(124, bytes(), bytes('SECRETprofileSECRET'), profile))
    expect(clean).toEqual(bmp(124, bytes(), bytes(Buffer.alloc(6), 'profile'), profile))
    expect(withoutNotes(clean!)).toEqual(clean)
  })

  it('may be in a BMP that names a file or is not understood', () => {
    const odd = { link: bmp(124, bytes(), bytes(), long(70, 0x4c494e4b)), png: bmp(40, bytes(), bytes(), long(30, 5)), head: bmp(64), cut: bmp(40).subarray(0, -1), far: bmp(40, bytes(), bytes(), long(10, 0xffffffff)) }
    for (const [name, one] of Object.entries(odd)) expect(withoutNotes(one), name).toBeNull()
    const whole = bmp(124)
    for (let n = 2; n < whole.length; n++) expect(withoutNotes(whole.subarray(0, n)), `${n}`).toBeNull()
  })

  it('cannot be found in a file that is cut off or wrong, and nothing breaks', () => {
    const files = [jpeg(seg(0xe1, bytes('Exif\0\0', tiff(6)))), png(chunk('eXIf', tiff(6))), webp(part('VP8X', Buffer.alloc(10)), part('VP8 ', bytes('odd')), part('EXIF', tiff(6)))]
    for (const whole of files) for (let n = 0; n < whole.length; n++) expect(() => withoutNotes(whole.subarray(0, n)), `${n}`).not.toThrow()
    expect(withoutNotes(files[0].subarray(0, -2))).toBeNull()
    expect(withoutNotes(files[1].subarray(0, -12))).toBeNull()
    // A table that says it has 65535 entries, and one that starts behind the end.
    const endless = bytes('II', [42, 0], le32(8), [255, 255], Buffer.alloc(40))
    expect(withoutNotes(jpeg(seg(0xe1, bytes('Exif\0\0', endless))))).toEqual(jpeg())
    expect(withoutNotes(jpeg(seg(0xe1, bytes('Exif\0\0II', [42, 0], le32(0xfffffff0), Buffer.alloc(20)))))).toEqual(jpeg())
  })
})
