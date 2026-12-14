// Tiny pictures for the picture tests, built from code: valid headers, and a fake decoder that needs no Electron.
import type { EncodedImage, ImageDecoder, ImageFormat, Raster } from '../../src/main/agent/imageProcess'
import { readDimensions } from '../../src/main/agent/imageProcess'

const u32 = (n: number): Buffer => {
  const b = Buffer.alloc(4)
  b.writeUInt32BE(n)
  return b
}

/** A PNG header with the given size and some filler (not decodable, which the fake decoder does not need). */
export function fakePng(width = 8, height = 6, extra = 16): Buffer {
  return Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), u32(13), Buffer.from('IHDR'), u32(width), u32(height), Buffer.alloc(5), u32(0), Buffer.alloc(extra, 7)])
}

/** A JPEG with a start-of-frame segment of the given size. */
export function fakeJpeg(width = 8, height = 6, extra = 16): Buffer {
  const sof = Buffer.from([0xff, 0xc0, 0x00, 0x0b, 0x08, height >> 8, height & 255, width >> 8, width & 255, 0x01, 0x01, 0x11, 0x00])
  return Buffer.concat([Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x04, 0, 0]), sof, Buffer.alloc(extra, 9)])
}

/** A lossy WebP (VP8) header with the given size. */
export function fakeWebp(width = 8, height = 6): Buffer {
  const chunk = Buffer.alloc(18)
  chunk.write('VP8 ', 0)
  chunk.writeUInt32LE(10, 4)
  chunk[11] = 0x9d
  chunk[12] = 0x01
  chunk[13] = 0x2a
  chunk.writeUInt16LE(width, 14)
  chunk.writeUInt16LE(height, 16)
  const riff = Buffer.alloc(12)
  riff.write('RIFF', 0)
  riff.writeUInt32LE(4 + chunk.length, 4)
  riff.write('WEBP', 8)
  return Buffer.concat([riff, chunk])
}

/** A picture that behaves like a decoded one: it records the sizes it was scaled to, and what it was asked to encode. */
export class FakeRaster implements Raster {
  constructor(
    public width: number,
    public height: number,
    private alpha = false,
    private pngSize = 100,
    private jpegSize = 100,
    public log: string[] = []
  ) {}
  resize(width: number, height: number): Raster {
    this.log.push(`resize ${width}x${height}`)
    return new FakeRaster(width, height, this.alpha, this.pngSize, this.jpegSize, this.log)
  }
  png(): Buffer {
    return Buffer.concat([fakePng(this.width, this.height, 0), Buffer.alloc(this.pngSize)])
  }
  jpeg(quality: number): Buffer {
    this.log.push(`jpeg q${quality}`)
    return Buffer.concat([fakeJpeg(this.width, this.height, 0), Buffer.alloc(this.jpegSize)])
  }
  hasAlpha(): boolean {
    return this.alpha
  }
}

/** Decodes by reading the header; `opts` shapes what the pictures are like. */
export function fakeDecoder(opts: { alpha?: boolean; pngSize?: number; jpegSize?: number; log?: string[]; fail?: boolean } = {}): ImageDecoder {
  return {
    decode: async (bytes: Buffer, format: ImageFormat) => {
      if (opts.fail) return null
      const d = readDimensions(bytes, format)
      return d ? new FakeRaster(d.width, d.height, opts.alpha, opts.pngSize, opts.jpegSize, opts.log) : null
    }
  }
}

/** An encoded screenshot for a fake page check. */
export function fakeShot(width = 40, height = 30): EncodedImage {
  return { bytes: fakePng(width, height), mime: 'image/png', ext: 'png', width, height }
}
