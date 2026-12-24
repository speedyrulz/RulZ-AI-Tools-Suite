// Pictures: magic bytes, limits, scaling, what the model is sent and what is kept (no Electron: a fake decoder).
import { mkdtemp, readdir, rm } from 'node:fs/promises'
import { writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { AttachmentStore } from '../src/main/agent/attachments'
import { contentTokens, messageTokens, mechanicalSummary, transcript } from '../src/main/agent/context'
import { encodeRaster, fitInside, MAX_PNG_BYTES, processImage, readDimensions, sniffImage, type Raster } from '../src/main/agent/imageProcess'
import { selectImages, toSentMessages } from '../src/main/agent/imageMessages'
import { appendText, contentText, imageIds, imagePlaceholder } from '../src/shared/content'
import { forModel } from '../src/shared/history'
import { attachedLabelOf, IMAGE_MAX_SIDE, IMAGE_TOKENS, MAX_IMAGE_INPUT_BYTES } from '../src/shared/pdf'
import type { WireMessage } from '../src/shared/types'
import type { PdfReader } from '../src/main/pdf/reader'
import { FakeRaster, fakeDecoder, fakeJpeg, fakePng, fakeWebp } from './helpers/imageBuilder'

const dirs: string[] = []
afterEach(async () => {
  await Promise.all(dirs.splice(0).map((d) => rm(d, { recursive: true, force: true })))
})
const reader: PdfReader = { run: async () => ({ pageCount: 2, title: '', pages: [] }) }
async function setup(decoder = fakeDecoder()) {
  const dir = await mkdtemp(join(tmpdir(), 'images-'))
  dirs.push(dir)
  return { dir, store: new AttachmentStore(dir, reader, { images: decoder }) }
}
async function upload(store: AttachmentStore, name: string, data: Buffer, owner: unknown = 'window') {
  const { uploadId } = await store.begin('proj', name, data.length, owner, owner === 'window')
  await store.chunk(uploadId, 0, data.toString('base64'), owner)
  return store.end(uploadId, owner)
}

describe('magic bytes', () => {
  it('tells PNG, JPEG and WebP by their first bytes, never by name', () => {
    expect(sniffImage(fakePng())).toBe('png')
    expect(sniffImage(fakeJpeg())).toBe('jpeg')
    expect(sniffImage(fakeWebp())).toBe('webp')
    expect(sniffImage(Buffer.from('%PDF-1.4'))).toBeNull()
    expect(sniffImage(Buffer.from('GIF89a......'))).toBeNull()
    expect(sniffImage(Buffer.from('RIFF....WAVE'))).toBeNull()
    expect(sniffImage(Buffer.alloc(0))).toBeNull()
  })
  it('reads the size from the header', () => {
    expect(readDimensions(fakePng(123, 45), 'png')).toEqual({ width: 123, height: 45 })
    expect(readDimensions(fakeJpeg(321, 54), 'jpeg')).toEqual({ width: 321, height: 54 })
    expect(readDimensions(fakeWebp(99, 77), 'webp')).toEqual({ width: 99, height: 77 })
    expect(readDimensions(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), 'png')).toBeNull()
  })
})

describe('limits and refusals', () => {
  it('refuses empty, non-pictures, over 10 MB, damaged and huge-pixel pictures with a plain sentence', async () => {
    const d = fakeDecoder()
    await expect(processImage(Buffer.alloc(0), d)).rejects.toThrow('empty')
    await expect(processImage(Buffer.from('hello world, not a picture'), d)).rejects.toThrow('Only PNG, JPEG and WebP')
    await expect(processImage(Buffer.concat([fakePng(), Buffer.alloc(MAX_IMAGE_INPUT_BYTES)]), d)).rejects.toThrow('at most 10 MB')
    await expect(processImage(fakePng(), fakeDecoder({ fail: true }))).rejects.toThrow('damaged')
    await expect(processImage(fakePng(20000, 20000), d)).rejects.toThrow('too big')
  })
  it('refuses a non-picture called .png, and a picture called .pdf is taken for what it is', async () => {
    const { store } = await setup()
    await expect(upload(store, 'x.png', Buffer.from('%PDF-1.4 not a picture'))).rejects.toThrow(/Only PNG, JPEG and WebP/)
    const item = await upload(store, 'sneaky.pdf', fakePng(10, 10))
    expect(item.kind).toBe('image')
  })
  it("takes a phone's picture as it takes the window's: scaled down, written anew and told by its first bytes", async () => {
    const { store } = await setup()
    const item = await upload(store, 'IMG_1.jpg', fakeJpeg(3000, 1000), 'some-phone-uuid')
    expect(item).toMatchObject({ kind: 'image', name: 'IMG_1.jpg', width: 1536, height: 512, mime: 'image/jpeg' })
    expect((await store.readImage('proj', item.id))!.data.length).toBe(item.bytes)
    expect((await upload(store, 'a.webp', fakeWebp(50, 40), 'some-phone-uuid')).kind).toBe('image')
    await expect(upload(store, 'x.png', Buffer.from('%PDF-1.4 not a picture'), 'some-phone-uuid')).rejects.toThrow(/Only PNG, JPEG and WebP/)
    await expect(upload(store, 'x.png', fakePng(20000, 20000), 'some-phone-uuid')).rejects.toThrow('too big')
    await expect(store.begin('proj', 'big.png', MAX_IMAGE_INPUT_BYTES + 1, 'some-phone-uuid')).rejects.toThrow('at most 10 MB')
  })
  it("refuses a phone's picture under a name that is not a picture's (the phone did not shrink it)", async () => {
    const { store, dir } = await setup()
    for (const name of ['scan.pdf', 'photo', 'photo.heic']) await expect(upload(store, name, fakeJpeg(), 'some-phone-uuid')).rejects.toThrow(/is a picture, but its name does not end in/)
    expect(await store.list('proj')).toEqual([])
    for (const project of await readdir(join(dir, 'attachments'))) expect(await readdir(join(dir, 'attachments', project))).toEqual([])
  })
  it('takes no picture from anyone when it has no way to open them', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'images-'))
    dirs.push(dir)
    const store = new AttachmentStore(dir, reader)
    for (const owner of ['window', 'some-phone-uuid']) {
      await expect(upload(store, 'a.png', fakePng(), owner)).rejects.toThrow('Pictures can not be attached here.')
    }
  })
})

describe('downscaling and encoding', () => {
  it('scales to the max side keeping the proportions, and never makes a picture bigger', () => {
    expect(fitInside(4000, 2000, IMAGE_MAX_SIDE)).toEqual({ width: 1536, height: 768 })
    expect(fitInside(1000, 500, IMAGE_MAX_SIDE)).toEqual({ width: 1000, height: 500 })
    expect(fitInside(10, 5000, 1536).height).toBe(1536)
  })
  it('processes a big picture: scaled, re-encoded, size recorded', async () => {
    const log: string[] = []
    const out = await processImage(fakePng(3072, 2048), fakeDecoder({ log }))
    expect(log).toContain('resize 1536x1024')
    expect([out.width, out.height]).toEqual([1536, 1024])
    expect(out.mime).toBe('image/png')
  })
  it('keeps see-through pictures as PNG, a JPEG as JPEG, and picks PNG for flat lossless ones only when it is not much bigger', () => {
    expect(encodeRaster(new FakeRaster(10, 10, true), { maxSide: 100, lossless: false }).mime).toBe('image/png')
    expect(encodeRaster(new FakeRaster(10, 10), { maxSide: 100, lossless: false }).mime).toBe('image/jpeg')
    expect(encodeRaster(new FakeRaster(10, 10, false, 200, 100), { maxSide: 100, lossless: true }).mime).toBe('image/png')
    expect(encodeRaster(new FakeRaster(10, 10, false, 5000, 100), { maxSide: 100, lossless: true }).mime).toBe('image/jpeg')
    expect(encodeRaster(new FakeRaster(10, 10, false, MAX_PNG_BYTES + 1, MAX_PNG_BYTES), { maxSide: 100, lossless: true }).mime).toBe('image/jpeg')
  })
  it('scales a see-through picture down until its PNG fits, and refuses one that never does', () => {
    /** A PNG as big as its raw pixels (a detailed picture with transparency). */
    class Detailed implements Raster {
      constructor(public width: number, public height: number, private fixed?: number) {}
      resize(w: number, h: number): Raster {
        return new Detailed(w, h, this.fixed)
      }
      png(): Buffer {
        return Buffer.alloc(this.fixed ?? this.width * this.height * 4)
      }
      jpeg(): Buffer {
        return Buffer.alloc(10)
      }
      hasAlpha(): boolean {
        return true
      }
    }
    const out = encodeRaster(new Detailed(1536, 1024), { maxSide: 1536, lossless: true })
    expect(out.mime).toBe('image/png')
    expect(out.bytes.length).toBeLessThanOrEqual(MAX_PNG_BYTES)
    expect([out.width, out.height]).toEqual([1152, 768])
    expect(() => encodeRaster(new Detailed(1536, 1024, MAX_PNG_BYTES + 1), { maxSide: 1536, lossless: true })).toThrow(/too much detail/)
  })
  it('stores a processed picture with its size, drops the original bytes, and reads it back', async () => {
    const { store, dir } = await setup()
    const item = await upload(store, 'Photo.PNG', fakePng(3000, 1000))
    expect(item).toMatchObject({ kind: 'image', pages: 0, width: 1536, height: 512, mime: 'image/png' })
    expect(item.name).toBe('Photo.png')
    const read = await store.readImage('proj', item.id)
    expect(read?.mime).toBe('image/png')
    expect(read!.data.length).toBe(item.bytes)
    // A picture is never given to read_pdf.
    expect(await store.resolve('proj', item.id)).toBeNull()
    expect(await store.list('proj')).toEqual([item])
    await store.remove('proj', item.id)
    expect(await store.readImage('proj', item.id)).toBeNull()
    expect(await readdir(join(dir, 'attachments'))).toBeTruthy()
  })
  it('attaches a picture by path (this computer), a WebP and a JPEG too', async () => {
    const { store, dir } = await setup()
    for (const [name, data] of [['a.webp', fakeWebp(50, 40)], ['b.jpg', fakeJpeg(50, 40)], ['c.png', fakePng(50, 40)]] as const) {
      writeFileSync(join(dir, name), data)
      const item = await store.attachPath('proj', join(dir, name))
      expect(item.kind).toBe('image')
      expect([item.width, item.height]).toEqual([50, 40])
    }
    expect((await store.list('proj')).length).toBe(3)
  })
  it('keeps a screenshot as a screenshot, apart from pictures the owner attached', async () => {
    const { store } = await setup()
    const shot = await store.addScreenshot('proj', { bytes: fakePng(40, 30), mime: 'image/png', ext: 'png', width: 40, height: 30 }, 'Screenshot of x')
    expect(shot.kind).toBe('screenshot')
    expect((await store.readImage('proj', shot.id))?.data.length).toBeGreaterThan(0)
  })
})

describe('what the model is sent', () => {
  const owner = (id: string, name = 'a.png'): WireMessage => ({ role: 'user', content: [{ type: 'text', text: 'Look' }, { type: 'image', attachment: id, name }], task: 't' })
  const shot = (id: string): WireMessage => ({ role: 'user', synthetic: 'screenshot', content: [{ type: 'text', text: '[shot]' }, { type: 'image', attachment: id, name: 's' }] })

  it('turns a marker into an image_url data URL read from the store, and flattens a message without pictures', async () => {
    const sent = await toSentMessages([owner('aaaa'), { role: 'assistant', content: 'ok' }], async () => ({ data: Buffer.from('PX'), mime: 'image/png' }))
    expect(sent[0].content).toEqual([{ type: 'text', text: 'Look' }, { type: 'image_url', image_url: { url: `data:image/png;base64,${Buffer.from('PX').toString('base64')}` } }])
    expect(sent[1].content).toBe('ok')
    const missing = await toSentMessages([owner('aaaa')], async () => null)
    expect(typeof missing[0].content).toBe('string')
    expect(missing[0].content).toContain('no longer available')
    expect(JSON.stringify(sent)).not.toContain('"attachment"')
  })
  it('sends the owner pictures of this task, and only the newest screenshot; the rest is text', () => {
    const messages: WireMessage[] = [owner('old1', 'old.png'), { role: 'assistant', content: 'x' }, owner('now1', 'now.png'), shot('s1'), { role: 'tool', tool_call_id: 'c', content: 'r' }, shot('s2')]
    const view = selectImages(messages, 2, true)
    expect(imageIds(view)).toEqual(['now1', 's2'])
    expect(contentText(view[0].content)).toContain(imagePlaceholder('old.png'))
    expect(contentText(view[3].content)).toContain('no longer shown')
    // the history itself is untouched
    expect(imageIds(messages)).toEqual(['old1', 'now1', 's1', 's2'])
  })
  it('sends only the last picture of a step that took several screenshots', () => {
    const several: WireMessage = {
      role: 'user',
      synthetic: 'screenshot',
      content: [{ type: 'text', text: '[shots]' }, { type: 'image', attachment: 'x1', name: 'a' }, { type: 'image', attachment: 'x2', name: 'b' }, { type: 'image', attachment: 'x3', name: 'c' }]
    }
    const view = selectImages([owner('a1'), shot('s1'), several], 0, true)
    expect(imageIds(view)).toEqual(['a1', 'x3'])
    expect(contentText(view[2].content).match(/no longer shown/g)).toHaveLength(2)
  })
  it('sends no picture at all to a model that cannot see them', () => {
    const view = selectImages([owner('a1'), shot('s1')], 0, false)
    expect(imageIds(view)).toEqual([])
    expect(contentText(view[0].content)).toContain('no longer shown')
  })
  it('counts a sent picture as 1,000 tokens', () => {
    expect(contentTokens([{ type: 'text', text: 'x'.repeat(32) }, { type: 'image', attachment: 'a' }])).toBe(10 + IMAGE_TOKENS)
    expect(messageTokens(owner('a'))).toBeGreaterThan(IMAGE_TOKENS)
  })
  it('merges consecutive user messages without losing pictures, and strips the synthetic mark', () => {
    const out = forModel([owner('a1'), shot('s1')])
    expect(out).toHaveLength(1)
    expect(imageIds(out)).toEqual(['a1', 's1'])
    expect(out[0].synthetic).toBeUndefined()
  })
  it('summaries and notes use placeholders, never bytes', () => {
    const messages: WireMessage[] = [owner('a1'), shot('s1'), { role: 'assistant', content: 'Done' }]
    expect(transcript(messages, 5000)).toContain('SCREENSHOT')
    expect(mechanicalSummary(messages)).not.toContain('"attachment"')
    expect(appendText(owner('a1').content, 'note')).toHaveLength(3)
    expect(attachedLabelOf([{ kind: 'image' }, { kind: 'image' }, {}] as never)).toBe('Attached 1 PDF and 2 images')
  })
})
