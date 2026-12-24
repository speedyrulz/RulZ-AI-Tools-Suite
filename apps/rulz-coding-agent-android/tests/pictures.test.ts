// Pictures from the phone: what a file is, what is refused and in which words, and above all that a picture's own bytes
// (which can say where it was made) never leave the phone. Drawing itself needs a browser and is not tested here.
import { describe, expect, it } from 'vitest'
import { createPdfStore, MAX_PICTURE_FILE_BYTES, nameList, refusalOf, refusalSentences, TOO_OLD_FOR_PICTURES, uploadError, type PdfDeps, type PdfSource } from '../src/lib/pdfUpload'
import { fileKind, fitInside, HEAD_BYTES, keepPng, liesOnItsSide, MAX_PNG_BYTES, pictureSize, sendName, ShrinkError, type SmallPicture } from '../src/lib/pictureShrink'
import { onlyPictures, parseShared, waitingFor, type SharedPdf } from '../src/lib/share'
import { MAX_IMAGE_INPUT_BYTES, MAX_PDF_ATTACH_BYTES } from '../src/shared/pdf'

const text = (s: string): number[] => [...s].map((c) => c.charCodeAt(0))
const bytes = (...parts: (string | number[])[]): Uint8Array => Uint8Array.from(parts.flatMap((p) => (typeof p === 'string' ? text(p) : p)))
const box = (main: string, ...others: string[]): Uint8Array => bytes([0, 0, 0, 16 + others.length * 4], 'ftyp', main, [0, 0, 0, 0], ...others, [0, 0, 0, 8], 'mdat')
const PNG = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
/** A photo's bytes: a place in it, which must never be sent. */
const JPEG = bytes([0xff, 0xd8, 0xff, 0xe1], 'Exif GPS 52.37 4.89 '.repeat(200))
const SMALL = bytes([0xff, 0xd8, 0xff, 0xe0], 'small and new')
const PDF = bytes('%PDF-1.7 a document')

describe('what a file is', () => {
  it('goes by the first bytes', () => {
    expect(fileKind(PDF)).toBe('pdf')
    expect(fileKind(bytes(PNG))).toBe('png')
    expect(fileKind(JPEG)).toBe('jpeg')
    expect(fileKind(bytes('RIFF', [1, 2, 3, 4], 'WEBPVP8 '))).toBe('webp')
    expect(fileKind(bytes('RIFF', [1, 2, 3, 4], 'WAVEfmt '))).toBe('other')
    expect(fileKind(bytes('GIF89a'))).toBe('gif')
    expect(fileKind(bytes('hello'))).toBe('other')
    expect(fileKind(new Uint8Array(0))).toBe('other')
  })
  it.each(['heic', 'heix', 'hevc', 'mif1', 'msf1'])('knows HEIC by its brand %s', (brand) => expect(fileKind(box(brand))).toBe('heic'))
  it('tells AVIF and video from HEIC', () => {
    expect(fileKind(box('avif', 'mif1'))).toBe('avif')
    expect(fileKind(box('mif1', 'miaf', 'avif'))).toBe('avif')
    expect(fileKind(box('isom', 'mp42'))).toBe('other')
  })
  it('accepts a PDF with a little before its header, but never a picture that has one inside', () => {
    expect(fileKind(bytes('x'.repeat(1000), '%PDF-1.4'))).toBe('pdf')
    expect(fileKind(bytes('x'.repeat(1100), '%PDF-1.4'))).toBe('other')
    expect(HEAD_BYTES).toBeGreaterThan(1024 + 5)
    expect(fileKind(bytes([0xff, 0xd8, 0xff, 0xe1], '%PDF-1.4'))).toBe('jpeg')
    expect(fileKind(bytes([...box('heic')].slice(), '%PDF-1.4'))).toBe('heic')
  })
})

describe('the size and turn a picture says it has', () => {
  const sof = (w: number, h: number): number[] => [0xff, 0xc0, 0, 17, 8, h >> 8, h & 255, w >> 8, w & 255, 3]
  it('reads PNG, WebP and JPEG', () => {
    expect(pictureSize(bytes(PNG, [0, 0, 0, 13], 'IHDR', [0, 0, 5, 160, 0, 0, 12, 48]), 'png')).toEqual({ width: 1440, height: 3120 })
    expect(pictureSize(bytes('RIFF', [0, 0, 0, 0], 'WEBPVP8X', [10, 0, 0, 0, 0, 0, 0, 0, 143, 1, 0, 43, 1, 0]), 'webp')).toEqual({ width: 400, height: 300 })
    expect(pictureSize(bytes([0xff, 0xd8], sof(4032, 3024)), 'jpeg')).toEqual({ width: 4032, height: 3024 })
  })
  it('skips the preview inside the photo data, and gives nothing for a cut-off header', () => {
    const preview = [0xff, 0xd8, ...sof(160, 120)]
    expect(pictureSize(bytes([0xff, 0xd8, 0xff, 0xe1, 0, preview.length + 2], preview, sof(4000, 3000)), 'jpeg')).toEqual({ width: 4000, height: 3000 })
    expect(pictureSize(bytes([0xff, 0xd8, 0xff, 0xe1, 200, 0, 1, 2, 3]), 'jpeg')).toBeNull()
    expect(pictureSize(bytes(PNG, [0, 0]), 'png')).toBeNull()
  })
  it('knows a photo on its side, in both byte orders', () => {
    const exif = (turn: number, little: boolean): Uint8Array => {
      const n = (v: number): number[] => (little ? [v, 0] : [0, v])
      const tiff = [...(little ? text('II') : text('MM')), ...n(42), ...(little ? [8, 0, 0, 0] : [0, 0, 0, 8]), ...n(1), ...(little ? [0x12, 1] : [1, 0x12]), ...n(3), ...(little ? [1, 0, 0, 0] : [0, 0, 0, 1]), ...n(turn), 0, 0]
      return bytes([0xff, 0xd8, 0xff, 0xe1, 0, tiff.length + 8], 'Exif', [0, 0], tiff, sof(40, 30))
    }
    for (const little of [true, false]) expect([1, 3, 6, 8].map((t) => liesOnItsSide(exif(t, little)))).toEqual([false, false, true, true])
    expect(liesOnItsSide(bytes([0xff, 0xd8], sof(40, 30)))).toBe(false)
  })
  it('fits inside the longest side and never makes a picture bigger', () => {
    expect(fitInside(3024, 4032, 1536)).toEqual({ width: 1152, height: 1536 })
    expect(fitInside(3, 20000, 1536)).toEqual({ width: 1, height: 1536 })
    expect(fitInside(7, 5, 1536)).toEqual({ width: 7, height: 5 })
  })
  it('keeps a PNG unless a JPEG is much smaller or it is too big', () => {
    expect(keepPng(300_000, 200_000)).toBe(true)
    expect(keepPng(900_000, 200_000)).toBe(false)
    expect(keepPng(MAX_PNG_BYTES + 1, MAX_PNG_BYTES)).toBe(false)
  })
})

describe('the name that is sent', () => {
  it('ends in what the file is', () => {
    expect(sendName('IMG_1.JPG', 'jpg')).toBe('IMG_1.JPG')
    expect(sendName('scan.jpeg', 'jpg')).toBe('scan.jpeg')
    expect(sendName('photo.pdf', 'jpg')).toBe('photo.jpg')
    expect(sendName('photo.jpg.pdf', 'jpg')).toBe('photo.jpg')
    expect(sendName('shot.webp', 'png')).toBe('shot.png')
    expect(sendName('bill.jpg', 'pdf')).toBe('bill.pdf')
    expect(sendName('v1.2 notes', 'pdf')).toBe('v1.2 notes.pdf')
    expect(sendName('.png', 'jpg')).toBe('picture.jpg')
    expect(sendName('12345', 'png')).toBe('12345.png')
  })
})

describe('what is refused, and in which words', () => {
  const none = { pdfs: 0, pictures: 0 }
  it('counts pictures and PDFs apart, each with its own size', () => {
    expect(refusalOf({ size: 1, kind: 'png' }, { pdfs: 10, pictures: 3 }, true)).toBeNull()
    expect(refusalOf({ size: 1, kind: 'png' }, { pdfs: 0, pictures: 4 }, true)).toBe('manyPictures')
    expect(refusalOf({ size: 1, kind: 'pdf' }, { pdfs: 9, pictures: 4 }, true)).toBeNull()
    expect(refusalOf({ size: 1, kind: 'pdf' }, { pdfs: 10, pictures: 0 }, true)).toBe('manyPdfs')
    expect(refusalOf({ size: MAX_PICTURE_FILE_BYTES, kind: 'jpeg' }, none, true)).toBeNull()
    expect(refusalOf({ size: MAX_PICTURE_FILE_BYTES + 1, kind: 'jpeg' }, none, true)).toBe('bigPicture')
    expect(refusalOf({ size: MAX_PDF_ATTACH_BYTES, kind: 'pdf' }, none, true)).toBeNull()
  })
  it('refuses pictures for an older computer, but not when it is not known', () => {
    expect(refusalOf({ size: 1, kind: 'jpeg' }, none, false)).toBe('oldForPictures')
    expect(refusalOf({ size: 1, kind: 'jpeg' }, none, null)).toBeNull()
    expect(refusalOf({ size: 1, kind: 'heic' }, none, false)).toBe('notPdf')
    expect(refusalOf({ size: 1, kind: 'pdf' }, none, false)).toBeNull()
  })
  it('says each reason once, with the names', () => {
    expect(nameList(['a', 'b', 'c'])).toBe('a, b and c')
    expect(nameList(['a', 'b', 'c', 'd', 'e'])).toBe('a, b and 3 more')
    expect(
      refusalSentences([
        { name: 'a.heic', why: 'heic' },
        { name: 'b.gif', why: 'gif' },
        { name: 'c.mp4', why: 'other' },
        { name: 'd.mp4', why: 'other' },
        { name: 'e.jpg', why: 'bigPicture' },
        { name: 'f.avif', why: 'avif' },
        { name: 'g.jpg', why: 'manyPictures' },
        { name: 'h.jpg', why: 'oldForPictures' },
        { name: 'i.jpg', why: 'oldForPictures' }
      ])
    ).toEqual([
      "a.heic is a HEIC photo, which can't be sent. Save a copy as JPEG, or send a screenshot of it.",
      "b.gif is a GIF, which can't be sent. Pictures can be PNG, JPEG or WebP.",
      'c.mp4 and d.mp4 are not PDFs or pictures (PNG, JPEG or WebP).',
      'e.jpg is bigger than 30 MB.',
      "f.avif is an AVIF picture, which can't be sent. Save a copy as JPEG, or send a screenshot of it.",
      'A message can have at most 4 pictures, so g.jpg was left out.',
      TOO_OLD_FOR_PICTURES
    ])
  })
  it('calls a picture a picture when its upload fails', () => {
    expect(uploadError(new Error('Lost the connection to pc.'), 'image').text).toBe('The connection to your computer dropped, so this picture did not go through.')
    expect(uploadError(new Error('Lost the connection to pc.')).text).toBe('The connection to your computer dropped, so this PDF did not go through.')
    expect(uploadError(new Error(''), 'image').text).toBe('This picture could not be sent.')
  })
})

const scope = { computer: 'pc', project: 'P' }
const settle = (ms = 15): Promise<void> => new Promise((r) => setTimeout(r, ms))
/** A computer and a phone that write down what happens; `sent` is every byte that left. */
function setup(over: Partial<PdfDeps> = {}) {
  const log: string[] = []
  const sent: Record<string, Buffer> = {}
  const said: string[] = []
  const released: string[] = []
  const shrunk: Uint8Array[] = []
  let n = 0
  const deps: PdfDeps = {
    begin: async (_p, name, size) => {
      const uploadId = `u${++n}`
      sent[uploadId] = Buffer.alloc(0)
      log.push(`begin ${name} ${size}`)
      return { uploadId, chunkBytes: 7 }
    },
    chunk: async (id, _i, b64) => void (sent[id] = Buffer.concat([sent[id], Buffer.from(b64, 'base64')])),
    end: async (id) => ({ id: id.padEnd(16, '0'), name: 'x', pages: 0, bytes: 1, kind: 'image', width: 2, height: 2 }),
    remove: async () => undefined,
    pictures: () => true,
    shrink: async (b): Promise<SmallPicture> => {
      shrunk.push(b)
      return { bytes: SMALL, ext: 'jpg' }
    },
    onProblem: (t) => void said.push(t),
    ...over
  }
  const store = createPdfStore(deps)
  store.getState().setScope(scope)
  const file = (name: string, data: Uint8Array, more: Partial<PdfSource> = {}): PdfSource => ({ name, size: data.length, slice: async (s, e) => data.slice(s, e), release: () => void released.push(name), ...more })
  const all = (): Buffer => Buffer.concat(Object.values(sent))
  return { store, s: () => store.getState(), log, sent, said, released, shrunk, file, all }
}

describe('a picture on its way', () => {
  it('is made small first, and only that goes: its size, its name and its bytes', async () => {
    const t = setup()
    t.s().add([t.file('IMG_1.jpg', JPEG)])
    expect(t.s().chips).toMatchObject([{ name: 'IMG_1.jpg', state: 'queued' }])
    expect(t.s().blocked()).toBe(true)
    await settle()
    expect(t.log).toEqual([`begin IMG_1.jpg ${SMALL.length}`])
    expect(t.sent.u1.equals(Buffer.from(SMALL))).toBe(true)
    expect(Buffer.from(t.shrunk[0]).equals(Buffer.from(JPEG))).toBe(true)
    expect(t.s().chips).toMatchObject([{ state: 'ready', kind: 'image', bytes: SMALL.length }])
    expect(t.released).toEqual(['IMG_1.jpg'])
  })
  it('is found under any name, also as a PDF, and a PDF under the name of a picture', async () => {
    const t = setup()
    t.s().add([t.file('holiday.pdf', JPEG, { type: 'application/pdf' }), t.file('bill.jpg', PDF, { type: 'image/jpeg' })])
    await settle()
    expect(t.log).toEqual([`begin holiday.jpg ${SMALL.length}`, `begin bill.pdf ${PDF.length}`])
    expect(t.all().includes('GPS')).toBe(false)
    expect(t.s().chips.map((c) => c.kind)).toEqual(['image', 'pdf'])
  })
  it('shows that it is being prepared, without a size until that is known', async () => {
    let go = (): void => undefined
    const t = setup({ shrink: () => new Promise((r) => (go = () => r({ bytes: SMALL, ext: 'png' }))) })
    t.s().add([t.file('a.webp', JPEG)])
    await settle()
    expect(t.s().chips).toMatchObject([{ state: 'preparing', bytes: 0, name: 'a.webp' }])
    expect([t.s().busy(), t.s().ids()]).toEqual([true, []])
    expect(t.log).toEqual([])
    go()
    await settle()
    expect(t.s().chips).toMatchObject([{ state: 'ready', bytes: SMALL.length, name: 'a.png' }])
  })
  it('is never sent as it was when it can not be made small', async () => {
    let broken = true
    const t = setup({
      shrink: async () => {
        if (broken) throw new ShrinkError('This picture could not be opened.', true)
        return { bytes: SMALL, ext: 'jpg' }
      }
    })
    t.s().add([t.file('a.jpg', JPEG)])
    await settle()
    expect(t.s().chips).toMatchObject([{ state: 'error', error: 'This picture could not be opened.', final: false }])
    expect([t.log, t.released]).toEqual([[], []])
    t.s().retry(t.s().chips[0].key)
    await settle()
    expect([t.s().chips[0].state, t.log]).toEqual(['error', []])
    broken = false
    t.s().retry(t.s().chips[0].key)
    await settle()
    expect(t.s().chips[0].state).toBe('ready')
    expect(t.all().equals(Buffer.from(SMALL))).toBe(true)
  })
  it('is let go of, with nothing to try again, when trying again can not help', async () => {
    const t = setup({ shrink: async () => Promise.reject(new ShrinkError('This picture is too big (20000 × 9000 pixels).', false)) })
    t.s().add([t.file('a.jpg', JPEG)])
    await settle()
    expect(t.s().chips).toMatchObject([{ state: 'error', final: true }])
    expect(t.released).toEqual(['a.jpg'])
    t.s().retry(t.s().chips[0].key)
    expect(t.s().chips[0].state).toBe('error')
  })
  it('is not sent when there is nothing to make it small with, or that gives too much', async () => {
    for (const shrink of [undefined, async (): Promise<SmallPicture> => ({ bytes: new Uint8Array(MAX_IMAGE_INPUT_BYTES + 1), ext: 'png' })]) {
      const t = setup({ shrink })
      t.s().add([t.file('a.jpg', JPEG)])
      await settle()
      expect(t.s().chips).toMatchObject([{ state: 'error', final: true }])
      expect(t.log).toEqual([])
    }
  })
  it('is not made small twice when only the upload failed', async () => {
    let fail = true
    const t = setup({ end: async () => (fail ? Promise.reject(new Error('Lost the connection to pc.')) : { id: 'a'.repeat(16), name: 'x', pages: 0, bytes: 1, kind: 'image' }) })
    t.s().add([t.file('a.jpg', JPEG)])
    await settle()
    expect(t.s().chips).toMatchObject([{ state: 'error', bytes: SMALL.length }])
    expect(t.released).toEqual(['a.jpg'])
    fail = false
    t.s().retry(t.s().chips[0].key)
    await settle()
    expect(t.s().chips[0].state).toBe('ready')
    expect(t.shrunk.length).toBe(1)
    expect(t.released).toEqual(['a.jpg'])
  })
  it('opens one at a time, also when the project changes while one is open', async () => {
    let open = 0
    let most = 0
    const t = setup({
      shrink: async () => {
        most = Math.max(most, ++open)
        await settle(10)
        open--
        return { bytes: SMALL, ext: 'jpg' }
      }
    })
    t.s().add([t.file('a.jpg', JPEG), t.file('b.jpg', JPEG), t.file('c.jpg', JPEG)])
    await settle(5)
    t.s().setScope({ computer: 'pc', project: 'Q' })
    t.s().add([t.file('d.jpg', JPEG)])
    await settle(60)
    expect(most).toBe(1)
    expect(t.log).toEqual([`begin d.jpg ${SMALL.length}`])
    expect(t.released.sort()).toEqual(['a.jpg', 'b.jpg', 'c.jpg', 'd.jpg'])
  })
  it('goes away when removed while it is prepared, and the next one still goes', async () => {
    let go = (): void => undefined
    let first = true
    const t = setup({
      shrink: async () => {
        if (first) await new Promise<void>((r) => (go = r))
        first = false
        return { bytes: SMALL, ext: 'jpg' }
      }
    })
    t.s().add([t.file('a.jpg', JPEG), t.file('b.jpg', JPEG)])
    await settle()
    await t.s().remove(t.s().chips[0].key)
    expect(t.released).toEqual(['a.jpg'])
    go()
    await settle()
    expect(t.log).toEqual([`begin b.jpg ${SMALL.length}`])
    expect(t.s().chips.map((c) => c.name)).toEqual(['b.jpg'])
  })
})

describe('files that can not go', () => {
  it('leaves out the fifth picture but not a PDF after it, lets go of what it does not take, and says it once', async () => {
    const t = setup()
    t.s().add([...Array.from({ length: 6 }, (_, i) => t.file(`p${i}.jpg`, JPEG)), t.file('a.pdf', PDF), t.file('x.gif', bytes('GIF89a')), t.file('y.heic', box('heic'))])
    await settle(30)
    expect(t.s().chips.map((c) => c.name)).toEqual(['p0.jpg', 'p1.jpg', 'p2.jpg', 'p3.jpg', 'a.pdf'])
    expect(t.said).toEqual([
      'A message can have at most 4 pictures, so p4.jpg and p5.jpg were left out.',
      "x.gif is a GIF, which can't be sent. Pictures can be PNG, JPEG or WebP.",
      "y.heic is a HEIC photo, which can't be sent. Save a copy as JPEG, or send a screenshot of it."
    ])
    expect(t.released.length).toBe(9)
    // Later ones count what is there.
    t.s().add([t.file('late.jpg', JPEG)])
    await settle()
    expect(t.said.at(-1)).toMatch(/so late\.jpg was left out/)
  })
  it('does not keep a refusal back while another file is slow to open', async () => {
    const t = setup()
    t.s().add([t.file('x.gif', bytes('GIF89a')), t.file('cloud.pdf', PDF, { slice: () => new Promise(() => undefined) })])
    await settle(500)
    expect(t.said).toEqual(["x.gif is a GIF, which can't be sent. Pictures can be PNG, JPEG or WebP."])
  })
  it('lets go of everything when there is no project, the computer is too old, or another project opens', async () => {
    const t = setup()
    t.s().setScope(null)
    t.s().add([t.file('a.jpg', JPEG)])
    expect(t.released).toEqual(['a.jpg'])
    t.s().setScope(scope)
    t.s().markOlder()
    t.s().add([t.file('b.jpg', JPEG)])
    expect(t.released).toEqual(['a.jpg', 'b.jpg'])
    t.store.setState({ older: false })
    t.s().add([t.file('c.jpg', JPEG)])
    t.s().setScope({ computer: 'pc2', project: 'P' })
    expect(t.released).toEqual(['a.jpg', 'b.jpg', 'c.jpg'])
    await settle()
    expect(t.log).toEqual([])
  })
  it('keeps a file it could not read, with the reason, so it can be tried again', async () => {
    let ok = false
    const t = setup()
    t.s().add([t.file('a.jpg', JPEG, { slice: async (s, e) => (ok ? JPEG.slice(s, e) : Promise.reject(new Error('a.jpg could not be read from this phone.'))) })])
    await settle()
    expect(t.s().chips).toMatchObject([{ state: 'error', error: 'a.jpg could not be read from this phone.' }])
    ok = true
    t.s().retry(t.s().chips[0].key)
    await settle()
    expect(t.s().chips[0].state).toBe('ready')
    expect(t.all().equals(Buffer.from(SMALL))).toBe(true)
  })
})

describe('an older computer', () => {
  it('gets PDFs only: a picture is refused with one sentence, whatever it is called', async () => {
    const t = setup({ pictures: () => false })
    t.s().add([t.file('a.jpg', JPEG), t.file('b.pdf', JPEG), t.file('c.pdf', PDF)])
    await settle()
    expect(t.said).toEqual([TOO_OLD_FOR_PICTURES])
    expect(t.log).toEqual([`begin c.pdf ${PDF.length}`])
    expect(t.shrunk).toEqual([])
    expect(t.released.sort()).toEqual(['a.jpg', 'b.pdf', 'c.pdf'])
  })
  it('found out only when it connects: the pictures go, told once, and nothing was sent', async () => {
    let known: boolean | null = null
    const t = setup({ pictures: () => known, begin: async () => Promise.reject(new Error('Not connected to pc.')) })
    t.s().add([t.file('a.jpg', JPEG), t.file('b.jpg', JPEG)])
    await settle()
    expect(t.s().chips.map((c) => c.state)).toEqual(['error', 'error'])
    known = false
    t.s().retry(t.s().chips[0].key)
    await settle()
    expect(t.s().chips).toEqual([])
    expect(t.said).toEqual([TOO_OLD_FOR_PICTURES])
  })
})

describe('the words for what is shared', () => {
  const f = (type?: string): SharedPdf => ({ id: 'x', name: 'x', size: 1, type })
  const word = (...types: (string | undefined)[]): string | null => waitingFor({ kind: 'pdfs', files: types.map(f) }, { connected: true, hasProject: false, busy: false })
  it('names pictures, PDFs and a mix', () => {
    expect(word('image/jpeg')).toBe('Open a project to add the shared picture.')
    expect(word('image/heic', 'image/png')).toBe('Open a project to add the shared pictures.')
    expect(word('application/pdf')).toBe('Open a project to add the shared PDF.')
    expect(word('application/pdf', 'image/png')).toBe('Open a project to add the shared files.')
    expect(word(undefined)).toBe('Open a project to add the shared file.')
    expect(word('video/mp4', 'video/mp4')).toBe('Open a project to add the shared files.')
  })
  it('waits for a running task with pictures too', () => {
    expect(waitingFor({ kind: 'pdfs', files: [f('image/png')] }, { connected: true, hasProject: true, busy: true })).toBe('Waiting for the current task to finish before adding the shared picture.')
  })
  it('gives a picture without a name one', () => {
    expect(parseShared({ kind: 'pdfs', files: [{ id: 's1', size: 3, type: 'image/png' }] })).toMatchObject({ files: [{ name: 'shared picture', type: 'image/png' }] })
    expect([onlyPictures([f('image/png')]), onlyPictures([f('image/png'), f('application/pdf')])]).toEqual([true, false])
  })
})
