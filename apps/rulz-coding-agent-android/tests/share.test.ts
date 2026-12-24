import { describe, expect, it } from 'vitest'
import { MAX_PDF_ATTACH_BYTES, MAX_PDFS_PER_MESSAGE } from '../src/shared/pdf'
import { base64Of, createPdfStore, type PdfDeps } from '../src/lib/pdfUpload'
import { bytesOfBase64, mergeSharedText, parseShared, readableShared, sharedSource, waitingFor, type SharedPdf } from '../src/lib/share'

const pdf = (name: string, size: number, id = name): SharedPdf => ({ id, name, size, type: 'application/pdf' })
const data = (n: number): Uint8Array => Uint8Array.from({ length: n }, (_, i) => (i < 5 ? '%PDF-'.charCodeAt(i) : (i * 13 + 5) & 255))

/** A fake native reader over `bytes`, honouring the 1 MB cap native puts on one call. */
function reader(bytes: Uint8Array) {
  const calls: { offset: number; length: number }[] = []
  const read = async (offset: number, length: number): Promise<{ data: string; bytes: number }> => {
    calls.push({ offset, length })
    const part = bytes.slice(offset, Math.min(offset + Math.min(length, 1024 * 1024), bytes.length))
    return { data: base64Of(part), bytes: part.length }
  }
  return { read, calls }
}

describe('parseShared', () => {
  it('takes text and trims it', () => {
    expect(parseShared({ kind: 'text', text: '  https://example.com/a  ' })).toEqual({ kind: 'text', text: 'https://example.com/a' })
  })
  it('drops empty text and unknown kinds', () => {
    expect(parseShared({ kind: 'text', text: '   ' })).toBeNull()
    expect(parseShared({ kind: 'image', files: [] })).toBeNull()
    expect(parseShared(null)).toBeNull()
    expect(parseShared('x')).toBeNull()
  })
  it('keeps PDFs with an id and fills in a missing name', () => {
    expect(parseShared({ kind: 'pdfs', files: [{ id: 's1', name: 'a.pdf', size: 10, type: 'application/pdf' }, { id: 's2', size: 'x' }, { name: 'no id' }] })).toEqual({
      kind: 'pdfs',
      files: [
        { id: 's1', name: 'a.pdf', size: 10, type: 'application/pdf' },
        { id: 's2', name: 'shared.pdf', size: 0, type: undefined }
      ]
    })
    expect(parseShared({ kind: 'pdfs', files: [] })).toBeNull()
  })
})

describe('mergeSharedText', () => {
  it('fills an empty box', () => {
    expect(mergeSharedText('', ' https://x.test ')).toBe('https://x.test')
    expect(mergeSharedText('  \n', 'hello')).toBe('hello')
  })
  it('adds on a new line after what is typed, without piling up blank lines', () => {
    expect(mergeSharedText('Read this', 'https://x.test')).toBe('Read this\nhttps://x.test')
    expect(mergeSharedText('Read this\n\n', 'https://x.test')).toBe('Read this\nhttps://x.test')
  })
  it('leaves the draft alone when there is nothing to add', () => {
    expect(mergeSharedText('keep', '  ')).toBe('keep')
  })
})

describe('shared PDFs against the limits', () => {
  /** Adds them as the app does; what is taken (by name) and what is said, at once and after a look at the files. */
  async function add(files: SharedPdf[], have = 0): Promise<{ accepted: string[]; problems: string[] }> {
    const problems: string[] = []
    const store = createPdfStore({
      begin: async () => ({ uploadId: 'u', chunkBytes: 1024 }),
      chunk: () => new Promise(() => undefined),
      end: async () => ({ id: 'a'.repeat(16), name: 'x.pdf', pages: 1, bytes: 1 }),
      remove: async () => undefined,
      onProblem: (t) => void problems.push(t)
    })
    store.getState().setScope({ computer: 'c', project: 'p' })
    const { read } = reader(data(4096))
    const all = [...Array.from({ length: have }, (_, i) => pdf(`had${i}.pdf`, 10)), ...files]
    const { readable, problems: unreadable } = readableShared(all)
    const atOnce = store.getState().add(readable.map((f) => sharedSource(f, read)))
    await new Promise((r) => setTimeout(r, 20))
    const names = store.getState().chips.map((c) => c.name)
    return { accepted: names.filter((n) => !n.startsWith('had')), problems: [...unreadable, ...atOnce, ...problems] }
  }
  it('accepts PDFs within the limits', async () => {
    expect(await add([pdf('a.pdf', 1000), pdf('b.pdf', MAX_PDF_ATTACH_BYTES)])).toEqual({ accepted: ['a.pdf', 'b.pdf'], problems: [] })
  })
  it('refuses a PDF over 50 MB and an empty one, with the picker sentences', async () => {
    const r = await add([pdf('big.pdf', MAX_PDF_ATTACH_BYTES + 1), pdf('empty.pdf', 0), pdf('ok.pdf', 5)])
    expect(r).toEqual({ accepted: ['ok.pdf'], problems: ['empty.pdf is empty.', 'big.pdf is bigger than 50 MB.'] })
  })
  it('counts PDFs already on the message against the limit of 10', async () => {
    const r = await add(Array.from({ length: 4 }, (_, i) => pdf(`f${i}.pdf`, 10)), MAX_PDFS_PER_MESSAGE - 2)
    expect(r).toEqual({ accepted: ['f0.pdf', 'f1.pdf'], problems: [`A message can have at most ${MAX_PDFS_PER_MESSAGE} PDFs, so f2.pdf and f3.pdf were left out.`] })
  })
})

describe('sharedSource', () => {
  it('reads a range in pieces of at most 512 KB and joins them in order', async () => {
    const bytes = data(2_000_000)
    const { read, calls } = reader(bytes)
    const src = sharedSource(pdf('a.pdf', bytes.length), read)
    const got = await src.slice(100_000, 1_900_000)
    expect(got.length).toBe(1_800_000)
    expect(Buffer.from(got).equals(Buffer.from(bytes.subarray(100_000, 1_900_000)))).toBe(true)
    expect(Math.max(...calls.map((c) => c.length))).toBeLessThanOrEqual(512 * 1024)
    expect(calls.map((c) => c.offset)).toEqual(calls.map((_, i) => 100_000 + i * 512 * 1024))
  })
  it('never asks for more than a piece however long the slice, so a 50 MB file goes in about 100 calls', async () => {
    const size = MAX_PDF_ATTACH_BYTES
    const calls: number[] = []
    const src = sharedSource(pdf('big.pdf', size), async (_offset, length) => {
      calls.push(length)
      return { data: base64Of(new Uint8Array(length)), bytes: length }
    })
    // The computer's chunk size is its own: slice it the way the upload does.
    for (let at = 0; at < size; at += 1024 * 1024) await src.slice(at, Math.min(size, at + 1024 * 1024))
    expect(calls.length).toBe(100)
    expect(Math.max(...calls)).toBe(512 * 1024)
  })
  it('fails when the phone cannot read the file any more', async () => {
    const src = sharedSource(pdf('gone.pdf', 100), async () => ({ data: '', bytes: 0 }))
    await expect(src.slice(0, 100)).rejects.toThrow(/could not be read/)
  })
  it('is a PDF source that goes through the normal upload with the same bytes', async () => {
    const bytes = data(1_300_000)
    const { read } = reader(bytes)
    const sent: string[] = []
    const deps: PdfDeps = {
      begin: async () => ({ uploadId: 'u1', chunkBytes: 400_000 }),
      chunk: async (_id, index, base64) => void (sent[index] = base64),
      end: async () => ({ id: 'a'.repeat(16), name: 'a.pdf', pages: 2, bytes: bytes.length }),
      remove: async () => undefined
    }
    const store = createPdfStore(deps)
    store.getState().setScope({ computer: 'c', project: 'p' })
    expect(store.getState().add([sharedSource(pdf('a.pdf', bytes.length), read)])).toEqual([])
    for (let i = 0; i < 50 && store.getState().busy(); i++) await new Promise((r) => setTimeout(r, 5))
    expect(store.getState().chips[0].state).toBe('ready')
    expect(sent.length).toBe(4)
    expect(Buffer.concat(sent.map((c) => Buffer.from(bytesOfBase64(c)))).equals(Buffer.from(bytes))).toBe(true)
  })
})

describe('waitingFor', () => {
  const link = { kind: 'text' as const, text: 'https://example.com/page' }
  it('says what it waits for, in order: connection, project, task', () => {
    expect(waitingFor(link, { connected: false, hasProject: false, busy: false })).toBe('Connect to your computer to add the shared link.')
    expect(waitingFor(link, { connected: true, hasProject: false, busy: false })).toBe('Open a project to add the shared link.')
    expect(waitingFor({ kind: 'text', text: 'some words' }, { connected: true, hasProject: false, busy: false })).toBe('Open a project to add the shared text.')
    expect(waitingFor({ kind: 'pdfs', files: [pdf('a.pdf', 1)] }, { connected: true, hasProject: true, busy: true })).toBe('Waiting for the current task to finish before adding the shared PDF.')
  })
  it('asks for a computer first when none is paired or chosen', () => {
    expect(waitingFor(link, { connected: false, hasProject: false, busy: false, hasComputer: false })).toBe('Add a computer to use the shared link.')
    expect(waitingFor({ kind: 'pdfs', files: [pdf('a.pdf', 1), pdf('b.pdf', 1)] }, { connected: false, hasProject: false, busy: false, hasComputer: false })).toBe('Add a computer to use the shared PDFs.')
    expect(waitingFor(link, { connected: false, hasProject: false, busy: false, hasComputer: true })).toBe('Connect to your computer to add the shared link.')
  })
  it('is null when it can be used, and text does not wait for a running task', () => {
    expect(waitingFor(link, { connected: true, hasProject: true, busy: true })).toBeNull()
    expect(waitingFor({ kind: 'pdfs', files: [pdf('a.pdf', 1), pdf('b.pdf', 1)] }, { connected: true, hasProject: true, busy: false })).toBeNull()
  })
})
