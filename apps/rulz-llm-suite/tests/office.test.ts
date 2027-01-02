/// <reference lib="dom" />
// Word, Excel and PowerPoint files attached to chats and indexed in document folders.
import { mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { strToU8, zipSync } from 'fflate'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { isOfficeFile } from '@shared/office'
import { isRagFile, sourceLabel } from '@shared/rag'
import { chunkOffice } from '../src/main/rag/chunk'
import type { Embedder } from '../src/main/rag/embedder'
import { listRagFiles, RagService, watchMatters } from '../src/main/rag/service'
import { readOffice } from '../src/main/pdf/office'
import { PdfWorkerReader } from '../src/main/pdf/reader'
import { MAX_ATTACH_CHARS } from '../src/main/pdf/text'
import { readOfficeAttachment } from '../src/main/pdf/tool'
import { filesToAttachments } from '../src/renderer/src/lib/attachments'
import { InProcessPdfReader } from './helpers/pdfBuilder'

afterEach(() => vi.unstubAllGlobals())

const zip = (files: Record<string, string>): Buffer => Buffer.from(zipSync(Object.fromEntries(Object.entries(files).map(([name, xml]) => [name, strToU8(xml)]))))
const docx = (...paras: string[]): Buffer =>
  zip({ 'word/document.xml': `<w:document><w:body>${paras.map((p) => `<w:p><w:r><w:t>${p}</w:t></w:r></w:p>`).join('')}</w:body></w:document>` })
const rels = (dir: string, n: number): string => `<Relationships>${Array.from({ length: n }, (_, i) => `<Relationship Id="rId${i + 1}" Target="${dir}/p${i + 1}.xml"/>`).join('')}</Relationships>`
const pptx = (...slides: string[]): Buffer =>
  zip({
    'ppt/presentation.xml': `<p:presentation><p:sldIdLst>${slides.map((_, i) => `<p:sldId id="${256 + i}" r:id="rId${i + 1}"/>`).join('')}</p:sldIdLst></p:presentation>`,
    'ppt/_rels/presentation.xml.rels': rels('slides', slides.length),
    ...Object.fromEntries(slides.map((s, i) => [`ppt/slides/p${i + 1}.xml`, `<p:sld><a:p><a:r><a:t>${s}</a:t></a:r></a:p></p:sld>`]))
  })
const xlsx = (sheets: Record<string, string[]>): Buffer =>
  zip({
    'xl/workbook.xml': `<workbook><sheets>${Object.keys(sheets).map((n, i) => `<sheet name="${n}" r:id="rId${i + 1}"/>`).join('')}</sheets></workbook>`,
    'xl/_rels/workbook.xml.rels': rels('worksheets', Object.keys(sheets).length),
    ...Object.fromEntries(Object.values(sheets).map((rows, i) => [`xl/worksheets/p${i + 1}.xml`, `<worksheet><sheetData>${rows.map((r) => `<row><c t="inlineStr"><is><t>${r}</t></is></c></row>`).join('')}</sheetData></worksheet>`]))
  })
const OLE2 = Uint8Array.from([0xd0, 0xcf, 0x11, 0xe0, 0xa1, 0xb1, 0x1a, 0xe1, 0, 0])

const OPEN = 'application/vnd.openxmlformats-officedocument.'
const TYPES: [string, string][] = [
  ['a.docx', `${OPEN}wordprocessingml.document`],
  ['a.xlsx', `${OPEN}spreadsheetml.sheet`],
  ['a.pptx', `${OPEN}presentationml.presentation`],
  ['a.docm', 'application/vnd.ms-word.document.macroEnabled.12'],
  ['a.xlsm', 'application/vnd.ms-excel.sheet.macroEnabled.12'],
  ['a.PPTM', 'application/vnd.ms-powerpoint.presentation.macroEnabled.12'],
  ['a.doc', 'application/msword'],
  ['a.xls', 'application/vnd.ms-excel'],
  ['a.ppt', 'application/vnd.ms-powerpoint']
]
const fakeFile = (name: string, type: string): File => ({ name, type, size: 3, arrayBuffer: async () => new TextEncoder().encode('a,b').buffer }) as unknown as File

describe('a main part with another name', () => {
  const main = (target: string): string =>
    `<Relationships><Relationship Id="rId9" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="${target}"/></Relationships>`

  it.each(['word/document2.xml', '/word/document2.xml'])('is found through the archive (%s), as Word for the web writes it', (target) => {
    const data = zip({ '_rels/.rels': main(target), 'word/document2.xml': '<w:document><w:body><w:p><w:r><w:t>Hello</w:t></w:r></w:p></w:body></w:document>' })
    expect(readOffice(data)).toEqual({ kind: 'docx', text: 'Hello' })
  })

  it('is found for slides and sheets too, with their own lists', () => {
    const slides = zip({ '_rels/.rels': main('ppt/show.xml'), 'ppt/show.xml': '<p:presentation><p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst></p:presentation>', 'ppt/_rels/show.xml.rels': rels('slides', 1), 'ppt/slides/p1.xml': '<p:sld><a:p><a:r><a:t>Hi</a:t></a:r></a:p></p:sld>' })
    expect(readOffice(slides)).toMatchObject({ kind: 'pptx', text: '[slide 1]\nHi', count: 1 })
    const sheets = zip({
      '_rels/.rels': main('xl/book.xml'),
      'xl/book.xml': '<workbook><sheets><sheet name="A" r:id="rId1"/></sheets></workbook>',
      'xl/_rels/book.xml.rels': '<Relationships><Relationship Id="rId1" Type="x/worksheet" Target="worksheets/s.xml"/><Relationship Id="rId2" Type="x/sharedStrings" Target="strings7.xml"/></Relationships>',
      'xl/strings7.xml': '<sst><si><t>shared</t></si></sst>',
      'xl/worksheets/s.xml': '<worksheet><sheetData><row><c t="s"><v>0</v></c></row></sheetData></worksheet>'
    })
    expect(readOffice(sheets)).toMatchObject({ kind: 'xlsx', text: '[sheet A]\nshared', count: 1 })
  })

  it('is no Office file when the named part is not there or something else', () => {
    for (const target of ['word/gone.xml', '../word/a.xml', 'other/a.xml']) expect(() => readOffice(zip({ '_rels/.rels': main(target), 'other/a.xml': '<a/>' }))).toThrow(/not a Word/)
  })
})

describe('which files are Office files', () => {
  it.each(TYPES)('%s is one, by name, by type alone, and is never read as text', async (name, type) => {
    expect(isOfficeFile({ name, type })).toBe(true)
    expect(isOfficeFile({ name, type: '' })).toBe(true)
    expect(isOfficeFile({ name: 'download', type })).toBe(true)
    const r = await filesToAttachments([fakeFile(name, type)])
    expect(r.attachments).toEqual([])
    expect(r.errors).toHaveLength(1)
  })

  it('a text extension wins over the type: Windows with Excel calls a .csv an Excel file', async () => {
    const type = 'application/vnd.ms-excel'
    expect(isOfficeFile({ name: 'data.csv', type })).toBe(false)
    const r = await filesToAttachments([fakeFile('data.csv', type)])
    expect(r.attachments).toMatchObject([{ kind: 'text', name: 'data.csv', text: 'a,b' }])
  })

  it('does not read other Office types as text', async () => {
    const r = await filesToAttachments([fakeFile('t.dotx', `${OPEN}wordprocessingml.template`)])
    expect(r.attachments).toEqual([])
  })
})

describe('Office attachments', () => {
  const reader = new InProcessPdfReader()
  const text = async (name: string, data: Buffer): Promise<string> => {
    const r = await readOfficeAttachment(name, data, reader)
    if (!r.ok) throw new Error(r.error)
    expect(r.cut).toBe(false)
    return r.text
  }
  const error = async (bytes: unknown): Promise<string> => {
    const r = await readOfficeAttachment('f.docx', bytes, reader)
    expect(r.ok).toBe(false)
    return r.ok ? '' : r.error
  }

  it('starts with a line saying what the file is', async () => {
    expect(await text('/x/a.docx', docx('Hello'))).toBe('a.docx: Word document\n\nHello')
    expect(await text('b.pptx', pptx('One'))).toBe('b.pptx: PowerPoint presentation, 1 slide\n\n[slide 1]\nOne')
    expect(await text('c.xlsx', xlsx({ Costs: ['Bolt'], Other: [] }))).toBe('c.xlsx: Excel workbook, 2 sheets\n\n[sheet Costs]\nBolt\n\n[sheet Other]')
  })

  it('cuts a very long file and says so in the text', async () => {
    const r = await readOfficeAttachment('long.docx', docx(...Array<string>(500).fill('x'.repeat(1000))), reader)
    expect(r.ok).toBe(true)
    if (r.ok) {
      expect(r.cut).toBe(true)
      expect(r.text.length).toBeLessThanOrEqual(MAX_ATTACH_CHARS)
      expect(r.text).toMatch(/so the rest is left out\.\]$/)
    }
  })

  it('refuses what it cannot read, with the reason', async () => {
    expect(await error(docx())).toMatch(/no readable text/)
    expect(await error(pptx('', ''))).toMatch(/no readable text/)
    expect(await error(xlsx({ Empty: [] }))).toMatch(/no readable text/)
    expect(await error(Buffer.from('plain text'))).toMatch(/not a Word, PowerPoint or Excel file/)
    expect(await error(OLE2)).toMatch(/old Word, Excel or PowerPoint file .* password-protected/)
    expect(await error('a string')).toMatch(/could not be read/)
    expect(await error(new Uint8Array(50 * 1024 * 1024 + 1))).toBe('f.docx is larger than 50 MB')
  })

  it('a worker that fails says file, not PDF', async () => {
    const workerPath = resolve(__dirname, 'fixtures/pdfWorkerStub.mjs')
    const fail = async (mode: string, opts: Partial<ConstructorParameters<typeof PdfWorkerReader>[0]> = {}): Promise<string> => {
      const job = { type: 'office' as const, query: mode }
      return new PdfWorkerReader({ workerPath, ...opts }).run(new Uint8Array([1]), job).then(() => 'read', (e: Error) => e.message)
    }
    const messages = [await fail('throw'), await fail('exit'), await fail('hang', { timeoutMs: 400 }), await fail('memory', { timeoutMs: 20_000, resourceLimits: { maxOldGenerationSizeMb: 48, maxYoungGenerationSizeMb: 8 } })]
    for (const m of messages) {
      expect(m).toMatch(/file/)
      expect(m).not.toMatch(/PDF|pages/)
    }
  })
})

describe('Office parts and chunks', () => {
  it('parts are given only when asked for, and the text stays as it was', () => {
    const file = pptx('One', 'Two')
    expect(readOffice(file)).not.toHaveProperty('parts')
    expect(readOffice(file, { parts: true })).toEqual({ ...readOffice(file), parts: [{ label: '1', text: 'One' }, { label: '2', text: 'Two' }] })
  })

  it('a line that looks like a marker does not change the slide or sheet', () => {
    const chunks = (data: Buffer): ReturnType<typeof chunkOffice> => {
      const o = readOffice(data, { parts: true })
      return chunkOffice(o.kind, o.parts!)
    }
    expect(chunks(docx('before', '[slide 9]', 'after'))).toEqual([{ text: 'before\n[slide 9]\nafter' }])
    expect(chunks(pptx('One', '[slide 9]'))).toEqual([{ text: 'One', page: 1 }, { text: '[slide 9]', page: 2 }])
  })

  it('every chunk of a sheet starts with its name', () => {
    const o = readOffice(xlsx({ Costs: Array<string>(100).fill('y'.repeat(60)), Empty: [], Last: ['z'] }), { parts: true })
    const chunks = chunkOffice(o.kind, o.parts!)
    expect(chunks.length).toBeGreaterThan(3)
    for (const c of chunks.slice(0, -1)) expect(c.text.startsWith('[sheet Costs]\n')).toBe(true)
    expect(chunks.at(-1)).toEqual({ text: '[sheet Last]\nz' })
  })

  it('a source in a presentation is a slide', () => {
    expect(sourceLabel({ file: 'a.pptx', page: 3 })).toBe('a.pptx, slide 3')
    expect(sourceLabel({ file: 'a.PPTM', page: 3 })).toBe('a.PPTM, slide 3')
    expect(sourceLabel({ file: 'a.pdf', page: 3 })).toBe('a.pdf, page 3')
  })
})

describe('Office files in document folders', () => {
  let root: string
  let docs: string
  let sent: string[]
  const embedder: Embedder = { name: () => 'm', dispose: () => undefined, embed: async (t) => (sent.push(...t), t.map(() => Float32Array.from([1, 0]))) }
  const reader = new InProcessPdfReader()
  let cutNames: string[]
  const service = (): RagService =>
    new RagService({
      dataDir: join(root, 'data'), embedder, onChange: () => undefined,
      readOffice: async (path) => {
        const office = (await reader.run(readFileSync(path), { type: 'office', parts: true })).office!
        return cutNames.some((n) => path.endsWith(n)) ? { ...office, cut: true } : office
      }
    })

  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), 'rulz-office-'))
    docs = join(root, 'docs')
    mkdirSync(docs)
    sent = []
    cutNames = []
  })
  afterEach(() => rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }))

  it('are indexed by type, and Office lock files are neither listed nor watched', async () => {
    writeFileSync(join(docs, 'a.docx'), docx('Word words'))
    writeFileSync(join(docs, 'b.xlsx'), xlsx({ Costs: ['Bolt'] }))
    writeFileSync(join(docs, 'c.pptx'), pptx('Slide words'))
    writeFileSync(join(docs, '~$a.docx'), 'lock')
    expect(await listRagFiles(docs)).toEqual(['a.docx', 'b.xlsx', 'c.pptx'])
    expect(watchMatters('rename', '~$a.docx')).toBe(false)
    expect(watchMatters('change', 'sub\\~$a.docx')).toBe(false)
    expect(watchMatters('change', 'sub\\a.docx')).toBe(true)
    for (const ext of ['docx', 'docm', 'xlsx', 'xlsm', 'pptx', 'pptm']) expect(isRagFile(`x.${ext}`)).toBe(true)
    expect(isRagFile('x.doc')).toBe(false)
    const s = service()
    await s.add(docs)
    await s.idle()
    expect(s.list()[0]).toMatchObject({ files: 3, chunks: 3, skipped: 0 })
    expect(s.list()[0]).not.toHaveProperty('cut')
    expect(sent.sort()).toEqual(['Slide words', 'Word words', '[sheet Costs]\nBolt'])
  })

  it('are added to an existing index without embedding the rest again, and a partly indexed one stays counted', async () => {
    writeFileSync(join(docs, 'a.txt'), 'plain words')
    const first = service()
    await first.add(docs)
    await first.idle()
    sent = []
    writeFileSync(join(docs, 'b.docx'), docx('Word words'))
    cutNames = ['b.docx']
    const second = service()
    await second.init()
    second.catchUp()
    await second.idle()
    expect(sent).toEqual(['Word words'])
    expect(second.list()[0]).toMatchObject({ files: 2, cut: 1 })
    sent = []
    // Nothing changed, first on the same service (index in memory), then after a restart.
    second.reindex(second.list()[0].id)
    await second.idle()
    expect(second.list()[0].cut).toBe(1)
    const third = service()
    await third.init()
    third.catchUp()
    await third.idle()
    expect(third.list()[0].cut).toBe(1)
    // The mark is kept with the file when others change around it.
    writeFileSync(join(docs, 'c.txt'), 'more words')
    third.reindex(third.list()[0].id)
    await third.idle()
    expect(sent).toEqual(['more words'])
    expect(third.list()[0]).toMatchObject({ files: 3, cut: 1 })
    rmSync(join(docs, 'b.docx'))
    third.reindex(third.list()[0].id)
    await third.idle()
    expect(third.list()[0]).not.toHaveProperty('cut')
  })
})
