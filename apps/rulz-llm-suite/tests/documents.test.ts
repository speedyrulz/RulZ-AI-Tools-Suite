// Documents in API requests: a PDF, Office or text document in a request becomes text (and page pictures for a model
// that reads images) before the model server gets it, in each of the three request shapes.
import http from 'node:http'
import { deflateSync, inflateSync } from 'node:zlib'
import { strToU8, zipSync } from 'fflate'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { ApiRequestLog, LoadedInstance, ModelEntry } from '@shared/types'
import type { InstanceManager } from '../src/main/engine/instances'
import { decodeEntities, readOffice, scanXml } from '../src/main/pdf/office'
import { IMAGE_KIND, encodePng, imageToPng } from '../src/main/pdf/png'
import { PdfProblem } from '../src/main/pdf/text'
import { ApiServer } from '../src/main/server/apiServer'
import { DocumentCache, DocumentProblem, documentNote, expandDocuments, hasDocuments } from '../src/main/server/documents'
import { InProcessPdfReader, buildPdf, buildScanPdf } from './helpers/pdfBuilder'

// ---------- helpers ----------

/** Reads a PNG this code wrote back into its size, colour type and pixel rows. */
function decodePng(png: Buffer): { width: number; height: number; colorType: number; pixels: Buffer } {
  expect(png.subarray(0, 8)).toEqual(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))
  let at = 8
  let width = 0
  let height = 0
  let colorType = -1
  const data: Buffer[] = []
  while (at < png.length) {
    const length = png.readUInt32BE(at)
    const type = png.toString('latin1', at + 4, at + 8)
    const body = png.subarray(at + 8, at + 8 + length)
    if (type === 'IHDR') {
      width = body.readUInt32BE(0)
      height = body.readUInt32BE(4)
      expect(body[8]).toBe(8)
      colorType = body[9]
    } else if (type === 'IDAT') data.push(body)
    at += 12 + length
  }
  const channels = colorType === 0 ? 1 : colorType === 2 ? 3 : 4
  const raw = inflateSync(Buffer.concat(data))
  const row = width * channels
  const pixels = Buffer.alloc(row * height)
  for (let y = 0; y < height; y++) {
    expect(raw[y * (row + 1)]).toBe(0)
    raw.copy(pixels, y * row, y * (row + 1) + 1, (y + 1) * (row + 1))
  }
  return { width, height, colorType, pixels }
}

const zip = (files: Record<string, string>): Buffer => Buffer.from(zipSync(Object.fromEntries(Object.entries(files).map(([name, xml]) => [name, strToU8(xml)]))))

const W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
const docx = (body: string): Buffer => zip({ '[Content_Types].xml': '<Types/>', 'word/document.xml': `<?xml version="1.0"?><w:document ${W}><w:body>${body}</w:body></w:document>` })
const para = (text: string): string => `<w:p><w:r><w:t>${text}</w:t></w:r></w:p>`

const pptx = (): Buffer =>
  zip({
    'ppt/presentation.xml':
      '<p:presentation xmlns:p="p" xmlns:r="r"><p:sldMasterIdLst><p:sldMasterId id="1" r:id="rId9"/></p:sldMasterIdLst><p:sldIdLst><p:sldId id="256" r:id="rId2"/><p:sldId id="257" r:id="rId1"/><p:sldId id="258" r:id="rId3"/></p:sldIdLst></p:presentation>',
    'ppt/_rels/presentation.xml.rels':
      '<Relationships><Relationship Id="rId1" Target="slides/slide1.xml"/><Relationship Id="rId2" Target="slides/slide2.xml"/><Relationship Id="rId3" Target="http://example.com/x" TargetMode="External"/><Relationship Id="rId9" Target="slideMasters/slideMaster1.xml"/></Relationships>',
    // Named slide1 but shown second: the presentation's list decides the order, not the file names.
    'ppt/slides/slide1.xml': '<p:sld xmlns:a="a"><a:p><a:r><a:t>Second </a:t></a:r><a:r><a:t>slide</a:t></a:r></a:p><a:p><a:r><a:t>  </a:t></a:r></a:p></p:sld>',
    'ppt/slides/slide2.xml': '<p:sld xmlns:a="a"><a:p><a:r><a:t>Title &amp; more</a:t></a:r></a:p><a:p><a:r><a:t>line one</a:t></a:r><a:br/><a:r><a:t>line two</a:t></a:r></a:p></p:sld>',
    'ppt/slideMasters/slideMaster1.xml': '<p:sldMaster xmlns:a="a"><a:p><a:r><a:t>Click to edit</a:t></a:r></a:p></p:sldMaster>'
  })

const xlsx = (): Buffer =>
  zip({
    'xl/workbook.xml': '<workbook xmlns:r="r"><sheets><sheet name="Costs" sheetId="1" r:id="rId1"/><sheet name="Empty" sheetId="2" r:id="rId2"/></sheets></workbook>',
    'xl/_rels/workbook.xml.rels': '<Relationships><Relationship Id="rId1" Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Target="/xl/worksheets/sheet2.xml"/></Relationships>',
    'xl/sharedStrings.xml': '<sst><si><t>Item</t></si><si><r><t>Pri</t></r><r><t>ce</t></r><rPh><t>reading</t></rPh></si><si><t>Bolt</t></si></sst>',
    'xl/worksheets/sheet1.xml':
      '<worksheet><sheetData>' +
      '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c><c r="D1" t="inlineStr"><is><t>note</t></is></c></row>' +
      '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>1.25</v></c><c r="C2" t="b"><v>1</v></c><c r="D2" t="s"><v>99</v></c></row>' +
      '<row r="3"><c r="A3"/></row>' +
      '<row r="4"><c r="C4"><f>SUM(B2:B3)</f><v>1.25</v></c></row>' +
      '</sheetData></worksheet>',
    'xl/worksheets/sheet2.xml': '<worksheet><sheetData/></worksheet>'
  })

const b64 = (b: Buffer | string): string => Buffer.from(b).toString('base64')
const pdfBlock = (pdf: Buffer, extra: Record<string, unknown> = {}): Record<string, unknown> => ({ type: 'document', source: { type: 'base64', media_type: 'application/pdf', data: b64(pdf) }, ...extra })
const anthropic = (...content: unknown[]): Record<string, unknown> => ({ model: 'm', max_tokens: 10, messages: [{ role: 'user', content }] })
const reader = (): InProcessPdfReader => new InProcessPdfReader()
const scan = (pages: Parameters<typeof buildScanPdf>[0]): Buffer => buildScanPdf(pages, (raw) => deflateSync(raw))

/** The content of the first message of an expanded request. */
async function expand(path: string, json: Record<string, unknown>, opts: Partial<Parameters<typeof expandDocuments>[2]> = {}): Promise<{ content: Record<string, unknown>[]; stats: { documents: number; pages: number; images: number; chars: number } }> {
  const out = await expandDocuments(path, json, { reader: reader(), vision: false, ...opts })
  if (!out) throw new Error('nothing to expand')
  const messages = (out.json.messages ?? out.json.input) as { content: Record<string, unknown>[] }[]
  return { content: messages[0].content, stats: out.stats }
}

// ---------- pictures ----------

describe('a picture as a PNG', () => {
  it('holds the pixels it was given', () => {
    const pixels = Uint8Array.from([255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30, 40, 50, 60, 70, 80, 90])
    const back = decodePng(encodePng(pixels, 3, 2, 3))
    expect(back).toMatchObject({ width: 3, height: 2, colorType: 2 })
    expect([...back.pixels]).toEqual([...pixels])
    expect(() => encodePng(pixels, 3, 3, 3)).toThrow(/fewer bytes/)
  })

  it('reads one bit a pixel with rows padded to whole bytes', () => {
    // 10 pixels wide: two bytes a row. Row 1 = 1010101010, row 2 = all white.
    const out = imageToPng({ width: 10, height: 2, kind: IMAGE_KIND.GRAY_1BPP, data: Uint8Array.from([0b10101010, 0b10000000, 0xff, 0xc0]) })
    const back = decodePng(out!.png)
    expect(back).toMatchObject({ width: 10, height: 2, colorType: 0 })
    expect([...back.pixels]).toEqual([255, 0, 255, 0, 255, 0, 255, 0, 255, 0, ...Array(10).fill(255)])
  })

  it('keeps transparency and shrinks a picture that is too large by whole steps', () => {
    const rgba = decodePng(imageToPng({ width: 1, height: 1, kind: IMAGE_KIND.RGBA_32BPP, data: Uint8Array.from([1, 2, 3, 4]) })!.png)
    expect(rgba.colorType).toBe(6)
    expect([...rgba.pixels]).toEqual([1, 2, 3, 4])
    // 5 by 4 of grey values, at most 2 on a side: steps of 3, so one pixel, the mean of the first 3 by 3 block.
    const data = new Uint8Array(5 * 4 * 3)
    for (let p = 0; p < 20; p++) data.fill(p * 10, p * 3, p * 3 + 3)
    const small = imageToPng({ width: 5, height: 4, kind: IMAGE_KIND.RGB_24BPP, data }, 2)!
    expect([small.width, small.height]).toEqual([1, 1])
    // Pixels 0,1,2, 5,6,7, 10,11,12 -> mean 6 -> 60.
    expect([...decodePng(small.png).pixels]).toEqual([60, 60, 60])
  })

  it('refuses what cannot be a picture', () => {
    const data = new Uint8Array(12)
    expect(imageToPng({ width: 2, height: 2, kind: 9, data })).toBeNull()
    expect(imageToPng({ width: 0, height: 2, kind: IMAGE_KIND.RGB_24BPP, data })).toBeNull()
    expect(imageToPng({ width: 3, height: 2, kind: IMAGE_KIND.RGB_24BPP, data })).toBeNull()
    expect(imageToPng({ width: 100_000, height: 100_000, kind: IMAGE_KIND.RGB_24BPP, data })).toBeNull()
    expect(imageToPng({ width: 2.5, height: 2, kind: IMAGE_KIND.RGB_24BPP, data })).toBeNull()
  })
})

// ---------- Office files ----------

describe('reading XML', () => {
  it('reports elements by local name with text, entities and CDATA, and skips the rest', () => {
    const seen: string[] = []
    scanXml('<?xml version="1.0"?><!DOCTYPE a [<!ENTITY big "x"><!ELEMENT a (b)>]><!-- no <c> --><ns:a k="1 &gt; 0" ns:id=\'q"q\'>one &amp; &#65;&#x42;&big;<b/><![CDATA[<raw> & ]]></ns:a>', {
      open: (name, attrs) => seen.push(`<${name} k=${attrs('k')} id=${attrs('id')} none=${attrs('none')}`),
      close: (name) => seen.push(`/${name}`),
      text: (t) => seen.push(`"${t}"`)
    })
    expect(seen).toEqual(['<a k=1 > 0 id=q"q none=undefined', '"one & AB&big;"', '<b k=undefined id=undefined none=undefined', '/b', '"<raw> & "', '/a'])
  })

  it('prefers an attribute by its full name over one with the same local name', () => {
    let id: string | undefined
    scanXml('<sldId id="256" r:id="rId2"/>', { open: (_n, attrs) => (id = attrs('r:id')) })
    expect(id).toBe('rId2')
  })

  it('drops control characters written as references and leaves unknown entities alone', () => {
    expect(decodeEntities('a&#0;b&#9;c&#x1F;d&#x110000;e&nbsp;f&#128512;')).toBe('ab\tcde&nbsp;f\u{1F600}')
  })

  it('stops at a tag that never ends', () => {
    const seen: string[] = []
    scanXml('<a><b attr="x>', { open: (n) => seen.push(n) })
    expect(seen).toEqual(['a'])
  })
})

describe('an Office file', () => {
  it('Word: a line per paragraph, tabs and breaks, tables as rows, a text box once', () => {
    const body =
      para('Heading') +
      '<w:p><w:r><w:t>a</w:t><w:tab/><w:t xml:space="preserve">b </w:t><w:br/><w:t>c</w:t></w:r></w:p>' +
      `<w:tbl><w:tr><w:tc>${para('r1c1')}</w:tc><w:tc>${para('r1c2')}${para('more')}</w:tc></w:tr><w:tr><w:tc>${para('r2c1')}</w:tc><w:tc><w:p/></w:tc></w:tr></w:tbl>` +
      `<mc:AlternateContent><mc:Choice>${para('in a box')}</mc:Choice><mc:Fallback>${para('in a box')}</mc:Fallback></mc:AlternateContent>` +
      '<w:p><w:r><w:instrText>PAGE</w:instrText><w:t>end &lt;here&gt;</w:t></w:r></w:p>'
    expect(readOffice(docx(body))).toEqual({ kind: 'docx', text: 'Heading\na\tb\nc\nr1c1 | r1c2 more\nr2c1 |\nin a box\nend <here>' })
  })

  it('Word: text outside the body is not the document', () => {
    const file = zip({ 'word/document.xml': `<w:document ${W}>${para('before')}<w:body>${para('inside')}</w:body></w:document>` })
    expect(readOffice(file).text).toBe('inside')
  })

  it('PowerPoint: slides in the order the presentation lists them, not the masters', () => {
    expect(readOffice(pptx())).toEqual({ kind: 'pptx', count: 2, text: '[slide 1]\nTitle & more\nline one\nline two\n\n[slide 2]\nSecond slide' })
  })

  it('Excel: sheets by name, shared, inline and true/false cells in their columns', () => {
    expect(readOffice(xlsx())).toEqual({ kind: 'xlsx', count: 2, text: '[sheet Costs]\nItem | Price |  | note\nBolt | 1.25 | TRUE |\n |  | 1.25\n\n[sheet Empty]' })
  })

  it('says what a file is when it is not one of the three', () => {
    const problem = (data: Uint8Array): string => {
      try {
        readOffice(data)
      } catch (e) {
        expect(e).toBeInstanceOf(PdfProblem)
        return (e as Error).message
      }
      return 'read'
    }
    expect(problem(Uint8Array.from([0xd0, 0xcf, 0x11, 0xe0, 0xa1, 0xb1, 0x1a, 0xe1, 0, 0]))).toMatch(/old Word, Excel or PowerPoint file/)
    expect(problem(Buffer.from('plain text'))).toMatch(/not a Word, PowerPoint or Excel file/)
    expect(problem(zip({ 'readme.txt': 'hello' }))).toMatch(/zip file is not a Word/)
    const cut = docx(para('x'))
    expect(problem(cut.subarray(0, cut.length - 30))).toMatch(/damaged/)
  })

  it('does not unpack a part larger than it may be', () => {
    // 70 MB of one letter packs to a few kilobytes; the size the archive claims is checked before unpacking.
    const big = Buffer.from(zipSync({ 'word/document.xml': new Uint8Array(70 * 1024 * 1024).fill(0x20) }))
    expect(big.length).toBeLessThan(1024 * 1024)
    expect(() => readOffice(big)).toThrow(/larger than 64 MB unpacked/)
  })
})

// ---------- the request ----------

describe('finding documents', () => {
  it('looks at the content parts of the request shapes that have them', () => {
    const doc = { type: 'document', source: { type: 'text', data: 'x' } }
    expect(hasDocuments('/v1/messages', anthropic({ type: 'text', text: 'hi' }, doc))).toBe(true)
    expect(hasDocuments('/v1/messages', anthropic({ type: 'tool_result', tool_use_id: 't', content: [doc] }))).toBe(true)
    expect(hasDocuments('/v1/messages', anthropic({ type: 'text', text: 'a document' }))).toBe(false)
    expect(hasDocuments('/v1/messages', { messages: [{ role: 'user', content: 'type: document' }] })).toBe(false)
    expect(hasDocuments('/v1/chat/completions', { messages: [{ role: 'user', content: [{ type: 'file', file: {} }] }] })).toBe(true)
    expect(hasDocuments('/v1/responses', { input: [{ role: 'user', content: [{ type: 'input_file' }] }] })).toBe(true)
    expect(hasDocuments('/v1/responses', { input: 'a string' })).toBe(false)
    expect(hasDocuments('/v1/completions', anthropic(doc))).toBe(false)
  })

  it('a request without one is left alone', async () => {
    expect(await expandDocuments('/v1/messages', anthropic({ type: 'text', text: 'hi' }), { vision: true })).toBeNull()
  })
})

describe('a PDF in a request', () => {
  const pdf = buildPdf([['First page.', 'Second line.'], null, ['Third page.']])

  it('Messages: becomes its text page by page in a frame, set off from the parts beside it', async () => {
    const request = anthropic({ type: 'text', text: 'Read this:' }, pdfBlock(pdf, { title: 'Report "Q3"\n.pdf', context: 'From the finance team', cache_control: { type: 'ephemeral' } }), { type: 'text', text: 'What does it say?' })
    const before = JSON.stringify(request)
    const { content, stats } = await expand('/v1/messages', request)
    expect(content).toEqual([
      { type: 'text', text: 'Read this:' },
      {
        type: 'text',
        text:
          '\n\n<document name="Report \'Q3\' .pdf" pages="3">\n<context>From the finance team</context>\n' +
          '--- Page 1 ---\nFirst page.\nSecond line.\n\n--- Page 2 ---\n(no readable text on this page; it may be a scan, and the model in use does not read pictures)\n\n--- Page 3 ---\nThird page.\n</document>\n\n'
      },
      { type: 'text', text: 'What does it say?' }
    ])
    expect(stats).toEqual({ documents: 1, pages: 3, images: 0, chars: (content[1].text as string).length })
    // The request the caller holds is not changed.
    expect(JSON.stringify(request)).toBe(before)
  })

  it('Chat Completions: a file part with a data: URL, and bare base64', async () => {
    const part = (file_data: string): Record<string, unknown> => ({ model: 'm', messages: [{ role: 'system', content: 'Be brief.' }, { role: 'user', content: [{ type: 'file', file: { filename: 'a.pdf', file_data, pages: '3' } }] }] })
    for (const data of [`data:application/pdf;base64,${b64(pdf)}`, b64(pdf)]) {
      const out = await expandDocuments('/v1/chat/completions', part(data), { reader: reader(), vision: false })
      const messages = out!.json.messages as { content: unknown }[]
      expect(messages[0].content).toBe('Be brief.')
      expect(messages[1].content).toEqual([{ type: 'text', text: '<document name="a.pdf" pages="3" read="3">\n--- Page 3 ---\nThird page.\n</document>' }])
    }
  })

  it('Responses: an input_file part', async () => {
    const request = { model: 'm', input: [{ role: 'user', content: [{ type: 'input_file', filename: 'a.pdf', file_data: `data:application/pdf;base64,${b64(pdf)}` }, { type: 'input_text', text: 'Summarise.' }] }] }
    const { content } = await expand('/v1/responses', request)
    expect(content.map((c) => c.type)).toEqual(['input_text', 'input_text'])
    expect(content[0].text).toMatch(/^<document name="a\.pdf" pages="3">\n--- Page 1 ---[\s\S]*\n<\/document>\n\n$/)
  })

  it('inside a tool result, with the pages asked for', async () => {
    const request = anthropic({ type: 'tool_result', tool_use_id: 't1', content: [{ type: 'text', text: 'The file:' }, pdfBlock(pdf, { pages: '1,3' })] }, { type: 'text', text: 'Go on.' })
    const { content, stats } = await expand('/v1/messages', request)
    expect(content[0]).toEqual({
      type: 'tool_result',
      tool_use_id: 't1',
      content: [
        { type: 'text', text: 'The file:' },
        { type: 'text', text: '\n\n<document name="document" pages="3" read="1,3">\n--- Page 1 ---\nFirst page.\nSecond line.\n\n--- Page 3 ---\nThird page.\n</document>' }
      ]
    })
    expect(content[1]).toEqual({ type: 'text', text: 'Go on.' })
    expect(stats).toMatchObject({ documents: 1, pages: 2 })
  })

  it('is read once however often it is sent, and again when read another way', async () => {
    const r = reader()
    const cache = new DocumentCache()
    const first = await expand('/v1/messages', anthropic(pdfBlock(pdf)), { reader: r, cache })
    const again = await expand('/v1/chat/completions', { messages: [{ role: 'user', content: [{ type: 'file', file: { file_data: b64(pdf) } }] }] }, { reader: r, cache })
    expect(r.calls).toBe(1)
    expect(again.content[0].text).toBe(first.content[0].text)
    await expand('/v1/messages', anthropic(pdfBlock(pdf)), { reader: r, cache, vision: true })
    await expand('/v1/messages', anthropic(pdfBlock(pdf, { pages: 2 })), { reader: r, cache })
    expect(r.calls).toBe(3)
    expect(cache.size).toBe(3)
  })

  it('the same bytes give the same text every time', async () => {
    const a = await expand('/v1/messages', anthropic(pdfBlock(pdf)))
    const b = await expand('/v1/messages', anthropic(pdfBlock(pdf)))
    expect(a.content).toEqual(b.content)
  })
})

describe('a scanned PDF', () => {
  // Page 1 is a picture only, page 2 has text only, page 3 a small picture with a caption, page 4 a large one with a caption.
  const pdf = scan([
    { image: { width: 80, height: 100, rgb: [200, 30, 30] } },
    { image: null, lines: ['Plain text page.'] },
    { image: { width: 80, height: 100, rgb: [0, 0, 0] }, lines: ['A caption.'] },
    { image: { width: 600, height: 600, rgb: [10, 200, 10] }, lines: ['Figure 1.'] }
  ])

  it('sends the pictures of pages with little text to a model that reads images', async () => {
    const { content, stats } = await expand('/v1/messages', anthropic(pdfBlock(pdf), { type: 'text', text: 'Describe it.' }), { vision: true })
    expect(content.map((c) => c.type)).toEqual(['text', 'image', 'text', 'image', 'text', 'text'])
    expect(content[0].text).toBe('<document name="document" pages="4">\n--- Page 1 --- (no text on this page: it is sent as a picture)\n')
    expect(content[2].text).toBe('--- Page 2 ---\nPlain text page.\n\n--- Page 3 ---\nA caption.\n\n--- Page 4 --- (little text on this page: its picture follows the text)\nFigure 1.\n')
    expect(content[4].text).toBe('\n</document>\n\n')
    const first = content[1].source as { type: string; media_type: string; data: string }
    expect(first).toMatchObject({ type: 'base64', media_type: 'image/png' })
    const png = decodePng(Buffer.from(first.data, 'base64'))
    expect(png).toMatchObject({ width: 80, height: 100, colorType: 2 })
    expect([...png.pixels.subarray(0, 6)]).toEqual([200, 30, 30, 200, 30, 30])
    expect(decodePng(Buffer.from((content[3].source as { data: string }).data, 'base64'))).toMatchObject({ width: 600, height: 600 })
    expect(stats).toMatchObject({ documents: 1, pages: 4, images: 2 })
  })

  it('writes a picture the way each request shape does', async () => {
    const one = scan([{ image: { width: 80, height: 100, rgb: [1, 2, 3] } }])
    const chat = await expand('/v1/chat/completions', { messages: [{ role: 'user', content: [{ type: 'file', file: { file_data: b64(one) } }] }] }, { vision: true })
    expect(chat.content.map((c) => c.type)).toEqual(['text', 'image_url', 'text'])
    expect((chat.content[1].image_url as { url: string }).url).toMatch(/^data:image\/png;base64,iVBOR/)
    const responses = await expand('/v1/responses', { input: [{ role: 'user', content: [{ type: 'input_file', file_data: b64(one) }] }] }, { vision: true })
    expect(responses.content.map((c) => c.type)).toEqual(['input_text', 'input_image', 'input_text'])
    expect(responses.content[1].image_url).toMatch(/^data:image\/png;base64,iVBOR/)
  })

  it('past the pictures one document may give, a page without text is only marked', async () => {
    const three = scan([{ image: { width: 80, height: 100, rgb: [1, 1, 1] } }, { image: { width: 80, height: 100, rgb: [2, 2, 2] } }, { image: null, lines: ['Text.'] }, { image: { width: 80, height: 100, rgb: [3, 3, 3] } }])
    const { pages } = await reader().run(three, { type: 'document', pages: null, maxPages: 10, images: true, maxImages: 1 })
    expect(pages?.map((p) => [p.page, !!p.image, !!p.imageLeftOut])).toEqual([
      [1, true, false],
      [2, false, true],
      [3, false, false],
      [4, false, true]
    ])
  })

  it('says so when the model does not read pictures', async () => {
    const { content, stats } = await expand('/v1/messages', anthropic(pdfBlock(pdf)))
    expect(content).toHaveLength(1)
    expect(content[0].text).toContain('--- Page 1 ---\n(no readable text on this page; it may be a scan, and the model in use does not read pictures)')
    expect(content[0].text).toContain('--- Page 4 ---\nFigure 1.')
    expect(stats.images).toBe(0)
  })
})

describe('other documents in a request', () => {
  it('Word, PowerPoint and Excel files, by their type or by their bytes', async () => {
    const word = docx(para('Hello from Word.'))
    const typed = await expand('/v1/messages', anthropic({ type: 'document', title: 'letter.docx', source: { type: 'base64', media_type: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document', data: b64(word) } }))
    expect(typed.content).toEqual([{ type: 'text', text: '<document name="letter.docx">\nHello from Word.\n</document>' }])
    const slides = await expand('/v1/responses', { input: [{ role: 'user', content: [{ type: 'input_file', filename: 'deck.pptx', file_data: b64(pptx()) }] }] })
    expect(slides.content[0].text).toMatch(/^<document name="deck\.pptx" slides="2">\n\[slide 1\]\nTitle & more/)
    const sheets = await expand('/v1/chat/completions', { messages: [{ role: 'user', content: [{ type: 'file', file: { filename: 'costs.xlsx', file_data: `data:application/octet-stream;base64,${b64(xlsx())}` } }] }] })
    expect(sheets.content[0].text).toMatch(/^<document name="costs\.xlsx" sheets="2">\n\[sheet Costs\]\nItem \| Price/)
    expect(typed.stats).toEqual({ documents: 1, pages: 0, images: 0, chars: (typed.content[0].text as string).length })
  })

  it('an Office file with no text says so', async () => {
    const { content } = await expand('/v1/messages', anthropic({ type: 'document', source: { type: 'base64', media_type: '', data: b64(docx('<w:p/>')) } }))
    expect(content[0].text).toBe('<document name="document">\n(This Word (.docx) file has no text.)\n</document>')
  })

  it('text: a text source, base64 text of several types, UTF-16 and a data: URL that is not base64', async () => {
    const texts = async (...parts: unknown[]): Promise<string[]> => (await expand('/v1/messages', anthropic(...parts), { reader: undefined })).content.map((c) => c.text as string)
    expect(await texts({ type: 'document', source: { type: 'text', media_type: 'text/plain', data: 'line one  \r\nline two\n\n\n\nend\u0000' } })).toEqual(['<document name="document">\nline one\nline two\n\nend\n</document>'])
    expect(await texts({ type: 'document', source: { type: 'base64', media_type: 'text/markdown; charset=utf-8', data: b64('# Título') } })).toEqual(['<document name="document">\n# Título\n</document>'])
    expect(await texts({ type: 'document', source: { type: 'base64', media_type: 'application/json', data: b64('{"a":1}') } })).toEqual(['<document name="document">\n{"a":1}\n</document>'])
    const utf16 = Buffer.concat([Buffer.from([0xff, 0xfe]), Buffer.from('wide', 'utf16le')])
    expect(await texts({ type: 'document', source: { type: 'base64', media_type: 'text/plain', data: b64(utf16) } })).toEqual(['<document name="document">\nwide\n</document>'])
    expect(await texts({ type: 'document', source: { type: 'text', data: '   ' } })).toEqual(['<document name="document">\n(This document is empty.)\n</document>'])
    const chat = await expand('/v1/chat/completions', { messages: [{ role: 'user', content: [{ type: 'file', file: { filename: 'n.txt', file_data: 'data:text/plain,hello%20there' } }] }] }, { reader: undefined })
    expect(chat.content).toEqual([{ type: 'text', text: '<document name="n.txt">\nhello there\n</document>' }])
  })

  it('a content document keeps its text and pictures', async () => {
    const source = { type: 'content', content: [{ type: 'text', text: 'Shown in the chart:' }, { type: 'image', source: { type: 'base64', media_type: 'image/png', data: 'AAAA' } }, { type: 'image', source: { type: 'url', url: 'https://example.com/a.png' } }] }
    const { content } = await expand('/v1/messages', anthropic({ type: 'document', title: 'notes', source }))
    expect(content).toEqual([
      { type: 'text', text: '<document name="notes">\nShown in the chart:' },
      { type: 'image', source: { type: 'base64', media_type: 'image/png', data: 'AAAA' } },
      { type: 'image', source: { type: 'url', url: 'https://example.com/a.png' } },
      { type: 'text', text: '\n</document>' }
    ])
    const plain = await expand('/v1/messages', anthropic({ type: 'document', source: { type: 'content', content: 'just text' } }))
    expect(plain.content[0].text).toBe('<document name="document">\njust text\n</document>')
  })

  it('several documents in one message stay apart', async () => {
    const doc = (data: string): unknown => ({ type: 'document', title: data, source: { type: 'text', data } })
    const { content, stats } = await expand('/v1/messages', anthropic(doc('one'), doc('two')))
    expect(content.map((c) => c.text)).toEqual(['<document name="one">\none\n</document>\n\n', '\n\n<document name="two">\ntwo\n</document>'])
    expect(stats.documents).toBe(2)
  })
})

describe('a document that cannot be read', () => {
  const refused = async (path: string, json: Record<string, unknown>, opts: Partial<Parameters<typeof expandDocuments>[2]> = {}): Promise<string> => {
    try {
      await expandDocuments(path, json, { reader: reader(), vision: false, ...opts })
    } catch (e) {
      expect(e).toBeInstanceOf(DocumentProblem)
      return (e as Error).message
    }
    return 'read'
  }
  const block = (source: unknown, extra: Record<string, unknown> = {}): Record<string, unknown> => anthropic({ type: 'document', source, ...extra })
  const chat = (file: unknown): Record<string, unknown> => ({ messages: [{ role: 'user', content: [{ type: 'file', file }] }] })

  it('says what to send in place of a file id or a link', async () => {
    expect(await refused('/v1/messages', block({ type: 'file', file_id: 'file_1' }))).toMatch(/keeps no files.*base64 source/)
    expect(await refused('/v1/messages', block({ type: 'url', url: 'https://example.com/a.pdf' }))).toMatch(/does not download documents.*base64 source/)
    expect(await refused('/v1/chat/completions', chat({ file_id: 'file-1' }))).toMatch(/A file part with a file_id: .*file_data \(a data: URL\)/)
    expect(await refused('/v1/responses', { input: [{ role: 'user', content: [{ type: 'input_file', file_url: 'https://example.com/a.pdf' }] }] })).toMatch(/An? input_file part with a file_url: .*does not download/)
    expect(await refused('/v1/chat/completions', chat({}))).toMatch(/needs file_data/)
    expect(await refused('/v1/chat/completions', chat(null))).toMatch(/needs a "file" object/)
  })

  it('names what is wrong with the source', async () => {
    expect(await refused('/v1/messages', anthropic({ type: 'document' }))).toMatch(/needs a source object/)
    expect(await refused('/v1/messages', block({ type: 'base64', media_type: 'application/pdf', data: 'not base64 !!!' }))).toMatch(/not valid base64/)
    expect(await refused('/v1/messages', block({ type: 'base64', media_type: 'application/pdf', data: 42 }))).toMatch(/must be a base64 string/)
    expect(await refused('/v1/messages', block({ type: 'other' }))).toMatch(/source type "other" is not read/)
    expect(await refused('/v1/messages', block({ type: 'content', content: [{ type: 'tool_use' }] }))).toMatch(/text and image blocks only/)
    expect(await refused('/v1/chat/completions', chat({ file_data: 'data:text/plain,%E0%A4%A' }))).toMatch(/not a valid data: URL/)
  })

  it('checks base64 with long runs of whitespace without holding up the app', async () => {
    const spaces = ' '.repeat(100_000)
    const at = performance.now()
    expect(await refused('/v1/messages', block({ type: 'base64', media_type: 'text/plain', data: `AAAA${spaces}!` }))).toMatch(/not valid base64/)
    expect(await refused('/v1/messages', block({ type: 'base64', media_type: 'text/plain', data: `AA=${spaces}=${spaces}!` }))).toMatch(/not valid base64/)
    expect(await refused('/v1/chat/completions', chat({ file_data: `data:text/plain;base64,AAAA${spaces}!` }))).toMatch(/not valid base64/)
    // It took seconds for each of these; now it takes a few milliseconds.
    expect(performance.now() - at).toBeLessThan(2000)
    // Whitespace in valid base64 is still fine, wherever it is.
    expect(await refused('/v1/messages', block({ type: 'base64', media_type: 'text/plain', data: ' aGVs\r\nbG8= \n' }))).toBe('read')
  }, 60_000)

  it('names what is wrong with the file', async () => {
    const pdf = buildPdf([['one'], ['two']])
    const base64 = (data: Buffer | string, media_type = 'application/pdf'): unknown => ({ type: 'base64', media_type, data: b64(data) })
    expect(await refused('/v1/messages', block(base64('hello')))).toMatch(/is not a PDF \(it does not start with %PDF-\)/)
    expect(await refused('/v1/messages', block(base64(buildPdf([['secret']], { encrypted: true })), { title: 'locked.pdf' }))).toMatch(/^Document "locked\.pdf": .*password/i)
    expect(await refused('/v1/messages', block(base64(pdf), { pages: '7' }))).toMatch(/^Document "document": /)
    expect(await refused('/v1/messages', block(base64(pdf), { pages: ['1'] }))).toMatch(/pages must name pages and ranges/)
    expect(await refused('/v1/messages', block(base64('hello', 'text/plain'), { pages: '1' }))).toMatch(/pages can be named for PDF documents only/)
    expect(await refused('/v1/messages', block(base64(Buffer.from([0xff, 0xff, 0xff, 0x00, 0x80]), 'text/plain')))).toMatch(/is not a PDF, a Word, PowerPoint or Excel file, or UTF-8 text/)
    expect(await refused('/v1/messages', block(base64('GIF89a', 'image/gif')))).toMatch(/the type "image\/gif" is not read/)
    expect(await refused('/v1/messages', block(base64(Buffer.from([0xd0, 0xcf, 0x11, 0xe0, 0xa1, 0xb1, 0x1a, 0xe1, 0]), 'application/msword')))).toMatch(/old Word, Excel or PowerPoint file/)
    expect(await refused('/v1/messages', block(base64(zip({ 'a.txt': 'x' }), 'application/zip')))).toMatch(/zip file is not a Word/)
    expect(await refused('/v1/messages', block(base64(pdf)), { reader: undefined })).toMatch(/PDF reading is not available/)
  })

  it('refuses more pages than one document may have, with the way around it', async () => {
    const long = buildPdf(Array.from({ length: 601 }, (_, i) => [`page ${i + 1}`]))
    const source = { type: 'base64', media_type: 'application/pdf', data: b64(long) }
    expect(await refused('/v1/messages', block(source))).toMatch(/it has 601 pages; at most 600 are read from one document\. Name the pages to read with "pages"/)
    const { content } = await expand('/v1/messages', block(source, { pages: '600-601' }))
    expect(content[0].text).toBe('<document name="document" pages="601" read="600-601">\n--- Page 600 ---\npage 600\n\n--- Page 601 ---\npage 601\n</document>')
  })

  it('refuses more documents than one request may hold', async () => {
    const many = Array.from({ length: 65 }, () => ({ type: 'document', source: { type: 'text', data: 'x' } }))
    expect(await refused('/v1/messages', anthropic(...many))).toMatch(/at most 64 documents/)
  })
})

describe('the document cache', () => {
  const parsed = (text: string): Parameters<DocumentCache['set']>[1] => ({ items: [{ kind: 'text', text }], attrs: '', pages: 0, images: 0 })

  it('keeps the newest entries within its limits', () => {
    const cache = new DocumentCache(2, 10)
    cache.set('a', parsed('aaaa'))
    cache.set('b', parsed('bbbb'))
    expect(cache.get('a')).toBeDefined()
    // 'a' was asked for last, so 'b' goes first.
    cache.set('c', parsed('cc'))
    expect([cache.get('a'), cache.get('b'), cache.get('c')].map((v) => !!v)).toEqual([true, false, true])
    // Too large to keep at all.
    cache.set('d', parsed('x'.repeat(11)))
    expect(cache.get('d')).toBeUndefined()
    // By size: 'a' (4) + 'c' (2) + 'e' (6) is over 10, so the oldest go until it fits.
    cache.set('e', parsed('eeeeee'))
    expect([cache.get('a'), cache.get('c'), cache.get('e')].map((v) => !!v)).toEqual([false, true, true])
    expect(cache.size).toBe(2)
  })
})

describe('the note for the request log', () => {
  it('counts what was read', () => {
    expect(documentNote({ documents: 1, pages: 0, images: 0, chars: 5 })).toBe('1 document read')
    expect(documentNote({ documents: 2, pages: 1, images: 1, chars: 5 })).toBe('2 documents, 1 page, 1 picture read')
    expect(documentNote({ documents: 1, pages: 1200, images: 3, chars: 5 })).toBe('1 document, 1,200 pages, 3 pictures read')
  })
})

// ---------- through the API server ----------

describe('a request with a document through the API server', () => {
  let upstream: http.Server
  let server: ApiServer
  let url: string
  let got: { path: string; body: Record<string, unknown> }[]
  let logged: ApiRequestLog[]
  let vision: boolean

  const listen = async (s: http.Server): Promise<number> => {
    await new Promise<void>((r) => s.listen(0, '127.0.0.1', () => r()))
    return (s.address() as { port: number }).port
  }

  beforeEach(async () => {
    got = []
    logged = []
    vision = false
    upstream = http.createServer((req, res) => {
      const chunks: Buffer[] = []
      req.on('data', (c: Buffer) => chunks.push(c))
      req.on('end', () => {
        got.push({ path: req.url ?? '', body: JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}') as Record<string, unknown> })
        res.writeHead(200, { 'content-type': 'application/json' }).end(JSON.stringify({ input_tokens: 7 }))
      })
    })
    const port = await listen(upstream)
    const inst = (): LoadedInstance => ({ instanceId: 'i1', modelId: 'm', modelName: 'm', status: 'ready', port, contextLength: null, config: DEFAULT_LOAD_CONFIG, adapters: [], hasVision: vision }) as unknown as LoadedInstance
    const instances = {
      list: () => [inst()],
      get: () => inst(),
      readyFor: () => inst(),
      baseUrl: () => `http://127.0.0.1:${port}`,
      acquire: () => () => undefined,
      fetch: (_i: LoadedInstance, path: string, init?: RequestInit) => fetch(`http://127.0.0.1:${port}${path}`, init),
      trackPrompt: async () => () => undefined
    } as unknown as InstanceManager
    const probe = http.createServer()
    const apiPort = await listen(probe)
    await new Promise<void>((r) => probe.close(() => r()))
    const model = { id: 'm', name: 'm', folder: '', path: 'C:\\m.gguf', files: [], sizeBytes: 1, info: null, modifiedAt: 0 } as ModelEntry
    server = new ApiServer({
      instances,
      getModels: () => [model],
      getSettings: () => ({ autoStart: false, port: apiPort, bind: 'localhost', apiKey: '', cors: false, idleUnloadMinutes: 0, defaultModelId: '', unknownModelFallback: false }),
      getLoadDefaults: () => ({ config: DEFAULT_LOAD_CONFIG, custom: false }),
      setLoadDefaults: async () => undefined,
      estimate: () => null,
      gpus: () => [],
      onStatus: () => undefined,
      onRequest: (entry) => {
        const at = logged.findIndex((l) => l.id === entry.id)
        if (at < 0) logged.push(entry)
        else logged[at] = entry
      },
      documentReader: new InProcessPdfReader()
    })
    await server.start()
    url = `http://127.0.0.1:${apiPort}`
  })
  afterEach(async () => {
    await server.stop()
    upstream.closeAllConnections()
    await new Promise<void>((r) => upstream.close(() => r()))
  })

  const post = (path: string, body: unknown): Promise<Response> => fetch(`${url}${path}`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) })
  const pdf = buildPdf([['The answer is 42.']])

  it('the model server gets the text in place of the document, and the log says what was read', async () => {
    const res = await post('/v1/messages/count_tokens', anthropic({ type: 'text', text: 'Read:' }, pdfBlock(pdf, { title: 'a.pdf' })))
    expect(res.status).toBe(200)
    await res.text()
    expect(got).toHaveLength(1)
    const messages = got[0].body.messages as { content: unknown }[]
    expect(messages[0].content).toEqual([
      { type: 'text', text: 'Read:' },
      { type: 'text', text: '\n\n<document name="a.pdf" pages="1">\n--- Page 1 ---\nThe answer is 42.\n</document>' }
    ])
    expect(JSON.stringify(got[0].body)).not.toContain('"document"')
    expect(logged.at(-1)?.notes).toEqual(['1 document, 1 page read'])
  })

  it('a scanned page goes as a picture only when the loaded model reads images', async () => {
    const scanned = scan([{ image: { width: 80, height: 100, rgb: [9, 9, 9] } }])
    const request = { model: 'm', messages: [{ role: 'user', content: [{ type: 'file', file: { filename: 's.pdf', file_data: b64(scanned) } }] }] }
    await (await post('/v1/chat/completions', request)).text()
    vision = true
    await (await post('/v1/chat/completions', request)).text()
    const types = got.map((g) => ((g.body.messages as { content: { type: string }[] }[])[0].content).map((c) => c.type))
    expect(types).toEqual([['text'], ['text', 'image_url', 'text']])
    expect(logged.at(-1)?.notes).toEqual(['1 document, 1 page, 1 picture read'])
  })

  it('a document that cannot be read is answered with 400 and never reaches the model server', async () => {
    const res = await post('/v1/messages', anthropic(pdfBlock(buildPdf([['x']], { encrypted: true }), { title: 'locked.pdf' })))
    expect(res.status).toBe(400)
    const body = (await res.json()) as { type?: string; error: { type: string; message: string } }
    expect(body.error.type).toBe('invalid_request_error')
    expect(body.error.message).toMatch(/^Document "locked\.pdf": /)
    expect(got).toHaveLength(0)
  })

  it('a request without a document goes through as it was sent', async () => {
    const raw = '{"model":"m",  "messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]}'
    await (await fetch(`${url}/v1/chat/completions`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: raw })).text()
    expect(got[0].body.messages).toEqual([{ role: 'user', content: [{ type: 'text', text: 'hi' }] }])
    expect(logged.at(-1)?.notes).toBeUndefined()
  })
})
