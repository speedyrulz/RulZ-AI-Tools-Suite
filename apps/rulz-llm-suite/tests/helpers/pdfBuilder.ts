// Small hand-written PDFs for the PDF tests: built from code, no files to download or keep.
import type { PdfJob, PdfJobResult } from '../../src/main/pdf/extract'
import { runPdfJob } from '../../src/main/pdf/extract'
import type { PdfReader } from '../../src/main/pdf/reader'

const esc = (s: string): string => s.replace(/\\/g, '\\\\').replace(/\(/g, '\\(').replace(/\)/g, '\\)')

/** A PDF with one Helvetica text page per entry. `encrypted` adds a password the file's check values do not match. */
export function buildPdf(pages: (string[] | null)[], opts: { title?: string; encrypted?: boolean; fontSize?: number } = {}): Buffer {
  const size = opts.fontSize ?? 12
  const objs: string[] = []
  const add = (body: string): number => objs.push(body)
  add('<< /Type /Catalog /Pages 2 0 R >>')
  const kids = pages.map((_, i) => `${4 + i * 2} 0 R`).join(' ')
  add(`<< /Type /Pages /Kids [${kids}] /Count ${pages.length} >>`)
  add('<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>')
  pages.forEach((lines, i) => {
    const content = lines?.length ? `BT /F1 ${size} Tf 72 720 Td ${size + 2} TL ${lines.map((l) => `(${esc(l)}) Tj T*`).join(' ')} ET` : ''
    add(`<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents ${5 + i * 2} 0 R >>`)
    add(`<< /Length ${content.length} >>\nstream\n${content}\nendstream`)
  })
  let info = ''
  if (opts.title) info = ` /Info ${add(`<< /Title (${esc(opts.title)}) >>`)} 0 R`
  let encrypt = ''
  if (opts.encrypted) {
    const hex = (b: string): string => b.repeat(32)
    encrypt = ` /Encrypt ${add(`<< /Filter /Standard /V 1 /R 2 /O <${hex('ab')}> /U <${hex('cd')}> /P -4 >>`)} 0 R /ID [<00112233445566778899aabbccddeeff> <00112233445566778899aabbccddeeff>]`
  }
  return assemble(objs, info + encrypt)
}

/** One page of Japanese text in a predefined encoding, which can only be read with pdf.js's character maps. */
export function buildJapanesePdf(): Buffer {
  const content = 'BT /F1 24 Tf 72 700 Td <30423044> Tj ET'
  return assemble([
    '<< /Type /Catalog /Pages 2 0 R >>',
    '<< /Type /Pages /Kids [4 0 R] /Count 1 >>',
    '<< /Type /Font /Subtype /Type0 /BaseFont /HeiseiMin-W3 /Encoding /UniJIS-UCS2-H /DescendantFonts [<< /Type /Font /Subtype /CIDFontType0 /BaseFont /HeiseiMin-W3 /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 2 >> /DW 1000 >>] >>',
    '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>',
    `<< /Length ${content.length} >>\nstream\n${content}\nendstream`
  ])
}

/** A PDF that claims `count` pages: a page tree node in its middle has a made-up count. Its first page has real text. */
export function buildFakeCountPdf(count: number): Buffer {
  const content = `BT /F1 8 Tf 72 720 Td 9 TL ${Array.from({ length: 600 }, (_, i) => `(line ${i} of ordinary text that fills up the page) Tj T*`).join(' ')} ET`
  const page = '<< /Type /Page /Parent 2 0 R /MediaBox [0 -20000 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>'
  return assemble([
    '<< /Type /Catalog /Pages 2 0 R >>',
    `<< /Type /Pages /Kids [4 0 R 6 0 R 7 0 R] /Count ${count} >>`,
    '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
    page,
    `<< /Length ${content.length} >>\nstream\n${content}\nendstream`,
    `<< /Type /Pages /Parent 2 0 R /Kids [4 0 R] /Count ${count - 2} >>`,
    page
  ])
}

function assemble(objs: string[], trailer = ''): Buffer {
  let out = '%PDF-1.4\n'
  const offsets: number[] = []
  objs.forEach((body, i) => {
    offsets.push(out.length)
    out += `${i + 1} 0 obj\n${body}\nendobj\n`
  })
  const xref = out.length
  out += `xref\n0 ${objs.length + 1}\n0000000000 65535 f \n${offsets.map((o) => `${String(o).padStart(10, '0')} 00000 n \n`).join('')}`
  out += `trailer\n<< /Size ${objs.length + 1} /Root 1 0 R${trailer} >>\nstartxref\n${xref}\n%%EOF\n`
  return Buffer.from(out, 'latin1')
}

/** Reads in the test's own thread (the app always uses a worker). */
export class InProcessPdfReader implements PdfReader {
  calls = 0
  run(data: Uint8Array, job: PdfJob): Promise<PdfJobResult> {
    this.calls++
    return runPdfJob(Uint8Array.from(data), job)
  }
}

/** Like assemble, for objects that hold bytes (an image). */
function assembleBytes(objs: (string | Buffer)[]): Buffer {
  const parts: Buffer[] = [Buffer.from('%PDF-1.4\n', 'latin1')]
  const offsets: number[] = []
  let length = parts[0].length
  objs.forEach((body, i) => {
    offsets.push(length)
    const obj = Buffer.concat([Buffer.from(`${i + 1} 0 obj\n`, 'latin1'), typeof body === 'string' ? Buffer.from(body, 'latin1') : body, Buffer.from('\nendobj\n', 'latin1')])
    parts.push(obj)
    length += obj.length
  })
  parts.push(
    Buffer.from(
      `xref\n0 ${objs.length + 1}\n0000000000 65535 f \n${offsets.map((o) => `${String(o).padStart(10, '0')} 00000 n \n`).join('')}trailer\n<< /Size ${objs.length + 1} /Root 1 0 R >>\nstartxref\n${length}\n%%EOF\n`,
      'latin1'
    )
  )
  return Buffer.concat(parts)
}

export interface ScanPage {
  /** The picture drawn over the whole page: its size and one RGB colour, or null for a page without one. */
  image: { width: number; height: number; rgb: [number, number, number] } | null
  /** Text on the page, if any. */
  lines?: string[]
}

/**
 * A PDF of pages that are pictures, as a scanner makes them: each page draws one image (raw RGB, deflated by the
 * caller's `deflate`, which keeps zlib out of this file's imports for the tests that do not need it), with optional text.
 */
export function buildScanPdf(pages: ScanPage[], deflate: (raw: Buffer) => Buffer): Buffer {
  const objs: (string | Buffer)[] = []
  const add = (body: string | Buffer): number => objs.push(body)
  add('<< /Type /Catalog /Pages 2 0 R >>')
  // Three objects per page from 4 on: the page, its content, its image.
  add(`<< /Type /Pages /Kids [${pages.map((_, i) => `${4 + i * 3} 0 R`).join(' ')}] /Count ${pages.length} >>`)
  add('<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>')
  pages.forEach((p, i) => {
    const text = p.lines?.length ? ` BT /F1 12 Tf 72 720 Td 14 TL ${p.lines.map((l) => `(${esc(l)}) Tj T*`).join(' ')} ET` : ''
    const content = `${p.image ? 'q 612 0 0 792 0 0 cm /Im1 Do Q' : ''}${text}`
    const xobject = p.image ? ` /XObject << /Im1 ${6 + i * 3} 0 R >>` : ''
    add(`<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >>${xobject} >> /Contents ${5 + i * 3} 0 R >>`)
    add(`<< /Length ${content.length} >>\nstream\n${content}\nendstream`)
    if (!p.image) {
      add('<< >>')
      return
    }
    const { width, height, rgb } = p.image
    const raw = Buffer.alloc(width * height * 3)
    for (let px = 0; px < width * height; px++) raw.set(rgb, px * 3)
    const packed = deflate(raw)
    add(
      Buffer.concat([
        Buffer.from(`<< /Type /XObject /Subtype /Image /Width ${width} /Height ${height} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /Length ${packed.length} >>\nstream\n`, 'latin1'),
        packed,
        Buffer.from('\nendstream', 'latin1')
      ])
    )
  })
  return assembleBytes(objs)
}
