// Reads text out of a PDF with pdf.js. It runs inside the PDF worker thread (or, in tests, in-process); the
// main thread never parses a file. pdf.js is used for text only: no rendering, no scripts, no fonts, no network.
import { existsSync } from 'node:fs'
import { cutAt } from '@shared/tools'
import { readOffice, type OfficeText } from './office'
import { imageToPng, type RawImage } from './png'
import { itemsToText, matchesOnPage, MAX_PAGE_CHARS, PdfProblem, parsePageRange, SEARCH_PAGES_SHOWN, type PageMatches, type PageText, type TextItemLike } from './text'

/** What to read. `pages` is the text the tool was given ("2-5"), checked against the real page count here. */
export type PdfJob =
  | { type: 'pages'; pages: string | null; /** Stop reading once this many characters are in hand (the page that crosses it is kept). */ maxChars: number }
  | { type: 'search'; pages: string | null; query: string }
  | {
      /** A whole document for a model: every page's text, and the picture of a page that has little or none. */
      type: 'document'
      pages: string | null
      /** More pages than this is refused, so the caller can ask for a range. */
      maxPages: number
      /** Read the main picture of pages with little or no text (for a model that reads images). */
      images: boolean
      /** Pictures after this many are left out; their pages say so. */
      maxImages: number
    }
  /** Not a PDF: the text of a Word, PowerPoint or Excel file (office.ts), read here so it shares the worker's limits. */
  | { type: 'office'; /** Also give the text by slide or sheet (OfficeText.parts). */ parts?: boolean }

/** A page with less text than this is read with its main picture too (a stamped scan, a slide). */
export const SPARSE_TEXT_CHARS = 200
/** On a page without text, a smaller picture is decoration, not the page. */
const MIN_SCAN_PIXELS = 64 * 64
/** On a page that has some text, its main picture must be this large to be sent as well. */
const MIN_PICTURE_PIXELS = 512 * 512
/** How long one picture may take to arrive from pdf.js: a picture it cannot decode never arrives. */
const IMAGE_WAIT_MS = 15_000
/** How long one document's pictures may take together: reading goes on without the later ones, well inside the worker's time limit. */
const PICTURES_BUDGET_MS = 30_000
/** The base64 text of all pictures of one document together; later pictures are left out. */
const MAX_IMAGE_CHARS = 48 * 1024 * 1024

export interface PdfJobResult {
  pageCount: number
  title: string
  /** The pages that were read, in order (a 'pages' job). */
  pages?: PageText[]
  /** Pages with matches (a 'search' job), and how many pages were searched. */
  hits?: PageMatches[]
  searched?: number
  /** The text of an Office file (an 'office' job). */
  office?: OfficeText
}

// The few browser classes pdf.js touches while loading in Node. Rendering is never used, so empty stand-ins do.
class StubMatrix {}
class StubPath {}

type PdfjsModule = typeof import('pdfjs-dist/legacy/build/pdf.mjs')
let loaded: Promise<PdfjsModule> | null = null

/**
 * Loads pdf.js once. Its Node path reaches for the optional canvas package; that package is not shipped and must
 * not load, so the lookup is answered with an empty module (pdf.js treats that as "no canvas" and goes on). Its fake worker is the
 * pdf.js worker module, handed over in a global because there is no separate worker file to open.
 */
export function loadPdfjs(): Promise<PdfjsModule> {
  loaded ??= (async () => {
    const g = globalThis as Record<string, unknown>
    g.DOMMatrix ??= StubMatrix
    g.Path2D ??= StubPath
    const real = process.getBuiltinModule
    process.getBuiltinModule = ((id: string) => {
      const mod = real.call(process, id as 'module') as typeof import('node:module')
      if (id !== 'module' && id !== 'node:module') return mod
      return {
        ...mod,
        createRequire: (from: string) => {
          const req = mod.createRequire(from)
          return Object.assign((request: string) => {
            // An empty module: pdf.js finds no canvas classes in it and uses the stand-ins above, without a warning.
            if (request.includes('@napi-rs/canvas')) return {}
            return req(request)
          }, req)
        }
      }
    }) as typeof process.getBuiltinModule
    try {
      const pdfjs = await import('pdfjs-dist/legacy/build/pdf.mjs')
      g.pdfjsWorker = await import('pdfjs-dist/legacy/build/pdf.worker.mjs')
      return pdfjs
    } finally {
      process.getBuiltinModule = real
    }
  })().catch((e) => {
    loaded = null
    throw e
  })
  return loaded
}

/** pdf.js errors by name, so a password or a damaged file gets its own message. */
function problemOf(err: unknown): PdfProblem {
  const name = (err as { name?: string })?.name ?? ''
  if (name === 'PasswordException') return new PdfProblem('password', 'This PDF is password-protected, so it cannot be read.')
  if (name === 'InvalidPDFException' || name === 'FormatError' || name === 'MissingPDFException' || name === 'UnknownErrorException')
    return new PdfProblem('damaged', 'This PDF is damaged or is not a readable PDF file.')
  // Not surely the file's fault (too little memory, for example), so it is tried again at the next update of a folder.
  return new PdfProblem('crash', `This PDF could not be read: ${(err as Error)?.message ?? String(err)}`)
}

const cleanTitle = (t: unknown): string => (typeof t === 'string' ? t.replace(/[\u0000-\u001f]/g, ' ').replace(/\s+/g, ' ').trim().slice(0, 200) : '')

/**
 * Runs a read job on the bytes of a PDF. `cmapDir` holds pdf.js's character maps, which
 * some Chinese, Japanese and Korean files need; without it those files read with gaps but the read does not fail.
 */
export async function runPdfJob(data: Uint8Array, job: PdfJob, opts: { cmapDir?: string } = {}): Promise<PdfJobResult> {
  if (job.type === 'office') return { pageCount: 0, title: '', office: readOffice(data, { parts: job.parts }) }
  const pdfjs = await loadPdfjs()
  // pdf.js takes the folder as a URL and refuses one that does not end in "/", a Windows path included.
  const cmaps = opts.cmapDir && existsSync(opts.cmapDir) ? { cMapUrl: `${opts.cmapDir.replace(/[\\/]+$/, '')}/`, cMapPacked: true } : {}
  const task = pdfjs.getDocument({
    data,
    ...cmaps,
    // Nothing the file contains may run or fetch anything: no scripts (pdf.js 6 has no eval path), no font faces, no
    // forms, no WebAssembly, no URLs (the bytes are passed in).
    disableFontFace: true,
    useWasm: false,
    useSystemFonts: false,
    enableXfa: false,
    useWorkerFetch: false,
    isOffscreenCanvasSupported: false,
    verbosity: 0
  })
  let doc: Awaited<typeof task.promise>
  try {
    doc = await task.promise
  } catch (e) {
    await task.destroy().catch(() => undefined)
    throw problemOf(e)
  }
  try {
    const pageCount = doc.numPages
    let title = ''
    try {
      title = cleanTitle(((await doc.getMetadata()).info as { Title?: unknown } | undefined)?.Title)
    } catch {
      // A broken info dictionary only costs the title.
    }
    const wanted = parsePageRange(job.pages, pageCount)
    const readPage = async (n: number): Promise<PageText> => {
      try {
        const page = await doc.getPage(n)
        const content = await page.getTextContent()
        page.cleanup()
        const text = itemsToText(content.items as TextItemLike[])
        if (text.length <= MAX_PAGE_CHARS) return { page: n, text }
        return { page: n, text: `${text.slice(0, cutAt(text, MAX_PAGE_CHARS))}\n[This page has more text than can be read (${MAX_PAGE_CHARS.toLocaleString('en-US')} characters); the rest is left out.]` }
      } catch {
        return { page: n, text: '', failed: true }
      }
    }
    let imagesStuck = false
    /** The largest picture drawn on a page as a PNG, or null when it has none of at least `minPixels` or it cannot be read. */
    const mainImage = async (n: number, minPixels: number): Promise<PageText['image'] | null> => {
      try {
        const page = await doc.getPage(n)
        try {
          const ops = await page.getOperatorList()
          let best: { id: string; pixels: number } | null = null
          for (let i = 0; i < ops.fnArray.length; i++) {
            if (ops.fnArray[i] !== pdfjs.OPS.paintImageXObject && ops.fnArray[i] !== pdfjs.OPS.paintImageXObjectRepeat) continue
            const [id, w, h] = ops.argsArray[i] as [unknown, unknown, unknown]
            if (typeof id !== 'string' || typeof w !== 'number' || typeof h !== 'number') continue
            if (!best || w * h > best.pixels) best = { id, pixels: w * h }
          }
          if (!best || best.pixels < minPixels) return null
          // Pictures shared between pages are kept with the document, the others with their page.
          const store = best.id.startsWith('g_') ? page.commonObjs : page.objs
          const raw = await new Promise<RawImage | null>((resolve) => {
            const timer = setTimeout(() => {
              // pdf.js never answered for this picture; the next one is not waited for either.
              imagesStuck = true
              resolve(null)
            }, IMAGE_WAIT_MS)
            try {
              store.get(best.id, (obj: unknown) => {
                clearTimeout(timer)
                resolve(obj && typeof obj === 'object' ? (obj as RawImage) : null)
              })
            } catch {
              clearTimeout(timer)
              resolve(null)
            }
          })
          const png = raw ? imageToPng(raw) : null
          return png ? { mediaType: 'image/png', base64: png.png.toString('base64'), width: png.width, height: png.height } : null
        } finally {
          page.cleanup()
        }
      } catch {
        return null
      }
    }
    if (job.type === 'document') {
      if (wanted.length > job.maxPages) {
        throw new PdfProblem('range', `it has ${wanted.length.toLocaleString('en-US')} pages${job.pages ? ' in the range asked for' : ''}; at most ${job.maxPages.toLocaleString('en-US')} are read from one document. Name the pages to read with "pages", such as "1-50".`)
      }
      const pages: PageText[] = []
      let images = 0
      let imageChars = 0
      const picturesUntil = Date.now() + PICTURES_BUDGET_MS
      for (const n of wanted) {
        const p = await readPage(n)
        const sparse = !p.failed && p.text.trim().length < SPARSE_TEXT_CHARS
        if (job.images && sparse && !imagesStuck) {
          if (images >= job.maxImages || imageChars >= MAX_IMAGE_CHARS || Date.now() > picturesUntil) {
            // Finding a page's picture means decoding it, so past the limit a page without text is only marked.
            if (!p.text.trim()) p.imageLeftOut = true
          } else {
            const image = await mainImage(n, p.text.trim() ? MIN_PICTURE_PIXELS : MIN_SCAN_PIXELS)
            if (image && imageChars + image.base64.length > MAX_IMAGE_CHARS) p.imageLeftOut = true
            else if (image) {
              p.image = image
              images++
              imageChars += image.base64.length
            }
          }
        }
        pages.push(p)
      }
      return { pageCount, title, pages }
    }
    if (job.type === 'pages') {
      const pages: PageText[] = []
      let chars = 0
      for (const n of wanted) {
        const p = await readPage(n)
        pages.push(p)
        chars += p.text.length
        if (chars > job.maxChars) break
      }
      return { pageCount, title, pages }
    }
    const hits: PageMatches[] = []
    for (const n of wanted) {
      const p = await readPage(n)
      const m = matchesOnPage(n, p.text, job.query)
      // Pages past the ones a result shows are only counted.
      if (m) hits.push(hits.length < SEARCH_PAGES_SHOWN ? m : { ...m, snippets: [] })
    }
    return { pageCount, title, hits, searched: wanted.length }
  } finally {
    await task.destroy().catch(() => undefined)
  }
}
