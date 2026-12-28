// The page texts read_pdf took out of the last PDFs it read. An agent mostly looks into the same document several times
// in a row, and each look would otherwise read the whole file again in a new worker thread. Kept in memory only.
import type { PdfJob, PdfJobResult } from './extract'
import { addMatches, parsePageRange, type PageMatches, type PageText } from './text'

const MAX_KEPT_FILES = 2
/** The text kept, of all files together. */
export const MAX_KEPT_CHARS = 5_000_000

interface KeptFile {
  /** The file's path, size and dates: a file that changed is another version, and read again. */
  version: string
  pageCount: number
  title: string
  pages: Map<number, PageText>
}

export class PdfTextCache {
  /** The one used last is at the end. */
  private files: KeptFile[] = []

  /** What a reader would answer, or null when a page it needs was not read yet. Throws a PdfProblem for a bad page range, as a reader does. */
  answer(version: string, job: PdfJob): PdfJobResult | null {
    const file = this.files.find((f) => f.version === version)
    if (!file) return null
    const { pageCount, title } = file
    const pages: PageText[] = []
    let chars = 0
    for (const n of parsePageRange(job.pages, pageCount)) {
      const p = file.pages.get(n)
      if (!p) return null
      pages.push(p)
      chars += p.text.length
      if (job.type === 'pages' && chars > job.maxChars) break
    }
    this.files = [...this.files.filter((f) => f !== file), file]
    if (job.type === 'pages') return { pageCount, title, pages }
    const hits: PageMatches[] = []
    for (const p of pages) addMatches(hits, p, job.query)
    return { pageCount, title, hits, searched: pages.length }
  }

  /** Keeps the pages a reader sent back. */
  keep(version: string, { pageCount, title, pages }: PdfJobResult): void {
    if (!pages?.length) return
    const file = this.files.find((f) => f.version === version) ?? { version, pageCount, title, pages: new Map<number, PageText>() }
    for (const p of pages) file.pages.set(p.page, p)
    this.files = [...this.files.filter((f) => f !== file), file]
    while (this.files.length > MAX_KEPT_FILES || this.chars() > MAX_KEPT_CHARS) this.files.shift()
  }

  clear(): void {
    this.files = []
  }

  private chars(): number {
    let n = 0
    for (const f of this.files) for (const p of f.pages.values()) n += p.text.length
    return n
  }
}
