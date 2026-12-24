import { markdownBook, plainTextBook, type Book, type BookChapter } from '@shared/guidedBook'
import type { SceneStatus } from '@shared/novel'

// The text and the file name of an exported manuscript (docs/PLAN-ten-features.md, F2): pure, so it can be tested.
// Headings and scene breaks are those of the desktop's book export (@shared/guidedBook).

export type ManuscriptFormat = 'markdown' | 'text'
export type ManuscriptChapter = BookChapter

export const mimeOf = (format: ManuscriptFormat): string => (format === 'markdown' ? 'text/markdown' : 'text/plain')

/** "Chapter 3: Night crossing", or "Chapter 3" for a chapter still called that. */
export function chapterHeading(n: number, title: string): string {
  const t = title.trim()
  return t === '' || /^chapter\s+\d+$/i.test(t) ? `Chapter ${n}` : `Chapter ${n}: ${t}`
}

/** The whole document. A chapter without any text keeps its heading. */
export function manuscriptText(title: string, chapters: ManuscriptChapter[], format: ManuscriptFormat): string {
  // (The writers use the title, the author and the chapters only.)
  const book: Book = { title, author: null, language: 'en', identifier: '', chapters, chars: 0, words: 0, illegalChars: 0 }
  return format === 'markdown' ? markdownBook(book) : plainTextBook(book)
}

/** A name every file system takes: no separators or reserved characters, and at most `maxBytes` of UTF-8. */
export function safeFileName(name: string, maxBytes = 80): string {
  const clean = name
    .replace(/[\u0000-\u001f\u007f\\/:*?"<>|]+/g, ' ')
    .replace(/\s+/g, ' ')
    .replace(/^[. ]+/, '')
  let out = ''
  let bytes = 0
  // (By whole characters, so none is cut in two.)
  for (const ch of clean) {
    bytes += new TextEncoder().encode(ch).length
    if (bytes > maxBytes) break
    out += ch
  }
  return out.replace(/[. ]+$/, '') || 'Story'
}

/** "Ferry.md", or "Ferry - Chapter 2 Night.txt" for one chapter. `chapter`: its heading. */
export function manuscriptName(title: string, chapter: string | null, format: ManuscriptFormat): string {
  const base = chapter ? safeFileName(`${safeFileName(title)} - ${chapter}`, 160) : safeFileName(title)
  return `${base}.${format === 'markdown' ? 'md' : 'txt'}`
}

/**
 * Whether a scene without a file was only planned and never written: it is still an idea or beats, and the computer
 * counted no words in it. Such a scene does not hold the export up (the summary lists it); any other one is missing.
 */
export function plannedOnly(status: SceneStatus, words: number | undefined): boolean {
  return (status === 'idea' || status === 'beats') && !words
}
