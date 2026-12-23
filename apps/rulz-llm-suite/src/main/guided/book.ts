// Guided writing S4 (docs/guided-writing-design.md 12.7): the book channels. guided:book reads the preview and writes
// nothing; guided:exportBook and guided:bookText save the author and language first (their own step), check the
// preview against what the screen showed, build the book with guidedBook.ts' buildBook, and write the files with
// bookFiles.ts (or return the text). The ipc layer runs the two changing calls on the project's serial queue.
import { promises as fs } from 'node:fs'
import { join } from 'node:path'
import {
  GUIDED_PHONE_EXPORT_FOLDER_MESSAGE,
  GUIDED_STALE_MESSAGE,
  guidedBookAuthor,
  guidedBookLanguage,
  type GuidedBookFormat,
  type GuidedBookPreview,
  type GuidedBookResult,
  type GuidedBookShown,
  type GuidedBookTextResult,
  type GuidedSetup,
  type GuidedStory
} from '@shared/guided'
import { BOOK_MAX_CHARS, BOOK_TOO_LONG_MESSAGE, bookWarnings, buildBook, markdownBook, plainTextBook, type Book, type BookSceneTexts } from '@shared/guidedBook'
import { guidedTextHash, sceneFolderPath, startedScenes, type GuidedSceneList } from '@shared/guidedScene'
import type { NovelProjectState } from '@shared/novel'
import { isBlankChapter } from '@shared/novelOutline'
import { wordCount } from '@shared/novelText'
import { assertAppPath, decodeBytes, retryTransient } from '../novel/files'
import { readJournal } from '../novel/journal'
import { BookExportError, bookExtension, bookSlug, checkExportFolder, ensureExportsFolder, exportBookFiles, orderedFormats, type BookFilesHooks } from './bookFiles'
import { checkSetupPatch, fileHashOf, GuidedStaleError, NOT_GUIDED_MESSAGE, strictUtf8, type GuidedStore } from './store'

/** The book changed since the screen showed it (a scene approved, reopened, edited, added or removed). */
export const GUIDED_BOOK_STALE_MESSAGE = 'The book changed since it was shown. Look at it again before you export.'
/** The phone's share limit (12.7 "Phone"); the phone checks it too. */
export const GUIDED_BOOK_SHARE_LIMIT = 300_000
export const guidedBookShareMessage = (chars: number): string =>
  `The book is too long to share from the phone (${chars.toLocaleString('en-US')} characters). Save it on the computer instead.`

const errText = (e: unknown): string => (e instanceof Error ? e.message : String(e))
const lf = (s: string): string => s.replace(/\r\n?/g, '\n')
const DEFAULT_TITLE = /^chapter\s+\d+$/i

export interface BookDeps {
  novel: { projectState(folder: string): Promise<NovelProjectState> }
  store: GuidedStore
  /** The scene list (guided:scenes): the summaries the blank-chapter rule and `finished` read. */
  list(folder: string): Promise<GuidedSceneList>
  /** Tests only: the export's file hooks. */
  fileHooks?: BookFilesHooks
  now?: () => Date
}

/** The preview plus what main read on the way (the approved texts), so the build does not read them twice. */
interface BookRead {
  root: string
  preview: GuidedBookPreview
  approvedTexts: Map<string, string>
  files: Map<string, string>
}

/** "Chapter N: <title>", or "Chapter N" when the title is empty or already reads "Chapter <number>". */
export function bookHeading(n: number, title: string): string {
  const t = title.trim()
  return t === '' || DEFAULT_TITLE.test(t) ? `Chapter ${n}` : `Chapter ${n}: ${t}`
}

/** What one copy of the book may take on disk before it is surely over the limit (UTF-8: at most 3 bytes per unit). */
const BOOK_BUDGET_BYTES = 3 * BOOK_MAX_CHARS

class TooBig extends Error {}

/** A file's size in bytes; 0 when it is not there or cannot be stat-ed (its read then decides). */
async function sizeOf(path: string): Promise<number> {
  return (await fs.stat(path).catch(() => null))?.size ?? 0
}

/**
 * Reads a file inside the project (assertAppPath, as readBytes), but never more than `cap` bytes: a file larger than
 * that, also one that grew after it was stat-ed, throws TooBig without being read whole. null when it is not there.
 */
async function readCapped(root: string, path: string, cap: number): Promise<Buffer | null> {
  await assertAppPath(root, path)
  let fh: import('node:fs/promises').FileHandle
  try {
    fh = await retryTransient(() => fs.open(path, 'r'))
  } catch (e) {
    const c = (e as NodeJS.ErrnoException).code
    if (c === 'ENOENT' || c === 'ENOTDIR') return null
    throw e
  }
  try {
    const size = (await fh.stat()).size
    if (size > cap) throw new TooBig()
    const chunks: Buffer[] = []
    let total = 0
    for (;;) {
      // One byte past the cap tells a file that grew past it.
      const want = Math.min(Math.max(size - total, 64 * 1024), cap + 1 - total)
      if (want <= 0) throw new TooBig()
      const buf = Buffer.alloc(want)
      const { bytesRead } = await fh.read(buf, 0, want, total)
      if (bytesRead === 0) break
      chunks.push(buf.subarray(0, bytesRead))
      total += bytesRead
      if (total > cap) throw new TooBig()
    }
    return Buffer.concat(chunks, total)
  } finally {
    await fh.close()
  }
}

/** guided:book (12.7): the preview. Writes nothing. */
async function readBook(d: BookDeps, folder: string): Promise<BookRead> {
  const st = await d.novel.projectState(folder)
  const root = st.folder
  const list = await d.list(root)
  const started = startedScenes(list.scenes)
  const preview: GuidedBookPreview = { folder: root, title: st.project.title, finished: list.finished, chapters: [], words: 0, chars: 0, problems: [] }
  const approvedTexts = new Map<string, string>()
  const files = new Map<string, string>()
  // The size limit (12.7 "Limits") before any text is read in full: the approved versions' byte sizes from their file
  // stats. UTF-8 takes at most 3 bytes per UTF-16 unit, so more than 3 x the limit in bytes is surely over it. Then,
  // while reading, the texts stop being read once the running count passes the limit.
  let over = false
  const tooLong = (): void => {
    over = true
    if (!preview.problems.includes(BOOK_TOO_LONG_MESSAGE)) preview.problems.push(BOOK_TOO_LONG_MESSAGE)
  }
  // Every file the preview reads is stat-ed first: each scene's manuscript file and its approved version (`.md`, or
  // the `.part` readVersionFile would fall back to). Each kind has its own budget of 3 x the limit in bytes (the book
  // is one copy of either); over it, nothing is read. Then each file is read with a cap of what is left of its
  // budget, so a file that grew between the stat and the read is refused, never read whole.
  const budget = { version: BOOK_BUDGET_BYTES, file: BOOK_BUDGET_BYTES }
  {
    let versions = 0
    let manuscripts = 0
    const used = st.outline.chapters.filter((chapter) => !isBlankChapter(chapter, st.words, started)).flatMap((chapter) => chapter.scenes)
    const indexes = await d.store.readSceneIndexes(root, used.map((s) => s.id))
    for (const [n, s] of used.entries()) {
      manuscripts += await sizeOf(join(root, 'manuscript', s.file))
      const ap = indexes[n].index?.approved
      if (!ap) continue
      const vdir = join(root, ...sceneFolderPath(s.id).split('/'), 'versions')
      versions += (await sizeOf(join(vdir, `${ap.versionId}.md`))) || (await sizeOf(join(vdir, `${ap.versionId}.part`)))
    }
    if (versions > budget.version || manuscripts > budget.file) tooLong()
  }
  let n = 0
  for (const chapter of st.outline.chapters) {
    if (isBlankChapter(chapter, st.words, started)) continue
    n++
    const ch: GuidedBookPreview['chapters'][number] = { chapterId: chapter.id, heading: bookHeading(n, chapter.title), scenes: [] }
    for (let i = 0; i < chapter.scenes.length; i++) {
      const s = chapter.scenes[i]
      const label = `Chapter ${n}, Scene ${i + 1}`
      files.set(s.id, s.file)
      // Read again right before the scene's text, one scene at a time, so an approval made meanwhile is seen.
      const [{ index: ix, damaged }] = await d.store.readSceneIndexes(root, [s.id])
      if (damaged || !ix) {
        preview.problems.push(damaged ? `${label} cannot be read.` : `${label} is not approved.`)
        continue
      }
      const ap = ix.approved
      if (!ap || ix.reopened) {
        preview.problems.push(`${label} is not approved.`)
        continue
      }
      if (over) {
        // Not read: the book is over the limit already, so Export is off and its numbers do not matter.
        ch.scenes.push({ sceneId: s.id, label, source: 'approved', approvalId: ap.id, fileHash: '', words: 0, journal: false })
        continue
      }
      const rel = `manuscript/${s.file}`
      let bytes: Buffer | null
      let vbytes: Buffer | null
      try {
        bytes = await readCapped(root, join(root, 'manuscript', s.file), budget.file).catch((e) => {
          if (e instanceof TooBig) throw e
          return null
        })
        budget.file -= bytes?.length ?? 0
        // The approved version: only its `.md` can be the approved text; a `.part` (read capped all the same) is not.
        const vdir = join(root, ...sceneFolderPath(s.id).split('/'), 'versions')
        const md = await readCapped(root, join(vdir, `${ap.versionId}.md`), budget.version).catch((e) => {
          if (e instanceof TooBig) throw e
          return null
        })
        vbytes = md
        if (!md) {
          const part = await readCapped(root, join(vdir, `${ap.versionId}.part`), budget.version).catch((e) => {
            if (e instanceof TooBig) throw e
            return null
          })
          budget.version -= part?.length ?? 0
        }
        budget.version -= md?.length ?? 0
      } catch {
        tooLong()
        ch.scenes.push({ sceneId: s.id, label, source: 'approved', approvalId: ap.id, fileHash: '', words: 0, journal: false })
        continue
      }
      const fileHash = fileHashOf(bytes)
      const vText = vbytes ? decodeBytes(vbytes).text : null
      const approvedText = vText !== null && guidedTextHash(vText) === ap.textHash ? vText : null
      const fileText = bytes ? decodeBytes(bytes).text : ''
      const source = approvedText === null ? 'unreadable' : fileHash !== ap.fileHash ? 'changed' : 'approved'
      const shownText = approvedText ?? fileText
      if (approvedText !== null) approvedTexts.set(s.id, approvedText)
      const journal = await readJournal(root, rel).catch(() => null)
      const words = wordCount(shownText)
      ch.scenes.push({
        sceneId: s.id,
        label,
        source,
        approvalId: ap.id,
        fileHash,
        words,
        // Unsaved Editor edits are never used; the dialog says so (12.7 "Which text").
        journal: !!journal && lf(journal.text) !== lf(fileText)
      })
      preview.words += words
      preview.chars += shownText.length
      if (preview.chars > BOOK_MAX_CHARS) tooLong()
    }
    preview.chapters.push(ch)
  }
  if (n === 0) preview.problems.push('The story has no scenes yet.')
  return { root, preview, approvedTexts, files }
}

export function bookPreview(d: BookDeps, folder: string): Promise<GuidedBookPreview> {
  return readBook(d, folder).then((r) => r.preview)
}

/** The request's shape (12.3): the three settings fields are required on every call. */
interface BookReq {
  folder: string
  changed: 'approved' | 'file'
  shown: GuidedBookShown
  author: string | null
  language: string
  rev: number
}

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)

export function checkBookRequest(raw: unknown): BookReq {
  if (!isRecord(raw)) throw new Error('The request is missing.')
  if (raw.changed !== 'approved' && raw.changed !== 'file') throw new Error('The request does not say which text to use for changed scenes.')
  if (!isRecord(raw.shown)) throw new Error('The request does not say what the screen showed.')
  for (const v of Object.values(raw.shown)) {
    if (!isRecord(v) || typeof v.approvalId !== 'string' || typeof v.fileHash !== 'string') throw new Error('The request does not say what the screen showed.')
  }
  if (!('author' in raw) || (raw.author !== null && typeof raw.author !== 'string')) throw new Error('The request has no author name.')
  if (typeof raw.language !== 'string') throw new Error('The request has no language.')
  if (typeof raw.rev !== 'number' || !Number.isInteger(raw.rev)) throw new Error('The request does not say which version of the guided story it is based on.')
  return { folder: raw.folder as string, changed: raw.changed, shown: raw.shown as GuidedBookShown, author: raw.author as string | null, language: raw.language, rev: raw.rev }
}

type SettingsOutcome = { ok: true; story: GuidedStory; saved: GuidedStory | null } | { ok: false; message: string; story: GuidedStory | null } | { ok: false; error: string }

/**
 * Saves bookAuthor and bookLanguage through GuidedStore.setSetup with the request's rev, as a step of its own; skipped
 * when both are unchanged. setSetup's write sends guided:changed (kind story) at once.
 */
async function saveSettings(d: BookDeps, root: string, req: BookReq): Promise<SettingsOutcome> {
  let clean: Partial<GuidedSetup>
  try {
    clean = checkSetupPatch({ bookAuthor: req.author, bookLanguage: req.language })
  } catch (e) {
    return { ok: false, message: errText(e), story: null }
  }
  const now = await d.store.read(root)
  if (now.damaged) return { ok: false, error: now.damaged }
  if (!now.story) return { ok: false, error: NOT_GUIDED_MESSAGE }
  const author = guidedBookAuthor({ bookAuthor: clean.bookAuthor ?? null })
  const language = guidedBookLanguage({ bookLanguage: clean.bookLanguage ?? null })
  if (author === guidedBookAuthor(now.story.setup) && language === guidedBookLanguage(now.story.setup)) return { ok: true, story: now.story, saved: null }
  // As guided:setSetup: a project that is read-only (project.json or outline.json does not parse) saves nothing.
  const st = await d.novel.projectState(root)
  if (st.blocked) return { ok: false, error: `${st.blocked} The project is read-only until that file is fixed.` }
  try {
    const next = await d.store.setSetup(root, req.rev, clean)
    return { ok: true, story: next, saved: next.rev !== now.story.rev ? next : null }
  } catch (e) {
    if (e instanceof GuidedStaleError) {
      const again = await d.store.read(root)
      return { ok: false, message: GUIDED_STALE_MESSAGE, story: again.story }
    }
    return { ok: false, message: errText(e), story: null }
  }
}

/** Same scene set, and every scene with the approval id and file hash the screen showed. */
function sameAsShown(preview: GuidedBookPreview, shown: GuidedBookShown): boolean {
  const scenes = preview.chapters.flatMap((c) => c.scenes)
  if (scenes.length !== Object.keys(shown).length) return false
  return scenes.every((s) => shown[s.sceneId]?.approvalId === s.approvalId && shown[s.sceneId]?.fileHash === s.fileHash)
}

type Built = { ok: true; book: Book; preview: GuidedBookPreview } | { ok: false; kind: 'stale' | 'notReady'; preview: GuidedBookPreview } | { ok: false; kind: 'error'; error: string }

/** The preview checked against the request, then the texts read (file text strict UTF-8) and the book built. */
async function build(d: BookDeps, root: string, req: BookReq, story: GuidedStory): Promise<Built> {
  const r = await readBook(d, root)
  if (r.preview.problems.length > 0) return { ok: false, kind: 'notReady', preview: r.preview }
  if (!sameAsShown(r.preview, req.shown)) return { ok: false, kind: 'stale', preview: r.preview }
  const texts: Record<string, BookSceneTexts> = {}
  let chosen = 0
  let fileBudget = BOOK_BUDGET_BYTES
  for (const ch of r.preview.chapters) {
    for (const s of ch.scenes) {
      const approved = r.approvedTexts.get(s.sceneId) ?? null
      const needFile = s.source === 'unreadable' || (s.source === 'changed' && req.changed === 'file')
      let file: string | null = null
      if (needFile) {
        let bytes: Buffer | null
        try {
          bytes = await readCapped(root, join(root, 'manuscript', r.files.get(s.sceneId) as string), fileBudget)
        } catch (e) {
          if (e instanceof TooBig) return { ok: false, kind: 'error', error: BOOK_TOO_LONG_MESSAGE }
          bytes = null
        }
        fileBudget -= bytes?.length ?? 0
        // The file changed since the preview read it: what the screen showed is no longer what would be exported.
        if (fileHashOf(bytes) !== s.fileHash) return { ok: false, kind: 'stale', preview: (await readBook(d, root)).preview }
        if (bytes) {
          try {
            file = strictUtf8(bytes)
          } catch {
            return { ok: false, kind: 'error', error: `The text of ${s.label} is not valid UTF-8, so the book was not exported.` }
          }
        }
      }
      texts[s.sceneId] = { approved, file }
      // The file texts chosen instead of the approved ones can make the book longer than the preview counted: stop
      // reading as soon as it passes the limit (buildBook checks it exactly again).
      chosen += (needFile ? file : approved)?.length ?? 0
      if (chosen > BOOK_MAX_CHARS) return { ok: false, kind: 'error', error: BOOK_TOO_LONG_MESSAGE }
    }
  }
  const b = buildBook(r.preview, texts, { author: req.author, language: req.language, changed: req.changed, createdAt: story.createdAt })
  if (!b.ok) return { ok: false, kind: 'error', error: b.error }
  return { ok: true, book: b.book, preview: r.preview }
}

function staleMessage(kind: 'stale' | 'notReady', preview: GuidedBookPreview): string {
  return kind === 'stale' ? GUIDED_BOOK_STALE_MESSAGE : preview.problems[0] ?? 'The book cannot be exported yet.'
}

/** guided:exportBook (12.7). `phone`: the caller is a phone (only `to.kind: 'project'`). */
export async function exportBook(d: BookDeps, root: string, raw: unknown, phone: boolean): Promise<GuidedBookResult> {
  let req: BookReq
  let formats: GuidedBookFormat[]
  let dir: string
  try {
    req = checkBookRequest(raw)
    const r = raw as Record<string, unknown>
    if (!Array.isArray(r.formats) || !r.formats.every((f) => typeof f === 'string')) throw new Error('No format was chosen.')
    formats = orderedFormats(r.formats as string[])
    if (formats.length === 0) throw new Error('No format was chosen.')
    const to = r.to as { kind?: unknown; path?: unknown } | null | undefined
    if (!isRecord(to) || (to.kind !== 'folder' && to.kind !== 'project')) throw new Error('The request does not say where to export.')
    if (to.kind === 'folder') {
      if (phone) throw new Error(GUIDED_PHONE_EXPORT_FOLDER_MESSAGE)
      const c = checkExportFolder(root, typeof to.path === 'string' ? to.path : '')
      if (!c.ok) throw new Error(c.message)
      dir = c.path
    } else dir = ''
  } catch (e) {
    return { ok: false, reason: 'error', error: errText(e), saved: null }
  }
  const s = await saveSettings(d, root, req)
  if (!s.ok) return 'error' in s ? { ok: false, reason: 'error', error: s.error, saved: null } : { ok: false, reason: 'settings', message: s.message, story: s.story, saved: null }
  const saved = s.saved
  try {
    const b = await build(d, root, req, s.story)
    if (!b.ok) return b.kind === 'error' ? { ok: false, reason: 'error', error: b.error, saved } : { ok: false, reason: b.kind, message: staleMessage(b.kind, b.preview), preview: b.preview, saved }
    if (dir === '') dir = ensureExportsFolder(root)
    const now = d.now?.() ?? new Date()
    const out = await exportBookFiles({ dir, book: b.book, formats, now, hooks: d.fileHooks })
    return { ok: true, files: out.files, warnings: [...bookWarnings(b.book, formats), ...out.warnings], saved }
  } catch (e) {
    return { ok: false, reason: 'error', error: e instanceof BookExportError ? e.message : `The book was not exported: ${errText(e)}`, saved }
  }
}

/** guided:bookText (12.7): the whole book as Markdown or plain text. */
export async function bookText(d: BookDeps, root: string, raw: unknown, phone: boolean): Promise<GuidedBookTextResult> {
  let req: BookReq
  let format: 'markdown' | 'text'
  try {
    req = checkBookRequest(raw)
    const f = (raw as Record<string, unknown>).format
    if (f !== 'markdown' && f !== 'text') throw new Error('The request does not say which format to use.')
    format = f
  } catch (e) {
    return { ok: false, reason: 'error', error: errText(e), saved: null }
  }
  const s = await saveSettings(d, root, req)
  if (!s.ok) return 'error' in s ? { ok: false, reason: 'error', error: s.error, saved: null } : { ok: false, reason: 'settings', message: s.message, story: s.story, saved: null }
  const saved = s.saved
  try {
    const b = await build(d, root, req, s.story)
    if (!b.ok) return b.kind === 'error' ? { ok: false, reason: 'error', error: b.error, saved } : { ok: false, reason: b.kind, message: staleMessage(b.kind, b.preview), preview: b.preview, saved }
    const text = format === 'markdown' ? markdownBook(b.book) : plainTextBook(b.book)
    if (phone && text.length > GUIDED_BOOK_SHARE_LIMIT) return { ok: false, reason: 'tooLong', message: guidedBookShareMessage(text.length), chars: text.length, saved }
    return { ok: true, text, name: `${bookSlug(b.book.title)}.${bookExtension(format)}`, chars: text.length, warnings: bookWarnings(b.book, [format]), saved }
  } catch (e) {
    return { ok: false, reason: 'error', error: errText(e), saved }
  }
}
