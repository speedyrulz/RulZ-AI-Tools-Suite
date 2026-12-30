import { useEffect, useState } from 'react'
import { bookDraftKey } from '../../lib/guidedScene'
import { GUIDED_PHONE_UPDATE_MESSAGE, guidedBookAuthor, guidedBookLanguage } from '@shared/guided'
import { BOOK_LANGUAGES, bookAsk, bookAskLine } from '../../lib/guidedScene'
import { useGuided } from '../../stores/guided'
import { useGuidedScene } from '../../stores/guidedScene'
import { Badge, Button, Field, Input, Select, Sheet, Spinner } from '../ui'
import { Card, Line } from './SceneSheet'
import { counted } from '../../lib/format'

/**
 * Story finished (design 12.7 "Phone"): every scene is approved. Export the book: share it as Markdown or text through
 * the share sheet, or ask the computer to save all four formats into the project's Exports folder. The phone never
 * receives .docx or .epub. Author and language are saved with the story by the same call.
 */
export function StoryFinishedSection() {
  const story = useGuided((s) => s.story)
  const s4 = useGuidedScene((s) => s.s4)
  const setBookOpen = useGuidedScene((s) => s.setBookOpen)
  const bookOpen = useGuidedScene((s) => s.bookOpen)
  const loadBook = useGuidedScene((s) => s.loadBook)
  const discard = useGuidedScene((s) => s.discardBookDrafts)
  const folder = useGuidedScene((s) => s.folder) ?? ''
  // One selector for each draft: a selector that builds a new array on every call renders without end.
  const authorTyped = useGuidedScene((s) => s.drafts[bookDraftKey(folder, 'bookAuthor')])
  const languageTyped = useGuidedScene((s) => s.drafts[bookDraftKey(folder, 'bookLanguage')])
  const typed = [authorTyped, languageTyped].filter(Boolean)
  if (!story) return null
  return (
    <Card>
      <div className="flex items-center gap-2">
        <p className="min-w-0 flex-1 text-[15px] font-medium">The story is finished</p>
        <Badge tone="ok">All scenes approved</Badge>
      </div>
      {s4 ? (
        <>
          <Line>Every scene is approved. You can export the book now.</Line>
          <Button
            variant="primary"
            className="w-full"
            onClick={() => {
              setBookOpen(true)
              void loadBook()
            }}
          >
            Export the book
          </Button>
        </>
      ) : (
        <Line tone="faint">{GUIDED_PHONE_UPDATE_MESSAGE}</Line>
      )}
      {!bookOpen && typed.length > 0 && (
        <div className="space-y-2 rounded-xl border border-border bg-panel p-3">
          <p className="text-[13.5px] font-medium">Not saved: what you typed for the book</p>
          {typed.map((d) => (
            <p key={d!.field} className="text-[13.5px] text-muted">
              {d!.label}: {d!.text || '(empty)'}
            </p>
          ))}
          <div className="flex gap-2">
            <Button size="sm" onClick={() => { setBookOpen(true); void loadBook() }}>
              Open the export
            </Button>
            <Button size="sm" variant="ghost" onClick={discard}>
              Use saved
            </Button>
          </div>
        </div>
      )}
      {bookOpen && <BookSheet />}
    </Card>
  )
}

function BookSheet() {
  const story = useGuided((s) => s.story)!
  const book = useGuidedScene((s) => s.book)
  const loading = useGuidedScene((s) => s.bookLoading)
  const busy = useGuidedScene((s) => s.bookBusy)
  const error = useGuidedScene((s) => s.bookError)
  const result = useGuidedScene((s) => s.bookResult)
  const setBookOpen = useGuidedScene((s) => s.setBookOpen)
  const loadBook = useGuidedScene((s) => s.loadBook)
  const exportBook = useGuidedScene((s) => s.exportBook)
  const shareBook = useGuidedScene((s) => s.shareBook)

  // What is typed lives in the store (kept after the sheet or the scene is left) until it is saved or discarded.
  const folder = useGuidedScene((s) => s.folder) ?? ''
  const authorDraft = useGuidedScene((s) => s.drafts[bookDraftKey(folder, 'bookAuthor')])
  const languageDraft = useGuidedScene((s) => s.drafts[bookDraftKey(folder, 'bookLanguage')])
  const setBookDraft = useGuidedScene((s) => s.setBookDraft)
  const discard = useGuidedScene((s) => s.discardBookDrafts)
  const author = authorDraft ? authorDraft.text : (guidedBookAuthor(story.setup) ?? '')
  const language = languageDraft ? languageDraft.text : guidedBookLanguage(story.setup)
  const setAuthor = (v: string): void => setBookDraft('bookAuthor', v)
  const setLanguage = (v: string): void => setBookDraft('bookLanguage', v)
  const [changed, setChanged] = useState<'approved' | 'file'>('approved')
  const ask = book ? bookAsk(book) : { changed: [], unreadable: [] }
  const askLine = bookAskLine(ask)
  // The two fields are in the language list or kept as a custom tag.
  const known = BOOK_LANGUAGES.some((l) => l.tag === language)
  useEffect(() => {
    if (ask.changed.length === 0) setChanged('approved')
  }, [ask.changed.length])

  const ready = !!book && book.problems.length === 0 && !busy
  const req = { changed, author, language }

  return (
    <Sheet open onOpenChange={(o) => !o && setBookOpen(false)} full title="Export the book" description={book ? `${book.title} · ${counted(book.words, 'word')}` : undefined}>
      <div className="mx-auto max-w-lg space-y-4 px-4 pb-8">
        {loading && !book && (
          <div className="flex items-center gap-2 text-sm text-faint">
            <Spinner /> Loading…
          </div>
        )}
        {error && (
          <div className="space-y-2">
            <Line tone="danger">{error}</Line>
            {error !== GUIDED_PHONE_UPDATE_MESSAGE && <Button disabled={busy} onClick={() => void loadBook()}>Try again</Button>}
          </div>
        )}
        {book && (
          <>
            {book.problems.map((p) => (
              <Line key={p} tone="warn">
                {p}
              </Line>
            ))}
            <Line tone="faint">
              {book.chapters.length} chapter{book.chapters.length === 1 ? '' : 's'}, {counted(book.chars, 'character')}.
            </Line>

            <Field label="Author" hint="Written into the book. Leave empty for none.">
              <Input value={author} maxLength={200} onChange={(e) => setAuthor(e.target.value)} aria-label="Author" />
            </Field>
            {(authorDraft || languageDraft) && (
              <Button size="sm" variant="ghost" onClick={discard}>
                Use saved author and language
              </Button>
            )}
            <Field label="Language">
              <Select value={known ? language : '__custom'} onChange={(e) => e.target.value !== '__custom' && setLanguage(e.target.value)} aria-label="Language">
                {BOOK_LANGUAGES.map((l) => (
                  <option key={l.tag} value={l.tag}>
                    {l.label} ({l.tag})
                  </option>
                ))}
                {!known && <option value="__custom">{language}</option>}
              </Select>
            </Field>

            {askLine && (
              <div className="space-y-2 rounded-xl border border-warn/30 bg-warn/10 p-2.5">
                <p className="text-[13.5px] text-warn-text">{askLine}</p>
                <Select value={changed} onChange={(e) => setChanged(e.target.value as 'approved' | 'file')} aria-label="Changed since approval">
                  <option value="approved">Use the approved text</option>
                  <option value="file">Use the text in the scene file now</option>
                </Select>
              </div>
            )}
            {ask.unreadable.length > 0 && (
              <Line tone="warn">
                The approved text of {ask.unreadable.join('; ')} cannot be read; the text in the scene file is used for {ask.unreadable.length === 1 ? 'it' : 'them'}.
              </Line>
            )}

            <div className="space-y-2">
              <Button variant="primary" className="w-full" disabled={!ready} onClick={() => void shareBook({ ...req, format: 'markdown' })}>
                Share as Markdown
              </Button>
              <Button className="w-full" disabled={!ready} onClick={() => void shareBook({ ...req, format: 'text' })}>
                Share as plain text
              </Button>
              <Line tone="faint">The phone shares Markdown or text, up to 300,000 characters. Longer books, and Word and e-book files, are saved on the computer.</Line>
              <Button className="w-full" disabled={!ready} onClick={() => void exportBook(req)}>
                Save on the computer (all four formats)
              </Button>
              <Line tone="faint">Markdown, Word, e-book and text files go into the project's Exports folder on the computer.</Line>
              {busy && (
                <div className="flex items-center gap-2 text-sm text-faint">
                  <Spinner /> Working…
                </div>
              )}
            </div>
            {result && (
              <div className="space-y-1 rounded-xl border border-border bg-panel-2 p-3">
                <p className="text-[14px] font-medium">Saved in the project's Exports folder</p>
                {result.files.map((f) => (
                  <p key={f} className="text-[13.5px] break-all text-muted">
                    {f}
                  </p>
                ))}
                {result.warnings.map((w) => (
                  <Line key={w} tone="warn">
                    {w}
                  </Line>
                ))}
              </div>
            )}
          </>
        )}
      </div>
    </Sheet>
  )
}
