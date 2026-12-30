import { CloudOff, FileWarning, History, Smartphone } from 'lucide-react'
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode, type RefObject } from 'react'
import { isDirty, isEntryPath, isGone } from '../lib/autosave'
import { readingStyle } from '../lib/readingPrefs'
import { applyPlace, placeFor, placeKey, placeNow } from '../lib/resume'
import { TOO_LARGE } from '../lib/remote'
import { deletedBanner, goneSheet, THROW_AWAY_QUESTION } from '../lib/waiting'
import { wordDiff } from '../lib/wordDiff'
import { useApp } from '../stores/app'
import type { EditorStore } from '../stores/editor'
import { useProject } from '../stores/project'
import { useResume } from '../stores/resume'
import { cn } from '../lib/format'
import { copyText } from '../lib/clipboard'
import { Badge, Button, Sheet, Spinner, Textarea } from './ui'

/** Saved / Saving / Not saved yet, next to the title. */
export function SaveBadge({ store }: { store: EditorStore }) {
  const buffer = store((s) => s.buffer)
  if (!buffer) return null
  if (buffer.readOnly) return <Badge>Read only</Badge>
  if (buffer.conflict) return <Badge tone="danger">Conflict</Badge>
  if (buffer.saving !== null) return <Badge tone="neutral">Saving…</Badge>
  // Typed without the computer: kept on the phone, sent when it answers. The top bar is full at 360 px, so on a narrow
  // screen only the icon shows (the words stay for a screen reader and as the title).
  if (buffer.waiting && isDirty(buffer))
    return (
      <span title="On this phone: not on your computer yet">
        <Badge tone="warn">
          <Smartphone size={12} aria-hidden />
          <span className="max-[400px]:sr-only">On this phone</span>
        </Badge>
      </span>
    )
  if (buffer.error && isDirty(buffer)) return <Badge tone="warn">Not saved</Badge>
  if (isDirty(buffer)) return <Badge tone="neutral">Unsaved</Badge>
  return <Badge tone="ok">Saved</Badge>
}

/** What the owner needs to know about the open file: a failed save, a change on the computer, an old draft. */
export function EditorBanners({ store }: { store: EditorStore }) {
  const buffer = store((s) => s.buffer)
  const offer = store((s) => s.offer)
  const actions = store.getState()
  if (!buffer) return null
  return (
    <div className="space-y-2 px-3 pt-2 empty:hidden">
      {offer && (
        <Banner icon={<History size={16} />} tone="warn" title="You have unsaved text from before">
          <p>
            {offer.fileChanged
              ? 'The file was also changed on the computer since then. If you bring your text back, you will see both versions before anything is replaced.'
              : 'This is what you had written when the app was closed.'}
          </p>
          <div className="mt-2 flex gap-2">
            <Button size="sm" variant="primary" onClick={actions.restoreDraft}>
              Bring it back
            </Button>
            <Button size="sm" onClick={actions.discardDraft}>
              Throw it away
            </Button>
          </div>
        </Banner>
      )}
      {buffer.waiting && isDirty(buffer) && !buffer.conflict && !buffer.error && !offer && (
        <p className="flex items-center gap-1.5 text-[12.5px] text-warn">
          <Smartphone size={14} className="shrink-0" aria-hidden /> Kept on this phone. It is sent when your computer answers.
        </p>
      )}
      {buffer.changedOnDisk === 'deleted' && !buffer.conflict && <RemovedBanner store={store} />}
      {buffer.changedOnDisk === 'changed' && !buffer.conflict && (
        <Banner icon={<FileWarning size={16} />} tone="warn" title="This file changed on the computer">
          <p>You have edits that aren’t saved yet.</p>
          <div className="mt-2 flex flex-wrap gap-2">
            <Button size="sm" onClick={() => void actions.saveNow()}>
              Compare
            </Button>
            <Button size="sm" onClick={() => void actions.loadFromDisk()}>
              Use the computer’s text
            </Button>
          </div>
        </Banner>
      )}
      {buffer.error && !buffer.conflict && !isDirty(buffer) && (
        <Banner icon={<CloudOff size={16} />} tone="warn" title="The last save didn’t go through">
          <p>{buffer.error} Your text is as it was before, and nothing is waiting to be saved.</p>
        </Banner>
      )}
      {buffer.error && !buffer.conflict && isDirty(buffer) && (
        <Banner icon={<CloudOff size={16} />} tone="warn" title="Your changes aren’t saved yet">
          <p>{buffer.error} {buffer.error === TOO_LARGE ? 'Your text stays on this phone until then.' : 'They stay here and I try again.'}</p>
          <div className="mt-2">
            <Button size="sm" onClick={() => void actions.saveNow()}>
              Try now
            </Button>
          </div>
        </Banner>
      )}
    </div>
  )
}

/**
 * The file was removed on the computer while it is open. Loading it again can only fail (there is nothing to load), so
 * the button is Save now, and only with unsaved text: saving brings up the choices (ConflictSheet).
 */
function RemovedBanner({ store }: { store: EditorStore }) {
  const buffer = store((s) => s.buffer)
  if (!buffer) return null
  const words = deletedBanner(isEntryPath(buffer.path), isDirty(buffer))
  return (
    <Banner icon={<FileWarning size={16} />} tone="warn" title={words.title}>
      <p>{words.text}</p>
      {words.button && (
        <div className="mt-2">
          <Button size="sm" onClick={() => void store.getState().saveNow()}>
            {words.button}
          </Button>
        </div>
      )}
    </Banner>
  )
}

function Banner({ icon, title, tone, children }: { icon: ReactNode; title: string; tone: 'warn'; children: ReactNode }) {
  return (
    <div className={cn('rounded-xl border p-3 text-[13.5px]', tone === 'warn' && 'border-warn/40 bg-warn/10 text-body')}>
      <div className="mb-1 flex items-center gap-1.5 font-medium text-warn-text">
        {icon} {title}
      </div>
      {children}
    </div>
  )
}

/**
 * Shown when a save found that the file on the computer is not what the phone started from, or that it is gone.
 * `onClosed` is told the path of the file when the owner's choice closed it (Keep it on this phone, Throw away): the
 * screen that showed it must not stay on an empty page.
 */
export function ConflictSheet({ store, onClosed }: { store: EditorStore; onClosed?: (path: string) => void }) {
  const buffer = store((s) => s.buffer)
  const conflict = buffer?.conflict ?? null
  const keep = store((s) => s.keepMine)
  const useDisk = store((s) => s.useDisk)
  const diskText = conflict?.diskText
  const mine = buffer?.text
  const gone = isGone(buffer)
  const diff = useMemo(() => (!gone && diskText !== undefined && mine !== undefined ? wordDiff(diskText, mine) : []), [gone, diskText, mine])
  if (gone && buffer) return <GoneSheet store={store} onClosed={onClosed} />
  return (
    <Sheet
      open={!!conflict}
      onOpenChange={() => undefined}
      dismissable={false}
      full
      title="The file changed on the computer"
      description="It was changed there after you opened it. Choose which text to keep."
      footer={
        <>
          <Button onClick={useDisk}>Use the computer’s text</Button>
          <Button variant="primary" onClick={() => void keep()}>
            Keep mine
          </Button>
        </>
      }
    >
      {conflict && buffer && (
        <div className="space-y-4 px-4 pb-4">
          <section>
            <h3 className="mb-1 text-[13px] font-medium tracking-wide text-faint uppercase">Changes from the computer’s text to yours</h3>
            <div className="max-h-64 overflow-y-auto rounded-lg bg-panel-2 p-2.5 text-[14px] leading-relaxed whitespace-pre-wrap text-body">
              {diff.map((p, i) =>
                p.kind === 'same' ? (
                  <span key={i}>{p.text.length > 260 ? `${p.text.slice(0, 110)} … ${p.text.slice(-110)}` : p.text}</span>
                ) : p.kind === 'add' ? (
                  <span key={i} className="rounded-sm bg-ok/20 text-text">
                    {p.text}
                  </span>
                ) : (
                  <span key={i} className="rounded-sm bg-danger/15 text-danger-text line-through decoration-1">
                    {p.text}
                  </span>
                )
              )}
            </div>
            <p className="mt-1 text-[12px] text-faint">Green is only in your text. Red, crossed out, is only on the computer.</p>
          </section>
          <section>
            <h3 className="mb-1 text-[13px] font-medium tracking-wide text-faint uppercase">On the computer</h3>
            <div className="max-h-56 overflow-y-auto rounded-lg border border-border p-2.5 text-[14px] leading-relaxed whitespace-pre-wrap text-body">{conflict.diskText || '(empty)'}</div>
          </section>
          <section>
            <h3 className="mb-1 text-[13px] font-medium tracking-wide text-faint uppercase">Yours</h3>
            <div className="max-h-56 overflow-y-auto rounded-lg border border-border p-2.5 text-[14px] leading-relaxed whitespace-pre-wrap text-body">{buffer.text || '(empty)'}</div>
          </section>
          <p className="text-[13px] text-muted">Keeping yours saves it over the computer’s text. The computer keeps a copy of the text it replaces in the file’s history.</p>
        </div>
      )}
    </Sheet>
  )
}

/**
 * The file is gone from the computer (it answered a save with an empty hash). There is nothing to compare, so no diff and
 * no empty "On the computer" box: only the owner's text and what can be done with it. The choices stay in the footer,
 * which does not scroll, so they are reachable on a small screen; throwing away asks in place first.
 */
function GoneSheet({ store, onClosed }: { store: EditorStore; onClosed?: (path: string) => void }) {
  const buffer = store((s) => s.buffer)
  const keepMine = store((s) => s.keepMine)
  const [asking, setAsking] = useState(false)
  const [busy, setBusy] = useState(false)
  const path = buffer?.path ?? ''
  const entry = isEntryPath(path)
  const words = goneSheet(entry)
  // Another file, or another question: the old question does not stay.
  useEffect(() => setAsking(false), [path])
  if (!buffer) return null

  const keepOnPhone = async (): Promise<void> => {
    setBusy(true)
    try {
      // False: it could not be kept here, the owner has been told, and the file stays open.
      if (await store.getState().keepOnPhone()) onClosed?.(path)
    } finally {
      setBusy(false)
    }
  }
  const throwAway = (): void => {
    store.getState().throwAway()
    setAsking(false)
    onClosed?.(path)
  }

  return (
    <Sheet
      open
      onOpenChange={() => undefined}
      dismissable={false}
      full
      title={words.title}
      description={words.description}
      footer={
        asking ? (
          <div className="flex w-full flex-col gap-2">
            <p className="text-[13.5px] text-muted">{THROW_AWAY_QUESTION}</p>
            <div className="flex gap-2">
              <Button className="flex-1" onClick={() => setAsking(false)}>
                Keep it
              </Button>
              <Button className="flex-1" variant="danger" onClick={throwAway}>
                Throw away
              </Button>
            </div>
          </div>
        ) : (
          <div className="flex w-full flex-col gap-2">
            {entry ? (
              <>
                <Button variant="primary" disabled={busy} onClick={() => void keepMine()}>
                  Make it again
                </Button>
                <Button disabled={busy} onClick={() => void keepOnPhone()}>
                  {busy && <Spinner />} Keep it on this phone
                </Button>
              </>
            ) : (
              <Button variant="primary" disabled={busy} onClick={() => void keepOnPhone()}>
                {busy && <Spinner />} Keep it on this phone
              </Button>
            )}
            <div className="flex gap-2">
              <Button className="flex-1" variant="ghost" onClick={() => copyText(buffer.text)}>
                Copy text
              </Button>
              <Button className="flex-1" variant="ghost" disabled={busy} onClick={() => setAsking(true)}>
                Throw away
              </Button>
            </div>
          </div>
        )
      }
    >
      <div className="space-y-4 px-4 pb-4">
        <section>
          <h3 className="mb-1 text-[13px] font-medium tracking-wide text-faint uppercase">Your text</h3>
          <div className="max-h-[45dvh] overflow-y-auto rounded-lg border border-border p-2.5 text-[14px] leading-relaxed whitespace-pre-wrap text-body">
            {buffer.text || '(empty)'}
          </div>
        </section>
        <p className="text-[13px] text-muted">{words.keepHelp}</p>
        {words.makeHelp && <p className="text-[13px] text-muted">{words.makeHelp}</p>}
      </div>
    </Sheet>
  )
}

/**
 * Keeps the place in a scene (lib/resume.ts) and puts it back each time the text box appears or shows another file,
 * without focusing it, so the keyboard stays down. While unsent text is offered back nothing is saved or restored.
 */
function usePlace(store: EditorStore, ref: RefObject<HTMLTextAreaElement | null>, on: boolean, onSelection?: (start: number, end: number) => void) {
  const file = store((s) => (on && s.buffer ? placeKey(s.computerId, s.buffer.folder, s.buffer.path) : null))
  const offered = store((s) => !!s.offer)
  /** The owner tapped or typed in this text: only then is the cursor theirs, and saved. */
  const touched = useRef(false)
  const look = (): { size: string; projectId?: string } => {
    const { textSize, lineSpacing } = useApp.getState()
    const state = useProject.getState().state
    const open = state && state.folder === store.getState().buffer?.folder
    return { size: `${textSize}/${lineSpacing}`, projectId: open ? state.project?.id : undefined }
  }

  useLayoutEffect(() => {
    touched.current = false
    const el = ref.current
    // (A passage picked by Search or Check wins over the kept place.)
    if (!file || !el || offered || store.getState().pendingSelection) return
    const { size, projectId } = look()
    const place = placeFor(useResume.getState().data, file, projectId)
    const at = place ? applyPlace(el, place, size) : null
    if (at === null) {
      // A new text box has its cursor at the very start: without a place of the owner's, Continue would write there. It goes
      // to the end, and the text stays where it is on screen.
      const top = el.scrollTop
      el.setSelectionRange(el.value.length, el.value.length)
      el.scrollTop = top
    }
    // What is on screen now is what Write with AI and Read aloud go by.
    onSelection?.(el.selectionStart, el.selectionEnd)
    // Only when the box appears, shows another file, or an offer was answered: never for typing.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [file, offered])

  return {
    /** The owner tapped in the text (the caret is placed a moment later). */
    touch: (): void => {
      touched.current = true
    },
    /** The text is selected by the app: that cursor is not the owner's. */
    forget: (): void => {
      touched.current = false
    },
    /** Notes the place as it is now; `cursor` with the cursor too, which only the owner's own tap or key does. */
    save: (cursor: boolean): void => {
      const el = ref.current
      const { buffer, offer } = store.getState()
      if (!file || !el || !buffer || offer || el.value !== buffer.text) return
      const { size, projectId } = look()
      const before = placeFor(useResume.getState().data, file, projectId)
      useResume.getState().setPlace(file, placeNow(el, before, { projectId, size, cursor: cursor && touched.current }, Date.now()))
    }
  }
}

/** A multi-line text box that follows the buffer. Its element is handed out so AI actions can read the selection. */
export function BufferTextarea({
  store,
  taRef,
  className,
  placeholder,
  label,
  onSelection,
  onRetry,
  keepPlace = false
}: {
  store: EditorStore
  taRef?: RefObject<HTMLTextAreaElement | null>
  className?: string
  placeholder?: string
  /** What the box is, for a screen reader. */
  label: string
  /** The selection as it was last seen (a button tap can collapse it before the tap is handled). */
  onSelection?: (start: number, end: number) => void
  /** Opens the file again after it could not be opened (the message says why, with a button for this). */
  onRetry?: () => void
  /** The scene editor: scroll and cursor are kept and put back. */
  keepPlace?: boolean
}) {
  const buffer = store((s) => s.buffer)
  const loading = store((s) => s.loading)
  const loadError = store((s) => s.loadError)
  const pending = store((s) => s.pendingSelection)
  const locked = store((s) => !!s.offer || s.leaving || s.applying)
  const own = useRef<HTMLTextAreaElement>(null)
  const ref = taRef ?? own
  const textSize = useApp((s) => s.textSize)
  const lineSpacing = useApp((s) => s.lineSpacing)
  const place = usePlace(store, ref, keepPlace, onSelection)

  useEffect(() => {
    const el = ref.current
    if (!el || !pending || !buffer) return
    place.forget()
    el.focus()
    el.setSelectionRange(pending.from, pending.to)
    // Bring the selected passage into view: scroll by how far down it is.
    const ratio = buffer.text.length ? pending.from / buffer.text.length : 0
    el.scrollTop = Math.max(0, ratio * el.scrollHeight - el.clientHeight / 3)
    store.getState().clearSelection()
  }, [pending, buffer, store, ref])

  if (!buffer) {
    // The file could not be opened (for example: it was never kept on this phone, and the computer can't be reached).
    if (!loading && loadError)
      return (
        <div role="alert" className="flex flex-1 flex-col items-center justify-center gap-3 px-8 text-center">
          <p className="text-[14px] text-muted">{loadError}</p>
          {onRetry && (
            <Button size="sm" onClick={onRetry}>
              Try again
            </Button>
          )}
        </div>
      )
    return <div className="flex flex-1 items-center justify-center text-faint">{loading ? <Spinner /> : null}</div>
  }
  return (
    <Textarea
      ref={ref}
      className={cn('min-h-0 flex-1 resize-none rounded-none border-0 bg-bg px-4 py-3 focus:border-0 focus:ring-0', className)}
      style={readingStyle(textSize, lineSpacing)}
      value={buffer.text}
      readOnly={buffer.readOnly || locked}
      placeholder={placeholder}
      aria-label={label}
      spellCheck
      onChange={(e) => {
        store.getState().edit(e.target.value)
        place.touch()
        place.save(true)
      }}
      onSelect={(e) => {
        onSelection?.(e.currentTarget.selectionStart, e.currentTarget.selectionEnd)
        place.save(true)
      }}
      onPointerUp={(e) => {
        onSelection?.(e.currentTarget.selectionStart, e.currentTarget.selectionEnd)
        place.touch()
      }}
      onClick={() => {
        place.touch()
        place.save(true)
      }}
      onKeyUp={(e) => {
        onSelection?.(e.currentTarget.selectionStart, e.currentTarget.selectionEnd)
        place.touch()
        place.save(true)
      }}
      onScroll={() => place.save(false)}
      onBlur={(e) => onSelection?.(e.currentTarget.selectionStart, e.currentTarget.selectionEnd)}
    />
  )
}
