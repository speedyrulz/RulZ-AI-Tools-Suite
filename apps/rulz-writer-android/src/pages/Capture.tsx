import * as DialogPrimitive from '@radix-ui/react-dialog'
import { ArrowLeft, CloudOff, Copy } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { toast } from 'sonner'
import { copyText } from '../lib/clipboard'
import { Button, Field, IconButton, Select, Textarea, TopBar } from '../components/ui'
import {
  captureBack,
  cleanNote,
  closedToast,
  defaultEntry,
  defaultProject,
  draftAfterAdd,
  findInbox,
  INBOX_NAME,
  nextEntryChoice,
  nextProjectChoice,
  submitMessage,
  takesNextShare,
  type EntryChoice,
  type ProjectChoice
} from '../lib/capture'
import { useCapture } from '../stores/capture'
import { useLink } from '../stores/link'
import { useProject } from '../stores/project'
import { useUi } from '../stores/ui'

/** What the Android back button does while the layer is open; set by the open layer. */
let backHandler: (() => void) | null = null

/** The back button: closes the quick note layer, asking first when the text in the box would be lost. */
export function requestCaptureBack(): void {
  if (backHandler) backHandler()
  else useUi.getState().closeCapture()
}

/**
 * Quick note as a layer over the current view: the pages underneath keep their state (forms, open sheets). It is a
 * modal dialog of its own, so it stacks over an open sheet the same way a second sheet would (Radix keeps one stack
 * of layers and focus scopes): the newest layer takes the pointer and the focus.
 */
export function CaptureOverlay() {
  const open = useUi((s) => s.captureOpen)
  return (
    <DialogPrimitive.Root open={open} onOpenChange={(o) => !o && requestCaptureBack()}>
      <DialogPrimitive.Portal>
        <DialogPrimitive.Content
          aria-describedby={undefined}
          className="fixed inset-0 z-[60] flex flex-col bg-bg focus:outline-none"
          // Nothing is outside a full-screen layer, except toasts: touching one must not close it.
          onPointerDownOutside={(e) => e.preventDefault()}
          onInteractOutside={(e) => e.preventDefault()}
          onEscapeKeyDown={(e) => {
            e.preventDefault()
            requestCaptureBack()
          }}
        >
          <DialogPrimitive.Title className="sr-only">Quick note</DialogPrimitive.Title>
          <CaptureBody />
        </DialogPrimitive.Content>
      </DialogPrimitive.Portal>
    </DialogPrimitive.Root>
  )
}

/** The entry choice while the chosen entry is gone: nothing is chosen until the writer picks one. */
const GONE = '\u0000gone'

/** Where the last note went, shown after it was kept on the phone (or refused). */
type Outcome = { kind: 'kept' | 'refused'; message: string }

/** Quick note: text from the Share sheet or the shortcut, added to the end of a Bible entry. */
export function CaptureBody() {
  const close = useUi((s) => s.closeCapture)
  const linkLoaded = useLink((s) => s.loaded)
  const currentId = useLink((s) => s.currentId)
  const computerId = currentId ?? ''
  const computerName = useLink((s) => s.computers.find((c) => c.id === s.currentId)?.name) ?? 'your computer'
  const connected = useLink((s) => s.state.kind === 'connected')
  const live = useProject((s) => s.projects)
  const loadList = useProject((s) => s.loadList)
  const cachedProjects = useCapture((s) => s.cache.projects[computerId])
  const lastCapture = useCapture((s) => s.lastCapture[computerId])
  const lastOpened = useCapture((s) => s.lastOpened[computerId])
  const incoming = useCapture((s) => s.incoming)
  const openFolder = useProject((s) => s.state?.folder)

  // The first shared text is in the box from the start; it leaves the store's list once the layer is on screen.
  const [text, setText] = useState(() => useCapture.getState().incoming[0]?.text ?? '')
  const shown = useRef(useCapture.getState().incoming[0]?.id ?? 0)
  const [folder, setFolder] = useState('')
  const [entryId, setEntryId] = useState('')
  const [entries, setEntries] = useState<EntryChoice[]>([])
  const [gone, setGone] = useState<string | null>(null)
  /** The note being added: 'saving' until it is kept on the phone, then 'kept' while it is on its way. */
  const [phase, setPhase] = useState<'idle' | 'saving' | 'kept'>('idle')
  const busy = phase !== 'idle'
  const [error, setError] = useState('')
  const [outcome, setOutcome] = useState<Outcome | null>(null)
  const [asking, setAsking] = useState(false)
  const touched = useRef(false)
  const submitting = useRef(false)
  /** The text of the note being added (the box stays editable meanwhile). */
  const submitted = useRef('')
  /**
   * Which draft is in the box: a new number each time a shared text comes in, or the box is emptied for the next one or
   * discarded. An add clears the box only while it still holds its own draft (two shares can have the same text).
   */
  const draftGen = useRef(0)
  const submittedGen = useRef(-1)
  /** The text in the box now, for an add that finishes after more typing. */
  const textRef = useRef(text)
  textRef.current = text
  /** False once the layer has closed: an add that finishes later only reports how it went. */
  const alive = useRef(true)
  useEffect(() => {
    alive.current = true
    return () => {
      alive.current = false
    }
  }, [])
  /** The computer the project choice was made for: another computer starts again. */
  const chosenFor = useRef<string | null>(null)

  const hasText = !!cleanNote(text)

  // What is in the box and not kept as a note is kept by the store, for when Android closes the app. (Before the effect
  // below, which takes a shared text off the store's list.)
  useEffect(() => {
    useCapture.getState().setBox(phase === 'kept' ? draftAfterAdd(submitted.current, text, draftGen.current === submittedGen.current) : text)
  }, [text, phase])

  // Shared text: the next one goes in the box once it is empty and the note being added (if any) is kept on the phone;
  // a text is never merged into another one or dropped. A share during the "saved on the phone" message starts a new
  // note. (An add that finishes later keeps the text in the box: it is not the text that was added.)
  useEffect(() => {
    if (shown.current) {
      useCapture.getState().dropIncoming(shown.current)
      shown.current = 0
    }
    if (!takesNextShare({ phase, asking, text, waiting: incoming.length })) return
    const next = incoming[0]
    draftGen.current++
    setText(next.text)
    setError('')
    useCapture.getState().setBox(next.text)
    useCapture.getState().dropIncoming(next.id)
  }, [incoming, phase, asking, text])

  // The Android back button (and Escape, and Cancel): asks before dropping text that was not added, closes the question
  // when it is showing, and waits only while a note being added is not yet kept on the phone. With another shared text
  // waiting, it comes next instead of the layer closing (as after an add or a discard).
  const requestClose = (): void => {
    const step = captureBack({
      asking,
      phase,
      text,
      submitted: submitted.current,
      waiting: useCapture.getState().incoming.length,
      sameDraft: draftGen.current === submittedGen.current
    })
    if (step === 'wait') return
    if (step === 'keep-writing') setAsking(false)
    else if (step === 'ask') setAsking(true)
    else if (step === 'next') {
      // The box empties (the note in it is kept); the next shared text goes in once nothing is being added.
      draftGen.current++
      setText('')
      setError('')
    } else close()
  }
  const requestRef = useRef(requestClose)
  requestRef.current = requestClose
  useEffect(() => {
    backHandler = () => requestRef.current()
    return () => {
      backHandler = null
    }
  }, [])

  useEffect(() => {
    if (connected && currentId) void loadList()
  }, [connected, currentId, loadList])

  const projects: ProjectChoice[] = useMemo(() => (live.length ? live.map((p) => ({ folder: p.folder, title: p.title })) : (cachedProjects ?? [])), [live, cachedProjects])
  useEffect(() => {
    if (connected && live.length) useCapture.getState().rememberProjects(projects)
  }, [connected, live.length, projects])

  // The project: kept through reconnects and list refreshes; chosen again for another computer or when it is gone.
  useEffect(() => {
    const reset = chosenFor.current !== computerId
    chosenFor.current = computerId
    setFolder((f) => nextProjectChoice(reset ? '' : f, projects, defaultProject(projects, lastCapture, lastOpened ?? openFolder), reset))
  }, [projects, computerId, lastCapture, lastOpened, openFolder])

  // Another project (or computer) starts on its Inbox.
  useEffect(() => {
    touched.current = false
    const cached = folder ? (useCapture.getState().cachedEntries(folder) ?? []) : []
    setEntryId(defaultEntry(cached))
    setGone(null)
    setEntries(cached)
  }, [folder, computerId])

  // Its entries, loaded again after a reconnect; the writer's choice stays unless its entry is gone.
  const entriesRef = useRef(entries)
  entriesRef.current = entries
  const entryRef = useRef(entryId)
  entryRef.current = entryId
  useEffect(() => {
    if (!folder) return
    let alive = true
    void useCapture.getState().loadEntries(folder).then((list) => {
      if (!alive || !list) return
      // Still waiting for the writer to choose again after the chosen entry went away.
      if (entryRef.current === GONE) {
        setEntries(list)
        return
      }
      const id = entryRef.current
      const name = entriesRef.current.find((e) => e.id === id)?.name ?? list.find((e) => e.id === id)?.name ?? ''
      const next = nextEntryChoice({ entryId: id, touched: touched.current, name }, list)
      setEntries(list)
      setEntryId(next.gone ? GONE : next.entryId)
      if (next.gone) setGone(next.gone)
    })
    return () => {
      alive = false
    }
  }, [folder, connected, computerId])

  const inbox = findInbox(entries)
  const sorted = useMemo(() => [...entries].sort((a, b) => a.name.localeCompare(b.name)), [entries])
  const entryName = entryId ? (entries.find((e) => e.id === entryId)?.name ?? INBOX_NAME) : INBOX_NAME
  const projectTitle = projects.find((p) => p.folder === folder)?.title ?? ''
  const canAdd = !busy && !!folder && hasText && !gone && entryId !== GONE

  const add = async (): Promise<void> => {
    if (submitting.current || !canAdd || !currentId) return
    submitting.current = true
    const sent = text
    submitted.current = sent
    submittedGen.current = draftGen.current
    setPhase('saving')
    setError('')
    setOutcome(null)
    try {
      const target = entryName
      const result = await useCapture.getState().submit({
        computerId: currentId,
        folder,
        projectTitle,
        entryId: entryId || null,
        entryName: target,
        inbox: !entryId || entryId === inbox?.id,
        text: sent,
        // Kept on the phone: Back and Cancel work again while it is on its way.
        onKept: () => {
          if (!alive.current) return
          // It is a note on the phone now: the box must not bring it back after a restart.
          useCapture.getState().setBox(draftAfterAdd(sent, textRef.current, draftGen.current === submittedGen.current))
          setPhase('kept')
        }
      })
      if (!alive.current) {
        // The layer was closed while the note was on its way (it was kept on the phone): only say how it went.
        const said = closedToast(result, target, computerName)
        if (said?.kind === 'success') toast.success(said.text)
        else if (said?.kind === 'info') toast.info(said.text)
        else if (said) toast.error(said.text)
        return
      }
      if (result.status === 'failed') {
        // Nothing was kept: the text stays in the box.
        setError(result.error)
        return
      }
      // Text typed while the note was being added stays in the box, as the next note, and so does a shared text that
      // came in meanwhile (even with the same text).
      const left = draftAfterAdd(sent, textRef.current, draftGen.current === submittedGen.current)
      setText(left)
      if (result.status === 'added') {
        toast.success(`Added to ${target}.`)
        if (left === '' && !useCapture.getState().incoming.length) close()
        return
      }
      // Refused, or kept on the phone (waiting, held, behind a refused note, or not confirmed yet).
      setOutcome(submitMessage(result, target, computerName))
    } finally {
      submitting.current = false
      if (alive.current) setPhase('idle')
    }
  }

  const header = (
    <TopBar>
      <IconButton label="Cancel" onClick={requestClose}>
        <ArrowLeft size={21} />
      </IconButton>
      <div className="min-w-0 flex-1 px-1">
        <h1 className="font-[family-name:var(--font-display)] text-[17px] font-semibold">Quick note</h1>
        {currentId && <p className="truncate text-[12px] text-faint">For {computerName}</p>}
      </div>
    </TopBar>
  )

  let body
  if (!linkLoaded) {
    body = <p className="py-10 text-center text-sm text-faint">Starting…</p>
  } else if (asking) {
    body = (
      <>
        <p className="rounded-xl border border-border bg-panel p-4 text-[15px]">Discard this note? It is not added anywhere.</p>
        <Button size="lg" variant="primary" className="w-full" onClick={() => setAsking(false)}>
          Keep writing
        </Button>
        <Button
          variant="danger"
          className="w-full"
          onClick={() => {
            setAsking(false)
            draftGen.current++
            setText('')
            setError('')
            // Another shared text waiting comes next; otherwise the layer closes.
            if (!useCapture.getState().incoming.length) close()
          }}
        >
          Discard
        </Button>
      </>
    )
  } else if (!currentId) {
    // Nothing is kept without a computer: the text can only be copied.
    body = (
      <>
        <Field label="Note">
          <Textarea rows={8} value={text} onChange={(e) => setText(e.target.value)} placeholder="Write or paste the note" />
        </Field>
        <p className="rounded-xl border border-border bg-panel p-4 text-[15px]">Add a computer first. Notes are added to the Bible of a project on your computer; copy the text to keep it until then.</p>
        <Button size="lg" variant="primary" className="w-full" disabled={!hasText} onClick={() => copyText(text)}>
          <Copy size={17} /> Copy
        </Button>
        <Button className="w-full" onClick={requestClose}>
          Close
        </Button>
      </>
    )
  } else if (outcome && !hasText) {
    body = (
      <>
        <p className={outcome.kind === 'refused' ? 'rounded-lg border border-danger-border bg-danger-bg p-3 text-[14px] text-danger-text' : 'rounded-xl border border-border bg-panel p-4 text-[15px]'}>
          {outcome.message}
        </p>
        <Button size="lg" variant="primary" className="w-full" onClick={requestClose}>
          Done
        </Button>
        <Button className="w-full" onClick={() => setOutcome(null)}>
          Write another note
        </Button>
      </>
    )
  } else {
    body = (
      <>
        {outcome && <p className="rounded-xl border border-border bg-panel p-3 text-[13px] text-muted">{outcome.message}</p>}
        <Field label="Note">
          <Textarea autoFocus={!text} rows={8} value={text} onChange={(e) => setText(e.target.value)} placeholder="Write or paste the note" />
        </Field>
        {incoming.length > 0 && (
          <p className="text-[13px] text-muted">
            {incoming.length === 1 ? 'Another shared text waits' : `${incoming.length} more shared texts wait`}: it comes next, as a note of its own.
          </p>
        )}
        <Field label="Project">
          <Select value={folder} onChange={(e) => setFolder(e.target.value)} disabled={projects.length === 0 || busy} aria-label="Project">
            {projects.length === 0 && <option value="">No projects yet</option>}
            {projects.map((p) => (
              <option key={p.folder} value={p.folder}>
                {p.title}
              </option>
            ))}
          </Select>
        </Field>
        <Field label="Add to">
          <Select
            value={entryId}
            onChange={(e) => {
              touched.current = true
              setGone(null)
              setEntryId(e.target.value)
            }}
            disabled={!folder || busy}
            aria-label="Bible entry"
          >
            {entryId === GONE && (
              <option value={GONE} disabled>
                Choose an entry
              </option>
            )}
            {!inbox && <option value="">{INBOX_NAME} (made when the note is added)</option>}
            {sorted.map((e) => (
              <option key={e.id} value={e.id}>
                {e.name}
              </option>
            ))}
          </Select>
        </Field>
        {gone && <p className="text-[13px] text-warn">“{gone}” is not in the project any more. Choose where the note goes.</p>}
        {!connected && (
          <p className="flex items-start gap-2 text-[13px] text-warn">
            <CloudOff size={16} className="mt-0.5 shrink-0" />
            {computerName} is not reachable right now. The note is kept on the phone and added when it is.
          </p>
        )}
        {!connected && projects.length === 0 && <p className="text-[13px] text-faint">The projects are listed once the phone has reached the computer.</p>}
        {error && <p className="rounded-lg border border-danger-border bg-danger-bg p-3 text-[14px] text-danger-text">{error}</p>}
        <Button size="lg" variant="primary" className="w-full" disabled={!canAdd} onClick={() => void add()}>
          Add note
        </Button>
        <Button className="w-full" disabled={phase === 'saving'} onClick={requestClose}>
          Cancel
        </Button>
      </>
    )
  }

  return (
    <div className="flex h-full flex-col">
      {header}
      <div className="px-safe pb-safe min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-lg space-y-4 px-4 py-4">{body}</div>
      </div>
    </div>
  )
}
