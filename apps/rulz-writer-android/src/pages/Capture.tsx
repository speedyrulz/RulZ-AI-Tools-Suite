import { ArrowLeft, CloudOff } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { toast } from 'sonner'
import { Button, Field, IconButton, Select, Textarea, TopBar } from '../components/ui'
import { cleanNote, defaultEntry, defaultProject, INBOX_NAME, findInbox, type EntryChoice, type ProjectChoice } from '../lib/capture'
import { useCapture } from '../stores/capture'
import { useLink } from '../stores/link'
import { useProject } from '../stores/project'
import { useUi } from '../stores/ui'

/** Quick note: text from the Share sheet or the shortcut, added to the end of a Bible entry. */
export function Capture() {
  const back = useUi((s) => s.back)
  const computerId = useLink((s) => s.currentId) ?? ''
  const computerName = useLink((s) => s.computers.find((c) => c.id === s.currentId)?.name) ?? 'your computer'
  const connected = useLink((s) => s.state.kind === 'connected')
  const live = useProject((s) => s.projects)
  const loadList = useProject((s) => s.loadList)
  const cachedProjects = useCapture((s) => s.cache.projects[computerId])
  const lastCapture = useCapture((s) => s.lastCapture[computerId])
  const lastOpened = useCapture((s) => s.lastOpened[computerId])
  const incoming = useCapture((s) => s.incoming)
  const openFolder = useProject((s) => s.state?.folder)

  const [text, setText] = useState('')
  const [folder, setFolder] = useState('')
  const [entryId, setEntryId] = useState('')
  const [entries, setEntries] = useState<EntryChoice[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [kept, setKept] = useState<string | null>(null)
  const touched = useRef(false)
  const handled = useRef(0)
  const submitting = useRef(false)

  // Shared text lands in the box; text shared while the screen is open is added under what is there.
  useEffect(() => {
    if (!incoming || incoming.id === handled.current) return
    handled.current = incoming.id
    setText((prev) => (prev.trim() ? `${prev.replace(/\s+$/, '')}\n\n${incoming.text}` : incoming.text))
    setKept(null)
    useCapture.getState().clearIncoming()
  }, [incoming])

  useEffect(() => {
    if (connected) void loadList()
  }, [connected, loadList])

  const projects: ProjectChoice[] = useMemo(() => (live.length ? live.map((p) => ({ folder: p.folder, title: p.title })) : (cachedProjects ?? [])), [live, cachedProjects])
  useEffect(() => {
    if (connected && live.length) useCapture.getState().rememberProjects(projects)
  }, [connected, live.length, projects])

  // The project: the last one a note went to, else the one opened last.
  useEffect(() => {
    if (folder && projects.some((p) => p.folder === folder)) return
    setFolder(defaultProject(projects, lastCapture, lastOpened ?? openFolder))
  }, [projects, folder, lastCapture, lastOpened, openFolder])

  // The entries of that project; the Inbox unless the writer picked another one.
  useEffect(() => {
    touched.current = false
    setEntries([])
    setEntryId('')
    if (!folder) return
    let alive = true
    void useCapture.getState().loadEntries(folder).then((list) => {
      if (!alive || !list) return
      setEntries(list)
      if (!touched.current) setEntryId(defaultEntry(list))
    })
    return () => {
      alive = false
    }
  }, [folder, connected])

  const hasInbox = !!findInbox(entries)
  const sorted = useMemo(() => [...entries].sort((a, b) => a.name.localeCompare(b.name)), [entries])
  const entryName = entryId ? (entries.find((e) => e.id === entryId)?.name ?? INBOX_NAME) : INBOX_NAME
  const projectTitle = projects.find((p) => p.folder === folder)?.title ?? ''
  const canAdd = !busy && !!folder && !!cleanNote(text)

  const add = async (): Promise<void> => {
    if (submitting.current || !canAdd) return
    submitting.current = true
    setBusy(true)
    setError('')
    try {
      const result = await useCapture.getState().submit({ folder, projectTitle, entryId: entryId || null, entryName, text })
      if (result.status === 'added') {
        toast.success(`Added to ${entryName}.`)
        back()
      } else if (result.status === 'queued') {
        setKept(entryName)
      } else {
        setError(result.error)
      }
    } finally {
      submitting.current = false
      setBusy(false)
    }
  }

  return (
    <div className="flex h-full flex-col">
      <TopBar>
        <IconButton label="Cancel" onClick={back}>
          <ArrowLeft size={21} />
        </IconButton>
        <div className="min-w-0 flex-1 px-1">
          <h1 className="font-[family-name:var(--font-display)] text-[17px] font-semibold">Quick note</h1>
          <p className="truncate text-[12px] text-faint">For {computerName}</p>
        </div>
      </TopBar>
      <div className="px-safe pb-safe min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-lg space-y-4 px-4 py-4">
          {kept !== null ? (
            <>
              <p className="rounded-xl border border-border bg-panel p-4 text-[15px]">Saved on the phone. It is added to {kept} when the computer is reachable.</p>
              <Button size="lg" variant="primary" className="w-full" onClick={back}>
                Done
              </Button>
            </>
          ) : (
            <>
              <Field label="Note">
                <Textarea autoFocus={!text} rows={8} value={text} onChange={(e) => setText(e.target.value)} placeholder="Write or paste the note" />
              </Field>
              <Field label="Project">
                <Select value={folder} onChange={(e) => setFolder(e.target.value)} disabled={projects.length === 0} aria-label="Project">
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
                    setEntryId(e.target.value)
                  }}
                  disabled={!folder}
                  aria-label="Bible entry"
                >
                  {!hasInbox && <option value="">{INBOX_NAME} (made when the note is added)</option>}
                  {sorted.map((e) => (
                    <option key={e.id} value={e.id}>
                      {e.name}
                    </option>
                  ))}
                </Select>
              </Field>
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
              <Button className="w-full" onClick={back}>
                Cancel
              </Button>
            </>
          )}
        </div>
      </div>
    </div>
  )
}
