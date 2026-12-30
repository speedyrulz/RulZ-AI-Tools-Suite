import { MessagesSquare, Plus, Redo2, Trash2, Undo2 } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { toast } from 'sonner'
import type { BibleEntry, BibleKind } from '@shared/novel'
import { untouched } from '../lib/autosave'
import { entryPath, stillOpenAfterRefusal } from '../lib/outlineOps'
import { errorMessage } from '../lib/format'
import { link } from '../lib/remote'
import { entrySheetLine, needsComputerLine } from '../lib/waiting'
import { historyLocked, useEntry } from '../stores/editor'
import { useProject } from '../stores/project'
import { useUi } from '../stores/ui'
import { BufferTextarea, ConflictSheet, EditorBanners, SaveBadge } from './EditorParts'
import { WhyOff } from './NeedsComputer'
import { Badge, Button, Field, Input, IconButton, Select, Sheet } from './ui'

const KINDS: { value: BibleKind; label: string; plural: string }[] = [
  { value: 'character', label: 'Character', plural: 'Characters' },
  { value: 'place', label: 'Place', plural: 'Places' },
  { value: 'lore', label: 'Lore', plural: 'Lore' },
  { value: 'other', label: 'Other', plural: 'Other' }
]

/** The story bible: entries by kind, opened as their own file (front matter and all). */
export function BibleTab() {
  const state = useProject((s) => s.state)
  const [openId, setOpenId] = useState<string | null>(null)
  const [adding, setAdding] = useState(false)
  // The project comes from the phone's copy: entries can be read and written, but not made or deleted.
  const fromCopy = useProject((s) => s.fromCopy)
  // An entry asked for (a waiting text on the Projects page, a search result): its sheet opens by itself, also when
  // this tab is already on screen.
  const wanted = useUi((s) => s.wantedEntry)
  useEffect(() => {
    if (wanted === null) return
    const id = useUi.getState().takeWantedEntry()
    if (id) setOpenId(id)
  }, [wanted])
  if (!state) return null

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-lg space-y-5 px-4 py-4">
        <Button className="w-full" disabled={fromCopy} onClick={() => setAdding(true)}>
          <Plus size={17} /> New entry
        </Button>
        {fromCopy && <WhyOff>{needsComputerLine('entries')}</WhyOff>}
        {state.bible.length === 0 && <p className="py-8 text-center text-[14px] text-faint">The story bible is empty. Add characters, places and notes the AI should know about.</p>}
        {KINDS.map((k) => {
          const entries = state.bible.filter((e) => e.kind === k.value)
          if (!entries.length) return null
          return (
            <section key={k.value} className="rounded-2xl border border-border bg-panel p-1.5">
              <h2 className="px-3 pt-2 pb-1 text-[13px] font-medium tracking-wide text-faint uppercase">{k.plural}</h2>
              {entries.map((e) => (
                <button key={e.id} className="flex w-full items-center gap-2 rounded-xl px-3 py-2.5 text-left active:bg-hover" onClick={() => setOpenId(e.id)}>
                  <span className="min-w-0 flex-1">
                    <span className="block truncate text-[15px] font-medium">{e.name}</span>
                    {e.aliases.length > 0 && <span className="block truncate text-[12.5px] text-faint">Also: {e.aliases.join(', ')}</span>}
                  </span>
                  {e.always && <Badge tone="accent">Always</Badge>}
                  {e.problems.length > 0 && <Badge tone="warn">Check</Badge>}
                </button>
              ))}
            </section>
          )
        })}
      </div>
      <EntrySheet id={openId} onClose={() => setOpenId(null)} onStillOpen={setOpenId} />
      <NewEntrySheet open={adding} onOpenChange={setAdding} onCreated={(e) => setOpenId(e.id)} />
    </div>
  )
}

function NewEntrySheet({ open, onOpenChange, onCreated }: { open: boolean; onOpenChange: (o: boolean) => void; onCreated: (e: BibleEntry) => void }) {
  const [name, setName] = useState('')
  const [kind, setKind] = useState<BibleKind>('character')
  const [busy, setBusy] = useState(false)
  const create = async (): Promise<void> => {
    const folder = useProject.getState().state?.folder
    if (!folder || !name.trim() || busy) return
    setBusy(true)
    try {
      const entry = await link.invoke('novel:createEntry', folder, name.trim(), kind)
      setName('')
      onOpenChange(false)
      await useProject.getState().reopen()
      onCreated(entry)
    } catch (e) {
      toast.error(errorMessage(e))
    } finally {
      setBusy(false)
    }
  }
  return (
    <Sheet
      open={open}
      onOpenChange={onOpenChange}
      title="New entry"
      footer={
        <>
          <Button onClick={() => onOpenChange(false)}>Cancel</Button>
          <Button variant="primary" disabled={!name.trim() || busy} onClick={() => void create()}>
            Create
          </Button>
        </>
      }
    >
      <div className="space-y-4 px-4 pb-4">
        <Field label="Name">
          <Input autoFocus value={name} onChange={(e) => setName(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && !e.nativeEvent.isComposing && void create()} placeholder="Mara Venn" />
        </Field>
        <Field label="Kind">
          <Select value={kind} onChange={(e) => setKind(e.target.value as BibleKind)}>
            {KINDS.map((k) => (
              <option key={k.value} value={k.value}>
                {k.label}
              </option>
            ))}
          </Select>
        </Field>
      </div>
    </Sheet>
  )
}

/** One entry file. The front matter (name, aliases, triggers…) is part of the text and is saved as it is. */
/** `onStillOpen`: another entry could not be let go of, so that one is shown. */
function EntrySheet({ id, onClose, onStillOpen }: { id: string | null; onClose: () => void; onStillOpen: (id: string) => void }) {
  const state = useProject((s) => s.state)
  const entry = state?.bible.find((e) => e.id === id)
  const buffer = useEntry((s) => s.buffer)
  const canUndo = useEntry((s) => s.canUndo)
  const canRedo = useEntry((s) => s.canRedo)
  const historyOff = useEntry(historyLocked)
  const [confirm, setConfirm] = useState(false)
  const fromCopy = useProject((s) => s.fromCopy)
  const setCharacter = useUi((s) => s.setCharacter)
  const setTab = useUi((s) => s.setTab)

  /** The hash the entry's file was opened with; null when that is not known (it was open already, or is not yet). */
  const opened = useRef<string | null>(null)

  useEffect(() => {
    opened.current = null
    if (!id || !state) return
    const { folder } = state
    let shown = true
    const wasOpen = useEntry.getState().buffer?.path === entryPath(id)
    void useEntry.getState().open(folder, entryPath(id)).then((ok) => {
      if (ok) {
        const b = useEntry.getState().buffer
        if (shown && !wasOpen && b?.path === entryPath(id)) opened.current = b.baseHash
        return
      }
      // (An entry stays open when the tab was left without closing its sheet, by a pairing link for example.)
      const entries = (useProject.getState().state?.bible ?? []).map((e) => ({ id: e.id, path: entryPath(e.id) }))
      const still = stillOpenAfterRefusal(entries, { folder, id }, shown ? id : null, useEntry.getState().buffer)
      if (still) onStillOpen(still)
    })
    return () => {
      shown = false
    }
    // Opens when the id changes; the project folder is stable while an entry is open.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id])

  const close = async (): Promise<boolean> => {
    const same = id !== null && !useProject.getState().fromCopy && untouched(useEntry.getState().buffer, entryPath(id), opened.current)
    // Stays open while a conflict waits for an answer: its sheet is shown instead.
    if (!(await useEntry.getState().leave())) return false
    onClose()
    // The list shows names and flags from the file, which may have changed (not when it was only read).
    if (!same) void useProject.getState().reopen()
    return true
  }

  return (
    <>
      <Sheet
        full
        open={!!id}
        onOpenChange={(o) => !o && void close()}
        title={entry?.name ?? id ?? ''}
        description={entry ? KINDS.find((k) => k.value === entry.kind)?.label : undefined}
      >
        <div className="flex h-full min-h-[40dvh] flex-col">
          <div className="flex items-center gap-2 px-4 pb-2">
            <SaveBadge store={useEntry} />
            <div className="flex-1" />
            <IconButton label="Undo" className="size-9" disabled={!canUndo || historyOff} onClick={() => useEntry.getState().undo()}>
              <Undo2 size={17} />
            </IconButton>
            <IconButton label="Redo" className="size-9" disabled={!canRedo || historyOff} onClick={() => useEntry.getState().redo()}>
              <Redo2 size={17} />
            </IconButton>
            {entry?.kind === 'character' && (
              <Button
                size="sm"
                disabled={fromCopy}
                onClick={async () => {
                  if (!(await close())) return
                  setCharacter(entry.id)
                  setTab('interview')
                }}
              >
                <MessagesSquare size={15} /> Interview
              </Button>
            )}
            <Button size="sm" variant="danger" disabled={fromCopy} onClick={() => setConfirm(true)}>
              <Trash2 size={15} /> Delete
            </Button>
          </div>
          {fromCopy && <WhyOff className="px-4 pb-1">{entrySheetLine(entry?.kind === 'character')}</WhyOff>}
          <EditorBanners store={useEntry} />
          {entry?.problems.length ? <p className="px-4 pt-2 text-[12.5px] text-warn">{entry.problems.join(' ')}</p> : null}
          <BufferTextarea store={useEntry} label="Entry text" className="min-h-[30dvh]" onRetry={() => state && void useEntry.getState().open(state.folder, entryPath(id!))} />
          {buffer && <p className="px-4 py-2 text-[12px] text-faint">The lines between the dashes at the top set the name, aliases and when the AI sees this entry. Change them with care.</p>}
        </div>
      </Sheet>
      {/* The entry was removed on the computer and the owner kept or threw away the text: the entry is closed, so its sheet is too. */}
      <ConflictSheet store={useEntry} onClosed={onClose} />
      <Sheet
        open={confirm}
        onOpenChange={setConfirm}
        title={`Delete “${entry?.name ?? ''}”?`}
        footer={
          <>
            <Button onClick={() => setConfirm(false)}>Cancel</Button>
            <Button
              variant="danger"
              onClick={async () => {
                setConfirm(false)
                if (!entry) return
                // The store saves unsent text first (so it is in the trash there), then lets the editor go. What the computer did
                // not take stays on this phone, in the list of waiting texts.
                if (await useProject.getState().deleteEntry(entry.id)) {
                  onClose()
                  toast.success('Deleted.')
                }
              }}
            >
              Delete
            </Button>
          </>
        }
      >
        <p className="px-4 pb-4 text-[15px] text-muted">The entry goes to this project’s trash on the computer. You can restore it from Trash, under Chapters and scenes.</p>
      </Sheet>
    </>
  )
}
