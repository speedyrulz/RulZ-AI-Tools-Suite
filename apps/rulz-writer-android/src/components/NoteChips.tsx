import { BookmarkPlus, Check, Pencil, Plus, Settings2, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { addToNote, type SavedNote } from '../lib/savedNotes'
import { useSavedNotes } from '../stores/savedNotes'
import { AskFirst } from './ResultParts'
import { Button, Sheet, Textarea } from './ui'

/** Saved instructions under a note: a tap adds one to it. */
export function NoteChips({ note, onChange }: { note: string; onChange: (note: string) => void }) {
  const notes = useSavedNotes((s) => s.notes)
  const [managing, setManaging] = useState(false)
  // (Read again when it failed before.)
  useEffect(() => void useSavedNotes.getState().ready(), [])
  const typed = note.trim()
  return (
    <div className="space-y-1">
      {notes.length > 0 && (
        <div role="group" aria-label="Saved instructions" className="flex flex-wrap gap-1.5">
          {notes.map((n) => (
            <button
              key={n.id}
              className="inline-flex h-11 max-w-full items-center gap-1.5 rounded-full border border-border bg-panel-2 px-3 text-[13.5px] active:border-accent/50 active:bg-hover"
              aria-label={`Add to the note: ${n.text}`}
              onClick={() => onChange(addToNote(note, n.text))}
            >
              <Plus size={14} className="shrink-0 text-muted" aria-hidden />
              <span className="max-w-56 truncate">{n.text}</span>
            </button>
          ))}
        </div>
      )}
      <div className="-ml-3 flex flex-wrap">
        {typed && !notes.some((n) => n.text === typed) && (
          <Button size="sm" variant="ghost" className="h-11" onClick={() => useSavedNotes.getState().add(typed)}>
            <BookmarkPlus size={15} /> Save this note
          </Button>
        )}
        <Button size="sm" variant="ghost" className="h-11" onClick={() => setManaging(true)}>
          <Settings2 size={15} /> Saved instructions
        </Button>
      </div>
      <ManageNotes open={managing} onOpenChange={setManaging} />
    </div>
  )
}

const NEW = 'new'

function ManageNotes({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const notes = useSavedNotes((s) => s.notes)
  const unread = useSavedNotes((s) => s.unread)
  const fresh = useSavedNotes((s) => s.drafts[NEW] ?? '')
  const { add, setDraft } = useSavedNotes.getState()
  return (
    <Sheet open={open} onOpenChange={onOpenChange} title="Saved instructions" description="One list for all your projects. A tap adds one to your note.">
      <div className="space-y-3 px-4 pb-4">
        {unread && <p className="text-[13.5px] text-warn">Your saved instructions could not be read just now. What you add joins them once they can be.</p>}
        {notes.length === 0 && !unread && <p className="text-[13.5px] text-faint">None yet.</p>}
        <ul className="space-y-2">
          {notes.map((n) => (
            <SavedRow key={n.id} saved={n} />
          ))}
        </ul>
        <div className="space-y-2">
          <Textarea rows={2} aria-label="New instruction" placeholder="New instruction" value={fresh} onChange={(e) => setDraft(NEW, e.target.value || undefined)} />
          <div className="flex justify-end">
            <Button
              disabled={!fresh.trim()}
              onClick={() => {
                add(fresh)
                setDraft(NEW, undefined)
              }}
            >
              <Plus size={15} /> Add
            </Button>
          </div>
        </div>
      </div>
    </Sheet>
  )
}

function SavedRow({ saved }: { saved: SavedNote }) {
  const key = `edit:${saved.id}`
  const draft = useSavedNotes((s) => s.drafts[key])
  const { setDraft, update, remove } = useSavedNotes.getState()
  const [deleting, setDeleting] = useState(false)
  return (
    <li className="space-y-2 rounded-xl border border-border bg-panel-2 p-2.5">
      {draft !== undefined ? (
        <>
          <Textarea rows={3} aria-label="Instruction" autoFocus value={draft} onChange={(e) => setDraft(key, e.target.value)} />
          <div className="flex justify-end gap-2">
            <Button variant="ghost" onClick={() => setDraft(key, undefined)}>
              Cancel
            </Button>
            <Button
              disabled={!draft.trim()}
              onClick={() => {
                update(saved.id, draft)
                setDraft(key, undefined)
              }}
            >
              <Check size={15} /> Save
            </Button>
          </div>
        </>
      ) : (
        <>
          <p className="text-[14px] break-words whitespace-pre-wrap text-body">{saved.text}</p>
          {deleting ? (
            <AskFirst question="Delete this instruction?" no="Keep it" yes="Delete" onNo={() => setDeleting(false)} onYes={() => remove(saved.id)} />
          ) : (
            <div className="flex justify-end gap-2">
              <Button variant="ghost" onClick={() => setDeleting(true)}>
                <Trash2 size={15} /> Delete
              </Button>
              <Button variant="ghost" onClick={() => setDraft(key, saved.text)}>
                <Pencil size={15} /> Edit
              </Button>
            </div>
          )}
        </>
      )}
    </li>
  )
}
