import { useEffect, useRef, useState } from 'react'
import { MAX_INSTRUCTION_CHARS as MAX_CHARS } from '@shared/defaults'
import { addToNotes } from '@shared/notes'
import { useWorkspace } from '../stores/workspace'
import { Button, Dialog, Textarea } from './ui'

/** "Things to always remember": the owner's notes, sent to the AI with every request. */
export function NotesDialog({ open, onOpenChange, add = '' }: { open: boolean; onOpenChange: (open: boolean) => void; add?: string }) {
  const memory = useWorkspace((s) => s.memory)
  const projectPath = useWorkspace((s) => s.project?.path)
  const setMemory = useWorkspace((s) => s.setMemory)
  const [text, setText] = useState('')
  /** What the box opened with: only text that differs from it is worth a question before it is thrown away. */
  const opened = useRef('')
  const [leaving, setLeaving] = useState(false)
  const box = useRef<HTMLTextAreaElement>(null)
  const keep = useRef<HTMLButtonElement>(null)
  // The safe answer has the focus. A moment late, because the notes behind still hold it while the question appears.
  useEffect(() => {
    if (!leaving) return
    const t = setTimeout(() => keep.current?.focus(), 0)
    return () => clearTimeout(t)
  }, [leaving])
  // Not again when the notes change meanwhile (on the phone): that would throw away what is being typed.
  useEffect(() => {
    if (!open) return
    opened.current = addToNotes(useWorkspace.getState().memory, add).text
    setText(opened.current)
    setLeaving(false)
  }, [open, projectPath, add])
  const close = (o: boolean): void => {
    if (!o && text.trim() !== opened.current.trim()) setLeaving(true)
    else onOpenChange(o)
  }
  const keepEditing = (): void => {
    setLeaving(false)
    // The box lost the focus when the question opened; it gets it back once the question is gone.
    setTimeout(() => box.current?.focus(), 0)
  }
  // Saving cuts anything over the limit without a word, so it must not be possible.
  const over = text.trim().length - MAX_CHARS

  return (
    <>
    <Dialog
      open={open}
      onOpenChange={close}
      title="Things to always remember"
      description="Write anything I should keep in mind for this project, one per line. I read these before every step, even after a long conversation."
      className="w-[min(600px,calc(100vw-48px))]"
      footer={
        <>
          <Button onClick={() => close(false)}>Cancel</Button>
          <Button
            variant="primary"
            disabled={over > 0}
            onClick={async () => {
              if (await setMemory(text)) onOpenChange(false)
            }}
          >
            Save
          </Button>
        </>
      }
    >
      <div className="px-5 py-4">
        {addToNotes(memory, add).already && <p className="mb-2 text-[13px] text-muted">That is already in your list.</p>}
        <Textarea
          ref={box}
          autoFocus
          rows={8}
          maxLength={MAX_CHARS}
          aria-label="Things to always remember"
          placeholder={'For example:\nUse blue, not purple.\nKeep everything in one window.\nThe app is for my grandmother, so use big text.'}
          value={text}
          onChange={(e) => setText(e.target.value)}
        />
        <div className="mt-1 text-right text-[11px] text-faint">
          {text.length.toLocaleString('en-US')} / {MAX_CHARS.toLocaleString('en-US')}
        </div>
        {over > 0 && (
          <p role="alert" className="mt-1 text-[13px] text-danger">
            This is too long to save by {over.toLocaleString('en-US')} {over === 1 ? 'character' : 'characters'}. Please shorten it.
          </p>
        )}
      </div>
    </Dialog>
    <Dialog
      open={open && leaving}
      stacked
      onOpenChange={(o) => !o && keepEditing()}
      title="Discard your changes?"
      footer={
        <>
          <Button ref={keep} onClick={keepEditing}>
            Keep editing
          </Button>
          <Button
            variant="danger"
            onClick={() => {
              setLeaving(false)
              onOpenChange(false)
            }}
          >
            Discard
          </Button>
        </>
      }
    >
      <p className="px-5 py-4 text-sm text-muted">The notes you typed are not saved.</p>
    </Dialog>
    </>
  )
}
