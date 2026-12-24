import { useEffect, useState } from 'react'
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
  // Not again when the notes change meanwhile (on the phone): that would throw away what is being typed.
  useEffect(() => {
    if (open) setText(addToNotes(useWorkspace.getState().memory, add).text)
  }, [open, projectPath, add])
  // Saving cuts anything over the limit without a word, so it must not be possible.
  const over = text.trim().length - MAX_CHARS

  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      title="Things to always remember"
      description="Write anything I should keep in mind for this project, one per line. I read these before every step, even after a long conversation."
      className="w-[min(600px,calc(100vw-48px))]"
      footer={
        <>
          <Button onClick={() => onOpenChange(false)}>Cancel</Button>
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
  )
}
