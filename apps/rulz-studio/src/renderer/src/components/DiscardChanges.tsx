// The question before typed changes are dropped, for the windows that edit a list of saved entries.
import { useEffect, useRef, useState, type MutableRefObject, type ReactNode } from 'react'
import { ConfirmDialog } from './ui'

/** `ask` runs `go` at once when nothing is unsaved, else after the user agreed. Put `question` in the window. */
export function useDiscard(): { ask: (dirty: boolean, go: () => void) => void; question: ReactNode } {
  const [pending, setPending] = useState<{ go: () => void } | null>(null)
  return {
    ask: (dirty, go) => (dirty ? setPending({ go }) : go()),
    question: (
      <ConfirmDialog
        open={pending !== null}
        onOpenChange={(open) => !open && setPending(null)}
        title="Discard your changes?"
        confirmLabel="Discard"
        cancelLabel="Keep editing"
        danger
        onConfirm={() => pending?.go()}
      >
        Your changes are not saved yet. If you discard them, they are gone.
      </ConfirmDialog>
    )
  }
}

/** For the window around such a form: `close` asks first while the form has set `dirty` (see useReportDirty). */
export function useDiscardOnClose(onClose: () => void): { dirty: MutableRefObject<boolean>; close: () => void; question: ReactNode } {
  const dirty = useRef(false)
  const { ask, question } = useDiscard()
  return { dirty, close: () => ask(dirty.current, onClose), question }
}

export function useReportDirty(dirty: boolean, ref: MutableRefObject<boolean> | undefined): void {
  useEffect(() => {
    if (!ref) return
    ref.current = dirty
    return () => {
      ref.current = false
    }
  }, [dirty, ref])
}
