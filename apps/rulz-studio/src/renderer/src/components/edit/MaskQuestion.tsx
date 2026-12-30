// The question before a painted mask that was never used is dropped for another picture.
import { useRef, useState, type ReactNode } from 'react'
import { useEdit, unsentMask } from '../../stores/edit'
import { ConfirmDialog } from '../ui'

/** `confirm` is true at once when no unused mask is at stake, else what the user answers. Put `question` on the page. */
export function useMaskQuestion(): { confirm: () => Promise<boolean>; question: ReactNode } {
  const [open, setOpen] = useState(false)
  const answer = useRef<(go: boolean) => void>(() => undefined)
  return {
    confirm: () => {
      if (!unsentMask(useEdit.getState())) return Promise.resolve(true)
      setOpen(true)
      return new Promise((resolve) => (answer.current = resolve))
    },
    question: (
      <ConfirmDialog
        open={open}
        onOpenChange={(o) => {
          if (o) return
          setOpen(false)
          // Discard closes the window first and answers right after: a promise keeps the first answer only
          queueMicrotask(() => answer.current(false))
        }}
        title="Discard your changes?"
        confirmLabel="Discard"
        cancelLabel="Keep editing"
        danger
        onConfirm={() => answer.current(true)}
      >
        The mask you painted has not been used yet. If you open another picture, it is gone.
      </ConfirmDialog>
    )
  }
}
