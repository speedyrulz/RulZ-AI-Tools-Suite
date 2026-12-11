import { useState, type ReactNode } from 'react'
import { dirtyDrafts, useGuided } from '../../../stores/guided'
import { unsavedActsCanon } from '../../../stores/guidedActs'
import { editedCardLabels } from '../../../stores/guidedPlan'
import { useGuidedScene } from '../../../stores/guidedScene'
import { ConfirmDialog } from '../common'

/**
 * Wraps an action that closes or replaces the open project (open another, new, close, delete). When a guided form has
 * unsaved changes it asks first ("Leave and lose the changes"); Cancel keeps everything as it is. `dialog` must be rendered.
 */
export function useLeaveGuard(): { guard: (action: () => void) => () => void; dialog: ReactNode } {
  const [pending, setPending] = useState<(() => void) | null>(null)
  const guard = (action: () => void) => (): void => {
    if (dirtyDrafts(useGuided.getState().drafts).length > 0 || editedCardLabels().length > 0 || unsavedActsCanon().length > 0 || useGuidedScene.getState().unsentLabels().length > 0) setPending(() => action)
    else action()
  }
  const unsaved = dirtyDrafts(useGuided.getState().drafts)
  const cards = [...editedCardLabels(), ...unsavedActsCanon()]
  const unsent = useGuidedScene.getState().unsentLabels()
  const names = [
    ...unsent,
    ...unsaved.map((d) => d.form.name.trim() || d.saved.name.trim() || (d.template === 'overview' ? 'Story overview' : d.template === 'style' ? 'Writing style' : 'New entry')),
    ...cards
  ]
  const dialog = (
    <ConfirmDialog
      open={pending !== null}
      onOpenChange={(open) => !open && setPending(null)}
      title="Leave this project?"
      body={
        <>
          <p>{names.length === 1 ? 'One guided form or plan has' : `${names.length} guided forms and plans have`} changes that are not saved:</p>
          <ul className="list-disc pl-5">
            {names.map((n, i) => (
              <li key={i}>{n}</li>
            ))}
          </ul>
          <p>If you leave now, those changes are lost.</p>
        </>
      }
      confirm="Leave and lose the changes"
      onConfirm={() => {
        // The drafts are not dropped here: the guided store clears them itself when the project really changes or
        // closes, so an action that only opens another dialog (and is cancelled there) leaves them as they were.
        const go = pending
        setPending(null)
        go?.()
      }}
    />
  )
  return { guard, dialog }
}
