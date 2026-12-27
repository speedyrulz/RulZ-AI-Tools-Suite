import { useEffect, useState, type ComponentProps } from 'react'
import { AskFirst } from './ResultParts'
import { Sheet } from './ui'

/**
 * A sheet that holds typed text. Back, a tap beside it, its X and the footer's Cancel (`close`) all ask first when
 * something was changed: on a phone each of them is easily hit by accident. While the text is being sent (`busy`) it
 * stays open, so what did not go through is still there.
 */
export function EditSheet({
  open = true,
  changed,
  busy = false,
  onClose,
  footer,
  ...sheet
}: Omit<ComponentProps<typeof Sheet>, 'open' | 'onOpenChange' | 'footer' | 'dismissable' | 'inCapture'> & {
  open?: boolean
  changed: boolean
  busy?: boolean
  onClose: () => void
  footer?: (close: () => void) => ComponentProps<typeof Sheet>['footer']
}) {
  const [asking, setAsking] = useState(false)
  // Closed while it asked (the answer to a save came in): the next opening starts without the question.
  useEffect(() => {
    if (!open) setAsking(false)
  }, [open])
  const close = (): void => {
    if (busy) return
    // Back while it asks is "no".
    if (asking) setAsking(false)
    else if (changed) setAsking(true)
    else onClose()
  }
  return (
    <Sheet
      {...sheet}
      open={open}
      onOpenChange={(o) => !o && close()}
      footer={
        asking && !busy ? (
          <AskFirst question="Discard your changes? What you typed is lost." no="Keep editing" yes="Discard" onNo={() => setAsking(false)} onYes={onClose} />
        ) : (
          footer?.(close)
        )
      }
    />
  )
}
