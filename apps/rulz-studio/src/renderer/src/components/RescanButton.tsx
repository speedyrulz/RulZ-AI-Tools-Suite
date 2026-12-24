// "Look for new files" on the LoRA and Model cards.
import { RefreshCw } from 'lucide-react'
import { cn } from '../lib/format'
import { useCatalog } from '../stores/catalog'
import { IconButton } from './ui'

export const RESCAN_LABEL = 'Rescan for new model and LoRA files'

export function RescanButton({ onRescanned }: { /** Asks again what the page worked out from the lists. */ onRescanned?: () => void }) {
  const busy = useCatalog((s) => s.rescanning)
  const rescan = useCatalog((s) => s.rescan)
  return (
    <IconButton
      label={RESCAN_LABEL}
      className="size-8"
      disabled={busy}
      aria-busy={busy}
      onClick={() => {
        void rescan().then((done) => {
          if (done) onRescanned?.()
        })
      }}
    >
      <RefreshCw size={16} className={cn(busy && 'animate-spin')} />
    </IconButton>
  )
}
