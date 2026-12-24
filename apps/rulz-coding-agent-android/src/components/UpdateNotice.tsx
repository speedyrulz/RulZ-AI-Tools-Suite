import { openInBrowser } from '../lib/native'
import { releasePage } from '../lib/update'
import { selectAvailable, useUpdate } from '../stores/update'
import { Button } from './ui'

/** The card that says a newer RulZ Agent can be downloaded. The app never downloads or installs anything itself. */
export function UpdateNotice() {
  const latest = useUpdate(selectAvailable)
  const dismissed = useUpdate((s) => s.dismissed)
  if (!latest || latest === dismissed) return null
  return (
    <section className="rounded-2xl border border-border bg-panel p-4" aria-label="Update available">
      <p className="text-[15px]">
        <b className="font-semibold">RulZ Agent {latest}</b> is available <span className="text-muted">(you have {__APP_VERSION__})</span>
      </p>
      <div className="mt-3 flex flex-wrap justify-end gap-2">
        <Button size="sm" variant="ghost" onClick={() => useUpdate.getState().dismiss()}>
          Not now
        </Button>
        <Button size="sm" variant="outline" onClick={() => void openInBrowser(releasePage(latest))}>
          Open download page
        </Button>
      </div>
    </section>
  )
}
