import { CloudOff, LoaderCircle } from 'lucide-react'
import { linkProblem } from '../lib/linkProblem'
import { link } from '../lib/remote'
import { useLink } from '../stores/link'
import { Button } from './ui'

export { linkProblem }

/** A floating strip above the message box while the connection is down (the page stays as it was). */
export function LinkBanner() {
  const state = useLink((s) => s.state)
  const name = useLink((s) => s.computers.find((c) => c.id === s.currentId)?.name ?? 'your computer')
  if (state.kind === 'connected' || state.kind === 'idle') return null
  const problem = linkProblem(state, name)
  return (
    <div
      role="status"
      className="fixed inset-x-3 bottom-[calc(var(--safe-area-inset-bottom,0px)+64px)] z-30 flex items-center gap-2 rounded-xl border border-warn/40 bg-panel px-3 py-2 text-[13px] text-warn shadow-lg"
    >
      {state.kind === 'connecting' ? <LoaderCircle size={15} className="shrink-0 animate-spin" /> : <CloudOff size={15} className="shrink-0" />}
      <span className="min-w-0 flex-1">{state.kind === 'connecting' ? `Reconnecting to ${name}…` : problem?.title}</span>
      {(state.kind === 'denied' || state.kind === 'outdated' || (state.kind === 'connecting' && state.attempt > 1)) && (
        <Button size="sm" variant="ghost" className="h-7 text-warn" onClick={() => link.retryNow()}>
          Try again
        </Button>
      )}
    </div>
  )
}
