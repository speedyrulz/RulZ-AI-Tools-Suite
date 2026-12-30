import { CloudOff, LoaderCircle } from 'lucide-react'
import { linkProblem } from '../lib/linkProblem'
import { link } from '../lib/remote'
import { useLink } from '../stores/link'
import { cn } from '../lib/format'
import { Button } from './ui'

export { linkProblem }

/** A strip while the connection is down (the page stays as it was). It takes its own room, so it never lies over the
 *  Start button: Main puts it above the tabs, Settings at its foot. */
export function LinkBanner({ className }: { className?: string }) {
  const state = useLink((s) => s.state)
  const name = useLink((s) => s.computers.find((c) => c.id === s.currentId)?.name ?? 'your computer')
  if (state.kind === 'connected' || state.kind === 'idle') return null
  const problem = linkProblem(state, name)
  return (
    <div
      role="status"
      className={cn('mx-3 my-1.5 flex shrink-0 items-center gap-2 rounded-xl border border-warn/40 bg-panel px-3 py-2 text-[13px] text-warn-text', className)}
    >
      {state.kind === 'connecting' ? <LoaderCircle size={15} className="shrink-0 animate-spin text-warn" /> : <CloudOff size={15} className="shrink-0 text-warn" />}
      <span className="min-w-0 flex-1">{state.kind === 'connecting' ? `Reconnecting to ${name}…` : problem?.title}</span>
      {(state.kind === 'denied' || state.kind === 'outdated' || (state.kind === 'connecting' && state.attempt > 1)) && (
        <Button size="sm" variant="ghost" className="h-7 text-warn-text" onClick={() => link.retryNow()}>
          Try again
        </Button>
      )}
    </div>
  )
}
