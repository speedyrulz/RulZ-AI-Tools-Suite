import { CloudOff, LoaderCircle } from 'lucide-react'
import type { LinkState } from '../lib/remote'
import { link } from '../lib/remote'
import { OFFLINE_BANNER, offlineBanner } from '../lib/waiting'
import { useApp } from '../stores/app'
import { useLink } from '../stores/link'
import { useProject } from '../stores/project'
import { useUi } from '../stores/ui'
import { Button } from './ui'

/** Why the phone isn't connected, in plain words. */
export function linkProblem(state: LinkState, name: string): { title: string; text: string; retry: boolean } | null {
  switch (state.kind) {
    case 'connected':
    case 'idle':
      return null
    case 'connecting':
      return state.attempt === 0
        ? { title: `Connecting to ${name}…`, text: '', retry: false }
        : {
            title: `Can't reach ${name}`,
            text: 'Check that Tailscale is on, here and on the computer, that RulZ LLM Suite is running there, and that Phone access is on in its Settings. I keep trying.',
            retry: true
          }
    case 'denied':
      return state.reason === 'locked'
        ? { title: 'Too many wrong codes', text: 'The computer stopped listening to this phone for 10 minutes. Then scan its QR code again.', retry: true }
        : state.reason === 'wrong-code' ? {
            title: 'The pairing code doesn’t match',
            text: 'It may have been changed on the computer. Open Settings > Phone access in RulZ LLM Suite and scan the QR code again.',
            retry: true
          } : { title: 'Connection refused', text: `The computer refused the connection (${state.reason}). Try again.`, retry: true }
    case 'outdated':
      return state.theirs > state.ours
        ? { title: 'This app needs an update', text: 'RulZ LLM Suite on the computer is newer than this app. Install the latest version of this app.', retry: false }
        : { title: 'The computer needs an update', text: 'This app is newer than RulZ LLM Suite on the computer. Update it there.', retry: false }
  }
}

/** Not connected, and the owner works offline (or the open project comes from the copy): the text is safe on the phone. */
function useOfflineMode(): boolean {
  const kind = useLink((s) => s.state.kind)
  const offlineChosen = useApp((s) => s.offline)
  const fromCopy = useProject((s) => s.fromCopy)
  return offlineBanner(kind, offlineChosen, fromCopy)
}

/**
 * The state of a connection that is down, as a line inside the workspace, under the top bar. A floating strip would
 * cover the buttons under the text (next scene, undo, Write with AI) for as long as the computer stays away.
 */
export function OfflineStrip() {
  const state = useLink((s) => s.state)
  const name = useLink((s) => s.computers.find((c) => c.id === s.currentId)?.name ?? 'your computer')
  const offline = useOfflineMode()
  if (state.kind === 'connected' || state.kind === 'idle') return null
  const reconnecting = state.kind === 'connecting' && !offline
  return (
    <div role="status" className="flex shrink-0 items-center gap-2 border-b border-border bg-panel px-4 py-1 text-[12.5px] text-warn">
      {reconnecting ? <LoaderCircle size={14} className="shrink-0 animate-spin" aria-hidden /> : <CloudOff size={14} className="shrink-0" aria-hidden />}
      <span className="min-w-0 flex-1">{offline ? OFFLINE_BANNER : reconnecting ? `Reconnecting to ${name}…` : linkProblem(state, name)?.title}</span>
      {/* Not for a version mismatch: trying again can't help until one of the apps is updated. */}
      {(state.kind === 'denied' || (state.kind === 'connecting' && state.attempt > 1)) && (
        <Button size="sm" variant="ghost" className="h-8 text-warn" onClick={() => link.retryNow()}>
          Try again
        </Button>
      )}
    </div>
  )
}

/** A floating strip above the message box while the connection is down (the page stays as it was). */
export function LinkBanner() {
  const state = useLink((s) => s.state)
  const name = useLink((s) => s.computers.find((c) => c.id === s.currentId)?.name ?? 'your computer')
  const offline = useOfflineMode()
  // In the workspace this is a line under the top bar (OfflineStrip).
  const workspaceView = useUi((s) => s.view === 'workspace')
  const projectOpen = useProject((s) => !!s.state)
  const inWorkspace = workspaceView && projectOpen
  // The play page too: the strip would cover the bar of the passage being read.
  const playing = useUi((s) => s.view === 'adventure-play')
  if (state.kind === 'connected' || state.kind === 'idle') return null
  if (inWorkspace || playing) return null
  const problem = linkProblem(state, name)
  return (
    <div
      role="status"
      className="fixed inset-x-3 bottom-[calc(var(--safe-area-inset-bottom,0px)+76px)] z-30 flex items-center gap-2 rounded-xl border border-warn/40 bg-panel px-3 py-2 text-[13px] text-warn shadow-lg"
    >
      {state.kind === 'connecting' && !offline ? <LoaderCircle size={15} className="shrink-0 animate-spin" /> : <CloudOff size={15} className="shrink-0" />}
      <span className="min-w-0 flex-1">
        {offline ? (
          <>
            {OFFLINE_BANNER}
            <span className="block text-[12px] text-muted">Looking for {name}…</span>
          </>
        ) : state.kind === 'connecting' ? (
          `Reconnecting to ${name}…`
        ) : (
          problem?.title
        )}
      </span>
      {/* Not for a version mismatch: trying again can't help until one of the apps is updated. */}
      {(state.kind === 'denied' || (state.kind === 'connecting' && state.attempt > 1)) && (
        <Button size="sm" variant="ghost" className="h-7 text-warn" onClick={() => link.retryNow()}>
          Try again
        </Button>
      )}
    </div>
  )
}
