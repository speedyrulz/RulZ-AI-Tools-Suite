import { Loader2 } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { toast } from 'sonner'
import { leftRunningText, stopWarning } from '@shared/running'
import type { AppView, StopInfo, StopResult } from '@shared/types'
import { errorMessage, invoke } from '../lib/api'
import { Button, Dialog } from './ui'

/** `done`: stopped, with something to say (programs left running, or the check could not be made). */
type Phase = 'checking' | 'ask' | 'stopping' | 'failed' | 'done'

/**
 * The question before a Stop (the app's page, its buttons and its tile ask the same one), and what follows: the
 * progress, a Force stop for a window app that did not close, or what is still running.
 */
export function StopDialog({ view, onClose }: { view: AppView; onClose: () => void }) {
  const { app } = view
  const [phase, setPhase] = useState<Phase>('checking')
  const [info, setInfo] = useState<StopInfo | null>(null)
  const [result, setResult] = useState<StopResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [forced, setForced] = useState(false)
  const alive = useRef(true)
  /** The dialog was cancelled or closed: a late answer to the question must not bring it back to the "ask" step. */
  const cancelled = useRef(false)

  useEffect(() => {
    alive.current = true
    cancelled.current = false
    void invoke('apps:stopInfo', app.id)
      .then((i) => {
        if (!alive.current || cancelled.current) return
        setInfo(i)
        setPhase('ask')
      })
      .catch((e) => {
        if (!alive.current || cancelled.current) return
        setError(errorMessage(e))
        setPhase('failed')
      })
    return () => {
      alive.current = false
    }
  }, [app.id])

  const close = (): void => {
    cancelled.current = true
    onClose()
  }

  const go = (force: boolean): void => {
    // A new try starts clean: the error of the last one is gone.
    setError(null)
    setResult(null)
    setForced(force)
    setPhase('stopping')
    void invoke('apps:stop', app.id, force)
      .then((r) => {
        if (r.stopped && !r.unchecked && !r.leftRunning.length) {
          toast.success(`${app.name} stopped`)
          close()
          return
        }
        if (!alive.current) {
          // Closed while it ran: the notes still reach the user.
          if (r.stopped) toast.success(`${app.name} stopped`)
          return
        }
        setResult(r)
        setPhase(r.stopped ? 'done' : 'failed')
      })
      .catch((e) => {
        if (!alive.current) return
        setError(errorMessage(e))
        setResult(null)
        setPhase('failed')
      })
  }

  const warning = info ? stopWarning(app, info) : null
  const nothing = phase === 'ask' && info !== null && info.programs.length === 0
  const wait = phase === 'checking' || phase === 'stopping'

  let footer
  if (phase === 'ask' && !nothing) {
    footer = (
      <>
        <Button variant="ghost" onClick={close}>
          Cancel
        </Button>
        <Button variant="primary" onClick={() => go(false)}>
          Stop
        </Button>
      </>
    )
  } else if (phase === 'failed' && result?.canForce) {
    footer = (
      <>
        <Button variant="ghost" onClick={close}>
          Leave it running
        </Button>
        <Button variant="danger" onClick={() => go(true)}>
          Force stop
        </Button>
      </>
    )
  } else if (!wait) {
    footer = <Button onClick={close}>Close</Button>
  }

  return (
    <Dialog
      open
      // The stop can't be taken back once it has begun: the window stays until it ends.
      onOpenChange={(o) => !o && phase !== 'stopping' && close()}
      title={`Stop ${app.name}?`}
      footer={footer}
    >
      <div className="space-y-3 text-[13px] text-muted">
        {phase === 'checking' && (
          <p className="flex items-center gap-2">
            <Loader2 className="size-4 animate-spin text-accent" /> Looking at what is running…
          </p>
        )}
        {phase === 'stopping' && (
          <p className="flex items-center gap-2">
            <Loader2 className="size-4 animate-spin text-accent" />
            {forced
              ? `Ending ${app.name}…`
              : info?.kind === 'window'
                ? `Waiting for ${app.name} to close. This can take up to 10 seconds.`
                : `Stopping ${app.name}…`}
          </p>
        )}
        {nothing && <p>Nothing from {app.name} is running now.</p>}
        {phase === 'ask' && !nothing && warning && (
          <>
            <p>{warning.lead}</p>
            {warning.work && <p className="text-warn-text">{warning.work}</p>}
          </>
        )}
        {phase === 'failed' && error && <p className="text-danger-text">{error}</p>}
        {phase === 'failed' && !error && result && (
          <>
            <p>
              {app.name} is still running
              {result.remaining.length > 0 && (
                <>
                  {' '}
                  (<span className="font-mono text-text">{result.remaining.join(', ')}</span> from its folder)
                </>
              )}
              .
            </p>
            {result.canForce && info && <p className="text-warn-text">{stopWarning(app, info).force}</p>}
            {!result.canForce && <p>Close it yourself, or end it in the Task Manager.</p>}
          </>
        )}
        {phase === 'done' && result && (
          <>
            {result.unchecked ? (
              <p>Stopped, but couldn&apos;t check that it closed.</p>
            ) : (
              <p>{app.name} stopped.</p>
            )}
            {result.leftRunning.length > 0 && (
              <p className="text-warn-text">
                Not stopped, because they are not in its folder: {leftRunningText(result.leftRunning)}.
              </p>
            )}
          </>
        )}
      </div>
    </Dialog>
  )
}
