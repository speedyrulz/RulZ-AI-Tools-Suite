import { Loader2 } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { toast } from 'sonner'
import { stopWarning } from '@shared/running'
import type { AppView, StopInfo, StopResult } from '@shared/types'
import { errorMessage, invoke } from '../lib/api'
import { Button, Dialog } from './ui'

type Phase = 'checking' | 'ask' | 'stopping' | 'failed'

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

  useEffect(() => {
    alive.current = true
    void invoke('apps:stopInfo', app.id)
      .then((i) => {
        if (!alive.current) return
        setInfo(i)
        setPhase('ask')
      })
      .catch((e) => {
        if (!alive.current) return
        setError(errorMessage(e))
        setPhase('failed')
      })
    return () => {
      alive.current = false
    }
  }, [app.id])

  const go = (force: boolean): void => {
    setForced(force)
    setPhase('stopping')
    void invoke('apps:stop', app.id, force)
      .then((r) => {
        if (r.stopped) {
          toast.success(`${app.name} stopped`)
          onClose()
          return
        }
        if (!alive.current) return
        setResult(r)
        setPhase('failed')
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
        <Button variant="ghost" onClick={onClose}>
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
        <Button variant="ghost" onClick={onClose}>
          Leave it running
        </Button>
        <Button variant="danger" onClick={() => go(true)}>
          Force stop
        </Button>
      </>
    )
  } else if (!wait) {
    footer = <Button onClick={onClose}>Close</Button>
  }

  return (
    <Dialog
      open
      // The stop can't be taken back once it has begun: the window stays until it ends.
      onOpenChange={(o) => !o && phase !== 'stopping' && onClose()}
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
      </div>
    </Dialog>
  )
}
