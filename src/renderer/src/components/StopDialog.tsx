import { Loader2 } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { toast } from 'sonner'
import { leftRunningText, stopTexts, stopWarning } from '@shared/running'
import type { AppView, StopInfo, StopResult } from '@shared/types'
import { errorMessage, invoke } from '../lib/api'
import { Button, Dialog } from './ui'

/**
 * `done`: stopped, with something to say (programs left running or left alone). `unknown`: the check afterwards could
 * not be made, so it is not known whether the app closed. `waiting`: a browser app's tray is still stopping, or waits
 * for an answer on its own question.
 */
type Phase = 'checking' | 'ask' | 'stopping' | 'failed' | 'done' | 'unknown' | 'waiting' | 'restarted'

/**
 * The question before a Stop (the app's page, its buttons and its tile ask the same one), and what follows: the
 * progress, a Force stop for a launcher-installed window app that did not close, or what is still running. A browser
 * app is stopped through its own tray icon, which the launcher asks to quit.
 */
export function StopDialog({ view, onClose }: { view: AppView; onClose: () => void }) {
  const { app } = view
  const texts = stopTexts(app.name)
  const [phase, setPhase] = useState<Phase>('checking')
  const [info, setInfo] = useState<StopInfo | null>(null)
  const [result, setResult] = useState<StopResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [forced, setForced] = useState(false)
  /** The question was asked again because something changed since it was first answered. */
  const [again, setAgain] = useState(false)
  /** Counts the stops and checks started here; a dialog that has gone, or an older one, does not act on its answer. */
  const request = useRef(0)

  useEffect(() => {
    // Effect-local: only the answer to this very question counts (not one that comes after the dialog is gone).
    let alive = true
    void invoke('apps:stopInfo', app.id)
      .then((i) => {
        if (!alive) return
        setInfo(i)
        setPhase('ask')
      })
      .catch((e) => {
        if (!alive) return
        setError(errorMessage(e))
        setPhase('failed')
      })
    return () => {
      alive = false
      request.current++
    }
  }, [app.id])

  const apply = (r: StopResult): void => {
    if (r.needsConfirm) {
      // Something changed since the question was answered: it is asked again with what is true now.
      setInfo(r.needsConfirm)
      setResult(null)
      setAgain(true)
      setPhase('ask')
      return
    }
    if (r.unknown) {
      setResult(r)
      setPhase('unknown')
      return
    }
    if (r.stillStopping) {
      setResult(r)
      setPhase('waiting')
      return
    }
    if (r.restarted) {
      // It started again while it was being stopped: it runs, and stopping the new programs is a new question.
      setResult(r)
      setPhase('restarted')
      return
    }
    if (r.stopped && !r.leftRunning.length && !r.skipped?.length) {
      toast.success(`${app.name} stopped`)
      onClose()
      return
    }
    setResult(r)
    setPhase(r.stopped ? 'done' : 'failed')
  }

  const run = (start: () => Promise<StopResult>): void => {
    const mine = ++request.current
    // A new try starts clean: the error and the answer of the last one are gone.
    setError(null)
    setResult(null)
    setPhase('stopping')
    void start()
      .then((r) => {
        if (request.current === mine) apply(r)
      })
      .catch((e) => {
        if (request.current !== mine) return
        setError(errorMessage(e))
        setResult(null)
        setPhase('failed')
      })
  }

  const go = (force: boolean): void => {
    setForced(force)
    // The Stop goes ahead only on the question this dialog showed (another one asked meanwhile does not count).
    const confirmId = info?.confirmId ?? null
    run(() => invoke('apps:stop', app.id, force, confirmId))
  }
  const check = (): void => {
    setForced(false)
    run(() => invoke('apps:stopCheck', app.id))
  }

  const browser = info?.kind === 'browser'
  const warning = info ? stopWarning(app, info) : null
  // What the question can offer: a Stop, a Force stop (a window app with no window to ask), or only a message.
  let blocked: string | null = null
  let nothing = false
  if (phase === 'ask' && info) {
    if (browser) {
      if (info.tray === 'old') blocked = texts.oldTray
      else if (info.tray !== 'ready') {
        if (info.programs.length) blocked = texts.noTray
        else nothing = true
      }
    } else if (!info.programs.length) {
      if (info.others.length) blocked = texts.noWindow
      else nothing = true
    } else if (!info.canClose && !info.canForce) blocked = texts.noWindow
  }
  const forceOnly = phase === 'ask' && !!info && !browser && !blocked && !nothing && !info.canClose && info.canForce
  const wait = phase === 'checking' || phase === 'stopping'

  let footer
  if (phase === 'ask' && !blocked && !nothing) {
    footer = (
      <>
        <Button variant="ghost" onClick={onClose}>
          Cancel
        </Button>
        {forceOnly ? (
          <Button variant="danger" onClick={() => go(true)}>
            Force stop
          </Button>
        ) : (
          <Button variant="primary" onClick={() => go(false)}>
            Stop
          </Button>
        )}
      </>
    )
  } else if (phase === 'unknown' || phase === 'waiting') {
    footer = (
      <>
        <Button variant="ghost" onClick={onClose}>
          Close
        </Button>
        <Button variant="primary" onClick={check}>
          Check again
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

  const leftRunning = result ? leftRunningText(result.leftRunning) : null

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
              : browser
                ? `Asking ${app.name} to quit through its tray icon. This can take up to a minute; if a job is running, it asks you first.`
                : `Waiting for ${app.name} to close. This can take up to 10 seconds.`}
          </p>
        )}
        {nothing && <p>Nothing from {app.name} is running now.</p>}
        {blocked && <p>{blocked}</p>}
        {phase === 'ask' && !blocked && !nothing && warning && info && (
          <>
            {again && <p className="text-warn-text">Things changed since you were asked. This is what is true now.</p>}
            {forceOnly ? <p>{app.name} has no window to ask to close. Force stop ends it at once.</p> : <p>{warning.lead}</p>}
            {forceOnly && <p className="text-warn-text">{warning.force}</p>}
            {warning.work && <p className="text-warn-text">{warning.work}</p>}
            {info.others.length > 0 && (
              <p>
                Left alone, because they are not part of it: <span className="font-mono text-text">{info.others.join(', ')}</span>.
              </p>
            )}
          </>
        )}
        {phase === 'unknown' && (
          <>
            <p className="text-warn-text">{texts.unknown}</p>
            <p>It is still shown as running until that is known.</p>
          </>
        )}
        {phase === 'waiting' && (
          <>
            <p>{texts.stillRunning}</p>
            <p>It is still shown as running until it has quit. Check again in a moment.</p>
          </>
        )}
        {phase === 'restarted' && result && (
          <>
            <p className="text-warn-text">{app.name} started again.</p>
            <p>
              It is still running (<span className="font-mono text-text">{result.remaining.join(', ')}</span>). Stop it again if you want it closed.
            </p>
            {leftRunning && <p>{leftRunning}</p>}
          </>
        )}
        {phase === 'failed' && error && <p className="text-danger-text">{error}</p>}
        {phase === 'failed' && !error && result && (
          <>
            {result.oldTray ? (
              <p>{texts.oldTray}</p>
            ) : browser ? (
              <p>{texts.stillRunning}</p>
            ) : result.canForce ? (
              <>
                <p>
                  {app.name} is still running
                  {result.remaining.length > 0 && (
                    <>
                      {' '}
                      (<span className="font-mono text-text">{result.remaining.join(', ')}</span>)
                    </>
                  )}
                  .
                </p>
                {info && <p className="text-warn-text">{stopWarning(app, info).force}</p>}
              </>
            ) : (
              <p>{texts.didntClose}</p>
            )}
          </>
        )}
        {(phase === 'done' || phase === 'failed') && result && (
          <>
            {phase === 'done' && <p>{app.name} stopped.</p>}
            {leftRunning && <p className="text-warn-text">{leftRunning}</p>}
            {!!result.skipped?.length && (
              <p className="text-warn-text">
                Left alone because they could not be checked: <span className="font-mono text-text">{result.skipped.join(', ')}</span>.
              </p>
            )}
          </>
        )}
      </div>
    </Dialog>
  )
}
