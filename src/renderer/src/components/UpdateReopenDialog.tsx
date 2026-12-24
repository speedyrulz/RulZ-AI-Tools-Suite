import { Loader2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { reopenQuestion, SAVED_TICK, type ReopenInfo } from '@shared/updateReopen'
import type { AppView } from '@shared/types'
import { errorMessage, invoke } from '../lib/api'
import { formatBytes } from '../lib/format'
import { act } from '../stores/apps'
import { Button, Checkbox, Dialog } from './ui'

/**
 * The question before an update of an app that runs (the app's page, its card and its tile ask the same one): it is
 * closed, updated and started again, as one job. Where that can't be done from here, it says why and how to do it by hand.
 */
export function UpdateReopenDialog({ view, onClose }: { view: AppView; onClose: () => void }) {
  const { app } = view
  const [phase, setPhase] = useState<'checking' | 'ask' | 'starting' | 'failed'>('checking')
  const [info, setInfo] = useState<ReopenInfo | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [saved, setSaved] = useState(false)

  useEffect(() => {
    // Effect-local: only the answer to this very question counts (not one that comes after the dialog is gone).
    let alive = true
    void invoke('apps:reopenInfo', app.id)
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
    }
  }, [app.id])

  const go = (): void => {
    setPhase('starting')
    // The job goes ahead only on the question this dialog showed.
    void invoke('apps:updateReopen', app.id, info?.stop?.confirmId ?? '', saved)
      // Also when the job's progress has taken this dialog's place by now: its owner still has it as open.
      .then(onClose)
      .catch((e) => {
        setError(errorMessage(e))
        setPhase('failed')
      })
  }

  const ready = phase === 'ask' && !!info?.stop
  const plain = phase === 'ask' && !!info?.notRunning
  const question = ready && info ? reopenQuestion(app, info, info.downloadSize ? formatBytes(info.downloadSize) : null) : null

  let footer
  if (ready || plain) {
    footer = (
      <>
        <Button variant="ghost" onClick={onClose}>
          Cancel
        </Button>
        {ready ? (
          <Button variant="primary" disabled={!!info?.tick && !saved} onClick={go}>
            Update and reopen
          </Button>
        ) : (
          <Button
            variant="primary"
            onClick={() => {
              onClose()
              void act(() => invoke('apps:update', app.id))
            }}
          >
            Update
          </Button>
        )}
      </>
    )
  } else if (phase === 'ask' || phase === 'failed') {
    footer = <Button onClick={onClose}>Close</Button>
  }

  return (
    <Dialog
      open
      onOpenChange={(o) => !o && phase !== 'starting' && onClose()}
      title={`Update ${app.name} and open it again?`}
      footer={footer}
    >
      <div className="space-y-3 text-[13px] text-muted">
        {(phase === 'checking' || phase === 'starting') && (
          <p className="flex items-center gap-2">
            <Loader2 className="size-4 animate-spin text-accent" /> {phase === 'checking' ? 'Looking at what is running…' : 'Starting the update…'}
          </p>
        )}
        {plain && <p>{app.name} isn't running any more. It can be updated as usual.</p>}
        {phase === 'ask' && info?.refusal && <p>{info.refusal}</p>}
        {question && (
          <>
            <p>{question.lead}</p>
            {question.notes.map((line) => (
              <p key={line}>{line}</p>
            ))}
            {question.warnings.map((line) => (
              <p key={line} className="text-warn-text">
                {line}
              </p>
            ))}
            {info?.tick && <Checkbox checked={saved} onChange={setSaved} label={SAVED_TICK} />}
          </>
        )}
        {phase === 'failed' && error && <p className="text-danger-text">{error}</p>}
      </div>
    </Dialog>
  )
}
