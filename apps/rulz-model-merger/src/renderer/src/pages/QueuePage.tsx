import { AlertTriangle, Info, ListOrdered, Pause, Play } from 'lucide-react'
import { useLayoutEffect, useRef, type RefObject } from 'react'
import { queueEntryEnded } from '@shared/queue'
import { QueueRow } from '../components/queue/QueueRows'
import { Button, Card, PageTitle, Switch } from '../components/ui'
import { QUEUE_EMPTY_TEXT, queueStateText, queueWaitingCount } from '../lib/queue'
import { useRowFocus } from '../lib/rowFocus'
import { useQueue } from '../stores/queue'

/** The queue: jobs added with "Add to queue" run one after another, started here and never by themselves. */
export function QueuePage() {
  const state = useQueue((s) => s.state)
  const start = useQueue((s) => s.start)
  const pause = useQueue((s) => s.pause)
  const clearFinished = useQueue((s) => s.clearFinished)
  const setStop = useQueue((s) => s.setStopOnFailure)
  const rowFocus = useRowFocus(state?.entries.map((e) => `${e.id} ${e.status}`).join() ?? '')
  const startButton = useRef<HTMLButtonElement>(null)
  const pauseButton = useRef<HTMLButtonElement>(null)
  const clearButton = useRef<HTMLButtonElement>(null)
  /** The button of the top card that was pressed while it had the focus, and the one that follows from it. */
  const pressed = useRef<{ from: HTMLButtonElement; next: RefObject<HTMLButtonElement | null> | null } | null>(null)
  const press = (button: EventTarget | null, next: RefObject<HTMLButtonElement | null> | null): void => {
    pressed.current = button && button === document.activeElement ? { from: button as HTMLButtonElement, next } : null
  }

  // Its own action turns that button off (or takes it away), and the focus would fall to the page: it goes on to the
  // button that follows, or to the list of jobs.
  useLayoutEffect(() => {
    const p = pressed.current
    if (!p) return
    // The user went somewhere else while the action ran: the focus stays there.
    if (document.activeElement && document.activeElement !== document.body && document.activeElement !== p.from) {
      pressed.current = null
      return
    }
    if (p.from.isConnected && !p.from.matches(':disabled')) return
    pressed.current = null
    const next = p.next?.current
    ;(next && !next.matches(':disabled') ? next : rowFocus.ref.current)?.focus()
  })

  if (!state) return <p className="text-[13px] text-muted">Loading the queue.</p>

  const waiting = queueWaitingCount(state)
  const ended = state.entries.filter((e) => queueEntryEnded(e.status)).length
  const locked = !!state.locked
  const startOff = locked || waiting === 0 || (state.running && !state.pausing)

  return (
    <div className="space-y-6">
      <PageTitle title="Queue">Jobs run one after another, unattended. The queue does not start by itself when the app opens.</PageTitle>

      <Card>
        <div className="flex flex-wrap items-center gap-4">
          {state.running ? (
            <Button
              ref={pauseButton}
              size="lg"
              disabled={state.pausing || locked}
              onClick={() => {
                press(pauseButton.current, startButton)
                void pause()
              }}
            >
              <Pause size={18} />
              {state.pausing ? 'Pausing after this job' : 'Pause after this job'}
            </Button>
          ) : null}
          <Button
            ref={startButton}
            variant="primary"
            size="lg"
            disabled={startOff}
            onClick={() => {
              press(startButton.current, pauseButton)
              void start()
            }}
          >
            <Play size={18} />
            {state.running && state.pausing ? 'Keep going' : 'Start queue'}
          </Button>
          <div className="flex items-center gap-2">
            <Switch id="queue-stop" checked={state.stopOnFailure} disabled={locked} onCheckedChange={(v) => void setStop(v)} label="Stop the queue when a job fails" />
            <label htmlFor="queue-stop" className="text-[13px]">
              Stop the queue when a job fails
            </label>
          </div>
          <div className="flex-1" />
          <Button
            ref={clearButton}
            disabled={ended === 0 || locked}
            onClick={() => {
              press(clearButton.current, null)
              void clearFinished()
            }}
          >
            Clear finished
          </Button>
        </div>
        <p className="mt-3 text-[13px] text-muted" aria-live="polite">
          {queueStateText(state)}
        </p>
        {state.notice && (
          <p className="mt-2 flex items-start gap-1.5 text-[13px] text-warn-text">
            <Info size={14} className="mt-0.5 shrink-0" />
            {state.notice}
          </p>
        )}
        {state.saveError && (
          <p className="mt-2 flex items-start gap-1.5 text-[13px] text-danger-text">
            <AlertTriangle size={14} className="mt-0.5 shrink-0" />
            {state.saveError} The jobs go on in memory, but the next job does not start until a save works.
          </p>
        )}
      </Card>

      <Card title="Jobs" description={waiting > 0 ? `${waiting} ${waiting === 1 ? 'job' : 'jobs'} still to do` : undefined}>
        <div ref={rowFocus.ref} onClickCapture={rowFocus.onClickCapture} tabIndex={-1} role="group" aria-label="Jobs">
          {state.entries.length === 0 ? (
            <div className="flex items-start gap-3 text-[13px] text-muted">
              <ListOrdered size={18} className="mt-0.5 shrink-0" />
              <p>{QUEUE_EMPTY_TEXT}</p>
            </div>
          ) : (
            <ul>
              {state.entries.map((e) => (
                <QueueRow key={e.id} entry={e} entries={state.entries} />
              ))}
            </ul>
          )}
        </div>
      </Card>
    </div>
  )
}
