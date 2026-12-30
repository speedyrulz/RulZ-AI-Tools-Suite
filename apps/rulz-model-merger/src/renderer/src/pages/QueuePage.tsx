import { AlertTriangle, Info, ListOrdered, Pause, Play } from 'lucide-react'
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
            <Button size="lg" disabled={state.pausing || locked} onClick={() => void pause()}>
              <Pause size={18} />
              {state.pausing ? 'Pausing after this job' : 'Pause after this job'}
            </Button>
          ) : null}
          <Button variant="primary" size="lg" disabled={startOff} onClick={() => void start()}>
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
          <Button disabled={ended === 0 || locked} onClick={() => void clearFinished()}>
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
