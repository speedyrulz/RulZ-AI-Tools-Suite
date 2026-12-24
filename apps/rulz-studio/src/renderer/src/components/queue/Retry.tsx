import type { GpuChoice, Job } from '@shared/types'
import { ChevronDown, ChevronUp, Copy, Puzzle, RotateCcw, SlidersHorizontal } from 'lucide-react'
import { useState } from 'react'
import { wasOnRental } from '../../lib/jobs'
import { notifyError, notifyInfo } from '../../lib/notify'
import { isRentalId } from '../../lib/rental'
import { currentCardView, fallbackCard, lostRental, rentalLost, useCardView } from '../../stores/cards'
import { useJobs } from '../../stores/jobs'
import { useRetry, type RetryAsk } from '../../stores/retry'
import { useTests } from '../../stores/tests'
import { RentalCardLine } from '../rental/CardLine'
import { Button, Dialog, Field, IconButton, Segmented, Spinner } from '../ui'

/** Retry of ended jobs of one batch. The pictures of a LoRA test that is still listed are looked after on the Test page. */
export function RetryActions({ jobs, label, what }: { jobs: Job[]; label: string; what: string }) {
  const testId = jobs[0]?.testId
  const listed = useTests((s) => !!testId && s.tests.some((t) => t.run.id === testId))
  const busy = useJobs((s) => jobs.some((j) => s.retrying[j.id]))
  if (jobs.length === 0) return null
  if (testId && listed) {
    return (
      <Button size="sm" variant="ghost" aria-label={`Fill the gaps in the test of ${what}`} onClick={() => void useTests.getState().extend(testId)}>
        <Puzzle size={14} />
        Fill the gaps
      </Button>
    )
  }
  return (
    <div className="flex shrink-0 items-center gap-1">
      <Button size="sm" variant="ghost" disabled={busy} aria-label={`${label}: ${what}`} onClick={() => void useRetry.getState().start(jobs)}>
        {busy ? <Spinner size={14} /> : <RotateCcw size={14} />}
        {label}
      </Button>
      {/* for a rental's jobs the button itself asks */}
      {!jobs.some(wasOnRental) && (
        <IconButton label={`Retry ${what} on another card`} className="size-8" disabled={busy} onClick={() => useRetry.getState().choose(jobs)}>
          <SlidersHorizontal size={14} />
        </IconButton>
      )}
    </div>
  )
}

/** The window that asks for the card. Mounted only while it asks, so each time starts from the default. */
export function RetryDialog() {
  const ask = useRetry((s) => s.ask)
  return ask ? <ChooseCard key={ask.jobs.map((j) => j.id).join()} ask={ask} /> : null
}

function ChooseCard({ ask }: { ask: RetryAsk }) {
  // A rental costs money: none is chosen beforehand, also when the jobs ran on it.
  const [gpu, setGpu] = useState<GpuChoice>(fallbackCard)
  const close = useRetry((s) => s.close)
  const busy = useJobs((s) => ask.jobs.some((j) => s.retrying[j.id]))
  const view = useCardView(gpu)
  const send = async (): Promise<void> => {
    if (lostRental(gpu, currentCardView(gpu))) {
      rentalLost(setGpu)
      return
    }
    if (await useJobs.getState().retry(ask.jobs.map((j) => j.id), currentCardView(gpu).effective)) close()
  }
  return (
    <Dialog
      open
      onOpenChange={(open) => {
        if (!open) close()
      }}
      title={ask.jobs.length === 1 ? 'Retry this job' : `Retry ${ask.jobs.length} jobs`}
      footer={
        <>
          <Button onClick={close}>Cancel</Button>
          <Button variant="primary" disabled={busy} onClick={() => void send()}>
            {busy ? <Spinner size={14} /> : <RotateCcw size={14} />}
            Retry
          </Button>
        </>
      }
    >
      <CardChoice ask={ask} gpu={gpu} view={view} onChange={setGpu} />
    </Dialog>
  )
}

/** What the window shows. */
export function CardChoice({ ask, gpu, view, onChange }: { ask: RetryAsk; gpu: GpuChoice; view: ReturnType<typeof useCardView>; onChange: (gpu: GpuChoice) => void }) {
  const workflow = ask.jobs.some((j) => j.settings.workflow)
  const options = workflow ? view.options.filter((o) => !isRentalId(o.value)) : view.options
  const rental = options.some((o) => isRentalId(o.value)) || ask.jobs.some(wasOnRental)
  return (
    <div className="space-y-3 text-[13px] text-body">
      <p>{ask.why ? `${ask.why} ` : ''}Choose where to run {ask.jobs.length === 1 ? 'it' : 'them'} now, with the same settings and seed.</p>
      <Field label="Card">
        <Segmented label="Card" stack={options.length > 3} value={view.effective} options={options} onChange={onChange} />
        <RentalCardLine gpu={view.effective} />
      </Field>
      {rental && <p className="text-xs text-warn-text">A rental costs money while it runs.</p>}
      {workflow && <p className="text-xs text-muted">Workflows run on your own cards only.</p>}
      {gpu === 'both' && view.online.length === 0 && <p className="text-xs text-muted">None of your cards is online now. The retry waits until one is.</p>}
    </div>
  )
}

/** Why a job failed: one line, and the whole text on demand. */
export function JobError({ text, open: first = false }: { text: string; open?: boolean }) {
  const [open, setOpen] = useState(first)
  const copy = async (): Promise<void> => {
    try {
      await navigator.clipboard.writeText(text)
      notifyInfo('Copied the error')
    } catch {
      notifyError(new Error('The error could not be copied.'))
    }
  }
  return (
    <div className="space-y-1.5">
      <div className="flex items-center gap-2">
        {!open && <p className="min-w-0 truncate text-xs text-danger-text">{text}</p>}
        <Button size="sm" variant="ghost" className="h-6 shrink-0 px-2 text-xs" aria-expanded={open} onClick={() => setOpen(!open)}>
          {open ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
          {open ? 'Hide the error' : 'Whole error'}
        </Button>
        {open && (
          <Button size="sm" variant="ghost" className="h-6 shrink-0 px-2 text-xs" onClick={() => void copy()}>
            <Copy size={12} />
            Copy
          </Button>
        )}
      </div>
      {open && (
        <pre className="max-h-60 overflow-auto rounded-lg border border-border bg-code-bg p-3 font-mono text-xs leading-5 break-words whitespace-pre-wrap text-danger-text select-text">{text}</pre>
      )}
    </div>
  )
}
