import { Gavel, Square, X } from 'lucide-react'
import { useState } from 'react'
import { agreement, DEFAULT_JUDGE_CRITERIA, JUDGE_CRITERIA_MAX, type JudgeItem, type JudgeSource, type JudgeVerdict } from '@shared/judge'
import { cn } from '../../lib/format'
import { jobKey, useJudge } from '../../stores/judge'
import { useModels } from '../../stores/models'
import { Button, Dialog, Field, IconButton, ProgressBar, Select, Switch, Textarea } from '../ui'

/**
 * The judge controls for one compare session or benchmark run: a Judge button that sets up and starts the judge, its
 * progress while it runs, and how often it agreed with your votes.
 */
export function JudgeBar({
  source,
  sourceId,
  items,
  pairs,
  disabled
}: {
  source: JudgeSource
  sourceId: string
  /** What to judge: `again` = also the pairs it already decided. */
  items: (again: boolean) => JudgeItem[]
  /** Every pair with your vote and the judge's verdict, for the agreement line. */
  pairs: { vote: string | null; judge?: JudgeVerdict | null }[]
  disabled?: boolean
}) {
  const job = useJudge((s) => s.jobs[jobKey(source, sourceId)])
  const [open, setOpen] = useState(false)
  const running = !!job && !job.ended
  const judged = pairs.filter((p) => p.judge).length
  const { both, agree } = agreement(pairs)
  return (
    <div className="flex flex-wrap items-center gap-2 text-xs text-muted">
      {running ? (
        <>
          <Gavel size={13} className="text-accent" />
          <span>
            Judging {job.done.toLocaleString()} of {job.total.toLocaleString()}
          </span>
          <ProgressBar value={job.total ? job.done / job.total : 0} className="w-28" />
          {job.note && <span className="text-faint">{job.note}</span>}
          <Button size="sm" variant="ghost" onClick={() => useJudge.getState().stop(source, sourceId)}>
            <Square size={12} /> Stop
          </Button>
        </>
      ) : (
        <>
          <Button size="sm" variant="ghost" onClick={() => setOpen(true)} disabled={disabled}>
            <Gavel size={13} /> Judge…
          </Button>
          {judged > 0 && (
            <span>
              Judge decided {judged.toLocaleString()} of {pairs.length.toLocaleString()}
              {both > 0 && `, agreed with you on ${agree.toLocaleString()} of ${both.toLocaleString()} (${Math.round((agree / both) * 100)} %)`}
            </span>
          )}
          {job?.ended && (job.note || job.ended === 'stopped') && (
            <span className="flex items-center gap-1 text-faint">
              {job.ended === 'stopped' ? 'Stopped.' : ''} {job.note}
              <IconButton size="sm" label="Dismiss" onClick={() => useJudge.getState().dismiss(source, sourceId)}>
                <X size={12} />
              </IconButton>
            </span>
          )}
        </>
      )}
      <JudgeDialog open={open} onOpenChange={setOpen} source={source} sourceId={sourceId} items={items} />
    </div>
  )
}

function JudgeDialog({
  open,
  onOpenChange,
  source,
  sourceId,
  items
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  source: JudgeSource
  sourceId: string
  items: (again: boolean) => JudgeItem[]
}) {
  const setup = useJudge((s) => s.setup)
  const models = useModels((s) => s.models).filter((m) => !m.remote)
  const [again, setAgain] = useState(false)
  const count = open ? items(again).length : 0
  const update = (patch: Partial<typeof setup>): void => useJudge.getState().saveSetup({ ...setup, ...patch })
  const start = async (): Promise<void> => {
    if (await useJudge.getState().start(source, sourceId, items(again))) onOpenChange(false)
  }
  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      title="Judge with a model"
      description="A model reads both answers to each prompt and says which is better. Its verdicts are kept beside your votes, never in place of them."
      footer={
        <>
          <Button variant="ghost" onClick={() => onOpenChange(false)}>
            Cancel
          </Button>
          <Button onClick={() => void start()} disabled={!setup.modelId || count === 0}>
            Judge {count.toLocaleString()} {count === 1 ? 'pair' : 'pairs'}
          </Button>
        </>
      }
    >
      <div className="space-y-3 px-5 py-4">
        <Field label="Judge model" hint="A strong model judges best; it should not be one of the models being compared. It is loaded if it is not.">
          <Select value={setup.modelId} onChange={(e) => update({ modelId: e.target.value })}>
            <option value="">Choose a model…</option>
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name}
                {m.cloud ? ' (OpenRouter)' : ''}
              </option>
            ))}
          </Select>
        </Field>
        <Field inline label="Ask in both orders" hint="Judges each pair twice with the answers swapped; if it changes its mind, the verdict is a tie. Fairer, twice as slow.">
          <Switch checked={setup.bothOrders} onCheckedChange={(v) => update({ bothOrders: v })} />
        </Field>
        <Field
          label="What to judge on"
          hint={
            <button className={cn('underline-offset-2 hover:underline', setup.criteria === DEFAULT_JUDGE_CRITERIA && 'hidden')} onClick={() => update({ criteria: DEFAULT_JUDGE_CRITERIA })}>
              Back to the default
            </button>
          }
        >
          <Textarea rows={3} maxLength={JUDGE_CRITERIA_MAX} value={setup.criteria} onChange={(e) => update({ criteria: e.target.value })} />
        </Field>
        <Field inline label="Judge again the pairs it already decided">
          <Switch checked={again} onCheckedChange={setAgain} />
        </Field>
      </div>
    </Dialog>
  )
}

/** The judge's verdict on one pair, in the words of the columns shown (`a`/`b` are what the columns are called). */
export function JudgeVerdictLine({ verdict, winnerLabel }: { verdict: JudgeVerdict; winnerLabel: string }) {
  return (
    <div className="flex items-start gap-1.5 text-xs text-muted">
      <Gavel size={13} className="mt-px shrink-0 text-accent" />
      <span>
        <span className="font-medium text-text">Judge ({verdict.model}): {winnerLabel}.</span> {verdict.reason}
        {verdict.consistent === false && <span className="text-faint"> (It changed its mind when the order was swapped.)</span>}
      </span>
    </div>
  )
}
