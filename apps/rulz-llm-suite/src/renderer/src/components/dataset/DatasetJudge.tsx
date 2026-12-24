// The judge of a dataset run: a model suggests Keep or Reject for the undecided outputs. Nothing here sets a verdict but
// the accept buttons.
import { Check, Gavel, Square, X } from 'lucide-react'
import { useMemo, useState } from 'react'
import type { DatasetItem, DatasetRun } from '@shared/dataset'
import { canGoBackTo, criteriaHash, judgeTargets, type DatasetSuggestions } from '@shared/datasetJudge'
import { DEFAULT_GRADE_CRITERIA, JUDGE_CRITERIA_MAX } from '@shared/judge'
import { loadJudgeSetup, useDataset } from '../../stores/dataset'
import { useModels } from '../../stores/models'
import { Button, Dialog, Field, ProgressBar, Select, Switch, Textarea } from '../ui'

const outputs = (n: number): string => `${n.toLocaleString()} output${n === 1 ? '' : 's'}`

/** The filters for suggestions. The one in use is always there, also when another run without suggestions was opened. */
export const judgeFilters = (judged: boolean, outdated: boolean, filter: string): [string, string][] => [
  ...(judged || filter === 'sugKeep' || filter === 'sugReject' ? ([['sugKeep', 'Suggested keep'], ['sugReject', 'Suggested reject']] as [string, string][]) : []),
  ...(outdated || filter === 'outdated' ? ([['outdated', 'Out-of-date suggestions']] as [string, string][]) : [])
]

/** Starts and stops the judge, says how it is doing, and accepts its suggestions for the whole run. */
export function DatasetJudgeBar({ run, found, writing }: { run: DatasetRun; found: DatasetSuggestions; writing: boolean }) {
  const { stop, acceptMany } = useDataset.getState()
  const [open, setOpen] = useState(false)
  const job = run.judging
  const outdated = found.outdated.length
  return (
    <div className="mt-3 flex flex-wrap items-center gap-2 text-xs text-muted">
      {job && !job.ended ? (
        <>
          <Gavel size={13} className="text-accent" />
          <span className="tabular-nums">
            Judging {job.done.toLocaleString()} of {job.total.toLocaleString()}
          </span>
          <ProgressBar value={job.total ? job.done / job.total : 0} className="w-28" />
          <Button size="sm" variant="ghost" onClick={() => void stop(true)}>
            <Square size={12} /> Stop judging
          </Button>
        </>
      ) : (
        <Button size="sm" variant="ghost" disabled={writing} title={writing ? 'Wait until the outputs are written, or stop the run first.' : 'A model reads the undecided outputs and suggests Keep or Reject.'} onClick={() => setOpen(true)}>
          <Gavel size={13} /> {outdated ? 'Judge again…' : 'Judge…'}
        </Button>
      )}
      {found.keep.length > 0 && (
        <Button size="sm" title="Keeps every undecided output the judge suggests to keep, in the whole run." onClick={() => void acceptMany(found.keep, 'keep')}>
          <Check size={12} /> Accept suggested keeps ({found.keep.length.toLocaleString()})
        </Button>
      )}
      {found.reject.length > 0 && (
        <Button size="sm" title="Rejects every undecided output the judge suggests to reject, in the whole run." onClick={() => void acceptMany(found.reject, 'reject')}>
          <X size={12} /> Accept suggested rejects ({found.reject.length.toLocaleString()})
        </Button>
      )}
      {job?.note && <span>{job.note}</span>}
      {outdated > 0 && (
        <span>
          {outdated.toLocaleString()} suggestion{outdated === 1 ? ' is' : 's are'} out of date: made with other criteria.
        </span>
      )}
      <Dialog open={open} onOpenChange={setOpen} title="Judge with a model" description="A model reads each undecided output with its prompt and suggests Keep or Reject. Your verdicts and the export change only when you accept a suggestion.">
        {open && <JudgeForm run={run} close={() => setOpen(false)} />}
      </Dialog>
    </div>
  )
}

function JudgeForm({ run, close }: { run: DatasetRun; close: () => void }) {
  const all = useModels((s) => s.models)
  const models = useMemo(() => all.filter((m) => !m.remote), [all])
  const [setup, setSetup] = useState(() => {
    const last = loadJudgeSetup()
    return { modelId: [run.judge?.modelId, last.modelId].find((id) => models.some((m) => m.id === id)) ?? '', criteria: run.judge?.criteria ?? last.criteria }
  })
  const [again, setAgain] = useState(false)
  const [busy, setBusy] = useState(false)
  const model = models.find((m) => m.id === setup.modelId)
  const { targets, outdated, others } = useMemo(() => {
    const targets = judgeTargets(run.items, { ...setup, again })
    const hash = criteriaHash(setup.criteria)
    return {
      targets: targets.length,
      outdated: targets.filter((i) => i.judged && i.judged.criteria !== hash).length,
      others: run.items.some((i) => i.verdict === null && i.judged?.criteria === hash && i.judged.model !== setup.modelId)
    }
  }, [run.items, setup, again])
  const goBack = !targets && canGoBackTo(run, setup.criteria)
  const start = async (): Promise<void> => {
    setBusy(true)
    if (await useDataset.getState().judge({ ...setup, again, ...(model?.cloud ? { agreed: targets } : {}) })) close()
    else setBusy(false)
  }
  return (
    <>
      <div className="space-y-3 px-5 py-4">
        <Field label="Judge model" hint={run.config.models.some((m) => m.modelId === setup.modelId) ? 'This model wrote outputs of this run, so it may favour its own.' : 'A strong model judges best. It is loaded if it is not.'}>
          <Select value={setup.modelId} onChange={(e) => setSetup((s) => ({ ...s, modelId: e.target.value }))}>
            <option value="">Choose a model…</option>
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name}
                {m.cloud ? ' (OpenRouter)' : ''}
              </option>
            ))}
          </Select>
        </Field>
        <Field
          label="What to judge on"
          hint={
            setup.criteria === DEFAULT_GRADE_CRITERIA ? (
              'Suggestions made with other criteria are out of date and are judged again.'
            ) : (
              <button className="underline-offset-2 hover:underline" onClick={() => setSetup((s) => ({ ...s, criteria: DEFAULT_GRADE_CRITERIA }))}>
                Back to the default
              </button>
            )
          }
        >
          <Textarea rows={4} maxLength={JUDGE_CRITERIA_MAX} value={setup.criteria} onChange={(e) => setSetup((s) => ({ ...s, criteria: e.target.value }))} />
        </Field>
        {(others || again) && (
          <Field inline label="Judge again what another model judged" hint="Its suggestions are replaced.">
            <Switch checked={again} onCheckedChange={setAgain} />
          </Field>
        )}
        <p className="text-xs text-muted">
          {targets
            ? `${outputs(targets)} to judge${outdated ? `, ${outdated.toLocaleString()} of them with a suggestion that is out of date` : ''}. Outputs flagged as cut off, duplicate or refusal are not judged.`
            : goBack
              ? 'Nothing to judge: the suggestions made with these criteria can be used again.'
              : 'Nothing to judge: every undecided output has a suggestion by these criteria, or a flag.'}
        </p>
        {model?.cloud && targets > 0 && (
          <p className="rounded-md border border-warn/25 bg-warn/10 px-3 py-2 text-xs text-warn-text">
            This judge runs at OpenRouter. {outputs(targets)} would be sent to OpenRouter and to the provider that answers, each with its prompt and as it is written here. {model.cloud.info.free ? 'This model is free.' : 'Every request costs money.'} Nothing is sent before you agree with the button below.
          </p>
        )}
      </div>
      <div className="flex justify-end gap-2 border-t border-border px-5 py-3">
        <Button variant="ghost" onClick={close}>
          Cancel
        </Button>
        <Button variant="primary" disabled={!model || busy || (!targets && !goBack)} onClick={() => void start()}>
          {goBack ? 'Use these criteria' : model?.cloud ? `Send ${outputs(targets)} to OpenRouter` : `Judge ${outputs(targets)}`}
        </Button>
      </div>
    </>
  )
}

/** The suggestion for one output, in words that cannot be read as the user's own verdict. */
export function JudgedLine({ item, judge, outdated }: { item: DatasetItem; judge: string; outdated: boolean }) {
  const mark = useDataset((s) => s.mark)
  const j = item.judged
  if (!j) return null
  const open = item.verdict === null
  return (
    <div className="mt-1.5 flex items-start gap-1.5 text-xs text-muted">
      <Gavel size={13} className="mt-px shrink-0 text-accent" />
      <span className="min-w-0">
        <span className={open && !outdated ? 'font-medium text-text' : undefined}>
          The judge ({judge}) {open ? 'suggests' : 'suggested'}: {j.pick}.
        </span>{' '}
        {j.reason}
        {outdated && <span className="text-faint"> (Out of date: made with other criteria.)</span>}
      </span>
      {open && !outdated && (
        <Button size="sm" variant="ghost" className="-my-1.5 shrink-0" onClick={() => void mark(item.id, { verdict: j.pick })}>
          {j.pick === 'keep' ? <Check size={12} /> : <X size={12} />} Accept
        </Button>
      )}
    </div>
  )
}
