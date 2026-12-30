import type { LikenessRecord, Person } from '@shared/likeness'
import type { TestStatus } from '@shared/types'
import { AlertTriangle, CheckCircle2, Clock, Gauge, Loader2, RefreshCw, Square } from 'lucide-react'
import { useState } from 'react'
import { answerText, OVERCOOK_NOTE, referencesText, scoreRows, zeroPointText } from '../../lib/likeness'
import { testProgress } from '../../lib/test-spec'
import { useLikeness } from '../../stores/likeness'
import { useTests } from '../../stores/tests'
import { columnPictures, columnsUsable } from '../../lib/testColumn'
import { Badge, Button, Dialog, ProgressBar, Select } from '../ui'
import { useColumnDialog } from './UseColumn'

/** Who a score button goes to: nobody yet (open the people window), the only person, or a choice. */
export function scoreTarget(people: Person[]): 'none' | 'one' | 'pick' {
  return people.length === 0 ? 'none' : people.length === 1 ? 'one' : 'pick'
}

/** Score this test / Score again: with one person it scores at once, with several it asks which, with none it opens
 *  the people window. */
function ScoreButton({ testId, label, ghost }: { testId: string; label: string; ghost?: boolean }) {
  const people = useLikeness((s) => s.people)
  const lastPerson = useLikeness((s) => s.personId)
  const score = useLikeness((s) => s.score)
  const setDialogOpen = useLikeness((s) => s.setDialogOpen)
  const [open, setOpen] = useState(false)
  const [choice, setChoice] = useState('')
  const target = scoreTarget(people)

  const press = (): void => {
    if (target === 'none') setDialogOpen(true)
    else if (target === 'one') void score(testId, people[0].id)
    else {
      setChoice(people.some((p) => p.id === lastPerson) ? lastPerson : people[0].id)
      setOpen(true)
    }
  }
  return (
    <>
      <Button size="sm" variant={ghost ? 'ghost' : 'secondary'} onClick={press}>
        {ghost ? <RefreshCw size={14} /> : <Gauge size={14} />}
        {label}
      </Button>
      <Dialog
        open={open}
        onOpenChange={setOpen}
        title="Score this test"
        footer={
          <>
            <Button onClick={() => setOpen(false)}>Cancel</Button>
            <Button
              disabled={!choice}
              onClick={() => {
                setOpen(false)
                void score(testId, choice)
              }}
            >
              Score
            </Button>
          </>
        }
      >
        <div className="space-y-2">
          <label htmlFor={`score-person-${testId}`} className="text-[13px] font-medium">
            Compare with
          </label>
          <Select id={`score-person-${testId}`} value={choice} onChange={(e) => setChoice(e.target.value)}>
            {people.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </Select>
        </div>
      </Dialog>
    </>
  )
}

function PhaseBadge({ phase }: { phase: LikenessRecord['phase'] }) {
  if (phase === 'waiting')
    return (
      <Badge>
        <Clock size={12} aria-hidden />
        Waiting to score
      </Badge>
    )
  if (phase === 'queued')
    return (
      <Badge>
        <Clock size={12} aria-hidden />
        Queued for scoring
      </Badge>
    )
  return (
    <Badge tone="accent">
      <Loader2 size={12} className="animate-spin" aria-hidden />
      Scoring
    </Badge>
  )
}

function ScoreTable({ status, record }: { status: TestStatus; record: LikenessRecord }) {
  const r = record.result!
  const run = status.run
  const use = useColumnDialog((s) => s.open)
  return (
    <div className="overflow-x-auto rounded-md border border-border">
      <table className="w-full min-w-max border-collapse text-xs tabular-nums">
        <thead>
          <tr className="text-left text-muted">
            <th scope="col" className="px-2 py-1.5 font-medium">
              <span className="sr-only">Measure</span>
            </th>
            {r.columns.map((c, i) => (
              <th key={i} scope="col" className="px-2 py-1.5 text-right font-medium">
                <div className="text-text">{run.cols[i] ?? `Column ${i + 1}`}</div>
                {c.baseline && <div className="font-normal text-faint">without the LoRA</div>}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {scoreRows(run, r).map((row) => (
            <tr key={row.key} className="border-t border-border">
              <th scope="row" className="px-2 py-1 text-left font-medium text-muted">
                {row.label}
              </th>
              {row.values.map((v, i) => (
                <td key={i} className="px-2 py-1 text-right">
                  {v}
                </td>
              ))}
            </tr>
          ))}
          {columnsUsable(status) && (
            <tr className="border-t border-border">
              <th scope="row" className="px-2 py-1 text-left font-medium text-muted">
                <span className="sr-only">Use the column</span>
              </th>
              {r.columns.map((_c, i) => (
                <td key={i} className="px-2 py-1 text-right">
                  <Button
                    size="sm"
                    variant="ghost"
                    aria-label={`Use column ${run.cols[i] ?? i + 1}`}
                    disabled={columnPictures(status, i, null).length === 0}
                    onClick={() => use(run.id, i)}
                  >
                    Use
                  </Button>
                </td>
              ))}
            </tr>
          )}
        </tbody>
      </table>
    </div>
  )
}

function DoneView({ status, record }: { status: TestStatus; record: LikenessRecord }) {
  const redraw = useLikeness((s) => s.redrawGrid)
  const drawing = useTests((s) => !!s.gridDrawing[status.run.id])
  const r = record.result!
  const a = answerText(status.run, r)
  const stale = !!status.run.gridItemId && record.gridScoresAt !== r.at
  return (
    <div className="space-y-1.5">
      <p className="flex items-center gap-1.5 text-[13px] font-medium">
        <CheckCircle2 size={14} className="shrink-0 text-ok" aria-hidden />
        {a.line}
      </p>
      {a.why && <p className="text-xs text-muted">{a.why}</p>}
      {a.facesOnly && (
        <p className="flex items-start gap-1.5 text-xs text-warn-text">
          <AlertTriangle size={12} className="mt-0.5 shrink-0" aria-hidden />
          {a.facesOnly}
        </p>
      )}
      {a.weak && (
        <p className="flex items-center gap-1.5 text-xs text-warn-text">
          <AlertTriangle size={12} className="shrink-0" aria-hidden />
          {a.weak}
        </p>
      )}
      {a.warning && (
        <p role="alert" className="flex items-start gap-1.5 text-xs text-warn-text">
          <AlertTriangle size={12} className="mt-0.5 shrink-0" aria-hidden />
          {a.warning}
        </p>
      )}
      <details className="group">
        <summary className="w-fit cursor-pointer text-xs text-muted hover:text-text">Scores by column</summary>
        <div className="mt-2 space-y-2">
          <ScoreTable status={status} record={record} />
          <div className="space-y-0.5 text-xs text-faint">
            <p>{referencesText(r, record.person)}</p>
            <p>{zeroPointText(r)}.</p>
            <p>{OVERCOOK_NOTE}</p>
            {r.notes.map((n) => (
              <p key={n}>{n}</p>
            ))}
          </div>
        </div>
      </details>
      {stale && (
        <div className="flex flex-wrap items-center gap-2">
          <Button size="sm" disabled={drawing} onClick={() => void redraw(status.run.id)}>
            <RefreshCw size={14} />
            Draw the grid with the scores
          </Button>
          <span className="text-xs text-faint">The old grid picture goes to the Recycle Bin.</span>
        </div>
      )}
    </div>
  )
}

/** The likeness part of a test row: progress while it is scored, the answer and table when it is done, Score this test
 *  when it was not scored. */
export function LikenessRow({ status }: { status: TestStatus }) {
  const record = useLikeness((s) => s.records[status.run.id])
  const cancel = useLikeness((s) => s.cancel)
  const p = testProgress(status)
  const finished = p.active === 0 && p.done > 0

  if (record && (record.phase === 'waiting' || record.phase === 'queued' || record.phase === 'scoring')) {
    const pct = record.progress === undefined ? null : Math.min(99, Math.floor(Math.min(1, Math.max(0, record.progress)) * 100 + 1e-9))
    return (
      <div className="space-y-1.5">
        <div className="flex flex-wrap items-center gap-2">
          <PhaseBadge phase={record.phase} />
          <Button size="sm" onClick={() => void cancel(status.run.id)}>
            <Square size={14} />
            {record.phase === 'scoring' ? 'Stop scoring' : 'Do not score'}
          </Button>
        </div>
        {record.phase === 'scoring' && (
          <div className="flex items-center gap-3">
            {pct !== null && <ProgressBar value={pct / 100} label={`Scoring ${status.run.spec.name}`} className="max-w-64" />}
            <span className="text-xs text-muted tabular-nums" aria-live="polite">
              {record.step ?? 'Scoring'}
              {pct !== null ? ` ${pct}%` : ''}
            </span>
          </div>
        )}
        {record.phase !== 'scoring' && (
          <p className="text-xs text-muted" aria-live="polite">
            {record.phase === 'waiting' ? 'Scoring starts when the pictures are done.' : 'Scoring starts soon.'}
          </p>
        )}
      </div>
    )
  }
  if (record?.phase === 'failed') {
    return (
      <div className="space-y-1.5">
        <p role="alert" className="flex items-start gap-1.5 text-xs text-danger-text">
          <AlertTriangle size={12} className="mt-0.5 shrink-0" aria-hidden />
          Scoring failed: {record.error ?? 'something went wrong'}
        </p>
        {/* an earlier result stays readable */}
        {record.result && <DoneView status={status} record={record} />}
        <ScoreButton testId={status.run.id} label="Score again" />
      </div>
    )
  }
  if (record?.phase === 'done' && record.result) {
    return (
      <div className="space-y-1.5">
        <DoneView status={status} record={record} />
        <ScoreButton testId={status.run.id} label="Score again" ghost />
      </div>
    )
  }
  if (record?.phase === 'cancelled') {
    return (
      <div className="flex flex-wrap items-center gap-2">
        <Badge>Scoring stopped</Badge>
        <ScoreButton testId={status.run.id} label="Score again" />
      </div>
    )
  }
  return finished ? <ScoreButton testId={status.run.id} label="Score this test" /> : null
}
