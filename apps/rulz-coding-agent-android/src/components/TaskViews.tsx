import { Ban, Check, ChevronRight, Circle, CircleDot, Gauge, FileMinus, FilePen, FilePlus, Hourglass, LoaderCircle, Minus, X } from 'lucide-react'
import { memo, useEffect, useMemo, useRef, useState } from 'react'
import { diffLines, withContext, type DiffLine } from '@shared/diff'
import { formatDollars } from '@shared/modes'
import type { ChangedFile, FileDiff, PlanItem, Step } from '@shared/types'
import { errorMessage, invoke } from '../lib/api'
import { draftSummary } from '../lib/drafts'
import { cn } from '../lib/format'
import { nearBottom } from '../lib/uiLogic'
import { shownTask, useWorkspace } from '../stores/workspace'
import { TextBlocks, useGrowing } from './TextBlocks'
import { Badge, Button, Select, Sheet } from './ui'

/** Which task's steps and files are shown, when there is more than one. */
export function TaskPicker() {
  const tasks = useWorkspace((s) => s.tasks)
  const selected = useWorkspace((s) => s.selectedTaskId)
  const select = useWorkspace((s) => s.selectTask)
  const task = shownTask(tasks, selected)
  if (tasks.length < 2) return task ? <div className="truncate px-4 pt-3 text-[13px] text-muted">{task.title}</div> : null
  return (
    <div className="px-4 pt-3">
      <Select value={task?.id ?? ''} onChange={(e) => select(e.target.value === tasks[tasks.length - 1].id ? null : e.target.value)} aria-label="Task">
        {[...tasks].reverse().map((t) => (
          <option key={t.id} value={t.id}>
            {t.title}
            {t.undone ? ' (undone)' : ''}
          </option>
        ))}
      </Select>
    </div>
  )
}

/** Speculative decoding (MTP / draft model) in the shown task: how many guesses the model kept, and the time that saved. Tap for the counts. */
export function DraftReadout() {
  const tasks = useWorkspace((s) => s.tasks)
  const selected = useWorkspace((s) => s.selectedTaskId)
  const [open, setOpen] = useState(false)
  const summary = draftSummary(shownTask(tasks, selected)?.draft)
  if (!summary) return null
  return (
    <div className="px-4 pt-2 text-[13px] text-faint">
      <button
        type="button"
        className="flex items-center gap-1.5 tabular-nums"
        onClick={() => setOpen(!open)}
        aria-expanded={open}
        aria-label={`Drafts ${summary.rate}% accepted, ${summary.saved}`}
      >
        <Gauge size={14} />
        <span>Drafts</span>
        <span>
          {summary.rate}% · {summary.saved}
        </span>
        <ChevronRight size={13} className={cn('transition-transform', open && 'rotate-90')} />
      </button>
      {open && (
        <div className="mt-1.5 space-y-1 rounded-lg bg-panel-2 px-3 py-2 text-muted">
          <p>Speculative decoding (MTP) in this task: {summary.detail}</p>
          <p className="text-[12px] text-faint">{summary.how}</p>
        </div>
      )}
    </div>
  )
}

/** What the shown task has cost at OpenRouter so far (only OpenRouter models report a cost). */
export function CostReadout() {
  const tasks = useWorkspace((s) => s.tasks)
  const selected = useWorkspace((s) => s.selectedTaskId)
  const cost = shownTask(tasks, selected)?.cost
  if (!cost) return null
  return (
    <div className="px-4 pt-2 text-[13px] text-faint tabular-nums" aria-label={`Cost ${formatDollars(cost)} at OpenRouter`}>
      Cost {formatDollars(cost)} at OpenRouter (without requests that were cut off)
    </div>
  )
}

function StepIcon({ status }: { status: Step['status'] }) {
  switch (status) {
    case 'running':
      return <LoaderCircle size={17} className="animate-spin text-accent" />
    case 'done':
      return <Check size={17} className="text-ok" />
    case 'error':
      return <X size={17} className="text-danger" />
    case 'waiting':
      return <Hourglass size={16} className="text-warn" />
    case 'refused':
      return <Ban size={16} className="text-danger" />
    case 'skipped':
      return <Minus size={17} className="text-faint" />
    default:
      return <Circle size={13} className="text-faint" />
  }
}

const STATUS_WORD: Partial<Record<Step['status'], string>> = {
  waiting: 'Waiting for your OK',
  error: 'Didn’t work; I’ll look at why',
  refused: 'Not allowed',
  skipped: 'Skipped'
}

/** The agent's own checklist for the task; nothing shows when the computer's agent is older than 0.20.0 or made none. */
export function PlanList() {
  const tasks = useWorkspace((s) => s.tasks)
  const selected = useWorkspace((s) => s.selectedTaskId)
  const task = shownTask(tasks, selected)
  const plan: PlanItem[] = task?.plan ?? []
  if (!plan.length) return null
  const live = task?.outcome === 'running'
  const done = plan.filter((p) => p.status === 'done').length
  return (
    <section className="px-4 pt-3" aria-label="Plan">
      <h3 className="font-[family-name:var(--font-display)] flex items-center gap-2 pb-1.5 text-[13px] font-semibold">
        Plan
        <Badge>
          {done} of {plan.length} done
        </Badge>
      </h3>
      <ul>
        {plan.map((p, i) => (
          <li key={i} className="flex items-start gap-2.5 py-1">
            <span className="mt-0.5 flex size-5 shrink-0 items-center justify-center">
              {p.status === 'done' ? (
                <Check size={15} className="text-ok" aria-label="Done" />
              ) : p.status === 'doing' && live ? (
                <LoaderCircle size={15} className="animate-spin text-accent" aria-label="Working on this" />
              ) : p.status === 'doing' ? (
                <CircleDot size={13} className="text-warn" aria-label="Started, not finished" />
              ) : (
                <Circle size={12} className="text-faint" aria-label="Not started" />
              )}
            </span>
            <span className={cn('min-w-0 flex-1 text-[14px] leading-snug', p.status !== 'doing' && 'text-muted')}>{p.text}</span>
          </li>
        ))}
      </ul>
    </section>
  )
}

export function StepList() {
  const tasks = useWorkspace((s) => s.tasks)
  const selected = useWorkspace((s) => s.selectedTaskId)
  const steps = shownTask(tasks, selected)?.steps ?? []
  if (!steps.length) return <p className="px-4 py-6 text-sm text-faint">What I'm doing will show up here, step by step.</p>
  return (
    <div className="px-2 py-2">
      {steps.map((s) => (
        <StepRow key={s.id} step={s} />
      ))}
    </div>
  )
}

/** Memoized: output comes in many small pieces, and only its own step changes. */
const StepRow = memo(function StepRow({ step }: { step: Step }) {
  const [open, setOpen] = useState(false)
  const outRef = useRef<HTMLPreElement>(null)
  // Follow the output only if the reader was at the end before this update; a box that was just opened starts at the end.
  const stick = useRef(true)
  useEffect(() => {
    if (open && outRef.current && stick.current) outRef.current.scrollTop = outRef.current.scrollHeight
  }, [open, step.output])
  const note = step.note ?? STATUS_WORD[step.status]

  return (
    <div className={cn('rounded-lg', open && 'bg-panel-2')}>
      <button className="flex w-full items-start gap-2.5 rounded-lg px-2 py-2.5 text-left active:bg-hover" onClick={() => {
          stick.current = true
          setOpen(!open)
        }}>
        <span className="mt-0.5 flex size-5 shrink-0 items-center justify-center">
          <StepIcon status={step.status} />
        </span>
        <span className="min-w-0 flex-1">
          <span className="block text-[15px] leading-snug">{step.title}</span>
          {note && step.status !== 'done' && step.status !== 'running' && <span className="block text-[12px] text-faint">{note}</span>}
        </span>
        <ChevronRight size={15} className={cn('mt-1 shrink-0 text-faint transition-transform', open && 'rotate-90')} aria-label="Show details" />
      </button>
      {open && (
        <div className="space-y-1.5 px-2 pb-2">
          {step.detail && <pre className="overflow-x-auto rounded border border-border bg-code px-2 py-1.5 font-mono text-[12px] whitespace-pre-wrap">{step.detail}</pre>}
          {step.output ? (
            <pre
              ref={outRef}
              onScroll={(e) => {
                const el = e.currentTarget
                stick.current = nearBottom(el.scrollTop, el.clientHeight, el.scrollHeight)
              }}
              className="max-h-72 overflow-auto rounded border border-border bg-code px-2 py-1.5 font-mono text-[12px] whitespace-pre-wrap text-muted">
              <TextBlocks text={step.output} />
            </pre>
          ) : (
            step.status === 'running' && <p className="text-[12px] text-faint">No output yet.</p>
          )}
        </div>
      )}
    </div>
  )
})

export function FileList() {
  // Not the whole tasks: they change with every piece of output.
  const taskId = useWorkspace((s) => shownTask(s.tasks, s.selectedTaskId)?.id ?? '')
  const files = useWorkspace((s) => shownTask(s.tasks, s.selectedTaskId)?.files)
  // The open diff keeps its own task: the list above it moves on to the next task by itself.
  const [diff, setDiff] = useState<{ taskId: string; file: ChangedFile } | null>(null)
  const gone = useWorkspace((s) => !!diff && !s.tasks.some((t) => t.id === diff.taskId))
  // Its task is no longer there (another project): closed for good, so it can't come back later.
  useEffect(() => {
    if (gone) setDiff(null)
  }, [gone])

  return (
    <>
      {files?.length ? (
        <ChangedFiles files={files} onPick={(file) => setDiff({ taskId, file })} />
      ) : (
        <p className="px-4 py-6 text-sm text-faint">Files I create or change will show up here. Tap one to see what changed.</p>
      )}
      <DiffSheet taskId={diff?.taskId ?? ''} file={gone ? null : (diff?.file ?? null)} onClose={() => setDiff(null)} />
    </>
  )
}

function ChangedFiles({ files, onPick }: { files: ChangedFile[]; onPick: (file: ChangedFile) => void }) {
  return (
    <div className="px-2 py-2">
      {files.map((f) => (
        <button key={f.path} onClick={() => onPick(f)} className="flex w-full items-center gap-2.5 rounded-lg px-2 py-3 text-left text-[14px] active:bg-hover">
          {f.change === 'created' ? (
            <FilePlus size={17} className="shrink-0 text-ok" />
          ) : f.change === 'deleted' ? (
            <FileMinus size={17} className="shrink-0 text-danger" />
          ) : (
            <FilePen size={17} className="shrink-0 text-warn" />
          )}
          <span className={cn('min-w-0 flex-1 break-all', f.change === 'deleted' && 'text-muted line-through')}>{f.path}</span>
          <span className="shrink-0 text-[12px] text-faint">{f.change === 'created' ? 'new' : f.change}</span>
        </button>
      ))}
    </div>
  )
}

/** Rows of a diff built in one go. */
const DIFF_ROWS = 250

/** Memoized: the rows that are there stay as they are while more are added below. */
const DiffRows = memo(function DiffRows({ lines, from, to }: { lines: (DiffLine | null)[]; from: number; to: number }) {
  return (
    <div>
      {lines.slice(from, to).map((l, i) =>
        l === null ? (
          <div key={i} className="border-y border-border bg-panel-2 px-3 py-0.5 text-[11px] text-faint">
            ⋯
          </div>
        ) : (
          <div key={i} className={cn('flex w-max min-w-full', l.kind === 'add' && 'diff-add', l.kind === 'del' && 'diff-del')}>
            <span className="w-9 shrink-0 pr-1.5 text-right text-faint select-none">{l.kind === 'del' ? l.oldNo : l.newNo}</span>
            <span className="w-3.5 shrink-0 text-faint select-none">{l.kind === 'add' ? '+' : l.kind === 'del' ? '−' : ''}</span>
            <span className="pr-3 whitespace-pre">{l.text}</span>
          </div>
        )
      )}
    </div>
  )
})

function DiffSheet({ taskId, file, onClose }: { taskId: string; file: ChangedFile | null; onClose: () => void }) {
  const projectPath = useWorkspace((s) => s.project?.path)
  const [diff, setDiff] = useState<FileDiff | null>(null)
  const [error, setError] = useState('')
  const [limit, setLimit] = useState(2000)

  useEffect(() => {
    setLimit(2000)
    setDiff(null)
    setError('')
    if (!file || !projectPath) return
    let cancelled = false
    invoke('files:diff', projectPath, taskId, file.path).then(
      (d) => !cancelled && setDiff(d),
      (e) => !cancelled && setError(errorMessage(e))
    )
    return () => {
      cancelled = true
    }
  }, [file, projectPath, taskId])

  const lines = useMemo(() => {
    if (!diff || diff.binary || diff.tooLarge) return null
    const all = diffLines(diff.before ?? '', diff.after ?? '')
    return file?.change === 'changed' ? withContext(all, 3) : all
  }, [diff, file])

  // The first rows at once, the others right after, a piece at a time.
  const total = Math.min(limit, lines?.length ?? 0)
  const pieces = useGrowing(Math.ceil(total / DIFF_ROWS), lines)

  return (
    <Sheet
      open={!!file}
      onOpenChange={(o) => !o && onClose()}
      full
      title={file?.path ?? ''}
      description={file?.change === 'created' ? 'New file' : file?.change === 'deleted' ? 'Deleted file' : 'Green lines were added, red lines removed'}
    >
      <div className="px-2 pb-4">
        {error && <p className="px-2 text-sm text-danger-text">{error}</p>}
        {!diff && !error && <p className="px-2 text-sm text-faint">Loading…</p>}
        {diff?.binary && <p className="px-2 text-sm text-muted">This isn't a text file, so there's nothing to show here.</p>}
        {diff?.tooLarge && <p className="px-2 text-sm text-muted">This file is too large to show here.</p>}
        {lines && (
          <div className="overflow-x-auto rounded-lg border border-border bg-code font-mono text-[11.5px] leading-relaxed">
            {lines.length === 0 && <p className="p-3 text-faint">(empty file)</p>}
            <div className="w-max min-w-full">
              {Array.from({ length: pieces }, (_, i) => (
                <DiffRows key={i} lines={lines} from={i * DIFF_ROWS} to={Math.min(total, (i + 1) * DIFF_ROWS)} />
              ))}
            </div>
          </div>
        )}
        {lines && lines.length > limit && <Button onClick={() => setLimit((n) => n + 2000)}>Show more</Button>}
      </div>
    </Sheet>
  )
}

/** Small count for the Files tab. */
export function FileCount() {
  const tasks = useWorkspace((s) => s.tasks)
  const selected = useWorkspace((s) => s.selectedTaskId)
  const n = shownTask(tasks, selected)?.files.length ?? 0
  return n ? <Badge className="px-1 py-0 text-[10px]">{n}</Badge> : null
}
