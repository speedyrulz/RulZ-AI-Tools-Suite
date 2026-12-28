import { ArrowDown, ArrowUp, ChevronRight, Play } from 'lucide-react'
import { Fragment, useMemo, useState } from 'react'
import { BENCH_KIND_HINTS, BENCH_KIND_NAMES, BENCH_TEXT_KINDS, comboLabel, compareRows, rowStatus, unfinishedModels, type BenchActive, type BenchCompareRow, type BenchmarkRun, type BenchRowStatus } from '@shared/benchmark'
import { fmtGbFromBytes, fmtMiB, fmtMs, fmtTps, nextCompareSort, queueCandidates, sortCompareRows, TWO_ENGINES_NOTE, twoEngines, type CompareKey, type CompareSort } from '../../lib/bench'
import { cn, formatNumber, relativeTime } from '../../lib/format'
import { benchActive, useBench } from '../../stores/bench'
import { useModels } from '../../stores/models'
import { Badge, Button, Tooltip } from '../ui'

const STATUS: Record<BenchRowStatus, { label: string; tone: 'neutral' | 'accent' | 'warn' | 'danger' | 'ok'; hint: string }> = {
  waiting: { label: 'Waiting', tone: 'neutral', hint: 'Its turn comes after the models before it.' },
  running: { label: 'Running', tone: 'accent', hint: 'Being measured now.' },
  done: { label: 'Done', tone: 'ok', hint: 'Measured.' },
  failed: { label: 'Failed', tone: 'danger', hint: 'The model could not be measured.' },
  skipped: { label: 'Skipped', tone: 'warn', hint: 'No combination was measured: the memory estimate said none would fit, or the engine left out a setting.' },
  stopped: { label: 'Stopped', tone: 'neutral', hint: 'The benchmark was stopped before this model was finished.' },
  none: { label: 'No result', tone: 'neutral', hint: 'This model was not started, or its run was deleted or is no longer kept.' }
}

/** Why a row has no figures, or that its results were not saved; '' when there is nothing to say. */
function rowError(row: BenchCompareRow): string {
  if (row.run?.error) return row.run.error
  return row.best ? '' : (row.run?.results.find((r) => r.status === 'failed')?.error ?? '')
}

const td = 'px-2 py-1 text-right whitespace-nowrap text-muted tabular-nums'

/** The comparison table: one row per model of a queue, sorted by a click (or Enter) on a column's name. */
export function BenchCompareTable({ rows, seriesId, active, nameOf }: { rows: BenchCompareRow[]; seriesId: string; active: BenchActive | null; nameOf: (modelId: string) => string }) {
  const [sort, setSort] = useState<CompareSort | null>(null)
  const kinds = BENCH_TEXT_KINDS.filter((k) => rows.some((r) => r.run?.prompt.kinds?.includes(k)))
  const name = (r: BenchCompareRow): string => r.run?.modelName ?? nameOf(r.modelId)
  const sorted = sortCompareRows(rows, sort, (r) => ({ name: name(r), status: STATUS[rowStatus(r, seriesId, active)].label }))
  const cols: { key: CompareKey; label: string; hint: string; left?: boolean }[] = [
    { key: 'model', label: 'Model', hint: 'The model’s name.', left: true },
    { key: 'status', label: 'Status', hint: 'Where this model stands in the queue.', left: true },
    { key: 'size', label: 'File size', hint: 'Size of the model file in GB.' },
    { key: 'gen', label: 'Gen t/s', hint: kinds.length > 1 ? 'Generation speed, tokens per second: the mean of the kinds of text.' : 'Generation speed, tokens per second.' },
    ...kinds.map((k) => ({ key: k, label: `${BENCH_KIND_NAMES[k]} t/s`, hint: `Generation speed writing ${BENCH_KIND_HINTS[k]}, tokens per second.` })),
    { key: 'prompt', label: 'Prompt t/s', hint: 'Prompt processing speed, tokens per second.' },
    { key: 'ttft', label: 'First token', hint: 'Time to first token, median.' },
    { key: 'vram', label: 'Peak VRAM', hint: 'Highest GPU memory the model added while loaded, summed over the GPUs, in GB.' },
    { key: 'context', label: 'Context (tokens)', hint: 'Context one request can use, in tokens. With llama.cpp this is the loaded context divided by the model’s Parallel slots; with Basalt each request can use all of it.' },
    { key: 'load', label: 'Load time', hint: 'From starting the server until the model was ready.' }
  ]
  return (
    <div className="overflow-x-auto rounded-lg border border-border">
      <table className="w-full min-w-[1180px] text-[12px]">
        <thead className="bg-panel-2 text-[11px] text-faint">
          <tr>
            {cols.map((c) => {
              const on = sort?.key === c.key
              return (
                <th key={c.key} className={cn('px-2 py-1.5 font-medium first:pl-3', c.left ? 'text-left' : 'text-right')} aria-sort={on ? (sort.dir === 'asc' ? 'ascending' : 'descending') : 'none'}>
                  <Tooltip content={c.hint}>
                    <button type="button" className={cn('inline-flex items-center gap-0.5 hover:text-text focus-visible:underline', on && 'text-text')} onClick={() => setSort((cur) => nextCompareSort(cur, c.key))}>
                      {c.label}
                      {on && (sort.dir === 'asc' ? <ArrowUp size={11} aria-hidden /> : <ArrowDown size={11} aria-hidden />)}
                    </button>
                  </Tooltip>
                </th>
              )
            })}
            <th className="px-2 py-1.5 text-left font-medium">Fastest settings</th>
          </tr>
        </thead>
        <tbody>
          {sorted.map((r) => {
            const st = STATUS[rowStatus(r, seriesId, active)]
            const error = rowError(r)
            const b = r.best
            return (
              <Fragment key={r.modelId}>
                <tr className="border-t border-border/60 hover:bg-hover/40">
                  <td className="py-1 pr-2 pl-3">
                    {name(r)}
                    {r.run?.engine === 'basalt' && (
                      <span className="ml-1.5">
                        <Badge>Basalt</Badge>
                      </span>
                    )}
                  </td>
                  <td className="px-2 py-1">
                    <Tooltip content={st.hint}>
                      <span>
                        <Badge tone={st.tone}>{st.label}</Badge>
                      </span>
                    </Tooltip>
                  </td>
                  <td className={td}>{fmtGbFromBytes(r.run?.modelSize)}</td>
                  <td className={cn(td, 'font-medium text-text')}>{fmtTps(b?.genTps)}</td>
                  {kinds.map((k) => (
                    <td key={k} className={td}>
                      {fmtTps(b?.kinds?.[k]?.genTps.median)}
                    </td>
                  ))}
                  <td className={td}>{fmtTps(b?.promptTps)}</td>
                  <td className={td}>{fmtMs(b?.ttftMs)}</td>
                  <td className={td}>{fmtMiB(b?.peakVramMiB)}</td>
                  <td className={td}>{b?.contextLength ? formatNumber(b.contextLength) : '—'}</td>
                  <td className={td}>{fmtMs(b?.loadMs)}</td>
                  <td className="px-2 py-1 text-muted">{b && r.run ? comboLabel(b.combo, r.run.buildLabels, r.run.engine) : '—'}</td>
                </tr>
                {error && (
                  <tr>
                    <td colSpan={cols.length + 1} className="px-3 pb-1.5 text-[11px] break-words text-danger">
                      {error}
                    </td>
                  </tr>
                )}
              </Fragment>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

/** The comparison of one queue: the table, how many models have a result, and running the missing ones again. */
export function BenchCompare({ seriesId }: { seriesId: string }) {
  const runs = useBench((s) => s.runs)
  const active = useBench((s) => s.active)
  const busy = useBench(benchActive)
  const queued = useBench((s) => s.queued[seriesId])
  const rerun = useBench((s) => s.rerun)
  const library = useModels((s) => s.models)
  const rows = useMemo(() => compareRows(runs, seriesId), [runs, seriesId])
  const measured = rows.filter((r) => r.best).length
  // A model that is gone from the library would only fail again, and main refuses the whole queue for it.
  const again = useMemo(() => {
    const usable = new Set(queueCandidates(library, '').map((m) => m.id))
    return queued ? unfinishedModels(rows, seriesId).filter((id) => usable.has(id)) : []
  }, [queued, rows, seriesId, library])
  const nameOf = (id: string): string => library.find((m) => m.id === id)?.name ?? id
  return (
    <div className="space-y-2">
      <div className="flex min-h-8 flex-wrap items-center gap-3 text-xs text-muted">
        <span className="min-w-0 flex-1 tabular-nums">
          {measured} of {rows.length} models have a result.
        </span>
        {!busy && again.length > 0 && (
          <Button size="sm" onClick={() => void rerun(seriesId, again)}>
            <Play size={12} /> Run the models that did not finish
          </Button>
        )}
      </div>
      <BenchCompareTable rows={rows} seriesId={seriesId} active={active} nameOf={nameOf} />
      <div className="text-[11px] text-faint">
        Every figure in a row comes from that model’s fastest combination. The context is what one request can use. It can differ between models when it
        is set to Auto, or when their Parallel slots differ. Speed says nothing about how good the answers are. All combinations of a model are on its own benchmark page.
      </div>
      {twoEngines(rows.flatMap((r) => (r.run ? [r.run] : []))) && <div className="text-[11px] text-faint">{TWO_ENGINES_NOTE}</div>}
    </div>
  )
}

/** One finished queue in the list: a line that opens its comparison. */
export function PastSeries({ run, defaultOpen }: { run: BenchmarkRun; defaultOpen: boolean }) {
  const [open, setOpen] = useState(defaultOpen)
  if (!run.series) return null
  return (
    <div className="rounded-lg border border-border">
      <button className="flex w-full min-w-0 items-center gap-2 px-3 py-2 text-left" onClick={() => setOpen(!open)} aria-expanded={open}>
        <ChevronRight size={13} className={cn('shrink-0 text-faint transition-transform', open && 'rotate-90')} />
        <span className="min-w-0 flex-1">
          <span className="block truncate text-[13px]">{run.label || 'Benchmark'}</span>
          <span className="block truncate text-[11px] text-faint">
            {new Date(run.startedAt).toLocaleString()} ({relativeTime(run.startedAt)}) · {run.series.modelIds.length} models
          </span>
        </span>
      </button>
      {open && (
        <div className="border-t border-border bg-panel-2/40 p-3">
          <BenchCompare seriesId={run.series.id} />
        </div>
      )}
    </div>
  )
}
