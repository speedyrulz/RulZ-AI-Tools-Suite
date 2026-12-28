import { useState } from 'react'
import { axisName, MAX_BENCH_RUNS, MAX_BENCH_SERIES } from '@shared/benchmark'
import type { ModelEntry } from '@shared/types'
import { modelSummary, type QueueEntry } from '../../lib/bench'
import { formatBytes } from '../../lib/format'
import { Input } from '../ui'

/** The checklist of further models to benchmark in the same queue. `queue`: the ticked ones as they would start (with the page's model). */
export function BenchQueuePicker({
  page,
  others,
  picked,
  queue,
  buildLabels,
  onToggle
}: {
  page: ModelEntry
  others: ModelEntry[]
  picked: string[]
  queue: QueueEntry[]
  buildLabels?: Record<string, string>
  onToggle: (modelId: string, on: boolean) => void
}) {
  const [find, setFind] = useState('')
  const full = picked.length + 1 >= MAX_BENCH_SERIES
  const q = find.trim().toLowerCase()
  // A ticked model stays in sight whatever is typed.
  const shown = q ? others.filter((m) => picked.includes(m.id) || m.name.toLowerCase().includes(q) || m.id.toLowerCase().includes(q)) : others
  return (
    <fieldset className="space-y-2 rounded-lg border border-border p-3">
      <div className="flex flex-wrap items-center gap-3">
        <div className="min-w-0 flex-1">
          <div className="text-[13px] font-medium">
            Several models <span className="font-normal text-faint tabular-nums">· {picked.length + 1} of at most {MAX_BENCH_SERIES} models</span>
          </div>
          <div className="text-[11px] text-faint">
            Tick more models to benchmark them one after another with one Start, and compare them in one table. Each starts from its own saved load
            settings and varies the same settings.
          </div>
        </div>
        {others.length > MAX_BENCH_SERIES && <Input className="h-7.5 w-52 text-xs" value={find} placeholder="Find a model" aria-label="Find a model to add" onChange={(e) => setFind(e.target.value)} />}
      </div>
      <div className="max-h-64 space-y-1 overflow-y-auto">
        <label className="flex items-center gap-1.5 text-[12.5px]">
          <input type="checkbox" checked disabled /> {page.name} <span className="text-faint">(this model)</span>
        </label>
        {shown.map((m) => {
          const on = picked.includes(m.id)
          const entry = on ? queue.find((e) => e.model.id === m.id) : undefined
          return (
            <div key={m.id}>
              <label className="flex items-center gap-1.5 text-[12.5px]">
                <input type="checkbox" checked={on} disabled={!on && full} onChange={(e) => onToggle(m.id, e.target.checked)} />
                <span className="min-w-0 truncate">{m.name}</span> <span className="shrink-0 text-faint tabular-nums">({formatBytes(m.sizeBytes)})</span>
              </label>
              {entry && (
                <div className="ml-5 text-[11px] text-faint">
                  {entry.problem ? <span className="text-danger">{entry.problem}</span> : entry.base ? modelSummary(entry.model, entry.base, buildLabels) : 'Reading the settings…'}
                  {entry.leftOut.length > 0 && <div className="text-warn">Not varied for this model, which cannot use it: {entry.leftOut.map((k) => axisName(k, page.engine)).join(', ')}.</div>}
                </div>
              )}
            </div>
          )
        })}
        {q && shown.length === 0 && <div className="text-xs text-muted">No model found.</div>}
      </div>
      {picked.length > 0 && (
        <div className="text-[11px] text-faint">
          Chat and other jobs wait until the whole queue is done. A model that fails does not stop the others. The table compares speed and memory; speed
          says nothing about how good the answers are. Each model uses one of the {MAX_BENCH_RUNS} saved runs.
        </div>
      )}
    </fieldset>
  )
}
