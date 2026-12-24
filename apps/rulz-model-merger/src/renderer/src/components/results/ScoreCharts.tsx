import { useMemo, useState } from 'react'
import { isFileAxis, type GridJob } from '@shared/grid'
import {
  CHART_BOX,
  chartName,
  formatScore,
  hasLpips,
  layoutSeries,
  lineSegments,
  pageSeries,
  segmentPath,
  tickIndexes,
  tickText,
  type ChartPoint,
  type Measure
} from '../../lib/scores'
import { rowLabel, yRowLabel } from '../../lib/results'
import { useScores } from '../../stores/scores'
import { Card, Segmented } from '../ui'
import { useShownEntry } from './ScoreLine'

/** How much of the end of a value's name always shows above a chart. */
const NAME_END = 10

/** One small chart for one row: the score against the swept value. Hover or focus on a point shows its value and score. */
function RowChart({ job, row, points, range, measure }: { job: GridJob; row: number; points: ChartPoint[]; range: { min: number; max: number }; measure: Measure }) {
  const [active, setActive] = useState<number | null>(null)
  const box = CHART_BOX
  const kind = job.request.axis.kind
  const categories = isFileAxis(kind)
  const plot = useMemo(() => layoutSeries(points, range, box), [points, range, box])
  const segments = useMemo(() => (categories ? [] : lineSegments(plot)), [plot, categories])
  const ticks = useMemo(() => tickIndexes(plot), [plot])
  const shown = active === null ? null : (plot.find((p) => p.col === active) ?? null)
  const title = job.request.axisY ? yRowLabel(job, row) : rowLabel(job, row, 60)
  const name = measure === 'ssim' ? 'SSIM' : 'LPIPS'
  const summary = plot.map((p) => `${p.label}: ${formatScore(p.value)}`).join('; ')
  const bottom = box.height - box.bottom
  const text = { fontSize: 12, fill: 'var(--muted)' }
  const faint = { fontSize: 12, fill: 'var(--faint)' }
  return (
    <figure className="min-w-0 rounded-lg border border-border bg-panel-2 p-3">
      <figcaption className="mb-1 flex items-baseline text-xs">
        <span className="mr-auto min-w-0 truncate pr-2 text-muted" title={title}>
          {title}
        </span>
        {/* A long file name is cut in its middle: its end (the epoch) and the score always show. */}
        <span className="min-w-0 truncate whitespace-pre text-faint tabular-nums" aria-hidden="true">
          {shown?.label.slice(0, -NAME_END)}
        </span>
        <span className="shrink-0 whitespace-pre text-faint tabular-nums" aria-hidden="true">
          {shown ? `${shown.label.slice(-NAME_END)} · ${name} ${formatScore(shown.value)}` : '\u00a0'}
        </span>
      </figcaption>
      <svg viewBox={`0 0 ${box.width} ${box.height}`} className="block h-auto w-full" role="group" aria-label={`${chartName(job, row, measure)}. ${summary}`}>
        <line x1={box.left} x2={box.width - box.right} y1={box.top} y2={box.top} stroke="var(--border)" strokeWidth={1} />
        <line x1={box.left} x2={box.width - box.right} y1={bottom} y2={bottom} stroke="var(--border-strong)" strokeWidth={1} />
        <text x={box.left - 6} y={box.top + 4} textAnchor="end" style={text} className="tabular-nums">
          {formatScore(range.max)}
        </text>
        <text x={box.left - 6} y={bottom} textAnchor="end" style={text} className="tabular-nums">
          {formatScore(range.min)}
        </text>
        {ticks.map((i) => (
          <text key={plot[i].col} x={plot[i].px} y={box.height - 6} textAnchor="middle" style={faint} className="tabular-nums">
            {tickText(kind, plot[i])}
          </text>
        ))}
        {segments.map((seg, i) => (
          <path key={i} d={segmentPath(seg)} fill="none" stroke="var(--chart-1)" strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
        ))}
        {plot.map((p) =>
          p.py === null ? null : (
            <g
              key={p.col}
              tabIndex={0}
              role="img"
              aria-label={`${p.label}, ${name} ${formatScore(p.value)}`}
              onMouseEnter={() => setActive(p.col)}
              onMouseLeave={() => setActive((a) => (a === p.col ? null : a))}
              onFocus={() => setActive(p.col)}
              onBlur={() => setActive((a) => (a === p.col ? null : a))}
              className="outline-none [&:focus-visible_.ring]:opacity-100"
            >
              <circle cx={p.px} cy={p.py} r={10} fill="transparent" />
              <circle className="ring" cx={p.px} cy={p.py} r={7} fill="none" stroke="var(--chart-1)" strokeWidth={1.5} opacity={active === p.col ? 1 : 0} />
              <circle cx={p.px} cy={p.py} r={4} fill="var(--chart-1)" stroke="var(--panel-2)" strokeWidth={2} />
              <title>{`${p.label}, ${name} ${formatScore(p.value)}`}</title>
            </g>
          )
        )}
      </svg>
    </figure>
  )
}

/** Small charts, one per row of the page shown, all on the same y range. The numbers under the cells are the table view. */
export function ScoreCharts({ job, page }: { job: GridJob; page: number }) {
  const { entry } = useShownEntry(job)
  const measure = useScores((s) => s.measure)
  const setMeasure = useScores((s) => s.setMeasure)
  const lp = hasLpips(entry)
  const m: Measure = lp ? measure : 'ssim'
  const data = useMemo(() => (entry ? pageSeries(job, entry, page, m) : null), [job, entry, page, m])
  if (!entry || !data || !data.range) return null
  const range = data.range
  const files = isFileAxis(job.request.axis.kind) ? (job.request.axis.kind === 'loraFile' ? 'LoRA file' : 'model file') : null
  return (
    <Card
      title="Score by value"
      description={files ? `One dot per ${files}. Hover or focus a dot to read it.` : 'Where the change starts. Hover or focus a point to read it.'}
      actions={
        lp ? (
          <Segmented
            label="Score"
            value={m}
            options={[
              { value: 'ssim' as const, label: 'SSIM' },
              { value: 'lpips' as const, label: 'LPIPS' }
            ]}
            onChange={setMeasure}
          />
        ) : undefined
      }
    >
      <div className="grid gap-3" style={{ gridTemplateColumns: 'repeat(auto-fill, minmax(260px, 1fr))' }}>
        {data.rows.map((row, i) => (
          <RowChart key={row} job={job} row={row} points={data.series[i]} range={range} measure={m} />
        ))}
      </div>
      <p className="mt-3 text-xs text-faint">All charts share one scale. The numbers under the cells have the same values.</p>
    </Card>
  )
}
