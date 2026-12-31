import { AlertTriangle, Check, Copy, Download, FileInput, Hammer, Loader2, Pencil, RefreshCw, Save, Trash2, Undo2, Upload } from 'lucide-react'
import { memo, useCallback, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from 'react'
import { useShallow } from 'zustand/react/shallow'
import type { QuantFormat, QuantMix, QuantReport } from '@shared/quant'
import type { MixAssignment, MixEstimate } from '@shared/quantOptimizer'
import { cn } from '../../lib/format'
import { QUANT_NAME_MAX, formatBytes, validQuantName } from '../../lib/quant'
import {
  BUDGET_NUMBER,
  BUDGET_SLIDER,
  FORMAT_BITS,
  FORMAT_CELL_CLASS,
  FORMAT_NAME,
  INT8_NUMBER,
  INT8_SLIDER,
  LAYER_SORTS,
  MIX_NAME_MAX,
  PIN_RING,
  SPEED_MAX,
  cellAriaLabel,
  filterLayerIndexes,
  formatError,
  layerErrorText,
  formatMs,
  groupByBlock,
  hasW6a8,
  layerKinds,
  layerLines,
  logPosition,
  mixNameError,
  nextFocus,
  reportFacts,
  speedNumbers,
  reportFormats,
  sensitivityAlpha,
  sensitivityBackground,
  sensitivityScale,
  settingsSummary,
  sizeRange,
  sizeWithShare,
  sortLayerIndexes,
  timeSavedMs,
  valueAtLog,
  layerSize,
  nextMixName,
  roundGb,
  type BlockRow,
  type LayerSort,
  type SensitivityScale
} from '../../lib/quantMix'
import { useQuant } from '../../stores/quant'
import { useMeasure } from '../../stores/quantMeasure'
import { useVerify } from '../../stores/quantVerify'
import { useMix, workingDirty, type HeatMode } from '../../stores/quantMix'
import { ModelSelect } from '../merge/controls'
import { AddToQueueButton } from '../queue/AddToQueueButton'
import { Badge, Button, Card, Checkbox, DebouncedInput, Dialog, Field, Input, NumberInput, Segmented, SELECT_CLASS } from '../ui'

const RANGE_CLASS = 'h-2 w-full cursor-pointer accent-accent disabled:cursor-not-allowed disabled:opacity-45'

function Confirm({
  open,
  title,
  text,
  action,
  onCancel,
  onConfirm
}: {
  open: boolean
  title: string
  text: string
  action: string
  onCancel: () => void
  onConfirm: () => void
}) {
  return (
    <Dialog
      open={open}
      onOpenChange={(o) => {
        if (!o) onCancel()
      }}
      title={title}
      footer={
        <>
          <Button onClick={onCancel}>Keep it</Button>
          <Button variant="danger" onClick={onConfirm}>
            <Trash2 size={14} />
            {action}
          </Button>
        </>
      }
    >
      <p className="text-[13px] text-muted">{text}</p>
    </Dialog>
  )
}

function Stat({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="rounded-lg border border-border bg-panel-2 px-3 py-2" title={hint}>
      <div className="text-xs text-faint">{label}</div>
      <div className="text-[13px] tabular-nums">{value}</div>
    </div>
  )
}

// ---- report ----

/** The report picker, import, delete, and the source of a report that has none. */
export function ReportCard() {
  const reports = useMix((s) => s.reports)
  const loading = useMix((s) => s.reportsLoading)
  const error = useMix((s) => s.reportsError)
  const reportId = useMix((s) => s.reportId)
  const report = useMix((s) => s.report)
  const meta = useMix((s) => s.meta)
  const detailLoading = useMix((s) => s.detailLoading)
  const detailError = useMix((s) => s.detailError)
  const sourceError = useMix((s) => s.sourceError)
  const settingSource = useMix((s) => s.settingSource)
  const models = useQuant((s) => s.models)
  const [confirm, setConfirm] = useState(false)
  const switchBlock = useMix((s) => s.switchBlock)
  const { loadReports, selectReport, importReport, deleteReport, setReportSource, confirmSwitch, cancelSwitch } = useMix.getState()
  return (
    <Card
      title="Report"
      description="A report holds each layer's measured error and speed in every format. Measure a model, or import a report.json from the Model Quantization Optimizer."
      actions={
        <div className="flex items-center gap-2">
          <Button size="sm" disabled={loading} onClick={() => void loadReports()}>
            <RefreshCw size={14} className={loading ? 'animate-spin' : undefined} />
            Refresh
          </Button>
          <Button size="sm" onClick={() => void importReport()}>
            <FileInput size={14} />
            Import report
          </Button>
        </div>
      }
    >
      <div className="space-y-4">
        {error && <p className="text-[13px] break-words text-danger-text">{error}</p>}
        {reports.length === 0 && !loading ? (
          <p className="text-[13px] text-muted">No reports yet. Measure a model in the Measure section, or import one.</p>
        ) : (
          <Field label="Report">
            <select aria-label="Report" className={SELECT_CLASS} value={reportId ?? ''} onChange={(e) => void selectReport(e.target.value || null)}>
              <option value="">Pick a report</option>
              {reports.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.name}
                </option>
              ))}
            </select>
          </Field>
        )}
        {detailLoading && (
          <p className="inline-flex items-center gap-2 text-[13px] text-muted">
            <Loader2 size={14} className="animate-spin" />
            Reading the report.
          </p>
        )}
        {detailError && <p className="text-[13px] break-words text-danger-text">{detailError}</p>}
        {meta && (
          <div className="space-y-3">
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
              <Stat label="Model" value={meta.modelName} />
              <Stat label="Layers" value={meta.layers.toLocaleString('en-US')} />
              <Stat label="Made" value={meta.origin === 'measured' ? 'Measured here' : 'Imported'} />
              <Stat label="Speed numbers" value={speedNumbers(meta, report)} />
            </div>
            <p className="text-xs text-faint">{reportFacts(meta, report)}</p>
            {!['Yes', 'No'].includes(speedNumbers(meta, report)) && (
              <p className="text-xs text-muted">Speed weight needs a time for every layer in every format and for a whole step.</p>
            )}
            {meta.source ? (
              <p className="text-[13px] break-all">
                <span className="text-muted">Source file: </span>
                {meta.source}
              </p>
            ) : (
              <div className="max-w-xl space-y-2">
                <Field
                  label="Source file"
                  hint="This report has no source file yet. Pick the model it was measured from; the app checks it is the same file before it builds from it."
                >
                  <ModelSelect label="Report source model" value="" options={models} placeholder="Pick the source model" disabled={settingSource} onChange={(v) => void setReportSource(v)} />
                </Field>
                {settingSource && (
                  <p className="inline-flex items-center gap-2 text-[13px] text-muted">
                    <Loader2 size={14} className="animate-spin" />
                    Checking the file.
                  </p>
                )}
                {sourceError && <p className="text-[13px] break-words text-danger-text">{sourceError}</p>}
              </div>
            )}
            <Button size="sm" variant="ghost" onClick={() => setConfirm(true)}>
              <Trash2 size={14} />
              Delete report
            </Button>
          </div>
        )}
      </div>
      <Dialog
        open={switchBlock !== null}
        onOpenChange={(o) => {
          if (!o) cancelSwitch()
        }}
        title="Switch report?"
        footer={
          <>
            <Button onClick={cancelSwitch}>Stay on this report</Button>
            <Button variant="danger" onClick={() => void confirmSwitch()}>
              Switch anyway
            </Button>
          </>
        }
      >
        <p className="text-[13px] break-words text-muted">
          Your mix changes could not be saved: {switchBlock?.error}. Switch anyway? The changes will be lost.
        </p>
      </Dialog>
      <Confirm
        open={confirm}
        title="Delete this report?"
        text="The report and its saved mixes are removed from the app. Files you already built from it stay where they are."
        action="Delete report"
        onCancel={() => setConfirm(false)}
        onConfirm={() => {
          setConfirm(false)
          if (reportId) void deleteReport(reportId)
        }}
      />
    </Card>
  )
}

// ---- optimizer controls ----

function SliderRow({
  label,
  slider,
  number,
  disabledReason
}: {
  label: string
  slider: ReactNode
  number: ReactNode
  disabledReason?: string | null
}) {
  return (
    <Field label={label} hint={disabledReason ?? undefined}>
      <div className="flex items-center gap-3">
        <div className="min-w-0 flex-1">{slider}</div>
        <div className="w-28 shrink-0">{number}</div>
      </div>
    </Field>
  )
}

/** Mode, budget or target, speed weight and the int8 protection threshold. */
export function OptimizerCard() {
  const settings = useMix((s) => s.settings)
  const report = useMix((s) => s.report)
  const meta = useMix((s) => s.meta)
  const patch = useMix((s) => s.patchSettings)
  const setMode = useMix((s) => s.setMode)
  const range = useMemo(() => (report ? sizeRange(report) : { min: 0, max: 0 }), [report])
  if (!report || !meta) return null
  const timing = meta.hasTiming
  const lo = Math.max(0.1, roundGb(range.min))
  const hi = Math.max(lo, roundGb(range.max))
  const vram = settings.mode === 'vram_target'
  return (
    <Card title="Optimizer" description={`Choose how the layers are shared between bf16, int8${hasW6a8(report) ? ', w6a8' : ''} and nvfp4. The picture and the estimate below update as you move the controls.`}>
      <div className="space-y-5">
        <Field label="Mode" hint={vram ? 'Reach a file size and lose as little as possible.' : 'Spend an error budget on the layers where it saves the most.'}>
          <Segmented
            label="Mode"
            value={settings.mode}
            onChange={setMode}
            options={[
              { value: 'error_budget', label: 'Error budget' },
              { value: 'vram_target', label: 'VRAM target' }
            ]}
          />
        </Field>
        {vram ? (
          <SliderRow
            label="Target size (GB, 1 GB = 10⁹ bytes)"
            slider={
              <input
                type="range"
                aria-label="Target size slider"
                className={RANGE_CLASS}
                min={lo}
                max={hi}
                step={0.1}
                value={Math.min(hi, Math.max(lo, settings.targetGb))}
                onChange={(e) => patch({ targetGb: Number(e.target.value) })}
              />
            }
            number={<NumberInput ariaLabel="Target size" value={settings.targetGb} min={0.1} max={Math.max(hi, settings.targetGb)} step={0.1} onCommit={(v) => patch({ targetGb: v })} />}
          />
        ) : (
          <SliderRow
            label="Error budget"
            slider={
              <input
                type="range"
                aria-label="Error budget slider"
                className={RANGE_CLASS}
                min={BUDGET_SLIDER.min}
                max={BUDGET_SLIDER.max}
                step={BUDGET_SLIDER.step}
                value={logPosition(settings.budget, BUDGET_SLIDER)}
                onChange={(e) => patch({ budget: valueAtLog(Number(e.target.value), 4) })}
              />
            }
            number={<NumberInput ariaLabel="Error budget" value={settings.budget} min={BUDGET_NUMBER.min} max={BUDGET_NUMBER.max} step={BUDGET_NUMBER.step} onCommit={(v) => patch({ budget: v })} />}
          />
        )}
        <SliderRow
          label="Speed weight (%)"
          disabledReason={timing ? 'How much layer speed counts against size and error. 0 ranks by size and error only.' : `This report has ${speedNumbers(meta, report) === 'No' ? 'no' : 'only some'} speed numbers, so speed is ignored.`}
          slider={
            <input
              type="range"
              aria-label="Speed weight slider"
              className={RANGE_CLASS}
              disabled={!timing}
              min={0}
              max={SPEED_MAX * 100}
              step={1}
              value={Math.round(settings.speedWeight * 100)}
              onChange={(e) => patch({ speedWeight: Number(e.target.value) / 100 })}
            />
          }
          number={<SpeedNumber disabled={!timing} value={settings.speedWeight} onCommit={(v) => patch({ speedWeight: v })} />}
        />
        <SliderRow
          label="int8 protection threshold"
          disabledReason={vram ? 'Used in Error budget mode only.' : 'A layer whose int8 error is above this starts at bf16 instead of int8.'}
          slider={
            <input
              type="range"
              aria-label="int8 threshold slider"
              className={RANGE_CLASS}
              disabled={vram}
              min={INT8_SLIDER.min}
              max={INT8_SLIDER.max}
              step={INT8_SLIDER.step}
              value={logPosition(settings.int8Threshold, INT8_SLIDER)}
              onChange={(e) => patch({ int8Threshold: valueAtLog(Number(e.target.value), 5) })}
            />
          }
          number={
            <NumberInput ariaLabel="int8 protection threshold" disabled={vram} value={settings.int8Threshold} min={INT8_NUMBER.min} max={INT8_NUMBER.max} step={INT8_NUMBER.step} onCommit={(v) => patch({ int8Threshold: v })} />
          }
        />
      </div>
    </Card>
  )
}

function SpeedNumber({ value, disabled, onCommit }: { value: number; disabled: boolean; onCommit: (v: number) => void }) {
  return <NumberInput ariaLabel="Speed weight (%)" disabled={disabled} value={Math.round(value * 100)} min={0} max={SPEED_MAX * 100} step={1} onCommit={(v) => onCommit(v / 100)} />
}

// ---- estimate ----

function countsText(est: MixEstimate, formats: QuantFormat[]): string {
  return formats.map((f) => `${FORMAT_NAME[f]} ${(est.counts[f] ?? 0).toLocaleString('en-US')}`).join(', ')
}

/** What the optimizer expects the mix to give. */
export function EstimateCard() {
  const computed = useMix((s) => s.computed)
  const error = useMix((s) => s.computeError)
  const report = useMix((s) => s.report)
  if (!report) return null
  return (
    <Card title="Estimate" description="What this mix is expected to give. The numbers come from the measurements, not from a built file.">
      {error && (
        <p className="flex items-start gap-1.5 rounded-lg border border-danger-border bg-danger-bg px-3 py-2 text-[13px] break-words text-danger-text">
          <AlertTriangle size={14} className="mt-0.5 shrink-0" />
          {error}
        </p>
      )}
      {computed && <EstimateBody report={report} est={computed.estimate} assignment={computed.assignment} />}
    </Card>
  )
}

function EstimateBody({ report, est, assignment }: { report: QuantReport; est: MixEstimate; assignment: MixAssignment }) {
  const w6a8 = hasW6a8(report)
  const slowerW6a8 = est.slowerW6a8Layers ?? 0
  const layersText = (n: number): string => `${n.toLocaleString('en-US')} ${n === 1 ? 'layer' : 'layers'}`
  return (
    <div className="space-y-3">
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat label="File size" value={sizeWithShare(est.bytes, est.bf16Bytes)} />
        <Stat
          label="Step time"
          value={est.stepMs !== null ? `${formatMs(est.stepMs)} (baseline ${formatMs(est.baselineStepMs)})` : 'No speed numbers'}
          hint="Estimated time of one denoise step, from the layer timings."
        />
        <Stat label="Sum of error" value={formatError(est.sumRelMse)} hint="A ranking aid. Verify measures the real result." />
        <Stat
          label={w6a8 ? 'Slower than int8' : 'nvfp4 slower than int8'}
          value={w6a8 ? `${slowerW6a8.toLocaleString('en-US')} w6a8, ${est.slowerLayers.toLocaleString('en-US')} nvfp4` : layersText(est.slowerLayers)}
          hint={`${w6a8 ? 'w6a8 and nvfp4' : 'nvfp4'} layers that ran slower than int8 when each layer was timed on its own.`}
        />
      </div>
      <p className="text-[13px] tabular-nums">Layers: {countsText(est, reportFormats(report))}</p>
      <p className="text-xs text-faint">The sum of error is a ranking aid. Verifying a built file measures the real result.</p>
      {assignment.notes.map((n, i) => (
        <p key={i} className="text-[13px] break-words text-warn-text">
          {n}
        </p>
      ))}
    </div>
  )
}

// ---- heatmap ----

interface RowProps {
  row: BlockRow
  layers: QuantReport['layers']
  assignments: Record<string, QuantFormat>
  pins: Record<string, QuantFormat>
  heat: HeatMode
  scale: SensitivityScale
  onCycle: (name: string) => void
  rowIndex: number
  /** The column that is the grid's tab stop in this row, or null. */
  tabCol: number | null
  onFocusCell: (row: number, col: number) => void
}

function rowsEqual(a: RowProps, b: RowProps): boolean {
  if (a.row !== b.row || a.layers !== b.layers || a.heat !== b.heat || a.scale !== b.scale || a.onCycle !== b.onCycle || a.rowIndex !== b.rowIndex || a.tabCol !== b.tabCol || a.onFocusCell !== b.onFocusCell) return false
  for (const i of a.row.indexes) {
    const name = a.layers[i].name
    if (a.assignments[name] !== b.assignments[name] || a.pins[name] !== b.pins[name]) return false
  }
  return true
}

/** One block: a label and a button per layer. Plain buttons, no per-cell component. */
const HeatRow = memo(function HeatRow({ row, layers, assignments, pins, heat, scale, onCycle, rowIndex, tabCol, onFocusCell }: RowProps) {
  return (
    <div role="row" className="flex items-start gap-3">
      <div role="rowheader" className="w-36 shrink-0 truncate pt-1 text-xs text-muted" title={row.block}>
        {row.block || 'No block'}
      </div>
      <div role="presentation" className="flex flex-wrap gap-1">
        {row.indexes.map((i, col) => {
          const layer = layers[i]
          const f = assignments[layer.name]
          const pinned = pins[layer.name]
          const sens = heat === 'sensitivity' && f
          return (
            <span key={layer.name} role="gridcell" className="inline-flex">
            <button
              type="button"
              data-i={i}
              data-r={rowIndex}
              data-c={col}
              tabIndex={tabCol === col ? 0 : -1}
              aria-label={cellAriaLabel(layer, f, pinned)}
              onFocus={() => onFocusCell(rowIndex, col)}
              onClick={() => onCycle(layer.name)}
              className={cn(
                'inline-flex size-7 items-center justify-center rounded-md text-[11px] font-medium tabular-nums focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent',
                f ? (sens ? 'border border-border text-text' : FORMAT_CELL_CLASS[f]) : 'border border-dashed border-border text-faint'
              )}
              style={{
                ...(sens ? { background: sensitivityBackground(sensitivityAlpha(layer, scale)) } : undefined),
                ...(pinned ? { boxShadow: PIN_RING } : undefined)
              }}
            >
              {f ? FORMAT_BITS[f] : '-'}
            </button>
            </span>
          )
        })}
      </div>
    </div>
  )
}, rowsEqual)

function Legend({ heat, formats }: { heat: HeatMode; formats: QuantFormat[] }) {
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted">
      {formats.map((f) => (
        <span key={f} className="inline-flex items-center gap-1.5">
          <span className={cn('inline-flex size-5 items-center justify-center rounded text-[11px] font-medium', FORMAT_CELL_CLASS[f])}>{FORMAT_BITS[f]}</span>
          {FORMAT_NAME[f]}
        </span>
      ))}
      <span className="inline-flex items-center gap-1.5">
        <span className="inline-flex size-5 items-center justify-center rounded border border-border bg-panel-2 text-[11px]" style={{ boxShadow: PIN_RING }}>
          8
        </span>
        pinned
      </span>
      {heat === 'sensitivity' && <span>
          Darker red means a larger nvfp4 error (log scale), or {formats.includes('w6a8') ? 'w6a8 or int8' : 'int8'} error for a layer that has none. The number is still the format.
        </span>}
    </div>
  )
}

/** One row per block, one cell per layer. */
export function Heatmap() {
  const report = useMix((s) => s.report)
  const computed = useMix((s) => s.computed)
  const pins = useMix((s) => s.settings.pins)
  const heat = useMix((s) => s.heat)
  const setHeat = useMix((s) => s.setHeat)
  const cyclePin = useMix((s) => s.cyclePin)
  const [hover, setHover] = useState<number | null>(null)
  // Roving tab stop: one cell of the grid is reachable with Tab, the arrow keys move between cells.
  const [focus, setFocus] = useState<{ row: number; col: number }>({ row: 0, col: 0 })
  const grid = useRef<HTMLDivElement>(null)
  const rows = useMemo(() => (report ? groupByBlock(report.layers) : []), [report])
  const scale = useMemo(() => (report ? sensitivityScale(report.layers) : { lo: 0, hi: 0 }), [report])
  const lengths = useMemo(() => rows.map((r) => r.indexes.length), [rows])
  const onFocusCell = useCallback((row: number, col: number) => setFocus((f) => (f.row === row && f.col === col ? f : { row, col })), [])
  if (!report) return null
  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>): void => {
    const el = (e.target as HTMLElement).closest?.('[data-r]') as HTMLElement | null
    if (!el) return
    const next = nextFocus(lengths, { row: Number(el.dataset.r), col: Number(el.dataset.c) }, e.key)
    if (!next) return
    e.preventDefault()
    setFocus(next)
    grid.current?.querySelector<HTMLElement>(`[data-r="${next.row}"][data-c="${next.col}"]`)?.focus()
  }
  // A filtered or reloaded report may have fewer rows than the remembered position.
  const tabRow = Math.min(focus.row, Math.max(0, rows.length - 1))
  const tabCol = Math.min(focus.col, Math.max(0, (lengths[tabRow] ?? 1) - 1))
  const assignments = computed?.assignment.assignments ?? {}
  const pick = (target: EventTarget): number | null => {
    const el = (target as HTMLElement).closest?.('[data-i]') as HTMLElement | null
    return el ? Number(el.dataset.i) : null
  }
  const layer = hover !== null ? report.layers[hover] : undefined
  return (
    <Card
      title="Layers by block"
      description="One cell per layer: the format the optimizer chose. Press a cell to pin the layer to a format; press again to go to the next, then back to automatic."
      actions={
        <Segmented
          label="Colour by"
          value={heat}
          onChange={setHeat}
          options={[
            { value: 'format', label: 'Format' },
            { value: 'sensitivity', label: 'Sensitivity' }
          ]}
        />
      }
    >
      <div className="space-y-3">
        <Legend heat={heat} formats={reportFormats(report)} />
        <div
          ref={grid}
          role="grid"
          aria-label="Layers by block"
          className="max-h-[28rem] space-y-1.5 overflow-y-auto"
          onKeyDown={onKeyDown}
          onMouseOver={(e) => setHover(pick(e.target))}
          onMouseLeave={() => setHover(null)}
          onFocus={(e) => setHover(pick(e.target))}
        >
          {rows.map((row, r) => (
            <HeatRow
              key={row.block}
              row={row}
              rowIndex={r}
              tabCol={r === tabRow ? tabCol : null}
              onFocusCell={onFocusCell}
              layers={report.layers}
              assignments={assignments}
              pins={pins}
              heat={heat}
              scale={scale}
              onCycle={cyclePin}
            />
          ))}
        </div>
        <div className="min-h-[5.5rem] rounded-lg border border-border bg-panel-2 px-3 py-2" aria-live="polite">
          {layer ? (
            <ul className="space-y-0.5 text-xs tabular-nums">
              {layerLines(layer, assignments[layer.name], pins[layer.name]).map((l, i) => (
                <li key={i} className={cn('break-all', i === 0 ? 'font-mono font-medium' : 'text-muted')}>
                  {l}
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-xs text-faint">Hover or focus a cell to see its layer.</p>
          )}
        </div>
      </div>
    </Card>
  )
}

// ---- layers table ----

const TABLE_STEP = 200

/** Layers with filters, sorting and a format select per row. */
export function LayersTable() {
  const report = useMix((s) => s.report)
  const computed = useMix((s) => s.computed)
  const pins = useMix((s) => s.settings.pins)
  const filter = useMix((s) => s.layerFilter)
  const sort = useMix((s) => s.layerSort)
  const setFilter = useMix((s) => s.setLayerFilter)
  const setSort = useMix((s) => s.setLayerSort)
  const setPin = useMix((s) => s.setPin)
  const releasePins = useMix((s) => s.releasePins)
  const [shown, setShown] = useState(TABLE_STEP)
  const layers = report?.layers ?? []
  const kinds = useMemo(() => layerKinds(layers), [layers])
  const indexes = useMemo(() => sortLayerIndexes(layers, filterLayerIndexes(layers, filter, pins), sort), [layers, filter, pins, sort])
  if (!report) return null
  const assignments = computed?.assignment.assignments ?? {}
  const pinCount = Object.keys(pins).length
  return (
    <Card
      title="Layers"
      description="Fix a layer to one format with its select. Pinned layers stay as set whatever the optimizer decides."
      actions={
        <Button size="sm" disabled={pinCount === 0} onClick={releasePins}>
          <Undo2 size={14} />
          Release pins
        </Button>
      }
    >
      <div className="space-y-3">
        <div className="flex flex-wrap items-end gap-3">
          <div className="w-40">
            <Field label="Kind">
              <select aria-label="Filter by kind" className={SELECT_CLASS} value={filter.kind} onChange={(e) => setFilter({ kind: e.target.value })}>
                <option value="">All kinds</option>
                {kinds.map((k) => (
                  <option key={k} value={k}>
                    {k}
                  </option>
                ))}
              </select>
            </Field>
          </div>
          <div className="w-56">
            <Field label="Block or layer name">
              <DebouncedInput aria-label="Filter by block or name" placeholder="Search" delay={200} value={filter.text} onCommit={(t) => setFilter({ text: t })} />
            </Field>
          </div>
          <div className="w-44">
            <Field label="Sort by">
              <select aria-label="Sort layers" className={SELECT_CLASS} value={sort} onChange={(e) => setSort(e.target.value as LayerSort)}>
                {LAYER_SORTS.filter((s) => s.value !== 'w6a8Error' || hasW6a8(report)).map((s) => (
                  <option key={s.value} value={s.value}>
                    {s.label}
                  </option>
                ))}
              </select>
            </Field>
          </div>
          <div className="pb-2">
            <Checkbox checked={filter.pinnedOnly} onChange={(v) => setFilter({ pinnedOnly: v })}>
              Pinned only
            </Checkbox>
          </div>
        </div>
        <p className="text-xs text-faint tabular-nums">
          {indexes.length.toLocaleString('en-US')} of {layers.length.toLocaleString('en-US')} layers, {pinCount} pinned
        </p>
        <div className="max-h-[32rem] overflow-auto rounded-lg border border-border">
          <table className="w-full text-left text-xs tabular-nums">
            <thead className="sticky top-0 bg-panel-2 text-faint">
              <tr>
                <th className="px-3 py-2 font-medium">Layer</th>
                <th className="px-3 py-2 font-medium">Kind</th>
                <th className="px-3 py-2 font-medium">Size</th>
                <th className="px-3 py-2 font-medium">int8 error</th>
                {hasW6a8(report) && <th className="px-3 py-2 font-medium">w6a8 error</th>}
                <th className="px-3 py-2 font-medium">nvfp4 error</th>
                <th className="px-3 py-2 font-medium">Time saved</th>
                <th className="px-3 py-2 font-medium">Chosen</th>
                <th className="px-3 py-2 font-medium">Pin</th>
              </tr>
            </thead>
            <tbody>
              {indexes.slice(0, shown).map((i) => {
                const l = layers[i]
                const saved = timeSavedMs(l)
                return (
                  <tr key={l.name} className="border-t border-border">
                    <td className="max-w-[22rem] px-3 py-1.5">
                      <div className="font-mono break-all select-text">{l.name}</div>
                      <div className="text-faint">{l.block}</div>
                    </td>
                    <td className="px-3 py-1.5">{l.kind}</td>
                    <td className="px-3 py-1.5">{formatBytes(layerSize(l))}</td>
                    <td className="px-3 py-1.5">{layerErrorText(l, 'int8_convrot')}</td>
                    {hasW6a8(report) && <td className="px-3 py-1.5">{layerErrorText(l, 'w6a8')}</td>}
                    <td className="px-3 py-1.5">{layerErrorText(l, 'nvfp4')}</td>
                    <td className="px-3 py-1.5">{saved === null ? '-' : formatMs(saved)}</td>
                    <td className="px-3 py-1.5">{assignments[l.name] ? FORMAT_NAME[assignments[l.name]] : '-'}</td>
                    <td className="px-3 py-1.5">
                      <select
                        aria-label={`Pin ${l.name}`}
                        className={cn(SELECT_CLASS, 'h-8 w-28 px-2 text-xs')}
                        value={pins[l.name] ?? ''}
                        disabled={l.allowed.length < 2}
                        onChange={(e) => setPin(l.name, (e.target.value || undefined) as QuantFormat | undefined)}
                      >
                        <option value="">Auto</option>
                        {l.allowed.map((f) => (
                          <option key={f} value={f}>
                            {FORMAT_NAME[f]}
                          </option>
                        ))}
                      </select>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        {indexes.length > shown && (
          <Button size="sm" onClick={() => setShown(shown + TABLE_STEP)}>
            Show {Math.min(TABLE_STEP, indexes.length - shown).toLocaleString('en-US')} more
          </Button>
        )}
      </div>
    </Card>
  )
}

// ---- mixes ----

function MixItem({ mix, loaded, dirty }: { mix: QuantMix; loaded: boolean; dirty: boolean }) {
  const store = useMix.getState()
  const estimate = useMix((s) => (s.loadedMixId === mix.id ? s.computed?.estimate : undefined))
  const outputName = useMix((s) => s.outputNames[mix.id] ?? (s.meta?.source ? s.outputNameFor(mix.id) : ''))
  const q = useQuant(useShallow((s) => ({ probe: s.probe, probing: s.probing, probeError: s.probeError })))
  void q
  const reason = useMix((s) => {
    void s.settings
    void s.loadedMixId
    void s.mixes
    void s.outputNames
    void s.meta
    void s.building
    return s.buildReason(mix.id)
  })
  // "Add to queue" asks the form questions only: running work does not matter, the queue waits for it.
  const queueReason = useMix((s) => {
    void s.settings
    void s.loadedMixId
    void s.mixes
    void s.outputNames
    void s.meta
    return s.queueReason(mix.id)
  })
  // The reason also depends on running quantize and measure jobs: subscribe so it is worked out again when one starts or ends.
  const quantBusy = useQuant((s) => s.jobs.some((j) => j.status === 'running'))
  const measureBusy = useMeasure((s) => s.jobs.some((j) => j.status === 'running'))
  const lpipsBusy = useQuant((s) => s.lpipsInstalling)
  const verifyBusy = useVerify((s) => s.jobs.some((j) => j.status === 'running'))
  const [renaming, setRenaming] = useState<string | null>(null)
  const [confirm, setConfirm] = useState(false)
  const mixes = useMix((s) => s.mixes)
  const renameError = renaming !== null ? mixNameError(renaming, mixes, mix.id) : null
  const nameBad = outputName.trim() === '' ? false : !validQuantName(outputName)
  void quantBusy
  void measureBusy
  void lpipsBusy
  void verifyBusy
  return (
    <li className={cn('space-y-3 rounded-lg border bg-panel-2 p-4', loaded ? 'border-border-strong' : 'border-border')}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="min-w-0">
          {renaming === null ? (
            <p className="flex flex-wrap items-center gap-2 text-[13px] font-medium break-words">
              {mix.name}
              {loaded && <Badge tone="neutral">Loaded</Badge>}
              {loaded && dirty && <Badge tone="warn">Changed</Badge>}
            </p>
          ) : (
            <div className="flex items-center gap-2">
              <Input
                aria-label="Mix name"
                autoFocus
                maxLength={MIX_NAME_MAX}
                className="w-64"
                value={renaming}
                onChange={(e) => setRenaming(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !renameError) {
                    store.renameMix(mix.id, renaming)
                    setRenaming(null)
                  }
                  if (e.key === 'Escape') setRenaming(null)
                }}
              />
              <Button
                size="sm"
                disabled={renameError !== null}
                onClick={() => {
                  store.renameMix(mix.id, renaming)
                  setRenaming(null)
                }}
              >
                <Check size={14} />
                Rename
              </Button>
              <Button size="sm" variant="ghost" onClick={() => setRenaming(null)}>
                Cancel
              </Button>
            </div>
          )}
          {renameError && <p className="mt-1 text-xs text-danger-text">{renameError}</p>}
          <p className="mt-0.5 text-xs text-faint tabular-nums">
            {settingsSummary(mix.settings)}
            {estimate ? `. Estimate: ${sizeWithShare(estimate.bytes, estimate.bf16Bytes)}` : ''}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Button size="sm" onClick={() => store.loadMix(mix.id)}>
            <Upload size={14} />
            Load
          </Button>
          {loaded && dirty && (
            <Button size="sm" onClick={() => store.updateMix(mix.id)}>
              <Save size={14} />
              Update mix
            </Button>
          )}
          <Button size="sm" variant="ghost" onClick={() => setRenaming(mix.name)}>
            <Pencil size={14} />
            Rename
          </Button>
          <Button size="sm" variant="ghost" onClick={() => store.duplicateMix(mix.id)}>
            <Copy size={14} />
            Duplicate
          </Button>
          <Button size="sm" variant="ghost" onClick={() => void store.exportRecipe(mix.id)}>
            <Download size={14} />
            Export recipe
          </Button>
          <Button size="sm" variant="ghost" onClick={() => setConfirm(true)}>
            <Trash2 size={14} />
            Delete
          </Button>
        </div>
      </div>
      <div className="flex flex-wrap items-end gap-3 border-t border-border pt-3">
        <div className="min-w-56 flex-1">
          <Field
            label="Output name"
            hint={
              nameBad ? (
                <span className="text-danger-text">Use letters, digits, spaces and - _ . only, at most {QUANT_NAME_MAX} characters.</span>
              ) : (
                'Saved in models/diffusion_models/quantized/. An existing file is never overwritten.'
              )
            }
          >
            <DebouncedInput aria-label="Output name" value={outputName} delay={250} onCommit={(v) => store.setOutputName(mix.id, v)} />
          </Field>
        </div>
        <div className="flex items-center gap-3 pb-6">
          <Button size="sm" variant={loaded ? 'primary' : 'secondary'} disabled={reason !== null} onClick={() => void store.build(mix.id)}>
            <Hammer size={14} />
            Build
          </Button>
          <AddToQueueButton size="sm" reason={queueReason} onAdd={() => store.addToQueue(mix.id)} />
        </div>
        {reason && <p className="basis-full text-xs text-muted">{reason}</p>}
      </div>
      <Confirm
        open={confirm}
        title="Delete this mix?"
        text={`"${mix.name}" is removed from this report. Files built from it stay where they are.`}
        action="Delete mix"
        onCancel={() => setConfirm(false)}
        onConfirm={() => {
          setConfirm(false)
          store.deleteMix(mix.id)
        }}
      />
    </li>
  )
}

/** Save the working settings as a mix; the saved mixes with Load, Rename, Duplicate, Delete, Export and Build. */
export function MixesCard() {
  const report = useMix((s) => s.report)
  const mixes = useMix((s) => s.mixes)
  const loadedMixId = useMix((s) => s.loadedMixId)
  const dirty = useMix((s) => workingDirty(s))
  const saveState = useMix((s) => s.saveState)
  const saveError = useMix((s) => s.saveError)
  const [name, setName] = useState<string | null>(null)
  if (!report) return null
  const shownName = name ?? nextMixName(mixes)
  const nameError = mixNameError(shownName, mixes)
  return (
    <Card
      title="Mixes"
      description="A mix is a named set of optimizer settings and pins for this report. Build turns one into a model file on the CPU."
      actions={
        <span className="text-xs text-faint" aria-live="polite">
          {saveState === 'saving' ? 'Saving' : saveState === 'saved' ? 'Saved' : saveState === 'error' ? 'Not saved' : ''}
        </span>
      }
    >
      <div className="space-y-4">
        <div className="flex flex-wrap items-end gap-3">
          <div className="w-64">
            <Field label="Mix name" hint={nameError ? <span className="text-danger-text">{nameError}</span> : undefined}>
              <Input aria-label="New mix name" maxLength={MIX_NAME_MAX} value={shownName} onChange={(e) => setName(e.target.value)} />
            </Field>
          </div>
          <div className="pb-0.5">
            <Button
              disabled={nameError !== null}
              onClick={() => {
                if (useMix.getState().saveAsMix(shownName)) setName(null)
              }}
            >
              <Save size={14} />
              Save as mix
            </Button>
          </div>
        </div>
        {saveError && <p className="text-[13px] break-words text-danger-text">{saveError}</p>}
        {mixes.length === 0 ? (
          <p className="text-[13px] text-muted">No saved mixes yet.</p>
        ) : (
          <ul className="space-y-3">
            {mixes.map((m) => (
              <MixItem key={m.id} mix={m} loaded={m.id === loadedMixId} dirty={m.id === loadedMixId && dirty} />
            ))}
          </ul>
        )}
      </div>
    </Card>
  )
}
