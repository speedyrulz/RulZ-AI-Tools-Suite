import { ChevronDown, ChevronRight, Loader2, RefreshCw } from 'lucide-react'
import { useState } from 'react'
import type { QuantSourceInfo } from '@shared/quant'
import { estimateText, formatBytes, formatParams, unfitText } from '../../lib/quant'
import { useQuant } from '../../stores/quant'
import { ModelSelect } from '../merge/controls'
import { Card, Field, IconButton } from '../ui'

const KEPT_SHOWN = 200

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border border-border bg-panel-2 px-3 py-2">
      <div className="text-xs text-faint">{label}</div>
      <div className="text-[13px] tabular-nums">{value}</div>
    </div>
  )
}

function KeptLayers({ kept }: { kept: QuantSourceInfo['keptLayers'] }) {
  const [open, setOpen] = useState(false)
  if (kept.length === 0) return <p className="text-[13px] text-muted">No layers are kept as stored.</p>
  const Icon = open ? ChevronDown : ChevronRight
  return (
    <div>
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        className="inline-flex items-center gap-1 text-[13px] text-muted hover:text-text"
      >
        <Icon size={14} />
        <span className="tabular-nums">{kept.length.toLocaleString('en-US')}</span> layers are kept as stored
      </button>
      {open && (
        <ul className="mt-2 max-h-64 space-y-1 overflow-y-auto rounded-lg border border-border bg-panel-2 p-2">
          {kept.slice(0, KEPT_SHOWN).map((k) => (
            <li key={k.name} className="text-xs">
              <code className="font-mono break-all select-text">{k.name}</code> <span className="text-faint">{k.reason}</span>
            </li>
          ))}
          {kept.length > KEPT_SHOWN && <li className="text-xs text-faint">And {(kept.length - KEPT_SHOWN).toLocaleString('en-US')} more.</li>}
        </ul>
      )}
    </div>
  )
}

function Info({ info }: { info: QuantSourceInfo }) {
  const ins = info.inspect
  const est = info.estimates
  return (
    <div className="space-y-3">
      {ins && (
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
          <Stat label="Model type" value={ins.arch || 'unknown'} />
          <Stat label="Stored as" value={ins.orig_dtype || 'unknown'} />
          <Stat label="File size" value={formatBytes(info.sizeBytes)} />
          <Stat label="Parameters" value={formatParams(ins.total_params)} />
          <Stat label="Quantizable layers" value={info.quantizableLayers.toLocaleString('en-US')} />
          <Stat label="Kept as stored" value={info.keptLayers.length.toLocaleString('en-US')} />
        </div>
      )}
      {est && (
        <p className="text-[13px] tabular-nums">
          Estimated size: <span className="font-medium">{estimateText(info.sizeBytes, est.int8_convrot)}</span> as int8,{' '}
          <span className="font-medium">{estimateText(info.sizeBytes, est.w6a8)}</span> as w6a8,{' '}
          <span className="font-medium">{estimateText(info.sizeBytes, est.nvfp4)}</span> as nvfp4.
        </p>
      )}
      <KeptLayers kept={info.keptLayers} />
      {unfitText(info.unfitLayers) && <p className="text-[13px] text-muted">{unfitText(info.unfitLayers)}</p>}
      {info.problems.map((p) => (
        <p key={p} className="rounded-lg border border-danger-border bg-danger-bg px-3 py-2 text-[13px] break-words text-danger-text">
          {p}
        </p>
      ))}
      {info.warnings.map((w) => (
        <p key={w} className="text-[13px] break-words text-warn-text">
          {w}
        </p>
      ))}
    </div>
  )
}

/** Source file picker and what the check found in it. */
export function SourceCard() {
  const models = useQuant((s) => s.models)
  const modelsLoading = useQuant((s) => s.modelsLoading)
  const modelsError = useQuant((s) => s.modelsError)
  const source = useQuant((s) => s.source)
  const info = useQuant((s) => s.info)
  const inspecting = useQuant((s) => s.inspecting)
  const inspectError = useQuant((s) => s.inspectError)
  const loadModels = useQuant((s) => s.loadModels)
  const setSource = useQuant((s) => s.setSource)
  const options = source && !models.includes(source) ? [source, ...models] : models

  return (
    <Card title="Source" description="A diffusion model from models/diffusion_models. Only the header is read; the weights are not loaded.">
      <div className="space-y-4">
        <Field label="Model file" hint={modelsError ? <span className="text-danger-text">{modelsError}</span> : undefined}>
          <div className="flex items-center gap-2">
            <div className="min-w-0 flex-1">
              <ModelSelect label="Source model" value={source ?? ''} options={options} placeholder="Pick a model file" onChange={setSource} />
            </div>
            <IconButton label="Refresh the list" disabled={modelsLoading} onClick={() => void loadModels()}>
              <RefreshCw size={14} className={modelsLoading ? 'animate-spin' : undefined} />
            </IconButton>
          </div>
        </Field>
        {inspecting && (
          <p className="inline-flex items-center gap-2 text-[13px] text-muted">
            <Loader2 size={14} className="animate-spin" />
            Reading the file. This can take tens of seconds the first time.
          </p>
        )}
        {inspectError && !inspecting && <p className="text-[13px] break-words text-danger-text">{inspectError}</p>}
        {info && !inspecting && <Info info={info} />}
      </div>
    </Card>
  )
}
