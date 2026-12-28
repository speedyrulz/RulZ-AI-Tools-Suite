import { useEffect, useState } from 'react'
import { isRemoteModelId } from '@shared/remote'
import type { GpuEstimate, LoadConfig, MemoryEstimate } from '@shared/types'
import { invoke } from '../../lib/api'
import { isCloudId } from '../../lib/cloud'
import { BASALT_VERDICT, isPlanned, noPlanText, planNotes } from '../../lib/basaltModels'
import { cn, formatBytes } from '../../lib/format'
import { calibrationNote } from '../../lib/bench'
import { useBasalt } from '../../stores/basalt'
import { useModels } from '../../stores/models'
import { Badge } from '../ui'

const VERDICT = {
  fits: { tone: 'ok', text: 'Fits in VRAM' },
  partial: { tone: 'warn', text: 'Partly on CPU (slower)' },
  tight: { tone: 'danger', text: 'Likely out of memory' },
  unknown: { tone: 'neutral', text: 'VRAM unknown' }
} as const

/**
 * The memory estimate for a model and settings. A remote model is estimated for a rental's GPUs: pass its id as
 * `rentalId`; without one a remote model has no estimate (this PC's GPUs say nothing about it).
 */
export function useEstimate(modelId: string | null, config: LoadConfig, rentalId?: number | null): MemoryEstimate | null {
  const [estimate, setEstimate] = useState<MemoryEstimate | null>(null)
  const key = JSON.stringify(config)
  useEffect(() => {
    // An OpenRouter model uses no memory here: there is nothing to estimate.
    if (!modelId || isCloudId(modelId, useModels.getState().models) || (isRemoteModelId(modelId) && !rentalId)) return setEstimate(null)
    let cancelled = false
    const t = setTimeout(() => {
      const ask = isRemoteModelId(modelId) && rentalId ? invoke('remote:estimate', rentalId, modelId, config) : invoke('models:estimate', modelId, config)
      ask.then((e) => !cancelled && setEstimate(e)).catch(() => !cancelled && setEstimate(null))
    }, 200)
    return () => {
      cancelled = true
      clearTimeout(t)
    }
  }, [modelId, key, rentalId])
  return estimate
}

/** What stays in system RAM, if anything: experts (MoE offload), a per-layer embedding table, tensor overrides, layers left on the CPU. */
function ramNote(e: MemoryEstimate): string | undefined {
  const table = e.cpuTableBytes ?? 0
  const parts = [
    { name: 'experts', bytes: e.cpuExpertBytes },
    { name: 'embedding table', bytes: table + (e.pleFileBytes ?? 0) },
    { name: 'overrides', bytes: (e.cpuOverrideBytes ?? 0) - table },
    { name: 'layers', bytes: e.cpuLayerBytes ?? 0 }
  ].filter((p) => p.bytes > 0)
  if (!parts.length) return undefined
  if (parts.length === 1) return `${formatBytes(parts[0].bytes)} ${parts[0].name} in RAM`
  return `${formatBytes(parts.reduce((sum, p) => sum + p.bytes, 0))} in RAM (${parts.map((p) => p.name).join(' + ')})`
}

/**
 * The fit verdict alone, for the picker's footer next to Load: the full estimate is further up the form, often out of
 * view once the settings are scrolled.
 */
export function FitBadge({ estimate }: { estimate: MemoryEstimate | null }) {
  if (!estimate) return null
  const v = (estimate.basalt ? BASALT_VERDICT : VERDICT)[estimate.verdict]
  const numbers = !estimate.basalt || isPlanned(estimate)
  return (
    <span title={numbers ? `Estimated ${formatBytes(estimate.gpuBytes)} on the GPU` : undefined}>
      <Badge tone={v.tone}>{v.text}</Badge>
    </span>
  )
}

export function EstimateView({ estimate }: { estimate: MemoryEstimate | null }) {
  if (!estimate) return null
  if (estimate.basalt) return <BasaltEstimateView estimate={estimate} />
  const v = VERDICT[estimate.verdict]
  return (
    <div className="rounded-lg border border-border bg-panel-2 p-3">
      <div className="mb-2 flex items-center justify-between">
        <span className="text-xs font-medium text-muted">Estimated memory</span>
        <Badge tone={v.tone}>{v.text}</Badge>
      </div>
      <div className="grid grid-cols-3 gap-2 text-xs">
        <Stat label="GPU" value={formatBytes(estimate.gpuBytes)} sub={estimate.freeVramBytes !== null ? `${formatBytes(estimate.freeVramBytes)} free` : undefined} />
        <Stat
          label="Weights"
          value={formatBytes(estimate.weightsBytes)}
          sub={ramNote(estimate)}
        />
        <Stat
          label="KV cache"
          value={estimate.kvBytes !== null ? formatBytes(estimate.kvBytes) : 'auto'}
          sub={estimate.contextLength ? `${estimate.contextLength.toLocaleString()} tokens` : 'sized by llama.cpp'}
        />
      </div>
      {estimate.moeCache && (
        <p className="mt-2 text-xs text-faint">
          Automatic GPU cache: the experts stay in RAM and the rest of the free VRAM becomes their cache. The GPU numbers are for the other weights.
        </p>
      )}
      {estimate.fill && estimate.fill.cpuLayers > 0 && (
        <p className="mt-2 text-xs text-faint">
          {estimate.fill.cpuLayers} of {estimate.fill.layers} layers run from system RAM{estimate.fill.spill === 'cap' ? ', because of the limit on the filled GPU' : ', because the GPUs are full'}.
        </p>
      )}
      {estimate.calibration && (
        <p className="mt-2 text-xs text-faint tabular-nums">
          {calibrationNote(estimate, formatBytes)}
          {estimate.calibration.otherBuild && <span className="text-warn-text"> from an older llama.cpp build</span>}
        </p>
      )}
      {estimate.adapterBytes > 0 && (
        <div className="mt-2 flex items-baseline justify-between text-xs">
          <span className="text-faint">Adapters</span>
          <span className="font-medium tabular-nums">{formatBytes(estimate.adapterBytes)}</span>
        </div>
      )}
      {estimate.perGpu.length > 0 && (
        <div className="mt-3 space-y-2 border-t border-border pt-2.5">
          {estimate.perGpu.map((g) => (
            <GpuRow key={g.index} gpu={g} layers={estimate.fill?.gpus.find((f) => f.index === g.index)?.layers} />
          ))}
        </div>
      )}
      {!estimate.calibration && estimate.scratch && estimate.scratch.overflowGpu !== null && (
        <p className="mt-2 text-xs text-danger-text">
          Prompt scratch buffer {formatBytes(estimate.scratch.bytes)} on GPU{estimate.scratch.overflowGpu} won't fit.
          {estimate.scratch.suggestedUbatch !== null
            ? ` Micro-batch ${estimate.scratch.suggestedUbatch} would.`
            : ' No smaller micro-batch would help.'}
        </p>
      )}
    </div>
  )
}

/** What Basalt itself worked out for a .basalt pack; without its plan there are no numbers to show, only the reason. */
function BasaltEstimateView({ estimate: e }: { estimate: MemoryEstimate }) {
  const ready = useBasalt((s) => !!s.status?.ready)
  useEffect(() => void useBasalt.getState().load(), [])
  const v = BASALT_VERDICT[e.verdict]
  const b = e.basalt!
  return (
    <div className="rounded-lg border border-border bg-panel-2 p-3">
      <div className="mb-2 flex items-center justify-between">
        <span className="text-xs font-medium text-muted">Estimated memory</span>
        <Badge tone={v.tone}>{v.text}</Badge>
      </div>
      {!isPlanned(e) ? (
        <p className="text-xs text-faint">{noPlanText(e, ready)}</p>
      ) : (
        <>
          <div className="grid grid-cols-3 gap-2 text-xs">
            <Stat label="GPU" value={formatBytes(e.gpuBytes)} sub={e.freeVramBytes !== null ? `${formatBytes(e.freeVramBytes)} free` : undefined} />
            {b.expertBytes > 0 && e.verdict !== 'unknown' ? (
              <Stat label="Experts on the GPU" value={formatBytes(b.expertGpuBytes)} sub={`of ${formatBytes(b.expertBytes)}`} />
            ) : (
              <Stat label="Weights" value={formatBytes(e.weightsBytes)} />
            )}
            <Stat
              label={`KV cache${b.kv ? ` (${b.kv})` : ''}`}
              value={e.kvBytes !== null ? formatBytes(e.kvBytes) : 'auto'}
              sub={e.contextLength ? `${e.contextLength.toLocaleString()} tokens` : undefined}
            />
          </div>
          {planNotes(e).map((note) => (
            <p key={note} className="mt-2 text-xs text-faint">
              {note}
            </p>
          ))}
          {e.adapterBytes > 0 && (
            <div className="mt-2 flex items-baseline justify-between text-xs">
              <span className="text-faint">Adapters</span>
              <span className="font-medium tabular-nums">{formatBytes(e.adapterBytes)}</span>
            </div>
          )}
          {e.perGpu.length > 0 && (
            <div className="mt-3 space-y-2 border-t border-border pt-2.5">
              {e.perGpu.map((g) => (
                <GpuRow key={g.index} gpu={g} />
              ))}
            </div>
          )}
        </>
      )}
    </div>
  )
}

function GpuRow({ gpu, layers }: { gpu: GpuEstimate; layers?: number }) {
  const over = gpu.bytes > gpu.freeBytes * 0.95
  const used = gpu.freeBytes > 0 ? Math.min(1, gpu.bytes / gpu.freeBytes) : 1
  return (
    <div className="space-y-1 text-xs">
      <div className="flex items-baseline justify-between gap-2">
        <span className="min-w-0 truncate text-muted">
          GPU{gpu.index}: {gpu.name} · {Math.round(gpu.share * 100)}%{layers !== undefined && ` · ${layers} layers`}
        </span>
        <span className={cn('shrink-0 tabular-nums', over && 'text-danger-text')}>
          {formatBytes(gpu.bytes)} <span className="text-faint">/ {formatBytes(gpu.freeBytes)} free</span>
        </span>
      </div>
      <div className="h-1 overflow-hidden rounded-full bg-track">
        <div className={cn('h-full rounded-full', over ? 'bg-danger' : 'bg-accent')} style={{ width: `${Math.round(used * 100)}%` }} />
      </div>
    </div>
  )
}

function Stat({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div>
      <div className="text-[11px] text-faint">{label}</div>
      <div className="font-medium tabular-nums">{value}</div>
      {sub && <div className="text-[11px] text-faint">{sub}</div>}
    </div>
  )
}
