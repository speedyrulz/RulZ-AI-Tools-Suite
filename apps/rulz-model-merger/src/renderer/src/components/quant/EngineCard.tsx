import { RefreshCw } from 'lucide-react'
import type { QuantProbe } from '@shared/quant'
import { useQuant } from '../../stores/quant'
import { Button, Card, StatusChip } from '../ui'

function versions(p: QuantProbe): string {
  const parts: Array<[string, string | null]> = [
    ['Python', p.python],
    ['torch', p.torch],
    ['comfy_kitchen', p.comfyKitchen],
    ['safetensors', p.safetensors],
    ['engine', p.engineVersion]
  ]
  return parts
    .filter(([, v]) => v)
    .map(([k, v]) => `${k} ${v}`)
    .join(', ')
}

/** Result of the engine check in WSL. */
export function EngineCard({ compact = false }: { compact?: boolean }) {
  const probe = useQuant((s) => s.probe)
  const probing = useQuant((s) => s.probing)
  const probeError = useQuant((s) => s.probeError)
  const runProbe = useQuant((s) => s.runProbe)

  const status = probing
    ? { tone: 'warn' as const, label: 'Checking the engine', busy: true }
    : probeError
      ? { tone: 'danger' as const, label: 'Engine check failed', busy: false }
      : !probe
        ? { tone: 'idle' as const, label: 'Not checked yet', busy: false }
        : probe.ok
          ? { tone: 'ok' as const, label: 'Engine ready', busy: false }
          : { tone: 'danger' as const, label: 'Engine has problems', busy: false }

  return (
    <Card
      title="Engine"
      description={compact ? undefined : 'Quantizing runs in WSL with your ComfyUI Python, on the CPU. The first check copies the bundled engine in.'}
      actions={
        <Button size="sm" disabled={probing} onClick={() => void runProbe()}>
          <RefreshCw size={14} className={probing ? 'animate-spin' : undefined} />
          Check again
        </Button>
      }
    >
      <div className="space-y-2">
        <StatusChip tone={status.tone} label={status.label} busy={status.busy} />
        {probeError && <p className="text-[13px] break-words text-danger-text">{probeError}</p>}
        {probe && !compact && <p className="text-xs text-faint tabular-nums">{versions(probe) || 'No versions reported.'}</p>}
        {probe?.problems.map((p) => (
          <p key={p} className="text-[13px] break-words text-danger-text">
            {p}
          </p>
        ))}
        {probe?.warnings.map((w) => (
          <p key={w} className="text-[13px] break-words text-warn-text">
            {w}
          </p>
        ))}
      </div>
    </Card>
  )
}
