import { CheckCircle2, Download, Loader2, RefreshCw } from 'lucide-react'
import { useState } from 'react'
import type { QuantProbe } from '@shared/quant'
import { quantJobIsActive } from '../../lib/quant'
import { measureJobIsActive } from '../../lib/quantMeasure'
import { verifyJobIsActive } from '../../lib/quantVerify'
import { LPIPS_LOG_ID, useQuant } from '../../stores/quant'
import { useMeasure } from '../../stores/quantMeasure'
import { useVerify } from '../../stores/quantVerify'
import { Button, Card, Dialog, StatusChip } from '../ui'
import { QuantLog } from './RunCard'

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

/** Adds the lpips package to a folder of this app, only when the user asks. Shown while lpips is missing. */
function LpipsInstall() {
  const lpips = useQuant((s) => s.lpips)
  const installing = useQuant((s) => s.lpipsInstalling)
  const error = useQuant((s) => s.lpipsError)
  const log = useQuant((s) => s.logs[LPIPS_LOG_ID] ?? '')
  const python = useQuant((s) => s.probe?.python ?? null)
  const quantBusy = useQuant((s) => s.jobs.some((j) => quantJobIsActive(j.status)))
  const measureBusy = useMeasure((s) => s.jobs.some((j) => measureJobIsActive(j.status)))
  const verifyBusy = useVerify((s) => s.jobs.some((j) => verifyJobIsActive(j.status)))
  const [confirm, setConfirm] = useState(false)
  const busy = quantBusy || measureBusy || verifyBusy
  const missing = !!lpips && !lpips.installed
  // The log of the install stays on screen after it ended until the next one starts.
  const showLog = installing || log !== '' || error !== null
  if (!missing && !showLog) return null
  return (
    <div className="space-y-2 border-t border-border pt-3">
      {missing && (
        <div className="flex flex-wrap items-center gap-3">
          <Button size="sm" disabled={installing || busy} onClick={() => setConfirm(true)}>
            {installing ? <Loader2 size={14} className="animate-spin" /> : <Download size={14} />}
            Install lpips
          </Button>
          <span className="min-w-0 flex-1 text-xs text-faint">
            {busy && !installing
              ? 'A quantize, measure or verify run is going. Install lpips when it ends.'
              : 'Adds the lpips package to a folder of this app so verify can score LPIPS. Needs the internet; the first score also downloads its weights (about 233 MB).'}
          </span>
        </div>
      )}
      {lpips?.installed && !installing && (
        <p className="inline-flex items-center gap-1.5 text-[13px] text-ok-text">
          <CheckCircle2 className="text-ok" size={14} />
          lpips {lpips.version ?? ''} installed
        </p>
      )}
      {error && <p className="text-[13px] break-words text-danger-text">{error}</p>}
      {showLog && <QuantLog text={log} height="h-28" label="lpips install log" />}
      <Dialog
        open={confirm}
        onOpenChange={setConfirm}
        title="Install lpips?"
        footer={
          <>
            <Button onClick={() => setConfirm(false)}>Cancel</Button>
            <Button
              variant="primary"
              onClick={() => {
                setConfirm(false)
                void useQuant.getState().installLpips()
              }}
            >
              <Download size={14} />
              Install lpips
            </Button>
          </>
        }
      >
        <div className="space-y-2 text-[13px] text-muted">
          <p>This runs the command below on this PC. It downloads lpips from the Python package index, so it needs the internet. It is put in a folder of this app, never into ComfyUI’s folder.</p>
          <code className="block rounded-md border border-border bg-panel px-2 py-1 font-mono text-xs break-all select-text">&lt;python&gt; -m pip install --target &lt;app folder&gt; --no-deps lpips</code>
          <p>
            &lt;python&gt; is the Python of your ComfyUI environment{python ? ` (Python ${python})` : ''}. Nothing else is installed or changed.
          </p>
        </div>
      </Dialog>
    </div>
  )
}

/** The engine check's note on the memory guard (MEMORY_GUARD_NOTE in main/quant/logic.ts): a plain fact, not a warning. */
export const isMemoryGuardNote = (text: string): boolean => text.startsWith("Runs are protected by the engine's memory guard")

/** Result of the engine check on this PC. */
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
      description={compact ? undefined : 'Quantizing runs on this PC with your ComfyUI Python. The first check looks at the bundled engine.'}
      actions={
        <Button size="sm" disabled={probing} onClick={() => void runProbe(true)}>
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
        {probe?.warnings
          .filter((w) => !isMemoryGuardNote(w))
          .map((w) => (
            <p key={w} className="text-[13px] break-words text-warn-text">
              {w}
            </p>
          ))}
        {probe?.warnings.filter(isMemoryGuardNote).map((w) => (
          <p key={w} className="text-[13px] break-words text-muted">
            {w}
          </p>
        ))}
        {probe?.ok && <LpipsInstall />}
      </div>
    </Card>
  )
}
