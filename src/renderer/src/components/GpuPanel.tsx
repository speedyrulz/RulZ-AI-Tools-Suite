import { useEffect, useState } from 'react'
import { GPU_EVERY_MS, memoryText, workLine } from '@shared/running'
import type { GpuStatus } from '@shared/types'
import { errorMessage, invoke } from '../lib/api'
import { useApps } from '../stores/apps'
import { Button, Dialog, ProgressBar } from './ui'

/**
 * The GPU panel: each card's memory and load from nvidia-smi, refreshed every few seconds while the panel is open, and
 * which of the suite's GPU apps run. Windows gives no memory per app, so none is shown.
 */
export function GpuPanel({ onClose }: { onClose: () => void }) {
  const apps = useApps((s) => s.apps)
  const [status, setStatus] = useState<GpuStatus | null>(null)
  const heavy = apps.filter((v) => v.running && v.app.gpuHeavy)

  useEffect(() => {
    let alive = true
    let reading = false
    const read = async (): Promise<void> => {
      // One read at a time: a slow nvidia-smi must not pile up.
      if (reading) return
      reading = true
      try {
        const s = await invoke('gpu:status')
        if (alive) setStatus(s)
      } catch (e) {
        if (alive) setStatus({ gpus: [], error: errorMessage(e) })
      } finally {
        reading = false
      }
    }
    // The reads run only while the window can be seen: nvidia-smi is not asked for a hidden or minimized window.
    let timer: ReturnType<typeof setInterval> | null = null
    const stop = (): void => {
      if (timer) clearInterval(timer)
      timer = null
    }
    const sync = (): void => {
      if (document.visibilityState === 'visible') {
        if (timer) return
        void read()
        timer = setInterval(() => void read(), GPU_EVERY_MS)
      } else {
        stop()
      }
    }
    sync()
    document.addEventListener('visibilitychange', sync)
    return () => {
      alive = false
      stop()
      document.removeEventListener('visibilitychange', sync)
    }
  }, [])

  return (
    <Dialog
      open
      onOpenChange={(o) => !o && onClose()}
      title="Graphics cards"
      description="Memory in use on each NVIDIA card, updated every few seconds."
      footer={<Button onClick={onClose}>Close</Button>}
    >
      <div className="space-y-4 text-[13px]">
        {!status && <p className="text-muted">Reading the cards…</p>}
        {status?.error && <p className="text-muted">{status.error}</p>}
        {status?.gpus.map((g) => {
          const share = g.usedMb !== null && g.totalMb ? g.usedMb / g.totalMb : null
          return (
            <div key={g.index} className="rounded-lg border border-border bg-panel-2 px-3.5 py-3">
              <div className="flex items-baseline justify-between gap-3">
                <span className="min-w-0 truncate font-medium text-text">
                  GPU {g.index}: {g.name}
                </span>
                <span className="shrink-0 text-muted tabular-nums">{g.load === null ? 'load not reported' : `${g.load}% load`}</span>
              </div>
              <div className="mt-2 flex items-center gap-3">
                <ProgressBar value={share} label={`Memory in use on GPU ${g.index}`} className="flex-1" />
                <span className="shrink-0 text-muted tabular-nums">{memoryText(g)}</span>
              </div>
            </div>
          )
        })}
        <div>
          <h3 className="text-xs font-medium tracking-wide text-faint uppercase">GPU apps running</h3>
          {heavy.length ? (
            <ul className="mt-1 space-y-1">
              {heavy.map((v) => {
                const line = workLine(v)
                return (
                  <li key={v.app.id} className="flex items-baseline justify-between gap-3">
                    <span className="shrink-0 text-text">{v.app.name}</span>
                    {line && (
                      <span className="min-w-0 truncate text-muted" title={line}>
                        {line}
                      </span>
                    )}
                  </li>
                )
              })}
            </ul>
          ) : (
            <p className="mt-1 text-muted">None of the suite's GPU apps are running.</p>
          )}
          <p className="mt-1 text-xs text-faint">Windows does not say how much memory each app uses, so only the card's total is shown.</p>
        </div>
      </div>
    </Dialog>
  )
}
