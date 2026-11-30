import { Shrink } from 'lucide-react'
import { useEffect } from 'react'
import { useShallow } from 'zustand/react/shallow'
import { EngineCard } from '../components/quant/EngineCard'
import { QuickCard } from '../components/quant/QuickCard'
import { RunCard } from '../components/quant/RunCard'
import { SourceCard } from '../components/quant/SourceCard'
import { Button, PageTitle, Tooltip } from '../components/ui'
import { quantBlockReason } from '../lib/quant'
import { blockState, useQuant } from '../stores/quant'

export function QuantizePage() {
  const state = useQuant(useShallow(blockState))
  const start = useQuant((s) => s.start)
  const reason = quantBlockReason(state)

  // The engine is checked and the file list read each time the page opens (a source chosen elsewhere stays chosen).
  useEffect(() => {
    const q = useQuant.getState()
    void q.runProbe()
    void q.loadModels()
    if (q.source && !q.info && !q.inspecting) void q.inspect()
  }, [])

  const button = (
    <Button variant="primary" size="lg" disabled={reason !== null} onClick={() => void start()}>
      <Shrink size={18} />
      Quantize
    </Button>
  )

  return (
    <div className="space-y-6">
      <PageTitle title="Quantize">
        Makes a smaller copy of a diffusion model that ComfyUI loads as it is. Runs in WSL on the CPU; ComfyUI does not need to be running. Your original is
        never changed.
      </PageTitle>
      <EngineCard />
      <SourceCard />
      <QuickCard />
      <div className="flex items-center gap-4">
        {reason ? (
          <Tooltip content={reason}>
            <span tabIndex={0} className="inline-flex">
              {button}
            </span>
          </Tooltip>
        ) : (
          button
        )}
        {reason && <span className="text-[13px] text-muted">{reason}</span>}
      </div>
      <RunCard />
    </div>
  )
}
