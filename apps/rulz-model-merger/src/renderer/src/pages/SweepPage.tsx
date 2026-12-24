import { LayoutGrid } from 'lucide-react'
import { useEffect } from 'react'
import { useShallow } from 'zustand/react/shallow'
import { GridResultCard } from '../components/grid/ResultCards'
import { MergeCard, PromptsCard, SecondSettingCard, TemplateCard, ValuesCard } from '../components/grid/SetupCards'
import { TestSetBar } from '../components/grid/TestSetBar'
import { TwoGpuCard, TwoGpuStatus } from '../components/grid/TwoGpuCard'
import { AddToQueueButton } from '../components/queue/AddToQueueButton'
import { Button, Dialog, PageTitle, Tooltip } from '../components/ui'
import { buildBlockState, estimateText, gridBlockReason, gridQueueReason } from '../lib/grid'
import { useApp } from '../stores/app'
import { useGrid } from '../stores/grid'
import { useMerge } from '../stores/merge'

export function SweepPage() {
  const status = useApp((s) => s.status)
  const recipe = useMerge((s) => s.recipe)
  const check = useMerge((s) => s.check)
  // Only what the Start check reads: the page does not redraw for every cell image that comes in.
  const form = useGrid(
    useShallow((s) => ({
      template: s.template,
      axisKey: s.axisKey,
      valuesText: s.valuesText,
      models: s.models,
      loraFiles: s.loraFiles,
      loraFileStrength: s.loraFileStrength,
      blockKeys: s.blockKeys,
      axisYKey: s.axisYKey,
      valuesTextY: s.valuesTextY,
      blockKeysY: s.blockKeysY,
      rowKind: s.rowKind,
      prompts: s.prompts,
      seed: s.seed,
      seeds: s.seeds,
      grids: s.grids,
      starting: s.starting,
      twoGpus: s.twoGpus,
      twoSecond: s.twoSecond,
      twoCheck: s.twoCheck,
      twoCheckedKey: s.twoCheckedKey,
      twoCheckError: s.twoCheckError,
      twoTicks: s.twoTicks,
      twoState: s.twoState
    }))
  )
  const pending = useGrid((s) => s.pendingStart)
  const start = useGrid((s) => s.start)

  // Earlier grids (for the running check) and the last workflow are read each time the page opens.
  useEffect(() => {
    void useGrid.getState().loadList()
    void useGrid.getState().reloadRemembered()
  }, [])

  const connected = !!status?.reachable && (status.own || status.sharedQueueAccepted)
  const reason = gridBlockReason(buildBlockState(connected, form, recipe, check))
  const queueReason = gridQueueReason(buildBlockState(connected, form, recipe, check))
  const button = (
    <Button variant="primary" size="lg" disabled={reason !== null} onClick={() => void start()}>
      <LayoutGrid size={18} />
      Start sweep
    </Button>
  )

  return (
    <div className="space-y-6">
      <PageTitle title="Sweep">
        Renders the merge from the Merge page at several values of one setting, or of two settings (one across, one down), for up to four prompts or four seeds, so you can compare them side by
        side, or with several LoRA files in turn (the epochs of one LoRA). It can also render one workflow with several model files (a model and its quantized copies). Nothing is saved as a model. Finished sweeps open in Results and are listed in History.
      </PageTitle>
      <TestSetBar />
      <TemplateCard />
      <MergeCard />
      <ValuesCard />
      <SecondSettingCard />
      <PromptsCard />
      <TwoGpuCard />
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
        <AddToQueueButton reason={queueReason} onAdd={() => useGrid.getState().addToQueue()} />
        {reason && <span className="text-[13px] text-muted">{reason}</span>}
      </div>
      <TwoGpuStatus />
      <GridResultCard />
      <Dialog
        open={pending !== null}
        onOpenChange={(o) => {
          if (!o) useGrid.getState().cancelStart()
        }}
        title={pending?.queue ? 'Add a big sweep to the queue?' : 'Start a big sweep?'}
        footer={
          <>
            <Button onClick={() => useGrid.getState().cancelStart()}>Cancel</Button>
            <Button variant="primary" onClick={() => void useGrid.getState().confirmStart()}>
              {pending?.queue ? 'Add to queue' : 'Start sweep'}
            </Button>
          </>
        }
      >
        {pending && (
          <p className="text-[13px] text-muted">
            This sweep makes {pending.cells} images. {pending.estimate ? `${estimateText(pending.estimate)}.` : 'There is no earlier sweep to estimate the time from.'} Nothing is saved as a model, but the ComfyUI
            server is busy until it is done. You can cancel it while it runs.{pending.queue ? ' It runs when the queue gets to it.' : ''}
          </p>
        )}
      </Dialog>
    </div>
  )
}
