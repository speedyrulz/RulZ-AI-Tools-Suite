import { Cloud, Ruler, Shrink, ShieldCheck } from 'lucide-react'
import { useEffect, type ReactNode } from 'react'
import { useShallow } from 'zustand/react/shallow'
import { EngineCard } from '../components/quant/EngineCard'
import { CalibrationCard, DeviceCard, MeasureCheckCard, MeasureRunCard, WorkflowCard, useMeasureSection } from '../components/quant/MeasureCards'
import { RentalCard, WhereCard } from '../components/quant/VastCards'
import { EstimateCard, Heatmap, LayersTable, MixesCard, OptimizerCard, ReportCard } from '../components/quant/MixCards'
import { QuickCard } from '../components/quant/QuickCard'
import { RunCard } from '../components/quant/RunCard'
import { SourceCard } from '../components/quant/SourceCard'
import { VerifyCheckCard, VerifyDeviceCard, VerifyRunCard, VerifySettingsCard, VerifyTargetCard, VerifyWorkflowCard, useVerifySection } from '../components/quant/VerifyCards'
import { Button, PageTitle, Segmented, Tooltip } from '../components/ui'
import { quantBlockReason } from '../lib/quant'
import { measureJobIsActive } from '../lib/quantMeasure'
import { verifyJobIsActive } from '../lib/quantVerify'
import { blockState, useQuant, type QuantSection } from '../stores/quant'
import { useKeys } from '../stores/keys'
import { useMeasure } from '../stores/quantMeasure'
import { useMix } from '../stores/quantMix'
import { useVerify } from '../stores/quantVerify'

const SECTIONS: Array<{ value: QuantSection; label: string }> = [
  { value: 'quick', label: 'Quick' },
  { value: 'measure', label: 'Measure' },
  { value: 'mixes', label: 'Mixes' },
  { value: 'verify', label: 'Verify' }
]

const INTRO: Record<QuantSection, string> = {
  quick: 'Makes a smaller copy of a diffusion model that ComfyUI loads as it is. Runs in WSL on the CPU; ComfyUI does not need to be running. Your original is never changed.',
  measure: 'Runs your own workflow to see how much each layer suffers in each format, and how fast it runs. The result is a report you can build mixes from.',
  mixes: 'Chooses a format for every layer from a report, to reach a size or an error you pick, and builds the mix into a model file. Your original is never changed.',
  verify: 'Renders a quantized file and its original with your workflow, then scores every image against the original to show what the quantization cost. Your files are never changed.'
}

/** A primary button with its reason beside it while it is off. */
function Action({ reason, children }: { reason: string | null; children: ReactNode }) {
  return (
    <div className="flex items-center gap-4">
      {reason ? (
        <Tooltip content={reason}>
          <span tabIndex={0} className="inline-flex">
            {children}
          </span>
        </Tooltip>
      ) : (
        children
      )}
      {reason && <span className="text-[13px] text-muted">{reason}</span>}
    </div>
  )
}

function QuickSection() {
  const state = useQuant(useShallow(blockState))
  const measureBusy = useMeasure((s) => s.jobs.some((j) => measureJobIsActive(j.status)))
  const verifyBusy = useVerify((s) => s.jobs.some((j) => verifyJobIsActive(j.status)))
  const start = useQuant((s) => s.start)
  const lpipsBusy = useQuant((s) => s.lpipsInstalling)
  const reason = quantBlockReason({ ...state, measureBusy, verifyBusy, lpipsBusy })
  return (
    <>
      <EngineCard />
      <SourceCard />
      <QuickCard />
      <Action reason={reason}>
        <Button variant="primary" size="lg" disabled={reason !== null} onClick={() => void start()}>
          <Shrink size={18} />
          Quantize
        </Button>
      </Action>
      <RunCard />
    </>
  )
}

function MeasureSection() {
  useMeasureSection()
  // Worked out again whenever any of its inputs change.
  const q = useQuant(useShallow((s) => ({ probe: s.probe, probing: s.probing, probeError: s.probeError, source: s.source, info: s.info, inspecting: s.inspecting, inspectError: s.inspectError, jobs: s.jobs })))
  void q
  const keysStatus = useKeys((s) => s.status)
  const keysError = useKeys((s) => s.error)
  void keysStatus
  void keysError
  const where = useMeasure((s) => s.form.target)
  const reason = useMeasure((s) => {
    void s.loadingWorkflow
    void s.form
    void s.workflow
    void s.check
    void s.checking
    void s.checkError
    void s.confirmed
    void s.jobs
    void s.starting
    void s.offer
    void s.offerKey
    void s.offerBusy
    void s.offerError
    void s.confirmedCapUsd
    return s.startReason()
  })
  const start = useMeasure((s) => s.start)
  const renting = where === 'vast'
  return (
    <>
      <EngineCard compact />
      <SourceCard />
      <WorkflowCard />
      <CalibrationCard />
      <WhereCard />
      {renting ? <RentalCard /> : <DeviceCard />}
      <MeasureCheckCard />
      <Action reason={reason}>
        <Button variant="primary" size="lg" disabled={reason !== null} onClick={() => void start()}>
          {renting ? <Cloud size={18} /> : <Ruler size={18} />}
          {renting ? 'Rent and measure' : 'Measure'}
        </Button>
      </Action>
      <MeasureRunCard />
    </>
  )
}

function VerifySection() {
  useVerifySection()
  // Worked out again whenever any of its inputs change.
  const q = useQuant(useShallow((s) => ({ probe: s.probe, probing: s.probing, probeError: s.probeError, jobs: s.jobs })))
  void q
  void useMeasure((s) => s.jobs)
  const reason = useVerify((s) => {
    void s.loadingWorkflow
    void s.target
    void s.form
    void s.workflow
    void s.check
    void s.checking
    void s.checkError
    void s.confirmed
    void s.jobs
    void s.starting
    return s.startReason()
  })
  const start = useVerify((s) => s.start)
  return (
    <>
      <EngineCard compact />
      <VerifyTargetCard />
      <VerifyWorkflowCard />
      <VerifySettingsCard />
      <VerifyDeviceCard />
      <VerifyCheckCard />
      <Action reason={reason}>
        <Button variant="primary" size="lg" disabled={reason !== null} onClick={() => void start()}>
          <ShieldCheck size={18} />
          Verify
        </Button>
      </Action>
      <VerifyRunCard />
    </>
  )
}

function MixesSection() {
  const reportId = useMix((s) => s.reportId)
  const loaded = useMix((s) => s.report !== null)
  useEffect(() => {
    const m = useMix.getState()
    void m.loadReports()
    // A report picked before (the store keeps it) is read again: its source or mixes may have changed.
    if (m.reportId && !m.report && !m.detailLoading) void m.selectReport(m.reportId)
  }, [])
  return (
    <>
      <EngineCard compact />
      <ReportCard />
      {reportId && loaded && (
        <>
          <OptimizerCard />
          <EstimateCard />
          <Heatmap />
          <LayersTable />
          <MixesCard />
        </>
      )}
      <RunCard />
    </>
  )
}

export function QuantizePage() {
  const section = useQuant((s) => s.section)
  const setSection = useQuant((s) => s.setSection)

  // The engine is checked and the file list read each time the page opens (a source chosen elsewhere stays chosen).
  useEffect(() => {
    const q = useQuant.getState()
    void q.runProbe()
    void q.loadModels()
    if (q.source && !q.info && !q.inspecting) void q.inspect()
  }, [])

  return (
    <div className="space-y-6">
      <PageTitle title="Quantize">{INTRO[section]}</PageTitle>
      <Segmented label="Section" value={section} options={SECTIONS} onChange={setSection} />
      {section === 'quick' ? <QuickSection /> : section === 'measure' ? <MeasureSection /> : section === 'verify' ? <VerifySection /> : <MixesSection />}
    </div>
  )
}
