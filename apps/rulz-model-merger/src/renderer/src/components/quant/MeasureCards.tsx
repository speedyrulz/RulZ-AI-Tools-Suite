import { AlertTriangle, CheckCircle2, FileJson, Info, Loader2, Plus, RefreshCw, Trash2, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { GridTemplateInfo } from '@shared/grid'
import { MEASURE_MAX_PROMPTS, type QuantDevice, type QuantMeasureIssue } from '@shared/quant'
import type { GpuInfo, ServerDevice } from '@shared/types'
import { cn, runningPercent } from '../../lib/format'
import { formatElapsed } from '../../lib/merge'
import { formatBytes } from '../../lib/quant'
import {
  MEASURE_JOB_STATUS,
  MEASURE_STEPS_MAX,
  MEASURE_TOKENS_MAX,
  MEASURE_TOKENS_MIN,
  confirmCodes,
  measureFraction,
  measureInputsReason,
  measureJobIsActive,
  measureRequestSummary,
  measureStageText,
  MEMORY_CAP_HINT,
  OPTIONAL_NUMBER_HINT,
  numbersError,
  optionalNumberError,
  parseOptionalNumber,
  promptsError,
  runsText,
  seedsError
} from '../../lib/quantMeasure'
import { useQuant } from '../../stores/quant'
import { useMeasure } from '../../stores/quantMeasure'
import { useMix } from '../../stores/quantMix'
import { VAST_CANCEL_TEXT } from '../../lib/quantVast'
import { Badge, Button, CancelButton, Card, Checkbox, DebouncedInput, Dialog, Field, NumberInput, StatusChip, Switch } from '../ui'
import { DevicePicker } from '../server/DevicePicker'
import { useNow } from '../jobs'
import { QuantLog } from './RunCard'
import { VastRunDetails } from './VastCards'

export const PROMPT_AREA =
  'min-h-16 w-full resize-y rounded-lg border border-border bg-panel px-3 py-2 text-[13px] placeholder:text-faint focus:border-accent'

/** The calibration workflow: picked from a file like the Sweep page's, with what was found in it. */
export function WorkflowCard() {
  const workflow = useMeasure((s) => s.workflow)
  const loading = useMeasure((s) => s.loadingWorkflow)
  const choose = useMeasure((s) => s.chooseWorkflow)
  return (
    <WorkflowCardView
      workflow={workflow}
      loading={loading}
      choose={() => void choose()}
      description="Your own ComfyUI workflow is run with the prompts below to record what goes into each layer. The source model replaces its model loader."
    />
  )
}

/** The workflow card of a section: the picked workflow and what was found in it (shared by Measure and Verify). */
export function WorkflowCardView({
  workflow,
  loading,
  choose,
  description
}: {
  workflow: GridTemplateInfo | null
  loading: boolean
  choose: () => void
  description: string
}) {
  return (
    <Card
      title="Workflow"
      description={description}
      actions={
        <Button size="sm" disabled={loading} onClick={choose}>
          {loading ? <Loader2 size={14} className="animate-spin" /> : <FileJson size={14} />}
          Choose workflow
        </Button>
      }
    >
      <p className="text-xs text-faint">Export your workflow from ComfyUI with Workflow &gt; Export (API).</p>
      {workflow && (
        <div className="mt-3 space-y-2">
          <p className="text-[13px] font-medium break-all" title={workflow.path}>
            {workflow.name}
          </p>
          {workflow.error ? (
            <p className="flex items-start gap-1.5 rounded-lg border border-danger-border bg-danger-bg px-3 py-2 text-[13px] break-words text-danger-text">
              <AlertTriangle size={14} className="mt-0.5 shrink-0" />
              {workflow.error}
            </p>
          ) : (
            <div className="flex flex-wrap gap-2">
              <Badge tone={workflow.modelLoader ? 'ok' : 'warn'}>
                {workflow.modelLoader ? `Model loader: ${workflow.modelLoader.classType}` : 'No model loader found'}
              </Badge>
              <Badge tone={workflow.promptInput ? 'ok' : 'warn'}>
                {workflow.promptInput ? `Prompt: ${workflow.promptInput.classType}` : 'No prompt node found'}
              </Badge>
              <Badge>
                {workflow.seedInputs.length} seed{workflow.seedInputs.length === 1 ? '' : 's'}
              </Badge>
            </div>
          )}
          {workflow.warnings.map((w, i) => (
            <p key={i} className="flex items-start gap-1.5 text-[13px] break-words text-warn-text">
              <AlertTriangle size={14} className="mt-0.5 shrink-0" />
              {w}
            </p>
          ))}
        </div>
      )}
    </Card>
  )
}

/** A number box that may be empty (null = the default). */
export function OptionalNumber({ label, value, onCommit }: { label: string; value: number | null; onCommit: (v: number | null) => void }) {
  const [text, setText] = useState(value === null ? '' : String(value))
  // A new key makes the box show the stored value again.
  const [resetKey, setResetKey] = useState(0)
  const bad = optionalNumberError(text) !== null
  return (
    <div className="space-y-1">
      <DebouncedInput
        key={resetKey}
        aria-label={label}
        aria-invalid={bad}
        className="tabular-nums"
        placeholder="Default"
        inputMode="decimal"
        value={value === null ? '' : String(value)}
        delay={300}
        onDraft={setText}
        onCommit={(t) => {
          const n = parseOptionalNumber(t)
          if (n !== undefined) onCommit(n)
        }}
        onBlur={() => {
          // The text could not be used: the box goes back to what is stored.
          if (bad) setResetKey((k) => k + 1)
        }}
      />
      {bad && <p className="text-xs text-danger-text">{OPTIONAL_NUMBER_HINT}</p>}
    </div>
  )
}

/** Prompts, seeds and the numbers of the calibration. */
export function CalibrationCard() {
  const form = useMeasure((s) => s.form)
  const patchForm = useMeasure((s) => s.patchForm)
  const setPrompt = useMeasure((s) => s.setPrompt)
  const addPrompt = useMeasure((s) => s.addPrompt)
  const removePrompt = useMeasure((s) => s.removePrompt)
  const pe = promptsError(form.prompts)
  const se = seedsError(form.seedsText)
  const ne = numbersError(form)
  return (
    <Card
      title="Calibration"
      description="Calibration runs your workflow with these prompts and records each layer's inputs. Measuring then scores every layer in every format on those inputs."
    >
      <div className="space-y-5">
        <Field label="Prompts" hint={`1 to ${MEASURE_MAX_PROMPTS} prompts. Use prompts like the ones you generate with, so the layers see typical inputs.`}>
          <div className="space-y-2">
            {form.prompts.map((p, i) => (
              <div key={i} className="flex items-start gap-2">
                <textarea
                  aria-label={`Prompt ${i + 1}`}
                  className={PROMPT_AREA}
                  placeholder={`Prompt ${i + 1}`}
                  value={p}
                  onChange={(e) => setPrompt(i, e.target.value)}
                />
                <Button size="sm" variant="ghost" aria-label={`Remove prompt ${i + 1}`} disabled={form.prompts.length <= 1} onClick={() => removePrompt(i)}>
                  <Trash2 size={14} />
                </Button>
              </div>
            ))}
            <Button size="sm" disabled={form.prompts.length >= MEASURE_MAX_PROMPTS} onClick={addPrompt}>
              <Plus size={14} />
              Add prompt
            </Button>
          </div>
        </Field>
        {/* Nothing typed yet is not an error: say what to do, in the quiet colour. */}
        {pe && (form.prompts.every((p) => p.trim() === '') ? <p className="text-[13px] text-muted">Type a prompt to start.</p> : <p className="text-[13px] text-danger-text">{pe}</p>)}
        <div className="max-w-md">
          <Field label="Seeds" hint="1 to 8 whole numbers, separated by commas. Prompts and seeds are paired: the runs equal whichever list is longer.">
            <DebouncedInput aria-label="Seeds" className="tabular-nums" value={form.seedsText} delay={250} onCommit={(t) => patchForm({ seedsText: t })} />
          </Field>
          {se && <p className="mt-1.5 text-[13px] text-danger-text">{se}</p>}
        </div>
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          <Field label="Steps" hint={`Sampler steps per run, 1 to ${MEASURE_STEPS_MAX}.`}>
            <NumberInput ariaLabel="Steps" value={form.steps} min={1} max={MEASURE_STEPS_MAX} step={1} onCommit={(v) => patchForm({ steps: Math.round(v) })} />
          </Field>
          <Field label="Timestep samples" hint="Denoise steps whose inputs are recorded, up to the steps.">
            <NumberInput ariaLabel="Timestep samples" value={form.timestepSamples} min={1} max={Math.max(1, form.steps)} step={1} onCommit={(v) => patchForm({ timestepSamples: Math.round(v) })} />
          </Field>
          <Field label="Tokens per layer" hint={`Rows kept per layer and run, ${MEASURE_TOKENS_MIN} to ${MEASURE_TOKENS_MAX}.`}>
            <NumberInput
              ariaLabel="Tokens per layer"
              value={form.maxTokensPerLayer}
              min={MEASURE_TOKENS_MIN}
              max={MEASURE_TOKENS_MAX}
              step={16}
              onCommit={(v) => patchForm({ maxTokensPerLayer: Math.round(v) })}
            />
          </Field>
        </div>
        {ne && <p className="text-[13px] text-danger-text">{ne}</p>}
        <div className="flex items-start gap-3">
          <Switch id="measure-benchmark" label="Measure speed" checked={form.benchmark} onCheckedChange={(v) => patchForm({ benchmark: v })} />
          <label htmlFor="measure-benchmark" className="text-[13px]">
            <span className="font-medium">Measure speed too</span>
            <span className="block text-xs text-faint">
              Times every layer in every format. Speed numbers need a GPU, and nvfp4 is only fast on an RTX 50-series card. Without them the optimizer ranks by size and
              error only.
            </span>
          </label>
        </div>
      </div>
    </Card>
  )
}

/** Device and memory limits. */
export function DeviceCard() {
  const form = useMeasure((s) => s.form)
  const gpus = useMeasure((s) => s.gpus)
  const loading = useMeasure((s) => s.gpusLoading)
  const error = useMeasure((s) => s.gpusError)
  const patchForm = useMeasure((s) => s.patchForm)
  const loadGpus = useMeasure((s) => s.loadGpus)
  return (
    <DeviceCardView
      form={form}
      gpus={gpus}
      loading={loading}
      error={error}
      patchForm={patchForm}
      loadGpus={() => void loadGpus()}
      description="Where calibration and measuring run. A GPU is much faster and is the only way to get speed numbers."
      pickHint="Pick a device. Nothing uses a GPU until you press Measure."
    />
  )
}

type DeviceFormPart = { device: QuantDevice | null; maxRamGb: number | null; minFreeRamGb: number | null; memCapGb: number | null }

/** Device and memory fields of a section (shared by Measure and Verify). */
export function DeviceCardView({
  form,
  gpus,
  loading,
  error,
  patchForm,
  loadGpus,
  description,
  pickHint
}: {
  form: DeviceFormPart
  gpus: GpuInfo[]
  loading: boolean
  error: string | null
  patchForm: (patch: Partial<DeviceFormPart>) => void
  loadGpus: () => void
  description: string
  pickHint: string
}) {
  // No card is marked until the user clicks one (index -1 matches nothing).
  const picked: ServerDevice = form.device ? (form.device.kind === 'cpu' ? { kind: 'cpu' } : { kind: 'gpu', index: form.device.index, name: '' }) : { kind: 'gpu', index: -1, name: '' }
  return (
    <Card
      title="Device and memory"
      description={description}
      actions={
        <Button size="sm" disabled={loading} onClick={loadGpus}>
          <RefreshCw size={14} className={loading ? 'animate-spin' : undefined} />
          Refresh
        </Button>
      }
    >
      <div className="space-y-5">
        <div className="space-y-2">
          <DevicePicker
            gpus={gpus}
            device={picked}
            servers={[]}
            onChange={(d) => patchForm({ device: d.kind === 'cpu' ? { kind: 'cpu' } : { kind: 'gpu', index: d.index } })}
          />
          {error && <p className="text-[13px] break-words text-danger-text">{error}</p>}
          {!form.device && <p className="text-xs text-faint">{pickHint}</p>}
        </div>
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          <Field label="Max RAM used (GB)" hint="Optional. The engine stops loading when it would pass this.">
            <OptionalNumber label="Max RAM in GB" value={form.maxRamGb} onCommit={(v) => patchForm({ maxRamGb: v })} />
          </Field>
          <Field label="Keep this much RAM free (GB)" hint="Optional. The RAM guard of the engine.">
            <OptionalNumber label="Minimum free RAM in GB" value={form.minFreeRamGb} onCommit={(v) => patchForm({ minFreeRamGb: v })} />
          </Field>
          <Field label="Memory cap (GiB)" hint={MEMORY_CAP_HINT}>
            <OptionalNumber label="Memory cap in GiB" value={form.memCapGb} onCommit={(v) => patchForm({ memCapGb: v })} />
          </Field>
        </div>
      </div>
    </Card>
  )
}

/** Blocks, confirm boxes and notes of a check (shared by Measure and Verify). */
export function CheckIssues({ issues, confirmed, setConfirmed }: { issues: QuantMeasureIssue[]; confirmed: string[]; setConfirmed: (code: string, on: boolean) => void }) {
  return (
    <>
      {issues
        .filter((i) => i.level === 'block')
        .map((i, n) => (
          <p key={`${n}-${i.code}`} className="flex items-start gap-1.5 rounded-lg border border-danger-border bg-danger-bg px-3 py-2 text-[13px] break-words text-danger-text">
            <AlertTriangle size={14} className="mt-0.5 shrink-0" />
            {i.message}
          </p>
        ))}
      {issues
        .filter((i) => i.level === 'confirm')
        .map((i, n) => (
          <div key={`${n}-${i.code}`} className="rounded-lg border border-border bg-panel-2 px-3 py-2">
            <Checkbox checked={confirmed.includes(i.code)} onChange={(on) => setConfirmed(i.code, on)}>
              <span className="min-w-0 break-words">{i.message}</span>
            </Checkbox>
          </div>
        ))}
      {issues
        .filter((i) => i.level === 'info')
        .map((i, n) => (
          <p key={`${n}-${i.code}`} className="flex items-start gap-1.5 text-[13px] break-words text-muted">
            <Info size={14} className="mt-0.5 shrink-0" />
            {i.message}
          </p>
        ))}
    </>
  )
}

/** The other model files a workflow loads, found or missing (shared by Measure and Verify). */
export function ExtraFiles({ files }: { files: Array<{ comfyFolder: string; name: string; found: boolean }> }) {
  return (
    <>
      {files.length > 0 && (
        <div>
          <div className="mb-1 text-xs text-faint">Other model files the workflow loads</div>
          <ul className="space-y-1">
            {files.map((f) => (
              <li key={`${f.comfyFolder}/${f.name}`} className="flex items-start gap-2 text-xs">
                {f.found ? <CheckCircle2 size={14} className="mt-0.5 shrink-0 text-ok" /> : <X size={14} className="mt-0.5 shrink-0 text-danger-text" />}
                <span className="min-w-0 break-all">
                  <span className="text-faint">{f.comfyFolder}/</span>
                  {f.name} <span className={f.found ? 'text-ok-text' : 'text-danger-text'}>{f.found ? 'found' : 'missing'}</span>
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </>
  )
}

/** What the check found, with the boxes that confirm its warnings. */
export function MeasureCheckCard() {
  const check = useMeasure((s) => s.check)
  const checking = useMeasure((s) => s.checking)
  const checkError = useMeasure((s) => s.checkError)
  const confirmed = useMeasure((s) => s.confirmed)
  const setConfirmed = useMeasure((s) => s.setConfirmed)
  const runCheck = useMeasure((s) => s.runCheck)
  const source = useQuant((s) => s.source)
  const workflow = useMeasure((s) => s.workflow)
  const form = useMeasure((s) => s.form)
  const inputsReason = measureInputsReason({ source, workflow, form }, { sources: false })
  return (
    <Card
      title="Check"
      description="Looks at the workflow, the model files it loads, the device and memory before anything is loaded. It runs again when you change something."
      actions={
        <Button size="sm" disabled={checking || inputsReason !== null} onClick={() => void runCheck(true)}>
          <RefreshCw size={14} className={checking ? 'animate-spin' : undefined} />
          Check
        </Button>
      }
    >
      <div className="space-y-3">
        {checking && (
          <p className="inline-flex items-center gap-2 text-[13px] text-muted">
            <Loader2 size={14} className="animate-spin" />
            Checking.
          </p>
        )}
        {!checking && !check && !checkError && <p className="text-[13px] text-muted">{inputsReason ?? 'Not checked yet.'}</p>}
        {checkError && <p className="text-[13px] break-words text-danger-text">{checkError}</p>}
        {check && !checking && (
          <>
            <p className="text-xs text-faint tabular-nums">{runsText(check.runs)}</p>
            <CheckIssues issues={check.issues} confirmed={confirmed} setConfirmed={setConfirmed} />
            {check.workflowWarnings.map((w, i) => (
              <p key={i} className="flex items-start gap-1.5 text-[13px] break-words text-warn-text">
                <AlertTriangle size={14} className="mt-0.5 shrink-0" />
                {w}
              </p>
            ))}
            <ExtraFiles files={check.extraFiles} />
            {confirmCodes(check).length === 0 && check.issues.every((i) => i.level === 'info') && !checking && (
              <p className="inline-flex items-center gap-1.5 text-[13px] text-ok-text">
                <CheckCircle2 size={14} className="text-ok" />
                Nothing blocks the measurement.
              </p>
            )}
          </>
        )}
      </div>
    </Card>
  )
}

function MeasureCurrent({ now }: { now: number }) {
  const job = useMeasure((s) => s.jobs[0])
  const log = useQuant((s) => (job ? (s.logs[job.id] ?? '') : ''))
  const cancel = useMeasure((s) => s.cancel)
  const deleteCaptures = useMeasure((s) => s.deleteCaptures)
  const deleting = useMeasure((s) => (job ? s.deleting.includes(job.id) : false))
  const [confirm, setConfirm] = useState(false)
  if (!job) return null
  const st = MEASURE_JOB_STATUS[job.status]
  const active = measureJobIsActive(job.status)
  const frac = measureFraction(job)
  const summary = measureRequestSummary(job.request)
  const elapsed = (job.finishedAt ?? now) - job.createdAt
  const vast = job.request?.target === 'vast' || !!job.rental
  return (
    <div>
      <div className="rounded-lg border border-border bg-panel-2 p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex min-w-0 flex-wrap items-center gap-x-4 gap-y-1">
            <StatusChip tone={st.tone} label={st.label} busy={st.busy} />
            <span className="font-mono text-xs">measure</span>
            <span className="text-xs text-faint tabular-nums">{formatElapsed(elapsed)}</span>
          </div>
          {active && (
            <div className="flex flex-wrap items-center gap-2">
              <CancelButton onCancel={() => cancel(job.id)} failures={job.rental?.stopFailed} />
              {vast && <span className="text-xs text-muted">{VAST_CANCEL_TEXT}</span>}
            </div>
          )}
        </div>
        <p className="mt-1 truncate text-xs text-muted" title={summary}>
          {summary}
        </p>
        {active && (
          <div className="mt-3">
            <div className="mb-1 flex justify-between text-xs text-muted">
              <span>{measureStageText(job)}</span>
              {frac !== null && <span className="tabular-nums">{runningPercent(frac)}%</span>}
            </div>
            <div
              className="h-1.5 overflow-hidden rounded-full bg-border"
              role="progressbar"
              aria-label="Measurement progress"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={frac === null ? undefined : runningPercent(frac)}
            >
              <div className={cn('h-full bg-accent transition-[width]', frac === null && 'w-1/3 animate-pulse')} style={frac === null ? undefined : { width: `${frac * 100}%` }} />
            </div>
          </div>
        )}
        {vast && <VastRunDetails job={job} active={active} />}
        {job.error && <p className="mt-3 text-[13px] break-words text-danger-text">{job.error}</p>}
        {job.status === 'done' && (
          <div className="mt-3 space-y-2">
            <p className="inline-flex items-center gap-1.5 text-[13px] font-medium text-ok-text">
              <CheckCircle2 size={14} className="text-ok" />
              Report ready
            </p>
            <div className="flex flex-wrap items-center gap-2">
              {job.reportId && (
                <Button
                  size="sm"
                  onClick={() => {
                    useQuant.getState().setSection('mixes')
                    void useMix.getState().loadReports().then(() => useMix.getState().selectReport(job.reportId))
                  }}
                >
                  Open in Mixes
                </Button>
              )}
              {job.captureBytes !== null && job.captureBytes > 0 && (
                <>
                  <span className="text-xs text-faint tabular-nums">Captures: {formatBytes(job.captureBytes)}</span>
                  <Button size="sm" variant="ghost" disabled={deleting} onClick={() => setConfirm(true)}>
                    <Trash2 size={14} />
                    Delete captures
                  </Button>
                </>
              )}
              {job.captureBytes === 0 && <span className="text-xs text-faint">No captures kept.</span>}
            </div>
          </div>
        )}
      </div>
      <div className="mt-4">
        <QuantLog text={log} />
      </div>
      <Dialog
        open={confirm}
        onOpenChange={setConfirm}
        title="Delete the captures?"
        footer={
          <>
            <Button onClick={() => setConfirm(false)}>Keep them</Button>
            <Button
              variant="danger"
              onClick={() => {
                setConfirm(false)
                void deleteCaptures(job.id)
              }}
            >
              <Trash2 size={14} />
              Delete captures
            </Button>
          </>
        }
      >
        <p className="text-[13px] text-muted">
          The recorded layer inputs ({formatBytes(job.captureBytes)}) are removed from the run folder. The report stays; you can still build mixes from it. To measure again you
          need a new calibration.
        </p>
      </Dialog>
    </div>
  )
}

/** The current or last measurement with its progress and log, and the earlier ones of this session. */
export function MeasureRunCard() {
  const jobs = useMeasure((s) => s.jobs)
  const now = useNow(jobs.some((j) => measureJobIsActive(j.status)))
  const earlier = jobs.slice(1)
  return (
    <>
      <Card title="Measure run" description="The newest measurement of this session. Every measurement is also listed on the History page.">
        {jobs[0] ? <MeasureCurrent now={now} /> : <p className="text-[13px] text-muted">No measurement yet.</p>}
      </Card>
      {earlier.length > 0 && (
        <Card title="Earlier measurements of this session">
          <ul className="space-y-3">
            {earlier.map((j) => {
              const st = MEASURE_JOB_STATUS[j.status]
              return (
                <li key={j.id} className="rounded-lg border border-border bg-panel-2 p-4">
                  <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
                    <StatusChip tone={st.tone} label={st.label} busy={st.busy} />
                    <span className="text-xs text-faint tabular-nums">{formatElapsed((j.finishedAt ?? now) - j.createdAt)}</span>
                  </div>
                  <p className="mt-1 truncate text-xs text-muted">{measureRequestSummary(j.request)}</p>
                  {(j.request?.target === 'vast' || j.rental) && <VastRunDetails job={j} active={measureJobIsActive(j.status)} />}
                  {j.error && <p className="mt-2 text-[13px] break-words text-danger-text">{j.error}</p>}
                </li>
              )
            })}
          </ul>
        </Card>
      )}
    </>
  )
}

/** Loads the GPU list once and keeps the check in step with the source card. */
export function useMeasureSection(): void {
  const source = useQuant((s) => s.source)
  useEffect(() => {
    const m = useMeasure.getState()
    if (m.gpus.length === 0 && !m.gpusLoading) void m.loadGpus()
  }, [])
  useEffect(() => {
    useMeasure.getState().scheduleCheck()
  }, [source])
}

