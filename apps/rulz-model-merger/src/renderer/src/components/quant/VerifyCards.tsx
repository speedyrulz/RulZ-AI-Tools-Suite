import { AlertTriangle, CheckCircle2, Images, Loader2, Plus, RefreshCw, Square, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { MEASURE_MAX_PROMPTS } from '@shared/quant'
import { cn } from '../../lib/format'
import { formatElapsed } from '../../lib/merge'
import { formatBytes } from '../../lib/quant'
import {
  VERIFY_JOB_STATUS,
  VERIFY_STEPS_MAX,
  verifyFraction,
  verifyJobIsActive,
  verifyNumbersError,
  verifyPromptsError,
  verifyRequestSummary,
  verifySeedsError,
  verifyStageText,
  seedsText
} from '../../lib/quantVerify'
import { useQuant } from '../../stores/quant'
import { useResults } from '../../stores/results'
import { useVerify } from '../../stores/quantVerify'
import { useApp } from '../../stores/app'
import { Button, Card, DebouncedInput, Dialog, Field, NumberInput, StatusChip, Switch } from '../ui'
import { CheckIssues, DeviceCardView, ExtraFiles, PROMPT_AREA, WorkflowCardView } from './MeasureCards'
import { QuantLog, useNow } from './RunCard'
import { VerifySummaryTable } from './VerifySummary'

const SELECT_CLASS =
  'h-9 w-full rounded-lg border border-border bg-panel px-3 text-[13px] focus:border-accent focus:outline-none disabled:cursor-not-allowed disabled:opacity-45'

/** The quantized file to check, with what the app knows about it (its original and its format). */
export function VerifyTargetCard() {
  const targets = useVerify((s) => s.targets)
  const loading = useVerify((s) => s.targetsLoading)
  const error = useVerify((s) => s.targetsError)
  const target = useVerify((s) => s.target)
  const check = useVerify((s) => s.check)
  const setTarget = useVerify((s) => s.setTarget)
  const loadTargets = useVerify((s) => s.loadTargets)
  const options = target && !targets.includes(target) ? [target, ...targets] : targets
  return (
    <Card
      title="Quantized file"
      description="A file this app built. It is rendered next to its original with your workflow and compared image by image."
      actions={
        <Button size="sm" disabled={loading} onClick={() => void loadTargets()}>
          <RefreshCw size={14} className={loading ? 'animate-spin' : undefined} />
          Refresh
        </Button>
      }
    >
      <div className="space-y-3">
        <Field label="File">
          <select aria-label="Quantized file to verify" className={SELECT_CLASS} value={target ?? ''} onChange={(e) => setTarget(e.target.value || null)}>
            <option value="">{loading ? 'Reading the folder' : options.length === 0 ? 'No quantized files found' : 'Pick a file'}</option>
            {options.map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>
        </Field>
        {error && <p className="text-[13px] break-words text-danger-text">{error}</p>}
        {!loading && !error && options.length === 0 && <p className="text-xs text-faint">Build a file on the Quick or Mixes section first. Only files made by this app can be verified.</p>}
        {target && check && (
          <dl className="grid gap-x-6 gap-y-1 text-[13px] sm:grid-cols-2">
            <div>
              <dt className="inline text-faint">Format </dt>
              <dd className="inline font-mono text-xs">{check.targetLabel ?? 'unknown'}</dd>
            </div>
            <div className="min-w-0">
              <dt className="inline text-faint">Original </dt>
              <dd className="inline font-mono text-xs break-all">{check.source ?? 'unknown'}</dd>
            </div>
          </dl>
        )}
      </div>
    </Card>
  )
}

/** The workflow card of Verify (the same picker and warnings as Measure). */
export function VerifyWorkflowCard() {
  const workflow = useVerify((s) => s.workflow)
  const loading = useVerify((s) => s.loadingWorkflow)
  const choose = useVerify((s) => s.chooseWorkflow)
  return (
    <WorkflowCardView
      workflow={workflow}
      loading={loading}
      choose={() => void choose()}
      description="Your own ComfyUI workflow renders the images. The original, the quantized file and the all-int8 reference each replace its model loader in turn."
    />
  )
}

/** Prompts, seeds, steps and the reference switch. */
export function VerifySettingsCard() {
  const form = useVerify((s) => s.form)
  const patchForm = useVerify((s) => s.patchForm)
  const setPrompt = useVerify((s) => s.setPrompt)
  const addPrompt = useVerify((s) => s.addPrompt)
  const removePrompt = useVerify((s) => s.removePrompt)
  const pe = verifyPromptsError(form.prompts)
  const se = verifySeedsError(form.seedsText)
  const ne = verifyNumbersError(form)
  return (
    <Card title="Images" description="Each seed is rendered once with each model. The quantized file is scored against the original's image for the same seed.">
      <div className="space-y-5">
        <Field label="Prompts" hint={`1 to ${MEASURE_MAX_PROMPTS} prompts. Seed 1 uses prompt 1, seed 2 prompt 2, and so on; with fewer prompts than seeds they repeat.`}>
          <div className="space-y-2">
            {form.prompts.map((p, i) => (
              <div key={i} className="flex items-start gap-2">
                <textarea aria-label={`Prompt ${i + 1}`} className={PROMPT_AREA} placeholder={`Prompt ${i + 1}`} value={p} onChange={(e) => setPrompt(i, e.target.value)} />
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
        {pe && <p className="text-[13px] text-danger-text">{pe}</p>}
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div>
            <Field label="Seeds" hint="1 to 8 whole numbers, separated by commas.">
              <DebouncedInput aria-label="Seeds" className="tabular-nums" value={form.seedsText} delay={250} onCommit={(t) => patchForm({ seedsText: t })} />
            </Field>
            {se && <p className="mt-1.5 text-[13px] text-danger-text">{se}</p>}
          </div>
          <Field label="Steps" hint={`Sampler steps per image, 1 to ${VERIFY_STEPS_MAX}.`}>
            <NumberInput ariaLabel="Steps" value={form.steps} min={1} max={VERIFY_STEPS_MAX} step={1} onCommit={(v) => patchForm({ steps: Math.round(v) })} />
          </Field>
        </div>
        {ne && <p className="text-[13px] text-danger-text">{ne}</p>}
        <div className="flex items-start gap-3">
          <Switch id="verify-reference" label="Also render an all-int8 reference" checked={form.referenceInt8} onCheckedChange={(v) => patchForm({ referenceInt8: v })} />
          <label htmlFor="verify-reference" className="text-[13px]">
            <span className="font-medium">Also render an all-int8 reference</span>
            <span className="block text-xs text-faint">Builds an all-int8 copy in the run folder, about half the original&apos;s size, to compare against.</span>
          </label>
        </div>
      </div>
    </Card>
  )
}

/** Device and memory limits of Verify. */
export function VerifyDeviceCard() {
  const form = useVerify((s) => s.form)
  const gpus = useVerify((s) => s.gpus)
  const loading = useVerify((s) => s.gpusLoading)
  const error = useVerify((s) => s.gpusError)
  const patchForm = useVerify((s) => s.patchForm)
  const loadGpus = useVerify((s) => s.loadGpus)
  return (
    <DeviceCardView
      form={form}
      gpus={gpus}
      loading={loading}
      error={error}
      patchForm={patchForm}
      loadGpus={() => void loadGpus()}
      description="Where the images are rendered. A GPU is much faster and is the only way to get step times and VRAM."
      pickHint="Pick a device. Nothing uses a GPU until you press Verify."
    />
  )
}

/** What the check found, with the boxes that confirm its warnings. */
export function VerifyCheckCard() {
  const check = useVerify((s) => s.check)
  const checking = useVerify((s) => s.checking)
  const checkError = useVerify((s) => s.checkError)
  const confirmed = useVerify((s) => s.confirmed)
  const setConfirmed = useVerify((s) => s.setConfirmed)
  const runCheck = useVerify((s) => s.runCheck)
  const inputsReason = useVerify((s) => {
    void s.target
    void s.workflow
    void s.form
    return s.inputsReason()
  })
  return (
    <Card
      title="Check"
      description="Looks at the file's record, its original, the workflow, the model files it loads, the device and memory before anything is loaded. It runs again when you change something."
      actions={
        <Button size="sm" disabled={checking || inputsReason !== null} onClick={() => void runCheck()}>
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
            <p className="text-xs text-faint tabular-nums">{`${check.images} image${check.images === 1 ? '' : 's'} will be rendered`}</p>
            <CheckIssues issues={check.issues} confirmed={confirmed} setConfirmed={setConfirmed} />
            {check.workflowWarnings.map((w, i) => (
              <p key={i} className="flex items-start gap-1.5 text-[13px] break-words text-warn-text">
                <AlertTriangle size={14} className="mt-0.5 shrink-0" />
                {w}
              </p>
            ))}
            <ExtraFiles files={check.extraFiles} />
            {check.issues.every((i) => i.level === 'info') && (
              <p className="inline-flex items-center gap-1.5 text-[13px] text-ok">
                <CheckCircle2 size={14} />
                Nothing blocks the verification.
              </p>
            )}
          </>
        )}
      </div>
    </Card>
  )
}

function VerifyCurrent({ now }: { now: number }) {
  const job = useVerify((s) => s.jobs[0])
  const log = useQuant((s) => (job ? (s.logs[job.id] ?? '') : ''))
  const cancel = useVerify((s) => s.cancel)
  const deleteReference = useVerify((s) => s.deleteReference)
  const deleting = useVerify((s) => (job ? s.deleting.includes(job.id) : false))
  const [confirm, setConfirm] = useState(false)
  if (!job) return null
  const st = VERIFY_JOB_STATUS[job.status]
  const active = verifyJobIsActive(job.status)
  const frac = verifyFraction(job)
  const summary = verifyRequestSummary(job.request)
  const elapsed = (job.finishedAt ?? now) - job.createdAt
  return (
    <div>
      <div className="rounded-lg border border-border bg-panel-2 p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex min-w-0 flex-wrap items-center gap-x-4 gap-y-1">
            <StatusChip tone={st.tone} label={st.label} busy={st.busy} />
            <span className="font-mono text-xs">verify</span>
            <span className="text-xs text-faint tabular-nums">{formatElapsed(elapsed)}</span>
          </div>
          {active && (
            <Button size="sm" variant="danger" onClick={() => void cancel(job.id)}>
              <Square size={12} />
              Cancel
            </Button>
          )}
        </div>
        <p className="mt-1 truncate text-xs text-muted" title={summary}>
          {summary}
        </p>
        {active && (
          <div className="mt-3">
            <div className="mb-1 flex justify-between text-xs text-muted">
              <span>{verifyStageText(job)}</span>
              {frac !== null && <span className="tabular-nums">{Math.round(frac * 100)}%</span>}
            </div>
            <div
              className="h-1.5 overflow-hidden rounded-full bg-border"
              role="progressbar"
              aria-label="Verification progress"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={frac === null ? undefined : Math.round(frac * 100)}
            >
              <div className={cn('h-full bg-accent transition-[width]', frac === null && 'w-1/3 animate-pulse')} style={frac === null ? undefined : { width: `${frac * 100}%` }} />
            </div>
          </div>
        )}
        {job.error && <p className="mt-3 text-[13px] break-words text-danger-text">{job.error}</p>}
        {job.status === 'done' && job.result && (
          <div className="mt-3 space-y-3">
            <p className="inline-flex items-center gap-1.5 text-[13px] font-medium text-ok">
              <CheckCircle2 size={14} />
              Verified, {seedsText(job.result.samples.length)}
            </p>
            <VerifySummaryTable result={job.result} />
            <div className="flex flex-wrap items-center gap-2">
              <Button
                size="sm"
                variant="primary"
                onClick={() => {
                  useResults.getState().showVerification(job.id)
                  useApp.getState().setPage('results')
                }}
              >
                <Images size={14} />
                Open in Results
              </Button>
              {job.referenceBytes !== null && job.referenceBytes > 0 && (
                <>
                  <span className="text-xs text-faint tabular-nums">Reference file: {formatBytes(job.referenceBytes)}</span>
                  <Button size="sm" variant="ghost" disabled={deleting} onClick={() => setConfirm(true)}>
                    <Trash2 size={14} />
                    Delete reference file
                  </Button>
                </>
              )}
              {job.referenceBytes === 0 && <span className="text-xs text-faint">No reference file kept.</span>}
            </div>
          </div>
        )}
      </div>
      <div className="mt-4">
        <QuantLog text={log} label="Verify log" />
      </div>
      <Dialog
        open={confirm}
        onOpenChange={setConfirm}
        title="Delete the reference file?"
        footer={
          <>
            <Button onClick={() => setConfirm(false)}>Keep it</Button>
            <Button
              variant="danger"
              onClick={() => {
                setConfirm(false)
                void deleteReference(job.id)
              }}
            >
              <Trash2 size={14} />
              Delete reference file
            </Button>
          </>
        }
      >
        <p className="text-[13px] text-muted">
          The all-int8 copy ({formatBytes(job.referenceBytes)}) is removed from the run folder. The images and numbers of this verification stay. Your original and the
          quantized file are not touched.
        </p>
      </Dialog>
    </div>
  )
}

/** The current or last verification with its progress and log, and the earlier ones of this session. */
export function VerifyRunCard() {
  const jobs = useVerify((s) => s.jobs)
  const now = useNow(jobs.some((j) => verifyJobIsActive(j.status)))
  // Stored verifications of earlier sessions are on the Results page; this card lists this session's runs.
  const earlier = jobs.slice(1)
  return (
    <>
      <Card title="Verify run" description="The newest verification. Every verification is also listed on the History page and on the Results page.">
        {jobs[0] ? <VerifyCurrent now={now} /> : <p className="text-[13px] text-muted">No verification yet.</p>}
      </Card>
      {earlier.length > 0 && (
        <Card title="Earlier verifications">
          <ul className="space-y-3">
            {earlier.map((j) => {
              const st = VERIFY_JOB_STATUS[j.status]
              return (
                <li key={j.id} className="rounded-lg border border-border bg-panel-2 p-4">
                  <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
                    <StatusChip tone={st.tone} label={st.label} busy={st.busy} />
                    <span className="text-xs text-faint tabular-nums">{formatElapsed((j.finishedAt ?? now) - j.createdAt)}</span>
                  </div>
                  <p className="mt-1 truncate text-xs text-muted">{verifyRequestSummary(j.request)}</p>
                  {j.error && <p className="mt-2 text-[13px] break-words text-danger-text">{j.error}</p>}
                  {j.status === 'done' && j.result && (
                    <div className="mt-2 flex items-center gap-2">
                      <Button
                        size="sm"
                        onClick={() => {
                          useResults.getState().showVerification(j.id)
                          useApp.getState().setPage('results')
                        }}
                      >
                        <Images size={14} />
                        Open in Results
                      </Button>
                    </div>
                  )}
                </li>
              )
            })}
          </ul>
        </Card>
      )}
    </>
  )
}

/** Loads the file and GPU lists once and keeps the check in step with the form. */
export function useVerifySection(): void {
  useEffect(() => {
    const v = useVerify.getState()
    void v.loadTargets()
    if (v.gpus.length === 0 && !v.gpusLoading) void v.loadGpus()
    v.scheduleCheck()
  }, [])
}
