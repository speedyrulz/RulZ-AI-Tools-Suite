import { AlertTriangle, CheckCircle2, Loader2, Plus, RefreshCw, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { QuantMeasureJob, QuantRemoteBuildTarget, QuantVastOptions } from '@shared/quant'
import { formatBytes } from '../../lib/quant'
import { buildMeasureRequest, checkKey } from '../../lib/quantMeasure'
import {
  UPLOAD_WARN_BYTES,
  bucketUploadError,
  capConfirmLabel,
  defaultSizeTag,
  formatHours,
  formatUsd,
  VAST_OFF_TEXT,
  remoteSourceError,
  rentalEndNotice,
  spendSoFarText,
  uploadStatus,
  currentOfferError
} from '../../lib/quantVast'
import { useKeys } from '../../stores/keys'
import { useMeasure } from '../../stores/quantMeasure'
import { useQuant } from '../../stores/quant'
import { IgnoreMachineButton } from './IgnoreMachineButton'
import { Badge, Button, Card, Checkbox, DebouncedInput, Field, Input, NumberInput, Segmented, StatusChip, Switch } from '../ui'

function patchVast(patch: Partial<QuantVastOptions>): void {
  const vast = useMeasure.getState().form.vast
  useMeasure.getState().patchForm({ vast: { ...vast, ...patch } })
}

/** This PC or a rented vast.ai GPU. */
export function WhereCard() {
  const target = useMeasure((s) => s.form.target)
  const patchForm = useMeasure((s) => s.patchForm)
  const loadKeys = useKeys((s) => s.load)
  useEffect(() => {
    void loadKeys()
  }, [loadKeys])
  return (
    <Card
      title="Where"
      description={
        target === 'vast'
          ? 'Rents a GPU on vast.ai, runs the measurement there, and destroys the machine when the run ends. Traffic is billed apart from the spend cap.'
          : 'The measurement runs on this PC.'
      }
    >
      <div className="space-y-2">
        <Segmented
          label="Where"
          value={target}
          // Rentals are off on Windows: the choice is shown, not selectable.
          onChange={(v) => patchForm({ target: v })}
          options={[
            { value: 'local', label: 'This PC' },
            { value: 'vast', label: 'Rented GPU (vast.ai)', disabled: true, title: VAST_OFF_TEXT }
          ]}
        />
        <p className="text-xs text-faint">{VAST_OFF_TEXT}</p>
      </div>
    </Card>
  )
}

function SourceChoice() {
  const form = useMeasure((s) => s.form)
  const patchForm = useMeasure((s) => s.patchForm)
  const source = useQuant((s) => s.source)
  const check = useMeasure((s) => s.check)
  const bytes = check?.uploadBytes
  const remoteErr = form.remoteSource.trim() ? remoteSourceError(form.remoteSource) : null
  return (
    <div className="space-y-3">
      <div className="text-[13px] font-medium">Model source</div>
      <Segmented
        label="Model source"
        value={form.sourceMode}
        onChange={(v) => patchForm({ sourceMode: v })}
        options={[
          { value: 'local', label: 'This file' },
          { value: 'remote', label: 'Remote source' }
        ]}
      />
      {form.sourceMode === 'local' ? (
        <div className="space-y-1 text-[13px] text-muted">
          {source ? <p className="break-all text-text">{source} will be uploaded.</p> : <p>Pick a source file above. It will be uploaded.</p>}
          <p className="tabular-nums">
            {typeof bytes === 'number' ? `Upload size ${formatBytes(bytes)}.` : 'The upload size appears after the check.'}
            {typeof bytes === 'number' && bytes >= UPLOAD_WARN_BYTES ? ' Over 2 GiB. The upload can take a while.' : ''} Traffic is billed apart from the spend cap.
          </p>
        </div>
      ) : (
        <Field
          label="Remote source"
          hint="hf:owner/repo/path, hf:owner/repo@rev/path, hf-bucket:owner/bucket/path, civitai:12345, or a https://civitai.com model link with a model version id."
        >
          <DebouncedInput
            aria-label="Remote source"
            mono
            value={form.remoteSource}
            placeholder="hf:owner/repo/model.safetensors"
            onCommit={(v) => patchForm({ remoteSource: v })}
          />
          {remoteErr && <p className="text-[13px] text-danger-text">{remoteErr}</p>}
        </Field>
      )}
    </div>
  )
}

function ExtraFilesChoice() {
  const form = useMeasure((s) => s.form)
  const patchForm = useMeasure((s) => s.patchForm)
  const files = useMeasure((s) => s.extraFiles)
  const checking = useMeasure((s) => s.checking)
  if (files.length === 0) {
    return (
      <p className="text-[13px] text-muted">
        {checking
          ? 'Looking for the files the workflow loads...'
          : 'No other model files to upload. The check lists them when the workflow loads any.'}
      </p>
    )
  }
  return (
    <div className="space-y-3">
      <div className="text-[13px] font-medium">Other files</div>
      <ul className="space-y-4">
        {files.map((f) => {
          const key = `${f.comfyFolder}/${f.name}`
          const mode = form.extraMode[key] ?? 'local'
          const text = form.extraRemote[key] ?? ''
          const err = mode === 'remote' && text.trim() ? remoteSourceError(text) : null
          return (
            <li key={key} className="space-y-2">
              <p className="flex items-start gap-2 text-[13px] break-all">
                {f.found ? <CheckCircle2 size={14} className="mt-0.5 shrink-0 text-ok" /> : <X size={14} className="mt-0.5 shrink-0 text-danger-text" />}
                <span>
                  <span className="text-faint">{f.comfyFolder}/</span>
                  {f.name}
                </span>
              </p>
              <Segmented
                label={`Source for ${key}`}
                value={mode}
                onChange={(v) => patchForm({ extraMode: { ...useMeasure.getState().form.extraMode, [key]: v } })}
                options={[
                  { value: 'local', label: 'Upload my copy' },
                  { value: 'remote', label: 'Remote source' }
                ]}
              />
              {mode === 'remote' && (
                <Field label={`Remote source for ${f.name}`} hint="Same forms as the model source.">
                  <DebouncedInput
                    aria-label={`Remote source for ${key}`}
                    mono
                    value={text}
                    placeholder="hf:owner/repo/file.safetensors"
                    onCommit={(v) => patchForm({ extraRemote: { ...useMeasure.getState().form.extraRemote, [key]: v } })}
                  />
                  {err && <p className="text-[13px] text-danger-text">{err}</p>}
                </Field>
              )}
            </li>
          )
        })}
      </ul>
    </div>
  )
}

function GpuNames() {
  const names = useMeasure((s) => s.form.vast.gpuNames)
  const [draft, setDraft] = useState('')
  const add = (): void => {
    const name = draft.trim()
    if (!name) return
    if (names.some((n) => n.toLowerCase() === name.toLowerCase())) return
    patchVast({ gpuNames: [...names, name] })
    setDraft('')
  }
  return (
    <Field label="GPUs" hint="Names as vast.ai lists them, for example RTX 5090.">
      <div className="mb-2 flex flex-wrap gap-2">
        {names.map((name, i) => (
          <span key={`${name}-${i}`} className="inline-flex h-7 items-center gap-1 rounded-full border border-border bg-panel-2 pr-1 pl-2.5 text-xs">
            {name}
            <button
              type="button"
              aria-label={`Remove ${name}`}
              className="rounded-full p-0.5 text-muted hover:bg-hover hover:text-text"
              onClick={() => patchVast({ gpuNames: names.filter((_, k) => k !== i) })}
            >
              <X size={14} />
            </button>
          </span>
        ))}
        {names.length === 0 && <span className="text-xs text-faint">Add at least one GPU name.</span>}
      </div>
      <div className="flex gap-2">
        <Input
          aria-label="GPU name"
          value={draft}
          placeholder="RTX 4090"
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') add()
          }}
        />
        <Button size="sm" onClick={add} disabled={draft.trim() === ''}>
          <Plus size={14} />
          Add
        </Button>
      </div>
    </Field>
  )
}

function BuildEditor() {
  const form = useMeasure((s) => s.form)
  const patchForm = useMeasure((s) => s.patchForm)
  const targets = form.buildTargets
  const setTargets = (next: QuantRemoteBuildTarget[]): void => patchForm({ buildTargets: next })
  const has = (format: 'int8_convrot' | 'nvfp4'): boolean => targets.some((t) => t.kind === 'all' && t.format === format)
  const bucketErr = form.buildUpload.trim() ? bucketUploadError(form.buildUpload) : null
  return (
    <div className="space-y-3">
      <div className="flex items-center gap-3">
        <Switch
          checked={form.buildOn}
          label="Build on the rental"
          onCheckedChange={(on) => {
            if (on) patchForm({ buildOn: true, vast: { ...useMeasure.getState().form.vast, sendTokens: true } })
            else patchForm({ buildOn: false })
          }}
        />
        <span className="text-[13px] font-medium">Build on the rental</span>
      </div>
      <p className="text-[13px] text-muted">Only all-format and size-target mixes can be built on a rental (no pins or error budget); built files go to the bucket and are not copied back.</p>
      {form.buildOn && (
        <div className="space-y-3">
          <div className="flex flex-wrap gap-2">
            <Button size="sm" disabled={has('int8_convrot') || targets.length >= 8} onClick={() => setTargets([...targets, { kind: 'all', format: 'int8_convrot' }])}>
              All int8
            </Button>
            <Button size="sm" disabled={has('nvfp4') || targets.length >= 8} onClick={() => setTargets([...targets, { kind: 'all', format: 'nvfp4' }])}>
              All nvfp4
            </Button>
            <Button
              size="sm"
              disabled={targets.length >= 8}
              onClick={() => setTargets([...targets, { kind: 'vram_target', targetGb: 8, speedWeight: 0.25, tag: '' }])}
            >
              Size target
            </Button>
          </div>
          {targets.length === 0 && <p className="text-[13px] text-muted">Add a build target, or turn the build off.</p>}
          <ul className="space-y-3">
            {targets.map((t, i) => (
              <li key={i} className="rounded-lg border border-border bg-panel-2 p-3">
                <div className="mb-2 flex items-center justify-between gap-2">
                  <span className="text-[13px] font-medium">{t.kind === 'all' ? (t.format === 'int8_convrot' ? 'All int8' : 'All nvfp4') : 'Size target'}</span>
                  <Button size="sm" variant="ghost" onClick={() => setTargets(targets.filter((_, k) => k !== i))}>
                    <X size={14} />
                    Remove
                  </Button>
                </div>
                {t.kind === 'vram_target' && (
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                    <Field label="Size (GB)">
                      <NumberInput
                        ariaLabel="Size target in GB"
                        value={t.targetGb}
                        min={0.1}
                        max={500}
                        step={0.1}
                        onCommit={(n) => {
                          const next = useMeasure.getState().form.buildTargets.slice()
                          const cur = next[i]
                          if (cur?.kind === 'vram_target') next[i] = { ...cur, targetGb: n }
                          setTargets(next)
                        }}
                      />
                    </Field>
                    <Field label="Speed weight" hint="0 ignores speed. 1 favours it.">
                      <NumberInput
                        ariaLabel="Speed weight"
                        value={t.speedWeight}
                        min={0}
                        max={1}
                        step={0.05}
                        onCommit={(n) => {
                          const next = useMeasure.getState().form.buildTargets.slice()
                          const cur = next[i]
                          if (cur?.kind === 'vram_target') next[i] = { ...cur, speedWeight: n }
                          setTargets(next)
                        }}
                      />
                    </Field>
                    <Field label="Tag" hint={`Empty uses ${defaultSizeTag(t.targetGb)}. Letters, digits, ".", "_" and "-".`}>
                      <DebouncedInput
                        aria-label="Size target tag"
                        value={t.tag}
                        placeholder={defaultSizeTag(t.targetGb)}
                        onCommit={(v) => {
                          const next = useMeasure.getState().form.buildTargets.slice()
                          const cur = next[i]
                          if (cur?.kind === 'vram_target') next[i] = { ...cur, tag: v.trim() }
                          setTargets(next)
                        }}
                      />
                    </Field>
                  </div>
                )}
              </li>
            ))}
          </ul>
          <Field label="Bucket" hint="hf-bucket:owner/bucket or hf-bucket:owner/bucket/prefix. Required when a build is set.">
            <DebouncedInput aria-label="Bucket" mono value={form.buildUpload} placeholder="hf-bucket:owner/bucket" onCommit={(v) => patchForm({ buildUpload: v })} />
            {bucketErr && <p className="text-[13px] text-danger-text">{bucketErr}</p>}
          </Field>
        </div>
      )}
    </div>
  )
}

function PriceBlock() {
  const form = useMeasure((s) => s.form)
  const source = useQuant((s) => s.source)
  const offer = useMeasure((s) => s.offer)
  const offerKey = useMeasure((s) => s.offerKey)
  const offerBusy = useMeasure((s) => s.offerBusy)
  const storedOfferError = useMeasure((s) => s.offerError)
  const offerErrorKey = useMeasure((s) => s.offerErrorKey)
  const confirmedCapUsd = useMeasure((s) => s.confirmedCapUsd)
  const confirmedFor = useMeasure((s) => s.confirmedFor)
  const inputsReason = useMeasure((s) => s.inputsReason())
  const checkPrice = useMeasure((s) => s.checkPrice)
  const setCapTick = useMeasure((s) => s.setCapTick)
  const currentKey = checkKey(buildMeasureRequest(source, form))
  const showOffer = offer !== null && !offerBusy && currentKey !== '' && offerKey === currentKey
  const offerError = currentOfferError(storedOfferError, offerErrorKey, currentKey)
  const cap = form.vast.maxTotalUsd
  const sendTokens = form.vast.sendTokens || form.buildOn
  return (
    <div className="space-y-3 border-t border-border pt-4">
      <div className="flex flex-wrap items-center gap-3">
        <Button size="sm" disabled={offerBusy || inputsReason !== null} onClick={() => void checkPrice()}>
          {offerBusy ? <Loader2 size={14} className="animate-spin" /> : <RefreshCw size={14} />}
          Check price
        </Button>
        {inputsReason && <span className="text-xs text-faint">{inputsReason}</span>}
      </div>
      {offerBusy && (
        <p className="inline-flex items-center gap-2 text-[13px] text-muted">
          <Loader2 size={14} className="animate-spin" />
          Checking the price.
        </p>
      )}
      {offerError && !offerBusy && <p className="text-[13px] break-words text-danger-text">{offerError}</p>}
      {showOffer && offer && (
        <div className="space-y-2 rounded-lg border border-border bg-panel-2 p-3">
          <div className="flex flex-wrap gap-2">
            <Badge>{offer.gpuName}</Badge>
            <Badge>
              <span className="tabular-nums">${formatUsd(offer.dph)} per hour</span>
            </Badge>
          </div>
          <p className="text-[13px] tabular-nums text-body">
            About {formatHours(offer.estimateHours)} hours, about ${formatUsd(offer.estimateUsd)}. Cap ${formatUsd(offer.capUsd)}.
          </p>
          <p className="text-xs text-faint">The real run searches again. The cap is what stops it. Traffic is billed apart.</p>
          {offer.machineListError && <p className="text-xs break-words text-danger-text">{offer.machineListError}. This price ignores your favorite and ignored machines.</p>}
          {offer.machineId ? <IgnoreMachineButton machineId={offer.machineId} gpu={offer.gpuName} dph={offer.dph} /> : null}
        </div>
      )}
      {!showOffer && !offerBusy && !offerError && <p className="text-[13px] text-muted">Check the price for these options. Nothing is rented yet.</p>}
      <Checkbox checked={currentKey !== '' && confirmedFor === currentKey && confirmedCapUsd === cap} onChange={setCapTick}>
        <span>{capConfirmLabel(cap, sendTokens)}</span>
      </Checkbox>
    </div>
  )
}

/** Rental options, the optional build, and the price check. Shown only for a vast.ai measurement. */
export function RentalCard() {
  const form = useMeasure((s) => s.form)
  const patchForm = useMeasure((s) => s.patchForm)
  useEffect(() => {
    if (form.buildOn && !form.vast.sendTokens) patchVast({ sendTokens: true })
  }, [form.buildOn, form.vast.sendTokens])
  return (
    <Card title="Rental" description="The cap is the binding limit. The machine that is actually rented can differ from the price check, because the search runs again.">
      <p className="mb-3 text-[13px] text-warn-text">{VAST_OFF_TEXT}</p>
      {/* Every control in it is off while rentals are not available on Windows. */}
      <fieldset disabled aria-label="Rental options" className="min-w-0 space-y-5 border-0 p-0 opacity-60">
        <SourceChoice />
        <ExtraFilesChoice />
        <div className="space-y-4 border-t border-border pt-4">
          <GpuNames />
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <Field label="Max $ per hour">
              <NumberInput ariaLabel="Max dollars per hour" value={form.vast.maxDph} min={0.01} max={1000} step={0.01} onCommit={(n) => patchVast({ maxDph: n })} />
            </Field>
            <Field label="Spend cap (USD)" hint="Required. The run stops and the machine is destroyed at this.">
              <NumberInput ariaLabel="Spend cap in USD" value={form.vast.maxTotalUsd} min={0.01} max={10000} step={0.01} onCommit={(n) => patchVast({ maxTotalUsd: n })} />
            </Field>
            <Field label="Time cap (hours)" hint="Required.">
              <NumberInput ariaLabel="Time cap in hours" value={form.vast.maxHours} min={0.1} max={168} step={0.1} onCommit={(n) => patchVast({ maxHours: n })} />
            </Field>
            <Field label="Min VRAM (GB)">
              <NumberInput ariaLabel="Minimum VRAM in GB" value={form.vast.minVramGb} min={1} max={256} step={1} onCommit={(n) => patchVast({ minVramGb: n })} />
            </Field>
            <Field label="Min RAM (GB)">
              <NumberInput ariaLabel="Minimum RAM in GB" value={form.vast.minRamGb} min={1} max={1024} step={1} onCommit={(n) => patchVast({ minRamGb: n })} />
            </Field>
            <Field label="Disk (GB)">
              <NumberInput ariaLabel="Disk in GB" value={form.vast.diskGb} min={10} max={4096} step={1} onCommit={(n) => patchVast({ diskGb: n })} />
            </Field>
          </div>
          <Field label="Excluded countries" hint="Two-letter codes. CN is excluded by default, because Hugging Face is blocked there. Empty means no country is excluded.">
            <DebouncedInput
              aria-label="Excluded countries"
              value={form.countriesText}
              placeholder="CN"
              onCommit={(t) => {
                const parts = t.split(/[\s,;]+/).filter(Boolean)
                const ok = parts.every((p) => /^[A-Za-z]{2}$/.test(p))
                const text = ok ? parts.map((p) => p.toUpperCase()).join(', ') : t
                const vast = useMeasure.getState().form.vast
                patchForm({ countriesText: text, ...(ok ? { vast: { ...vast, excludeCountries: parts.map((p) => p.toUpperCase()) } } : {}) })
              }}
            />
          </Field>
          <div className="space-y-1.5">
            <div className="flex items-center gap-3">
              <Switch checked={form.vast.sendTokens || form.buildOn} disabled={form.buildOn} label="Send tokens" onCheckedChange={(on) => patchVast({ sendTokens: on })} />
              <span className="text-[13px]">Send Hugging Face and Civitai tokens</span>
            </div>
            <p className="text-xs text-faint">
              {form.buildOn
                ? 'Sending tokens stays on while a build is set, because the upload needs the Hugging Face token on the rented machine.'
                : 'Off keeps those tokens on this PC. Turn it on for a private or Civitai file. A bucket-scoped Hugging Face token is safer.'}
            </p>
          </div>
        </div>
        <div className="border-t border-border pt-4">
          <BuildEditor />
        </div>
        <PriceBlock />
      </fieldset>
    </Card>
  )
}

/** Instance, spend, destroy and uploads for one vast measure job. */
export function VastRunDetails({ job, active }: { job: QuantMeasureJob; active: boolean }) {
  const checking = useMeasure((s) => s.checkingRental.includes(job.id))
  const checkRental = useMeasure((s) => s.checkRental)
  const rental = job.rental
  if (job.request?.target !== 'vast' && !rental) return null
  const notice = rentalEndNotice(rental, !active, job.error)
  const uploads = rental?.uploads ?? []
  return (
    <div className="mt-3 space-y-2">
      {rental && (
        <p className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted tabular-nums">
          {rental.label && <span className="break-all">Label {rental.label}</span>}
          {rental.instanceId !== null && <span>Instance {rental.instanceId}</span>}
          {rental.offer?.machineId ? <span>Machine {rental.offer.machineId}</span> : null}
          {rental.rate !== null && <span>${formatUsd(rental.rate)} per hour</span>}
          <span>{spendSoFarText(rental.spentUsd)}</span>
        </p>
      )}
      {rental?.offer?.machineId ? <IgnoreMachineButton machineId={rental.offer.machineId} gpu={rental.offer.gpuName} dph={rental.rate ?? rental.offer.dph} /> : null}
      {notice && (
        <div className="flex flex-wrap items-center gap-2">
          <p className={notice.tone === 'ok' ? 'inline-flex items-center gap-1.5 text-[13px] font-medium text-ok' : 'text-[13px] break-words text-danger-text'}>
            {notice.tone === 'ok' && <CheckCircle2 size={14} />}
            {notice.tone === 'danger' && <AlertTriangle size={14} className="mt-0.5 inline shrink-0" />}
            {notice.text}
          </p>
          {notice.recheck && (
            <a className="text-[13px] text-danger-text underline" href="https://cloud.vast.ai/instances/" target="_blank" rel="noreferrer">vast.ai console</a>
          )}
          {notice.recheck && (
            <Button size="sm" variant="ghost" disabled title={VAST_OFF_TEXT} onClick={() => void checkRental(job.id)}>
              {checking ? <Loader2 size={14} className="animate-spin" /> : <RefreshCw size={14} />}
              Check again
            </Button>
          )}
        </div>
      )}
      {uploads.length > 0 && (
        <ul className="space-y-2">
          {uploads.map((u, i) => {
            const st = uploadStatus(u.status)
            return (
              <li key={`${u.name}-${i}`} className="rounded-lg border border-border px-3 py-2 text-xs">
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                  <span className="font-medium break-all">{u.name}</span>
                  <span className="tabular-nums text-faint">{formatBytes(u.bytes)}</span>
                  <StatusChip tone={st.tone} label={st.label} />
                </div>
                {u.remotePath && <p className="mt-1 font-mono break-all text-muted">{u.remotePath}</p>}
                {u.error && <p className="mt-1 break-words text-danger-text">{u.error}</p>}
              </li>
            )
          })}
        </ul>
      )}
    </div>
  )
}
