import { describe, expect, it } from 'vitest'
import type { QuantMeasureJob, QuantRentalState } from '../src/shared/quant'
import { measureEntrySummary } from '../src/renderer/src/lib/history'
import { buildMeasureRequest, checkKey, defaultMeasureForm, measureInputsReason, measureStageText } from '../src/renderer/src/lib/quantMeasure'
import {
  bucketUploadError,
  capConfirmLabel,
  capTickAfterOptionChange,
  confirmedCapAfterTick,
  currentOfferError,
  defaultSizeTag,
  extraSourcesFromForm,
  keysInputDisabled,
  keysStorageReason,
  priceState,
  remoteSourceError,
  rentalDecisionKey,
  rentalEndNotice,
  spendSoFarText,
  uploadStatus,
  vastGateReason,
  vastInputsReason,
  vastStartReason,
  type VastGate
} from '../src/renderer/src/lib/quantVast'

const vastForm = () => ({ ...defaultMeasureForm(), target: 'vast' as const })

describe('remote source validation', () => {
  it('accepts Hugging Face, bucket and Civitai sources', () => {
    expect(remoteSourceError('hf:owner/repo/model.safetensors')).toBeNull()
    expect(remoteSourceError('hf:owner/repo@rev/path/model.safetensors')).toBeNull()
    expect(remoteSourceError('hf-bucket:owner/bucket/path/model.safetensors')).toBeNull()
    expect(remoteSourceError('civitai:12345')).toBeNull()
    expect(remoteSourceError('https://civitai.com/api/download/models/12345')).toBeNull()
    expect(remoteSourceError('https://www.civitai.com/models/5/name?modelVersionId=8')).toBeNull()
  })

  it('refuses a source that is not one of those forms', () => {
    expect(remoteSourceError('')).toContain('Give a remote source')
    expect(remoteSourceError('hf:owner/repo')).not.toBeNull()
    expect(remoteSourceError('hf:owner/repo@/file')).not.toBeNull()
    expect(remoteSourceError('hf:owner/repo/../x')).toContain('not valid')
    expect(remoteSourceError('hf-bucket:owner/bucket')).not.toBeNull()
    expect(remoteSourceError('hf-bucket:owner/bucket/../x')).toContain('not valid')
    expect(remoteSourceError('civitai:abc')).toContain('numeric')
    expect(remoteSourceError('http://civitai.com/api/download/models/1')).toContain('https://')
    expect(remoteSourceError('https://example.com/model')).toContain('https://civitai.com')
    expect(remoteSourceError('https://civitai.com/models/1')).toContain('modelVersionId')
    expect(remoteSourceError('just a name')).toContain('hf:owner/repo/path')
  })

  it('accepts a bucket upload with or without a prefix, and refuses a file source used as one', () => {
    expect(bucketUploadError('hf-bucket:owner/bucket')).toBeNull()
    expect(bucketUploadError('hf-bucket:owner/bucket/prefix')).toBeNull()
    expect(bucketUploadError('hf-bucket:owner/bucket/a/b')).toBeNull()
    expect(bucketUploadError('hf:owner/repo/file')).not.toBeNull()
    expect(bucketUploadError('hf-bucket:owner')).not.toBeNull()
    expect(bucketUploadError('hf-bucket:owner/bucket/..')).toContain('hf-bucket:owner/bucket')
    expect(bucketUploadError('hf-bucket:owner//prefix')).not.toBeNull()
  })
})

describe('cap tick', () => {
  it('stores the cap at the tick and clears it when the cap or a rental option changes', () => {
    const form = vastForm()
    const key = rentalDecisionKey(form)
    const gpu = rentalDecisionKey({ ...form, vast: { ...form.vast, gpuNames: ['RTX 4090'] } })
    const cap = rentalDecisionKey({ ...form, vast: { ...form.vast, maxTotalUsd: 4 } })
    const local = rentalDecisionKey(defaultMeasureForm())
    expect(confirmedCapAfterTick(true, 3)).toBe(3)
    expect(confirmedCapAfterTick(false, 3)).toBeNull()
    expect(confirmedCapAfterTick(true, 0)).toBeNull()
    expect(capTickAfterOptionChange(3, key, key, 3)).toBe(3)
    expect(capTickAfterOptionChange(3, key, gpu, 3)).toBeNull()
    expect(capTickAfterOptionChange(3, key, cap, 4)).toBeNull()
    expect(capTickAfterOptionChange(3, key, key, 4)).toBeNull()
    expect(local).toBe('local')
    expect(rentalDecisionKey({ ...defaultMeasureForm(), vast: { ...form.vast, maxTotalUsd: 9 } })).toBe('local')
  })

  it('the confirm sentence names the cap, and the token sentence only when tokens are sent', () => {
    expect(capConfirmLabel(3, false)).toBe('Rent and spend up to $3.00, plus traffic.')
    expect(capConfirmLabel(3, true)).toBe('Rent and spend up to $3.00, plus traffic. My Hugging Face and Civitai tokens go to the rented machine.')
  })
})

describe('vast start reasons', () => {
  const open: VastGate = {
    loadFailed: false,
    encryptionAvailable: true,
    vastKey: true,
    hfToken: true,
    civitaiToken: true,
    sshKey: true,
    needsHf: false,
    needsCivitai: false,
    price: 'ready',
    priceError: null,
    capConfirmed: true
  }

  it('names the first missing key, price check or cap tick', () => {
    expect(vastGateReason(open)).toBeNull()
    expect(vastGateReason({ ...open, loadFailed: true, encryptionAvailable: null })).toBe('Cloud keys could not be checked.')
    expect(vastGateReason({ ...open, encryptionAvailable: null })).toBe('Cloud keys have not been checked yet.')
    // No encryption does not stop a rental: keys from the environment or the PC files need none.
    expect(vastGateReason({ ...open, encryptionAvailable: false })).toBeNull()
    expect(vastGateReason({ ...open, vastKey: false })).toBe('Set the vast.ai API key in Settings.')
    expect(vastGateReason({ ...open, sshKey: false })).toBe('Create the app SSH key in Settings.')
    expect(vastGateReason({ ...open, needsHf: true, hfToken: false })).toBe('Set the Hugging Face token in Settings.')
    expect(vastGateReason({ ...open, needsCivitai: true, civitaiToken: false })).toBeNull()
    expect(vastGateReason({ ...open, price: 'checking' })).toBe('The price check is running.')
    expect(vastGateReason({ ...open, price: 'failed', priceError: 'no offer' })).toBe('The price check failed: no offer')
    expect(vastGateReason({ ...open, price: 'missing' })).toBe('Check the price for these options.')
    expect(vastGateReason({ ...open, capConfirmed: false })).toBe('Tick the box to confirm the spend cap.')
    expect(vastStartReason('Add at least one GPU name.', open)).toBe('Add at least one GPU name.')
    expect(vastStartReason(null, { ...open, capConfirmed: false })).toContain('Tick')
  })

  it('treats an offer as ready only for the request it was checked against', () => {
    expect(priceState({ busy: true, error: 'x', offerKey: 'a', currentKey: 'a', hasOffer: true })).toBe('checking')
    expect(priceState({ busy: false, error: null, offerKey: 'a', currentKey: 'a', hasOffer: true })).toBe('ready')
    expect(priceState({ busy: false, error: null, offerKey: 'a', currentKey: 'b', hasOffer: true })).toBe('missing')
    expect(priceState({ busy: false, error: 'no offer', offerKey: null, currentKey: 'a', hasOffer: false })).toBe('failed')
  })

  it('checks the rental form before a machine can be priced', () => {
    const form = vastForm()
    expect(vastInputsReason(form)).toBeNull()
    expect(vastInputsReason({ ...form, vast: { ...form.vast, gpuNames: [] } })).toContain('GPU')
    expect(vastInputsReason({ ...form, vast: { ...form.vast, maxTotalUsd: 0 } })).toContain('spend cap')
    expect(vastInputsReason({ ...form, vast: { ...form.vast, maxHours: 0 } })).toContain('time cap')
    expect(vastInputsReason({ ...form, sourceMode: 'remote', remoteSource: '' })).toContain('Give a remote source')
    expect(vastInputsReason({ ...form, sourceMode: 'remote', remoteSource: 'hf:a/b/c.safetensors', vast: { ...form.vast, sendTokens: false } })).toBeNull()
    expect(vastInputsReason({ ...form, buildOn: true, buildTargets: [], vast: { ...form.vast, sendTokens: false } })).toContain('Sending tokens')
    expect(vastInputsReason({ ...form, buildOn: true, buildTargets: [], vast: { ...form.vast, sendTokens: true } })).toContain('build target')
    expect(vastInputsReason({ ...form, buildOn: true, vast: { ...form.vast, sendTokens: true }, buildTargets: [{ kind: 'all', format: 'int8_convrot' }], buildUpload: 'hf-bucket:o/b' })).toBeNull()
    expect(defaultSizeTag(18.5)).toBe('18p5gb')
    expect(defaultSizeTag(5)).toBe('5gb')
  })

  it('validates current extra files and the main process limits', () => {
    const form = vastForm()
    const extra = { ...form, extraFiles: ['a/file'], extraMode: { 'a/file': 'remote' as const, 'old/file': 'remote' as const }, extraRemote: { 'a/file': '', 'old/file': '' } }
    expect(vastInputsReason(extra)).toContain('a/file')
    expect(vastInputsReason({ ...extra, extraFiles: [] })).toBeNull()
    expect(extraSourcesFromForm({ ...extra, extraRemote: { 'a/file': 'hf:a/b/c', 'old/file': 'hf:a/b/d' } })).toEqual({ 'a/file': 'hf:a/b/c' })
    for (const vast of [{ diskGb: 9 }, { maxDph: 101 }, { maxTotalUsd: 10001 }, { gpuNames: ['bad!'] }, { gpuNames: Array(21).fill('GPU') }]) expect(vastInputsReason({ ...form, vast: { ...form.vast, ...vast } })).not.toBeNull()
    expect(remoteSourceError('civitai:1234567890123')).not.toBeNull()
    expect(remoteSourceError('hf:bad owner/repo/file')).not.toBeNull()
    expect(bucketUploadError('hf-bucket:bad owner/bucket')).not.toBeNull()
  })

  it('relaxed vastInputsReason skips remote source checks while keeping GPU, price, cap and build rules', () => {
    const base = {
      ...vastForm(),
      sourceMode: 'remote' as const,
      remoteSource: '',
      extraFiles: ['a/file', 'b/file'],
      extraMode: { 'a/file': 'remote' as const, 'b/file': 'remote' as const },
      extraRemote: { 'a/file': '', 'b/file': 'not a source' }
    }
    expect(vastInputsReason(base)).toContain('Give a remote source')
    expect(vastInputsReason(base, { sources: false })).toBeNull()
    expect(vastInputsReason({ ...base, remoteSource: 'bad' }, { sources: false })).toBeNull()
    expect(vastInputsReason({ ...base, vast: { ...base.vast, gpuNames: [] } }, { sources: false })).toContain('GPU')
    expect(vastInputsReason({ ...base, vast: { ...base.vast, maxDph: 0 } }, { sources: false })).toContain('price per hour')
    expect(vastInputsReason({ ...base, vast: { ...base.vast, maxTotalUsd: 0 } }, { sources: false })).toContain('spend cap')
    expect(vastInputsReason({ ...base, vast: { ...base.vast, maxHours: 0 } }, { sources: false })).toContain('time cap')
    expect(vastInputsReason({ ...base, countriesText: 'bad' }, { sources: false })).toContain('two-letter')
    expect(vastInputsReason({ ...base, buildOn: true, buildTargets: [], vast: { ...base.vast, sendTokens: true } }, { sources: false })).toContain('build target')
  })

  it('relaxed measureInputsReason and buildMeasureRequest omit empty or invalid remote sources while strict stays unchanged', () => {
    const wf = { error: null, modelLoader: { id: '1' }, promptInput: { id: '2' } }
    const base = {
      ...vastForm(),
      workflowPath: 'C:\\w\\flow.json',
      prompts: ['a red fox'],
      sourceMode: 'remote' as const,
      remoteSource: '',
      extraFiles: ['text_encoders/enc.safetensors', 'vae/v.safetensors', 'loras/l.safetensors'],
      extraMode: {
        'text_encoders/enc.safetensors': 'remote' as const,
        'vae/v.safetensors': 'remote' as const,
        'loras/l.safetensors': 'remote' as const
      },
      extraRemote: {
        'text_encoders/enc.safetensors': '',
        'vae/v.safetensors': 'bad source',
        'loras/l.safetensors': 'hf:owner/repo/lora.safetensors'
      }
    }
    // Strict still blocks and returns null.
    expect(measureInputsReason({ source: null, workflow: wf, form: base })).toContain('Give a remote source')
    expect(buildMeasureRequest(null, base)).toBeNull()
    expect(measureInputsReason({ source: null, workflow: wf, form: { ...base, remoteSource: 'hf:owner/repo/model.safetensors' } })).toContain('text_encoders/enc.safetensors')
    expect(buildMeasureRequest(null, { ...base, remoteSource: 'hf:owner/repo/model.safetensors' })).toBeNull()

    // Relaxed allows the check request, omits empty/invalid main remoteSource, clears leftover local source, and drops invalid extra remote texts.
    expect(measureInputsReason({ source: null, workflow: wf, form: base }, { sources: false })).toBeNull()
    const relaxedEmpty = buildMeasureRequest('leftover.safetensors', base, [], { sources: false })
    expect(relaxedEmpty).not.toBeNull()
    expect(relaxedEmpty?.source).toBe('')
    expect(relaxedEmpty?.remoteSource).toBeUndefined()
    expect(relaxedEmpty?.extraSources).toEqual({ 'loras/l.safetensors': 'hf:owner/repo/lora.safetensors' })

    const relaxedInvalid = buildMeasureRequest(null, { ...base, remoteSource: 'hf:bad' }, [], { sources: false })
    expect(relaxedInvalid?.remoteSource).toBeUndefined()
    expect(checkKey(relaxedInvalid)).toBe(checkKey(relaxedEmpty))

    // Once the main remote source is valid, the relaxed request carries it and its checkKey changes.
    const relaxedValid = buildMeasureRequest(null, { ...base, remoteSource: 'hf:owner/repo/model.safetensors' }, [], { sources: false })
    expect(relaxedValid?.remoteSource).toBe('hf:owner/repo/model.safetensors')
    expect(checkKey(relaxedValid)).not.toBe(checkKey(relaxedEmpty))
  })

  it('disables key inputs when encryption is missing or the status is unknown', () => {
    expect(keysStorageReason(null)).toBeNull()
    expect(keysStorageReason({ encryptionAvailable: false, set: { VAST_API_KEY: false, HF_TOKEN: false, CIVITAI_TOKEN: false }, from: { VAST_API_KEY: null, HF_TOKEN: null, CIVITAI_TOKEN: null }, envVar: { VAST_API_KEY: null, HF_TOKEN: null, CIVITAI_TOKEN: null }, appUnreadable: { VAST_API_KEY: false, HF_TOKEN: false, CIVITAI_TOKEN: false }, sshKey: { exists: false, publicKey: null, fingerprint: null } })).toContain('cannot encrypt keys')
    expect(keysInputDisabled(null, false)).toBe(true)
    expect(keysInputDisabled(null, true)).toBe(true)
    expect(keysInputDisabled({ encryptionAvailable: false, set: { VAST_API_KEY: false, HF_TOKEN: false, CIVITAI_TOKEN: false }, from: { VAST_API_KEY: null, HF_TOKEN: null, CIVITAI_TOKEN: null }, envVar: { VAST_API_KEY: null, HF_TOKEN: null, CIVITAI_TOKEN: null }, appUnreadable: { VAST_API_KEY: false, HF_TOKEN: false, CIVITAI_TOKEN: false }, sshKey: { exists: false, publicKey: null, fingerprint: null } }, false)).toBe(true)
    expect(keysInputDisabled({ encryptionAvailable: true, set: { VAST_API_KEY: false, HF_TOKEN: false, CIVITAI_TOKEN: false }, from: { VAST_API_KEY: null, HF_TOKEN: null, CIVITAI_TOKEN: null }, envVar: { VAST_API_KEY: null, HF_TOKEN: null, CIVITAI_TOKEN: null }, appUnreadable: { VAST_API_KEY: false, HF_TOKEN: false, CIVITAI_TOKEN: false }, sshKey: { exists: false, publicKey: null, fingerprint: null } }, false)).toBe(false)
  })
})

describe('vast run text', () => {
  const job = (stage: QuantMeasureJob['stage']): Pick<QuantMeasureJob, 'stage' | 'progress'> => ({ stage, progress: null })

  it('names each rental stage', () => {
    expect(measureStageText(job('rent'))).toBe('Renting a GPU')
    expect(measureStageText(job('upload'))).toBe('Starting the machine and uploading files')
    expect(measureStageText(job('calibrate'))).toBe('Calibrating')
    expect(measureStageText(job('measure'))).toBe('Measuring')
    expect(measureStageText(job('build'))).toBe('Building')
    expect(measureStageText(job('fetch'))).toBe('Fetching results')
    expect(measureStageText(job('destroy'))).toBe('Destroying the rented machine')
  })

  it('says the spend so far, and that traffic is extra', () => {
    expect(spendSoFarText(1.2)).toBe('$1.20 so far, plus traffic.')
    expect(spendSoFarText(0)).toBe('$0.00 so far, plus traffic.')
    expect(spendSoFarText(null)).toBe('Spend so far is not known yet, plus traffic.')
  })

  it('says when the machine was destroyed, and when that is not confirmed', () => {
    const rental = (over: Partial<QuantRentalState> = {}): QuantRentalState => ({
      offer: null,
      instanceId: 4,
      label: 'mqo-measure-a',
      rate: 0.4,
      rentedAt: 1,
      spentUsd: 0.5,
      destroyed: false,
      uploads: [],
      ...over
    })
    expect(rentalEndNotice(rental({ destroyed: true }), true)).toEqual({ tone: 'ok', text: 'Rented machine destroyed', recheck: false })
    expect(rentalEndNotice(rental(), true)?.text).toBe('Not confirmed destroyed: check the vast.ai console for mqo-measure-a')
    expect(rentalEndNotice(rental(), true)?.tone).toBe('danger')
    expect(rentalEndNotice(rental(), false)).toBeNull()
    // Closed by the owner after a look at the console: no warning, unless the machine turns up again (destroyed false).
    const closed = 'Rental closed by you: you checked the vast.ai console yourself on 2026-12-21.'
    expect(rentalEndNotice(rental({ destroyed: null }), true, closed)).toBeNull()
    expect(rentalEndNotice(rental({ destroyed: false }), true, closed)?.tone).toBe('danger')
    expect(rentalEndNotice(rental({ destroyed: null, instanceId: null, label: null }), true)).toBeNull()
    // destroyed false is a warning even with no instance and no label (app start could not list earlier rentals).
    expect(rentalEndNotice(rental({ destroyed: false, instanceId: null, label: null }), true)?.tone).toBe('danger')
    // A price-check failure belongs to the request it was for.
    expect(currentOfferError('boom', 'k1', 'k1')).toBe('boom')
    expect(currentOfferError('boom', 'k1', 'k2')).toBeNull()
    expect(currentOfferError('boom', 'k1', '')).toBeNull()
    expect(currentOfferError(null, 'k1', 'k1')).toBeNull()
    expect(rentalEndNotice(rental({ destroyed: null, instanceId: null, label: null }), true, 'Rental not confirmed destroyed: unknown')?.tone).toBe('danger')
    expect(uploadStatus('uploaded').label).toBe('Uploaded')
    expect(uploadStatus('failed').tone).toBe('danger')
    expect(uploadStatus('built').label).toBe('Built')
  })

  it('a history entry names the GPU and the final spend when they are known', () => {
    const request = {
      source: 'f/a.safetensors',
      workflowPath: 'w',
      prompts: ['p', 'q'],
      seeds: [1],
      steps: 8,
      timestepSamples: 4,
      maxTokensPerLayer: 512,
      benchmark: true,
      device: { kind: 'cpu' as const },
      maxRamGb: null,
      minFreeRamGb: null,
      memCapGb: null,
      confirmed: [] as string[],
      target: 'vast' as const
    }
    const entry = (over: Partial<QuantMeasureJob> = {}): QuantMeasureJob => ({
      id: 'm',
      kind: 'measure',
      request,
      status: 'done',
      stage: 'destroy',
      createdAt: 1,
      finishedAt: 2,
      progress: null,
      error: null,
      runDir: null,
      captureBytes: null,
      reportId: 'r',
      ...over
    })
    expect(measureEntrySummary(entry())).toBe('a, 2 calibration runs, on vast.ai, done')
    expect(measureEntrySummary(entry({ error: 'Rental not confirmed destroyed: unknown', rental: { offer: null, instanceId: null, label: null, rate: null, rentedAt: null, spentUsd: null, destroyed: null, uploads: [] } }))).toContain('rental not confirmed destroyed')
    expect(
      measureEntrySummary(
        entry({
          rental: {
            offer: { offerId: '1', gpuName: 'RTX 5090', dph: 0.4, estimateHours: 1, estimateUsd: 0.4, capUsd: 3 },
            instanceId: 1,
            label: 'mqo',
            rate: 0.4,
            rentedAt: 1,
            spentUsd: 1.2,
            destroyed: true,
            uploads: []
          }
        })
      )
    ).toBe('a, 2 calibration runs, on vast.ai (RTX 5090), done, $1.20')
  })
})
