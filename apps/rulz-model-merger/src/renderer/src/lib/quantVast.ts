// Pure helpers for a vast.ai measurement (no React, no IPC). Mirrors the source grammar in
// engine/mqo/sources.py and the bucket grammar in engine/mqo/upload.py.
import type { QuantKeysStatus, QuantOpenRental, QuantRemoteBuild, QuantRemoteBuildTarget, QuantRentals, QuantRentalState, QuantVastOptions } from '@shared/quant'

export const UPLOAD_WARN_BYTES = 2 * 1024 ** 3
export const VAST_CANCEL_TEXT = 'Stops the run and destroys the rented machine.'
const BUILD_TAG = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/
const BAD_CHARS = /[\\\0?#]|[\u0000-\u001f]/

export type MeasureTarget = 'local' | 'vast'
export type SourceMode = 'local' | 'remote'

/** The rental fields the Measure form holds. `countriesText` is what the user typed. */
export interface VastFormFields {
  target: MeasureTarget
  sourceMode: SourceMode
  remoteSource: string
  /** "<comfyFolder>/<name>" -> upload the local copy, or type a remote source. Missing means upload. */
  extraMode: Record<string, SourceMode>
  extraRemote: Record<string, string>
  extraFiles: string[]
  vast: QuantVastOptions
  countriesText: string
  buildOn: boolean
  buildTargets: QuantRemoteBuildTarget[]
  buildUpload: string
}

/** USD with two decimals, for caps, rates and spend. */
export function formatUsd(n: number): string {
  return n.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
}

/** Hours with up to two decimals and no trailing zeros. */
export function formatHours(n: number): string {
  const rounded = Math.round(n * 100) / 100
  return String(rounded)
}

/** 18.5 -> "18p5gb", the tag mqo uses when a size target has none. */
export function defaultSizeTag(targetGb: number): string {
  const text = targetGb.toFixed(6).replace(/0+$/, '').replace(/\.$/, '')
  return `${text.replace('.', 'p')}gb`
}

function splitTwo(value: string): string[] {
  const parts: string[] = []
  let rest = value
  for (let i = 0; i < 2; i++) {
    const at = rest.indexOf('/')
    if (at < 0) break
    parts.push(rest.slice(0, at))
    rest = rest.slice(at + 1)
  }
  parts.push(rest)
  return parts
}

/** Why a model source is not hf:, hf-bucket: or civitai:, or null when it is usable. */
export function remoteSourceError(raw: string): string | null {
  const source = raw.trim()
  if (!source) return 'Give a remote source.'
  if (source.length > 1000 || /[\0-\x1f\x7f]/.test(source) || source.split('/').some((p) => p === '.' || p === '..')) return 'That source is not valid.'
  if (source.startsWith('hf-bucket:')) return bucketSourceError(source)
  if (source.startsWith('hf:')) return hfSourceError(source)
  // A Civitai model link uses ?modelVersionId=. Backslash and control characters are still refused.
  if (/[\\\0]|[\u0000-\u001f]/.test(source)) return 'That source has a character that is not allowed.'
  if (source.startsWith('civitai:') || source.startsWith('http://') || source.startsWith('https://')) return civitaiSourceError(source)
  return 'Use hf:owner/repo/path, hf:owner/repo@rev/path, hf-bucket:owner/bucket/path, or civitai:<id> or a civitai.com URL.'
}

function hfSourceError(source: string): string | null {
  if (!/^hf:[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9][A-Za-z0-9._-]*(@[A-Za-z0-9][A-Za-z0-9._\-]*)?(\/[^\s?#\\/]+)+$/.test(source)) return 'That Hugging Face source is not valid.'
  if (BAD_CHARS.test(source)) return 'That source has a character that is not allowed.'
  const parts = splitTwo(source.slice(3))
  if (parts.length !== 3 || parts.some((p) => p === '')) return 'Use hf:owner/repo/path or hf:owner/repo@rev/path.'
  const [owner, repoRev, path] = parts
  const at = repoRev.indexOf('@')
  const repo = at < 0 ? repoRev : repoRev.slice(0, at)
  const rev = at < 0 ? '' : repoRev.slice(at + 1)
  if (!owner || !repo || (at >= 0 && !rev)) return 'Use hf:owner/repo/path or hf:owner/repo@rev/path.'
  if (path.split('/').some((p) => p === '' || p === '.' || p === '..')) return 'That Hugging Face path is not valid.'
  return null
}

/** A file inside a bucket. The upload target (owner/bucket only) is a different check. */
function bucketSourceError(source: string): string | null {
  if (!/^hf-bucket:[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9][A-Za-z0-9._-]*(\/[^\s?#\\/]+)+$/.test(source)) return 'That Hugging Face bucket source is not valid.'
  if (BAD_CHARS.test(source)) return 'That source has a character that is not allowed.'
  const parts = splitTwo(source.slice('hf-bucket:'.length))
  if (parts.length !== 3 || parts.some((p) => p === '')) return 'Use hf-bucket:owner/bucket/path.'
  const segments = [...parts[2].split('/'), parts[0], parts[1]]
  if (segments.some((p) => p === '' || p === '.' || p === '..')) return 'That Hugging Face bucket path is not valid.'
  return null
}

function civitaiSourceError(source: string): string | null {
  if (source.startsWith('civitai:')) {
    return /^\d{1,12}$/.test(source.slice('civitai:'.length)) ? null : 'A Civitai source needs a numeric model version id.'
  }
  let url: URL
  try {
    url = new URL(source)
  } catch {
    return 'That address is not a valid URL.'
  }
  if (url.protocol !== 'https:' || (url.hostname !== 'civitai.com' && url.hostname !== 'www.civitai.com') || url.username || url.password || url.port) {
    return 'A Civitai address must be an https://civitai.com link.'
  }
  if (/^\/api\/download\/models\/\d{1,12}\/?$/.test(url.pathname)) return null
  if (/^\/models\/\d+(\/[^/]*)?\/?$/.test(url.pathname)) {
    const id = url.searchParams.get('modelVersionId') ?? ''
    return /^\d{1,12}$/.test(id) ? null : 'That Civitai link needs a numeric modelVersionId.'
  }
  return 'That Civitai link is not a model version this app can use.'
}

/** Why `hf-bucket:owner/bucket[/prefix]` is not a build upload target, or null. */
export function bucketUploadError(raw: string): string | null {
  const spec = raw.trim()
  if (spec.length > 300 || /[\0-\x1f\x7f]/.test(spec) || !/^hf-bucket:[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9][A-Za-z0-9._-]*(\/[^\s?#\\/]+)*$/.test(spec)) return 'That bucket is not valid.'
  if (!spec.startsWith('hf-bucket:')) return 'The bucket must look like hf-bucket:owner/bucket or hf-bucket:owner/bucket/prefix.'
  if (BAD_CHARS.test(spec)) return 'That bucket has a character that is not allowed.'
  const parts = spec.slice('hf-bucket:'.length).split('/')
  if (parts.length < 2 || parts.some((p) => p === '' || p === '.' || p === '..')) {
    return 'The bucket must look like hf-bucket:owner/bucket or hf-bucket:owner/bucket/prefix.'
  }
  return null
}

/** Two-letter country codes, or null when some token is not one. Empty means no country is excluded. */
export function parseCountries(text: string): string[] | null {
  const parts = text.split(/[\s,;]+/).filter(Boolean)
  if (parts.some((p) => !/^[A-Za-z]{2}$/.test(p))) return null
  return parts.map((p) => p.toUpperCase())
}

function sourceFamily(raw: string): 'hf' | 'civitai' | null {
  const source = raw.trim()
  if (source.startsWith('hf:') || source.startsWith('hf-bucket:')) return 'hf'
  if (source.startsWith('civitai:')) return 'civitai'
  if (/^https:\/\/(www\.)?civitai\.com\//i.test(source)) return 'civitai'
  return null
}

/** Hugging Face or Civitai tokens this form would need on the rented machine. */
export function tokenNeeds(form: Pick<VastFormFields, 'sourceMode' | 'remoteSource' | 'extraMode' | 'extraRemote' | 'buildOn'>): { hf: boolean; civitai: boolean } {
  const sources: string[] = []
  if (form.sourceMode === 'remote') sources.push(form.remoteSource)
  for (const [key, mode] of Object.entries(form.extraMode)) if (mode === 'remote') sources.push(form.extraRemote[key] ?? '')
  let hf = form.buildOn
  let civitai = false
  for (const source of sources) {
    const family = sourceFamily(source)
    if (family === 'hf') hf = true
    if (family === 'civitai') civitai = true
  }
  return { hf, civitai }
}

/** The first thing wrong with the rental form, or null when a vast request can be built. Pass `{ sources: false }` for
 *  the check so it can list the workflow's extra files before the user enters remote sources. */
export function vastInputsReason(form: VastFormFields, opts?: { sources?: boolean }): string | null {
  const v = form.vast
  if (v.gpuNames.length < 1 || v.gpuNames.length > 20 || v.gpuNames.some((n) => !/^[A-Za-z0-9 _.-]{1,40}$/.test(n.trim()))) return 'Name 1 to 20 valid GPU models.'
  if (!(Number.isFinite(v.maxDph) && v.maxDph > 0 && v.maxDph <= 100)) return 'The highest price per hour must be above 0 and at most 100.'
  if (!(Number.isFinite(v.maxTotalUsd) && v.maxTotalUsd > 0 && v.maxTotalUsd <= 10000)) return 'The spend cap must be above 0 and at most 10000.'
  if (!(Number.isFinite(v.maxHours) && v.maxHours > 0 && v.maxHours <= 168)) return 'The time cap must be above 0 and at most 168 hours.'
  if (!(Number.isFinite(v.minVramGb) && v.minVramGb > 0 && v.minVramGb <= 1024)) return 'The minimum VRAM must be above 0 and at most 1024 GB.'
  if (!(Number.isFinite(v.minRamGb) && v.minRamGb > 0 && v.minRamGb <= 4096)) return 'The minimum RAM must be above 0 and at most 4096 GB.'
  if (!(Number.isFinite(v.diskGb) && v.diskGb >= 10 && v.diskGb <= 4096)) return 'The disk size must be from 10 to 4096 GB.'
  if (!parseCountries(form.countriesText)) return 'Excluded countries are two-letter codes, for example CN.'
  if (opts?.sources !== false) {
    if (form.sourceMode === 'remote') {
      const err = remoteSourceError(form.remoteSource)
      if (err) return err
    }
    for (const [key, mode] of Object.entries(form.extraMode)) {
      if (mode !== 'remote' || !form.extraFiles.includes(key)) continue
      const text = (form.extraRemote[key] ?? '').trim()
      if (!text) return `Give a remote source for ${key}, or upload your copy.`
      const err = remoteSourceError(text)
      if (err) return `${key}: ${err}`
    }
  }
  if (form.buildOn) {
    if (!form.vast.sendTokens) return 'Sending tokens stays on while a build is set, because the upload needs the Hugging Face token on the rented machine.'
    const targets = buildTargetsError(form.buildTargets)
    if (targets) return targets
    const bucket = bucketUploadError(form.buildUpload)
    if (bucket) return bucket
  }
  return null
}

function targetSuffix(t: QuantRemoteBuildTarget): string | null {
  if (t.kind === 'all') return `all_${t.format}`
  if (!(typeof t.targetGb === 'number' && Number.isFinite(t.targetGb) && t.targetGb > 0)) return null
  const tag = t.tag.trim() || defaultSizeTag(t.targetGb)
  return `${tag.toLowerCase()}_mix`
}

function buildTargetsError(targets: QuantRemoteBuildTarget[]): string | null {
  if (targets.length < 1) return 'Add a build target, or turn the build off.'
  if (targets.length > 8) return 'A rental can build at most 8 targets.'
  const seen = new Set<string>()
  for (const t of targets) {
    if (t.kind === 'vram_target') {
      if (!(typeof t.targetGb === 'number' && Number.isFinite(t.targetGb) && t.targetGb > 0)) return 'The size target must be a number of GB above 0.'
      if (!(typeof t.speedWeight === 'number' && t.speedWeight >= 0 && t.speedWeight <= 1)) return 'The speed weight must be from 0 to 1.'
      const tag = t.tag.trim()
      if (tag && !BUILD_TAG.test(tag)) return 'A tag may only use letters, digits, ".", "_" and "-", and must start with a letter or digit.'
    }
    const suffix = targetSuffix(t)
    if (!suffix) return 'The size target must be a number of GB above 0.'
    if (seen.has(suffix)) return t.kind === 'all' ? 'Each all-format target can be built once.' : 'Two size targets would use the same tag.'
    seen.add(suffix)
  }
  return null
}

/** Targets with an empty size tag filled the way mqo would fill it. */
export function normalizeBuildTargets(targets: QuantRemoteBuildTarget[]): QuantRemoteBuildTarget[] {
  return targets.map((t) => (t.kind === 'all' ? { kind: 'all', format: t.format } : { kind: 'vram_target', targetGb: t.targetGb, speedWeight: t.speedWeight, tag: t.tag.trim() || defaultSizeTag(t.targetGb) }))
}

export function remoteBuildFromForm(form: VastFormFields): QuantRemoteBuild | null {
  if (!form.buildOn) return null
  return { targets: normalizeBuildTargets(form.buildTargets), upload: form.buildUpload.trim() }
}

/** Remote extras the request should carry. An upload ("local") is left out: missing means upload. With `validOnly`,
 *  empty or invalid remote texts are left out too so a relaxed check request passes main-process validation. */
export function extraSourcesFromForm(form: VastFormFields, opts?: { validOnly?: boolean }): Record<string, string> {
  const out: Record<string, string> = {}
  for (const [key, mode] of Object.entries(form.extraMode)) {
    if (mode !== 'remote' || !form.extraFiles.includes(key)) continue
    const text = (form.extraRemote[key] ?? '').trim()
    if (!text) continue
    if (opts?.validOnly && remoteSourceError(text)) continue
    out[key] = text
  }
  return out
}

/**
 * Everything that clears the spend-cap tick: the cap and the rental options, the source, the extra files and the
 * build. Calibration and the workflow are not in here (they only make the price check stale).
 * A local measurement is one key, so editing hidden rental fields does not matter.
 */
export function rentalDecisionKey(form: VastFormFields): string {
  if (form.target !== 'vast') return 'local'
  return JSON.stringify({
    sourceMode: form.sourceMode,
    remoteSource: form.sourceMode === 'remote' ? form.remoteSource.trim() : '',
    extraMode: form.extraMode,
    extraRemote: form.extraRemote,
    vast: form.vast,
    countries: form.countriesText.trim(),
    buildOn: form.buildOn,
    targets: form.buildOn ? form.buildTargets : [],
    upload: form.buildOn ? form.buildUpload.trim() : ''
  })
}

/** The cap stored when the user ticks the box, or null when they clear it. */
export function confirmedCapAfterTick(on: boolean, capUsd: number): number | null {
  if (!on || !(typeof capUsd === 'number' && Number.isFinite(capUsd) && capUsd > 0)) return null
  return capUsd
}

/**
 * The tick after an edit. A different rental decision clears it. A tick that is not the cap now shown is cleared too,
 * so a changed cap never stays confirmed.
 */
export function capTickAfterOptionChange(confirmedCapUsd: number | null, prevKey: string, nextKey: string, capUsd: number): number | null {
  if (prevKey !== nextKey) return null
  if (confirmedCapUsd !== capUsd) return null
  return confirmedCapUsd
}

export type PriceFreshness = 'checking' | 'failed' | 'ready' | 'missing'

/** Whether the dry-run offer still describes the request that is on screen. */
/** The price-check failure, only while the request it was for is still the one on screen. */
export function currentOfferError(error: string | null, errorKey: string | null, currentKey: string): string | null {
  return error && currentKey !== '' && errorKey === currentKey ? error : null
}

export function priceState(args: { busy: boolean; error: string | null; offerKey: string | null; currentKey: string; hasOffer: boolean }): PriceFreshness {
  if (args.busy) return 'checking'
  if (args.hasOffer && args.currentKey !== '' && args.offerKey === args.currentKey) return 'ready'
  if (args.error) return 'failed'
  return 'missing'
}

export interface VastGate {
  loadFailed: boolean
  /** null = keys:status has not returned. */
  encryptionAvailable: boolean | null
  vastKey: boolean
  hfToken: boolean
  civitaiToken: boolean
  sshKey: boolean
  needsHf: boolean
  needsCivitai: boolean
  price: PriceFreshness
  priceError: string | null
  capConfirmed: boolean
}

/** Why Rent and measure stays off after the ordinary measure check has passed, or null. */
export function vastGateReason(g: VastGate): string | null {
  if (g.loadFailed) return 'Cloud keys could not be checked.'
  if (g.encryptionAvailable === null) return 'Cloud keys have not been checked yet.'
  if (!g.vastKey) return 'Set the vast.ai API key in Settings.'
  if (!g.sshKey) return 'Create the app SSH key in Settings.'
  if (g.needsHf && !g.hfToken) return 'Set the Hugging Face token in Settings.'
  if (g.price === 'checking') return 'The price check is running.'
  if (g.price === 'failed') return `The price check failed: ${g.priceError ?? 'try again.'}`
  if (g.price !== 'ready') return 'Check the price for these options.'
  if (!g.capConfirmed) return 'Tick the box to confirm the spend cap.'
  return null
}

/** The form error first, then the keys, price and cap. */
export function vastStartReason(inputError: string | null, gate: VastGate): string | null {
  return inputError ?? vastGateReason(gate)
}

/** The confirm box. The second sentence is only there when tokens go to the machine. */
export function capConfirmLabel(capUsd: number, sendTokens: boolean): string {
  const first = `Rent and spend up to $${formatUsd(capUsd)}, plus traffic.`
  return sendTokens ? `${first} My Hugging Face and Civitai tokens go to the rented machine.` : first
}

/** Said with the confirmation of a rental: when the app destroys the machine, and what can still go wrong. */
export const RENTAL_END_NOTE =
  'The app destroys the machine when the run ends, when you cancel and when you close the app. If vast.ai or this PC’s connection fails at that moment, a machine can keep running until its time limit, so look at the vast.ai console after a run that ended badly.'

export const VAST_CONSOLE_URL = 'https://cloud.vast.ai/instances/'

/** Spent so far. Traffic is never inside this number. */
export function spendSoFarText(spentUsd: number | null | undefined): string {
  if (typeof spentUsd !== 'number' || !Number.isFinite(spentUsd)) return 'Spend so far is not known yet, plus traffic.'
  return `$${formatUsd(spentUsd)} so far, plus traffic.`
}

/** After the run ends: destroyed, or not confirmed. Null when no machine was rented, or when the owner closed the rental
 *  after a look at the vast.ai console (the job's error says so). */
export function rentalEndNotice(rental: QuantRentalState | null | undefined, ended: boolean, error?: string | null): { tone: 'ok' | 'danger'; text: string; recheck: boolean } | null {
  if (!ended || !rental) return null
  if (rental.destroyed === true) return { tone: 'ok', text: 'Rented machine destroyed', recheck: false }
  if (rental.destroyed === null && /rental closed by you:/i.test(error ?? '')) return null
  // destroyed false is always a warning (e.g. app start could not list earlier rentals: no instance, no label).
  if (rental.destroyed === false || rental.instanceId != null || rental.label != null || /rental not confirmed destroyed:/i.test(error ?? '')) {
    const label = typeof rental.label === 'string' && rental.label.trim() ? rental.label.trim() : 'this run'
    return { tone: 'danger', text: `Not confirmed destroyed: check the vast.ai console for ${label}`, recheck: true }
  }
  return null
}

export function uploadStatus(status: QuantRentalState['uploads'][number]['status']): { label: string; tone: 'ok' | 'danger' | 'idle' } {
  if (status === 'uploaded') return { label: 'Uploaded', tone: 'ok' }
  if (status === 'failed') return { label: 'Failed', tone: 'danger' }
  return { label: 'Built', tone: 'idle' }
}

/** Keys cannot be typed when encryption is missing or the status is not known yet. */
export function keysInputDisabled(status: QuantKeysStatus | null, loading: boolean): boolean {
  return loading || !status || !status.encryptionAvailable
}

/** The sentence shown when this PC cannot encrypt, or null. */
export function keysStorageReason(status: QuantKeysStatus | null): string | null {
  if (status && !status.encryptionAvailable) return 'This PC cannot encrypt keys, so a key cannot be saved in this app. Keys from the environment or the PC key files still work.'
  return null
}

/** "Add to my vast.ai account" needs the vast.ai key and the app SSH key, and nothing else going on. */
export function canAddSshKey(status: QuantKeysStatus | null, busy: boolean): boolean {
  return !!status?.set.VAST_API_KEY && !!status.sshKey?.exists && !busy
}

/** The state of an open rental in words. */
export function rentalStateLabel(state: QuantOpenRental['state']): string {
  switch (state) {
    case 'running':
      return 'Running'
    case 'alive':
      return 'Still running after its run ended'
    case 'unknown':
      return 'Not known if it is gone'
    default:
      return 'Not checked yet'
  }
}

/** The tone of a rental's state: danger only for a machine vast.ai still lists after its run is over. */
export function rentalStateTone(state: QuantOpenRental['state']): 'ok' | 'warn' | 'danger' {
  return state === 'alive' ? 'danger' : state === 'running' ? 'ok' : 'warn'
}

/** Whether the card of rented machines has anything to show. */
export function rentalsHaveNews(r: QuantRentals | null | undefined): boolean {
  return !!r && (r.open.length > 0 || r.strangers.length > 0 || r.problems.length > 0)
}

/** How many open rentals are not known to be gone and not known to be there (unknown, or not checked yet). */
export function rentalsUnsettledCount(r: QuantRentals | null | undefined): number {
  return r ? r.open.filter((o) => o.state === 'unknown' || o.state === 'unchecked').length : 0
}
/** How many rentals have a machine that vast.ai still lists after its run ended: the badge on the Quantize entry of the side bar. */
export function rentalsAliveCount(r: QuantRentals | null | undefined): number {
  return r ? r.open.filter((o) => o.state === 'alive').length : 0
}

/** The label of the Quantize entry of the side bar: it says so when a machine is still running after its run. */
export function quantizeNavLabel(alive: number, unsettled = 0, problems = 0): string {
  if (alive > 0) return `Quantize, ${alive} rented ${alive === 1 ? 'machine is' : 'machines are'} still running`
  if (unsettled > 0) return `Quantize, ${unsettled} rented ${unsettled === 1 ? 'machine is' : 'machines are'} not known to be gone`
  return problems > 0 ? 'Quantize, a problem with the records of rented machines' : 'Quantize'
}

/** The sentence of the confirmation of "Destroy it now". */
export function destroyConfirmText(machineId: number, label: string): string {
  return `This destroys machine ${machineId} (${label}) on vast.ai now. It cannot be undone, and results still on the machine are lost.`
}

/** The sentence of the confirmation of "I checked the vast.ai console". */
export function dismissConfirmText(label: string): string {
  return `The app stops watching this rental (${label}). Do it only when you looked at the vast.ai console and no machine of it is there.`
}

/** One machine of a rental in a line: its number, the state vast.ai gave and the rate. */
export function machineText(m: { id: number; status: string | null; dph: number | null }): string {
  const rate = typeof m.dph === 'number' && Number.isFinite(m.dph) ? `, $${formatUsd(m.dph)} per hour` : ''
  return `Machine ${m.id}${m.status ? `, ${m.status}` : ''}${rate}`
}
