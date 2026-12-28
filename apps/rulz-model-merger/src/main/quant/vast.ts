// Pure logic of measuring on a rented vast.ai GPU (Q5): request checks, the job.json blocks, mqo's vast.ai lines, masking
// of keys, and the calls to the vast.ai account (its SSH keys and its number) over the injected HTTP function. The rental
// records and the rule that says a machine is gone are in rentals.ts, the app's SSH key in sshKey.ts, what is started and
// with which environment in winEngine.ts (onlineSpec).
//
// Keys never appear in anything built here: job.json holds none, and errors never quote a response body.
import type {
  QuantMeasureRequest,
  QuantRentalState,
  QuantVastOffer,
  QuantVastOptions
} from '@shared/quant'
import { isQuickFormat } from './logic'
import { accountId } from './rentals'

/** Local files above this are worth a note: their upload takes a while and traffic is billed apart from the cap. */
export const UPLOAD_WARN_BYTES = 2 * 1024 ** 3
export const VAST_API = 'https://console.vast.ai/api/v0/'

// ---------------------------------------------------------------------------------------------------------------
// request

const REMOTE_HF = /^hf:[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9][A-Za-z0-9._-]*(@[A-Za-z0-9][A-Za-z0-9._\-]*)?(\/[^\s?#\\/]+)+$/
const REMOTE_BUCKET = /^hf-bucket:[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9][A-Za-z0-9._-]*(\/[^\s?#\\/]+)+$/
const REMOTE_CIVITAI = /^civitai:\d{1,12}$/
const BUCKET_TARGET = /^hf-bucket:[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9][A-Za-z0-9._-]*(\/[^\s?#\\/]+)*$/
const BUILD_TAG = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/

/**
 * A remote source as mqo reads it: hf:owner/repo[@rev]/file, hf-bucket:owner/bucket/file, civitai:<version id>, or a
 * Civitai https link (sources._version), which becomes civitai:<version id> so no query string (a token, say) is kept
 * in job.json or the job. null when it is none of these.
 */
export function normalizeRemoteSource(s: unknown): string | null {
  if (typeof s !== 'string') return null
  const t = s.trim()
  if (t.length > 1000 || /[\0-\x1f\x7f]/.test(t)) return null
  if (t.startsWith('https://')) {
    let u: URL
    try {
      u = new URL(t)
    } catch {
      return null
    }
    if (u.protocol !== 'https:' || (u.hostname !== 'civitai.com' && u.hostname !== 'www.civitai.com') || u.username || u.password || u.port) return null
    const direct = /^\/api\/download\/models\/(\d{1,12})\/?$/.exec(u.pathname)
    if (direct) return `civitai:${direct[1]}`
    if (/^\/models\/\d+(\/[^/]*)?\/?$/.test(u.pathname)) {
      const v = u.searchParams.get('modelVersionId') ?? ''
      return /^\d{1,12}$/.test(v) ? `civitai:${v}` : null
    }
    return null
  }
  if (t.split('/').some((p) => p === '..' || p === '.')) return null
  return REMOTE_HF.test(t) || REMOTE_BUCKET.test(t) || REMOTE_CIVITAI.test(t) ? t : null
}

export function remoteSourceOk(s: unknown): s is string {
  return normalizeRemoteSource(s) !== null
}

/** The request with every remote source in mqo's plain form (Civitai links become civitai:<id>). */
export function normalizeVastRequest(req: QuantMeasureRequest): QuantMeasureRequest {
  if (req.target !== 'vast') return req
  const out = { ...req }
  if (typeof req.remoteSource === 'string') out.remoteSource = normalizeRemoteSource(req.remoteSource) ?? req.remoteSource
  if (req.extraSources && typeof req.extraSources === 'object') {
    out.extraSources = Object.fromEntries(
      Object.entries(req.extraSources).map(([k, v]) => [k, v === 'local' ? v : (normalizeRemoteSource(v) ?? v)])
    )
  }
  return out
}

export function bucketTargetOk(s: unknown): s is string {
  if (typeof s !== 'string' || s.length > 300 || /[\0-\x1f\x7f]/.test(s)) return false
  if (s.split('/').some((p) => p === '..' || p === '.')) return false
  return BUCKET_TARGET.test(s)
}

const num = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)

/** Plain sentences for everything wrong with the vast.ai parts of a request (empty = valid). */
export function validateVastRequest(req: QuantMeasureRequest): string[] {
  const out: string[] = []
  const v = req.vast as QuantVastOptions | null | undefined
  if (!v || typeof v !== 'object') return ['Set the rental options.']
  if (!Array.isArray(v.gpuNames) || v.gpuNames.length < 1 || v.gpuNames.length > 20 || v.gpuNames.some((g) => typeof g !== 'string' || !/^[A-Za-z0-9 _.-]{1,40}$/.test(g))) {
    out.push('Name 1 to 20 GPU models, as vast.ai lists them (e.g. RTX 5090).')
  }
  if (!num(v.maxDph) || v.maxDph <= 0 || v.maxDph > 100) out.push('The highest price per hour must be above $0.')
  if (!num(v.maxTotalUsd) || v.maxTotalUsd <= 0 || v.maxTotalUsd > 10000) out.push('The spend cap must be above $0.')
  if (!num(v.maxHours) || v.maxHours <= 0 || v.maxHours > 168) out.push('The time cap must be above 0 hours (at most 168).')
  if (!num(v.minVramGb) || v.minVramGb <= 0 || v.minVramGb > 1024) out.push('The GPU memory must be a number of GB above 0.')
  if (!num(v.minRamGb) || v.minRamGb <= 0 || v.minRamGb > 4096) out.push('The RAM must be a number of GB above 0.')
  if (!num(v.diskGb) || v.diskGb < 10 || v.diskGb > 4096) out.push('The disk must be at least 10 GB.')
  if (!Array.isArray(v.excludeCountries) || v.excludeCountries.some((c) => typeof c !== 'string' || !/^[A-Za-z]{2}$/.test(c))) {
    out.push('Excluded countries are two-letter codes such as CN.')
  }
  if (typeof v.sendTokens !== 'boolean') out.push('Sending the tokens must be on or off.')
  if (req.remoteSource !== undefined && req.remoteSource !== null && !remoteSourceOk(req.remoteSource)) {
    out.push('The model source must look like hf:owner/repo[@revision]/file, hf-bucket:owner/bucket/file, civitai:<version id> or a Civitai https link.')
  }
  if (req.extraSources !== undefined) {
    const x = req.extraSources as unknown
    if (!x || typeof x !== 'object' || Array.isArray(x)) out.push('The sources of the extra files are not valid.')
    else {
      for (const [k, s] of Object.entries(x as Record<string, unknown>)) {
        if (typeof k !== 'string' || k.length > 500 || (s !== 'local' && !remoteSourceOk(s))) {
          out.push(`The source of ${String(k).slice(0, 80)} must be "local", hf:, hf-bucket: or civitai:.`)
          break
        }
      }
    }
  }
  const b = req.build
  if (b !== undefined && b !== null) {
    if (typeof b !== 'object' || !Array.isArray(b.targets) || b.targets.length < 1 || b.targets.length > 8) {
      out.push('Give 1 to 8 builds.')
    } else {
      const seen = new Set<string>()
      for (const t of b.targets) {
        let suffix: string | null = null
        if (t && t.kind === 'all' && isQuickFormat(t.format)) suffix = `all_${t.format}`
        else if (t && t.kind === 'vram_target') {
          if (!num(t.targetGb) || t.targetGb <= 0 || t.targetGb > 1000) out.push('A size target must be a number of GB above 0.')
          else if (!num(t.speedWeight) || t.speedWeight < 0 || t.speedWeight > 1) out.push('The speed weight of a size target must be from 0 to 1.')
          else if (typeof t.tag !== 'string' || !BUILD_TAG.test(t.tag)) out.push('A size target needs a tag of letters, digits, ".", "_" or "-".')
          else suffix = `${t.tag}_mix`
        } else out.push('A build is either one format for all layers or a size target.')
        if (suffix) {
          if (seen.has(suffix.toLowerCase())) out.push('Two builds would write the same file.')
          seen.add(suffix.toLowerCase())
        }
      }
    }
    if (!b || !bucketTargetOk(b.upload)) out.push('Builds need a Hugging Face bucket to upload to (hf-bucket:owner/bucket[/folder]).')
    if (v.sendTokens === false) out.push('Builds upload with HF_TOKEN, so the tokens must be sent to the rented machine.')
  }
  if (req.confirmedCapUsd !== undefined && req.confirmedCapUsd !== null && !num(req.confirmedCapUsd)) out.push('The confirmed spend cap is not a number.')
  return out
}

/** The job name of a vast measurement: from the local file, else the last part of the remote source. */
export function vastSourceName(req: QuantMeasureRequest): string {
  if (typeof req.source === 'string' && req.source.trim() !== '') return req.source
  const r = typeof req.remoteSource === 'string' ? req.remoteSource : ''
  return r.split(/[/:]/).pop() || 'model'
}

/** Map UI rental and build options to mqo's job contract (CONTRACTS.md: vast + build blocks). */
const idList = (ids: number[]): number[] => [...new Set(ids.filter((n) => Number.isSafeInteger(n) && n > 0))].sort((a, b) => a - b)

/** `ignoreMachines` / `favoriteMachines`: vast.ai machine ids from the shared list; the engine skips the first and prefers the second. Missing = none.
 *  `label`: the exact label of the machine (a real run; the price check rents nothing and has none). */
export function vastJobBlocks(req: QuantMeasureRequest, ignoreMachines: number[] = [], favoriteMachines: number[] = [], label: string | null = null): Record<string, unknown> {
  const v = req.vast
  if (!v) throw new Error('Rental options are required.')
  const result: Record<string, unknown> = {
    ignore_machines: idList(ignoreMachines),
    favorite_machines: idList(favoriteMachines.filter((n) => !ignoreMachines.includes(n))),
    vast: {
      ...(label ? { label } : {}),
      gpu_names: v.gpuNames,
      max_dph: v.maxDph,
      max_total_usd: v.maxTotalUsd,
      max_hours: v.maxHours,
      min_vram_gb: v.minVramGb,
      min_ram_gb: v.minRamGb,
      disk_gb: v.diskGb,
      exclude_countries: v.excludeCountries.map((c) => c.toUpperCase()),
      send_tokens: v.sendTokens,
      comfy_repo: 'https://github.com/speedyrulz/ComfyUI',
      comfy_ref: 'master',
      // The calibration captures (GBs) stay on the instance: only report.json is needed here, and copying them would
      // take paid time and traffic billed outside the spend cap.
      fetch_calibration: false
    }
  }
  if (req.build) {
    result.build = {
      targets: req.build.targets.map((t) =>
        t.kind === 'all'
          ? { kind: 'all', format: t.format }
          : { kind: 'vram_target', target_gb: t.targetGb, speed_weight: t.speedWeight, tag: t.tag }
      ),
      upload: req.build.upload
    }
  }
  return result
}

// ---------------------------------------------------------------------------------------------------------------
// masking of keys

export const HIDDEN_LINE = '[hidden] (this line held a key)'

/**
 * Hides every secret (4+ characters) inside a JSON text: string values and object keys are masked after JSON.parse, so
 * escaped characters are handled and numbers are never touched. Text without a secret comes back unchanged (byte for
 * byte). Text that is not JSON gets plain replacement (the report store refuses it anyway).
 */
export function maskJsonText(text: string, secrets: Array<string | null | undefined>): string {
  const keys = [...new Set(secrets.filter((s): s is string => typeof s === 'string' && s.length >= 4))].sort((x, y) => y.length - x.length)
  if (!keys.length) return text
  const hide = (s: string): string => {
    let out = s
    for (const k of keys) out = out.split(k).join('[hidden]')
    return out
  }
  let data: unknown
  try {
    data = JSON.parse(text)
  } catch {
    return hide(text)
  }
  let changed = false
  const walk = (v: unknown): unknown => {
    if (typeof v === 'string') {
      const h = hide(v)
      if (h !== v) changed = true
      return h
    }
    if (Array.isArray(v)) return v.map(walk)
    if (v && typeof v === 'object') {
      // Null prototype: an own "__proto__" key stays a plain key. Two keys that mask to the same name both stay.
      const o = Object.create(null) as Record<string, unknown>
      for (const [k, x] of Object.entries(v as Record<string, unknown>)) {
        let hk = hide(k)
        if (hk !== k) {
          changed = true
          for (let n = 2; Object.prototype.hasOwnProperty.call(o, hk) || Object.prototype.hasOwnProperty.call(v, hk); n++) hk = `${hide(k)} (${n})`
        }
        o[hk] = walk(x)
      }
      return o
    }
    return v
  }
  const masked = walk(data)
  return changed ? JSON.stringify(masked, null, 2) : text
}

/** A function that hides every line holding one of the secrets (values shorter than 4 characters are not matched). */
export function makeMasker(secrets: Array<string | null | undefined>): (text: string) => string {
  const list = [...new Set(secrets.filter((s): s is string => typeof s === 'string' && s.length >= 4))]
  if (!list.length) return (t) => t
  return (text) => {
    if (!list.some((s) => text.includes(s))) return text
    return text
      .split(/(\r\n|\n|\r)/)
      .map((part) => (list.some((s) => part.includes(s)) ? HIDDEN_LINE : part))
      .join('')
  }
}

// ---------------------------------------------------------------------------------------------------------------
// the vast.ai account

export type HttpFn = (
  method: 'GET' | 'POST',
  url: string,
  headers: Record<string, string>,
  body?: string
) => Promise<{ status: number; text: string }>

/** Is the public key's base64 part anywhere in the response (JSON strings first, then the raw text)? */
export function vastListsKey(responseText: string, publicKey: string): boolean {
  const body = publicKey.trim().split(/\s+/)[1]
  if (!body) return false
  try {
    const strings: string[] = []
    const walk = (v: unknown): void => {
      if (typeof v === 'string') strings.push(v)
      else if (Array.isArray(v)) v.forEach(walk)
      else if (v && typeof v === 'object') Object.values(v).forEach(walk)
    }
    walk(JSON.parse(responseText))
    if (strings.some((s) => s.includes(body))) return true
  } catch {
    // Not JSON: the raw text below.
  }
  return responseText.includes(body) || responseText.includes(body.replace(/\//g, '\\/'))
}

function httpProblem(status: number): string {
  if (status === 401 || status === 403) return `vast.ai did not accept the API key (HTTP ${status}).`
  if (status === 429) return 'vast.ai asked to slow down (HTTP 429). Try again in a minute.'
  return `vast.ai answered HTTP ${status}.`
}

/** Lists the account's SSH keys and adds the app key only when it is not listed. Errors never hold a response body or
 *  the API key. */
export async function addSshKeyToVast(publicKey: string, apiKey: string, http: HttpFn): Promise<'added' | 'present'> {
  if (!/^ssh-ed25519 [A-Za-z0-9+/=]+/.test(publicKey)) throw new Error('The app SSH key is not valid.')
  const headers = { Authorization: `Bearer ${apiKey}`, Accept: 'application/json' }
  let list: { status: number; text: string }
  try {
    list = await http('GET', `${VAST_API}ssh/`, headers)
  } catch {
    throw new Error('vast.ai could not be reached.')
  }
  if (list.status < 200 || list.status >= 300) throw new Error(`The SSH keys of the vast.ai account could not be listed: ${httpProblem(list.status)}`)
  if (vastListsKey(list.text, publicKey)) return 'present'
  let add: { status: number; text: string }
  try {
    add = await http('POST', `${VAST_API}ssh/`, { ...headers, 'Content-Type': 'application/json' }, JSON.stringify({ ssh_key: publicKey.trim() }))
  } catch {
    throw new Error('vast.ai could not be reached.')
  }
  if (add.status < 200 || add.status >= 300) throw new Error(`The SSH key was not added to the vast.ai account: ${httpProblem(add.status)}`)
  return 'added'
}

/** Whether the vast.ai account lists the app SSH key (read only). Without it a rental pays for SSH attempts that
 *  can never log in, so the price check refuses before anything is rented. */
export async function vastHasSshKey(publicKey: string, apiKey: string, http: HttpFn): Promise<boolean> {
  let list: { status: number; text: string }
  try {
    list = await http('GET', `${VAST_API}ssh/`, { Authorization: `Bearer ${apiKey}`, Accept: 'application/json' })
  } catch {
    throw new Error('vast.ai could not be reached.')
  }
  if (list.status < 200 || list.status >= 300) throw new Error(`The SSH keys of the vast.ai account could not be listed: ${httpProblem(list.status)}`)
  return vastListsKey(list.text, publicKey)
}

/** The number of the account an API key belongs to (GET users/current/; not secret), or null when vast.ai does not say. */
export async function vastAccountId(apiKey: string, http: HttpFn): Promise<string | null> {
  try {
    const r = await http('GET', `${VAST_API}users/current/`, { Authorization: `Bearer ${apiKey}`, Accept: 'application/json' })
    if (r.status !== 200) return null
    return accountId((JSON.parse(r.text) as { id?: unknown } | null)?.id)
  } catch {
    return null
  }
}

// ---------------------------------------------------------------------------------------------------------------
// what the price check needs from ComfyUI's Python

/** Run as `python -c`: the versions of requests and huggingface_hub, and whether the latter has bucket support. No torch. */
export const VAST_TOOLS_PY = [
  'try:',
  '    import requests',
  '    print("RULZ_VCHK_REQUESTS=" + str(requests.__version__))',
  'except Exception:',
  '    print("RULZ_VCHK_REQUESTS=")',
  'try:',
  '    import huggingface_hub as h',
  '    print("RULZ_VCHK_HUB=" + str(h.__version__) + " " + str(int(hasattr(h, "download_bucket_files") or hasattr(h.HfApi, "download_bucket_files"))))',
  'except Exception:',
  '    print("RULZ_VCHK_HUB=")',
  ''
].join('\n')

export interface VastTools {
  requests: string | null
  hub: string | null
  hubBuckets: boolean
}

/** Null when the check did not run to its end (then nothing is known). */
export function parseVastTools(stdout: string): VastTools | null {
  const val = (n: string): string | null | undefined => {
    const m = new RegExp(`^RULZ_VCHK_${n}=(.*)$`, 'm').exec(stdout)
    return m ? m[1].replace(/\r$/, '').trim() || null : undefined
  }
  const requests = val('REQUESTS')
  const hub = val('HUB')
  if (requests === undefined || hub === undefined) return null
  const [version, buckets] = hub ? hub.split(/\s+/) : [null, null]
  return { requests, hub: version || null, hubBuckets: buckets === '1' }
}

// ---------------------------------------------------------------------------------------------------------------
// mqo's vast.ai lines

export type VastLine =
  | { kind: 'offer'; offer: QuantVastOffer }
  | { kind: 'created'; instanceId: number; label: string }
  | { kind: 'unclear'; label: string }
  /** The engine found machines by the run's label after a rental request without a clear answer (and destroys them). */
  | { kind: 'found'; instanceIds: number[] }
  | { kind: 'rate'; rate: number }
  | { kind: 'status'; status: 'starting' | 'running' | 'complete' | 'failed' }
  | { kind: 'capped' }
  | { kind: 'notRetrieved' }
  | { kind: 'built'; name: string }
  | { kind: 'uploaded'; name: string }
  | { kind: 'buildFailed'; name: string }

/** Parse the offer printed by mqo (`Offer <id>: <gpu>, $<rate>/hour; estimate <h> hours, $<usd> (limit $<cap>)`). */
export function parseVastOffer(line: string): QuantVastOffer | null {
  const m = /Offer\s+(\d+):\s*(.+?),\s*\$([\d.]+)\/hour;\s*estimate\s+([\d.]+)\s+hours,\s*\$([\d.]+)\s*\(limit\s+\$([\d.]+)\)(?:,\s*machine\s+(\d+))?/i.exec(line)
  if (!m) return null
  const [dph, estimateHours, estimateUsd, capUsd] = m.slice(3, 7).map(Number)
  if (![dph, estimateHours, estimateUsd, capUsd].every(Number.isFinite)) return null
  const machine = m[7] ? Number(m[7]) : null
  const known = machine !== null && Number.isSafeInteger(machine) && machine > 0
  return { offerId: m[1], ...(known ? { machineId: machine } : {}), gpuName: m[2], dph, estimateHours, estimateUsd, capUsd }
}

const fileName = (p: string): string => p.split('/').pop() ?? p

/** One line of `mqo run` for a vast job (engine/mqo/remote/vast.py run_vast and pipeline.run_builds). */
export function parseVastLine(raw: string): VastLine | null {
  const line = raw.trim()
  const offer = parseVastOffer(line)
  if (offer && line.startsWith('Offer ')) return { kind: 'offer', offer }
  let m = /^Vast instance (\d+) created \((mqo-[A-Za-z0-9._-]+)\)$/.exec(line)
  if (m) return { kind: 'created', instanceId: Number(m[1]), label: m[2] }
  m = /destroyed instance\(s\) \[([\d, ]+)\] labelled mqo-/.exec(line)
  if (m) return { kind: 'found', instanceIds: m[1].split(',').map(Number).filter((n) => Number.isSafeInteger(n) && n > 0) }
  m = /^Destroyed instance (\d+) \(mqo-/.exec(line) ?? /^Could not destroy instance (\d+); run: /.exec(line)
  if (m) return { kind: 'found', instanceIds: [Number(m[1])] }
  // Not "Interrupted while renting; looking for ...": that is the engine after a stop, not an answer of vast.ai.
  m = /^Vast create response unclear; looking for instance labelled (mqo-[A-Za-z0-9._-]+)/.exec(line)
  if (m) return { kind: 'unclear', label: m[1] }
  m = /no instance labelled (mqo-[A-Za-z0-9._-]+) was found/.exec(line)
  if (m) return { kind: 'unclear', label: m[1] }
  m = /^Instance rate \$([\d.]+)\/hour/.exec(line)
  if (m && Number.isFinite(Number(m[1]))) return { kind: 'rate', rate: Number(m[1]) }
  if (line === 'starting' || line === 'running' || line === 'complete' || line === 'failed') return { kind: 'status', status: line }
  if (line === 'Remote run reached its time or spend limit') return { kind: 'capped' }
  if (line === 'Could not retrieve all remote results') return { kind: 'notRetrieved' }
  m = /^\[mqo\] wrote (\S+\.safetensors) \(\d+ bytes\)$/.exec(line)
  if (m) return { kind: 'built', name: fileName(m[1]) }
  m = /^\[mqo\] uploaded (\S+)$/.exec(line)
  if (m) return { kind: 'uploaded', name: fileName(m[1]) }
  m = /^\[mqo\] (\S+\.safetensors) failed: /.exec(line)
  if (m) return { kind: 'buildFailed', name: m[1] }
  return null
}

export function emptyRental(): QuantRentalState {
  return { offer: null, instanceId: null, label: null, rate: null, rentedAt: null, spentUsd: null, destroyed: null, uploads: [] }
}

/** uploads.json (CONTRACTS.md: schema mqo/1, kind uploads) -> the rental's upload list. `mask` hides keys in text the
 *  remote run wrote (a failed upload's error can echo a token) before anything is stored. */
export function mapUploads(json: unknown, mask: (text: string) => string = (text) => text): QuantRentalState['uploads'] {
  const files = (json as { files?: unknown } | null)?.files
  if (!Array.isArray(files)) return []
  const clip = (value: string, max: number): string => mask(value).slice(0, max)
  const out: QuantRentalState['uploads'] = []
  for (const f of files.slice(0, 64)) {
    if (!f || typeof f !== 'object') continue
    const e = f as Record<string, unknown>
    if (typeof e.name !== 'string') continue
    const status = e.status === 'uploaded' || e.status === 'built' ? e.status : 'failed'
    out.push({
      name: clip(e.name, 300),
      remotePath: typeof e.remote_path === 'string' ? clip(e.remote_path, 500) : null,
      bytes: typeof e.bytes === 'number' && Number.isFinite(e.bytes) ? e.bytes : null,
      status,
      error: typeof e.error === 'string' ? clip(e.error, 500) : null
    })
  }
  return out
}
