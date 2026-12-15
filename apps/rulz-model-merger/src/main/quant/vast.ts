// Pure logic of measuring on a rented vast.ai GPU (Q5): request checks, the job.json blocks, the run / dry-run / check
// scripts, mqo's vast.ai lines, masking of keys, the app SSH key, and the rental check. No I/O except the injected HTTP
// call of addSshKeyToVast.
//
// Keys never appear in anything built here: scripts read them from the environment of wsl.exe (WSLENV), job.json holds
// none, and errors never quote a response body.
import type {
  QuantKeyName,
  QuantMeasureRequest,
  QuantRentalState,
  QuantVastOffer,
  QuantVastOptions
} from '@shared/quant'
import type { OwnServerSettings } from '@shared/types'
import { bashPath } from '../server/scripts'
import { shellQuote, type WslOptions } from '../server/wsl'
import { pythonExpr, START_TIME_OF } from './scripts'

/** The app's own SSH key pair in WSL. */
export const SSH_DIR = '$HOME/.rulz-model-merger/ssh'
export const SSH_KEY = `${SSH_DIR}/id_ed25519`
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
        if (t && t.kind === 'all' && (t.format === 'int8_convrot' || t.format === 'nvfp4')) suffix = `all_${t.format}`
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

/** `ignoreMachines` / `favoriteMachines`: vast.ai machine ids from the shared list; the engine skips the first and prefers the second. Missing = none. */
export function vastJobBlocks(req: QuantMeasureRequest, ignoreMachines: number[] = [], favoriteMachines: number[] = []): Record<string, unknown> {
  const v = req.vast
  if (!v) throw new Error('Rental options are required.')
  const result: Record<string, unknown> = {
    ignore_machines: idList(ignoreMachines),
    favorite_machines: idList(favoriteMachines.filter((n) => !ignoreMachines.includes(n))),
    vast: {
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
// keys: environment and masking

export type KeyValues = Partial<Record<QuantKeyName, string | null>>

/**
 * Environment of wsl.exe for a vast run, passed into WSL by WSLENV (/u). All three names are always given: a key that is
 * not set goes as an empty string. mqo's load_secrets reads os.environ first and its own .env file only for a name that is
 * missing, so an empty value (WSL passes it through) keeps a token that this app does not know about, and the user did not
 * confirm, from being picked up from that file and sent to the machine.
 */
export function rentalEnv(keys: KeyValues): WslOptions {
  const env: NodeJS.ProcessEnv = {}
  const wslenv: string[] = []
  for (const name of ['VAST_API_KEY', 'HF_TOKEN', 'CIVITAI_TOKEN'] as QuantKeyName[]) {
    const v = keys[name]
    env[name] = typeof v === 'string' ? v : ''
    wslenv.push(`${name}/u`)
  }
  return { env, wslenv }
}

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
// app SSH key

/** Prints RULZ_SSH_PUB=<public key> and RULZ_SSH_FP=<fingerprint line> when the key exists. With `create`, makes it
 *  first (owner-only folder and file); never prints or reads the private key. */
export function buildSshKeyScript(create: boolean): string {
  const lines = [`D="${SSH_DIR}"`, `K="${SSH_KEY}"`]
  if (create) {
    lines.push(
      'command -v ssh-keygen >/dev/null 2>&1 || { echo "RULZ_ERR=ssh-keygen is not installed in WSL (sudo apt install openssh-client)."; exit 3; }',
      'umask 077',
      'mkdir -p -- "$D" && chmod 700 -- "$D" || { echo "RULZ_ERR=The SSH key folder could not be made."; exit 3; }',
      'if [ ! -f "$K" ]; then ssh-keygen -q -t ed25519 -N "" -C rulz-model-merger -f "$K" </dev/null >/dev/null 2>&1 || { echo "RULZ_ERR=ssh-keygen could not make the key."; exit 3; }; fi',
      'chmod 600 -- "$K" || true',
      'if [ ! -f "$K.pub" ]; then ssh-keygen -y -f "$K" > "$K.pub" 2>/dev/null || { echo "RULZ_ERR=The public key could not be written."; exit 3; }; fi'
    )
  }
  lines.push(
    'if [ -f "$K" ] && [ -f "$K.pub" ]; then',
    '  echo "RULZ_SSH_PUB=$(head -n 1 -- "$K.pub")"',
    '  echo "RULZ_SSH_FP=$(ssh-keygen -lf "$K.pub" 2>/dev/null | head -n 1)"',
    'fi',
    'true',
    ''
  )
  return lines.join('\n')
}

export function parseSshKey(stdout: string): { exists: boolean; publicKey: string | null; fingerprint: string | null; error: string | null } {
  const err = /^RULZ_ERR=(.*)$/m.exec(stdout)?.[1]?.replace(/\r$/, '') ?? null
  const pub = /^RULZ_SSH_PUB=(ssh-ed25519 [A-Za-z0-9+/=]+(?: [^\r\n]*)?)\r?$/m.exec(stdout)?.[1] ?? null
  const fp = /^RULZ_SSH_FP=([^\r\n]+)\r?$/m.exec(stdout)?.[1]?.trim() || null
  return { exists: !!pub, publicKey: pub, fingerprint: pub ? fp : null, error: err }
}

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

// ---------------------------------------------------------------------------------------------------------------
// preflight in WSL

/** Prints the tools a vast run needs: ssh, scp, ssh-agent, ssh-add, the app key, and Python's requests and
 *  huggingface_hub (version, and whether it has bucket support). Starts nothing, imports no torch. */
export function buildVastCheckScript(s: OwnServerSettings): string {
  const has = (tool: string, name: string): string =>
    `if command -v ${tool} >/dev/null 2>&1; then echo "RULZ_VCHK_${name}=1"; else echo "RULZ_VCHK_${name}=0"; fi`
  return [
    `RULZ_COMFY="$(cd ${bashPath(s.comfyDir)} 2>/dev/null && pwd -P)" || RULZ_COMFY=""`,
    has('ssh', 'SSH'),
    has('scp', 'SCP'),
    has('ssh-agent', 'AGENT'),
    has('ssh-add', 'ADD'),
    `if [ -f "${SSH_KEY}" ] && [ -f "${SSH_KEY}.pub" ]; then echo "RULZ_VCHK_KEY=1"; else echo "RULZ_VCHK_KEY=0"; fi`,
    'export CUDA_VISIBLE_DEVICES=',
    `PY=${pythonExpr(s)}`,
    'R="$("$PY" -c "import requests; print(requests.__version__)" 2>/dev/null | tail -n 1)"',
    'echo "RULZ_VCHK_REQUESTS=$R"',
    'H="$("$PY" -c "import huggingface_hub as h; print(h.__version__, int(hasattr(h, \'download_bucket_files\')))" 2>/dev/null | tail -n 1)"',
    'echo "RULZ_VCHK_HUB=$H"',
    'true',
    ''
  ].join('\n')
}

export interface VastEnvFacts {
  ssh: boolean
  scp: boolean
  agent: boolean
  sshKey: boolean
  requests: string | null
  hub: string | null
  hubBuckets: boolean
}

export function parseVastCheck(stdout: string): VastEnvFacts {
  const flag = (n: string): boolean => new RegExp(`^RULZ_VCHK_${n}=1`, 'm').test(stdout)
  const val = (n: string): string | null => new RegExp(`^RULZ_VCHK_${n}=(.*)$`, 'm').exec(stdout)?.[1]?.replace(/\r$/, '').trim() || null
  const hub = val('HUB')
  const [hubVersion, buckets] = hub ? hub.split(/\s+/) : [null, null]
  return {
    ssh: flag('SSH'),
    scp: flag('SCP'),
    agent: flag('AGENT') && flag('ADD'),
    sshKey: flag('KEY'),
    requests: val('REQUESTS'),
    hub: hubVersion || null,
    hubBuckets: buckets === '1'
  }
}

/** `stat` of local files: RULZ_FSIZE|<index>|<bytes> per file that exists. */
export function buildFileSizesScript(paths: string[]): string {
  const lines = paths.map((p, i) => `S=$(stat -c %s -- ${shellQuote(p)} 2>/dev/null) && echo "RULZ_FSIZE|${i}|$S"`)
  return [...lines, 'true', ''].join('\n')
}

export function parseFileSizes(stdout: string): Map<number, number> {
  const out = new Map<number, number>()
  for (const raw of stdout.split('\n')) {
    const m = /^RULZ_FSIZE\|(\d+)\|(\d+)\r?$/.exec(raw)
    if (m) out.set(Number(m[1]), Number(m[2]))
  }
  return out
}

// ---------------------------------------------------------------------------------------------------------------
// run script

export interface VastScriptOptions {
  /** Absolute WSL run folder (holds job.json). */
  cwd: string
  installDir: string
  /** `mqo run job.json --dry-run`: only the offer, no ssh-agent. */
  dryRun: boolean
}

/**
 * `python -m mqo run job.json` for target "vast". No systemd-run. The real run starts a private ssh-agent with the app
 * key: `exec ssh-agent -- bash -c '... exec python ...'` keeps this shell's pid all the way down to Python (ssh-agent
 * runs the command in its original process and forks the agent off, which exits when Python does), so RULZ_PID is the
 * Python process and a SIGINT sent there reaches mqo's handler, which destroys the instance. Keys come only from the
 * environment (WSLENV); none is in this text.
 */
export function buildVastScript(s: OwnServerSettings, o: VastScriptOptions): string {
  const py = pythonExpr(s)
  const args = ['run', 'job.json', ...(o.dryRun ? ['--dry-run'] : [])].map(shellQuote).join(' ')
  const lines = [
    `RULZ_COMFY="$(cd ${bashPath(s.comfyDir)} 2>/dev/null && pwd -P)" || { echo "RULZ_ERR=The ComfyUI folder was not found."; exit 3; }`,
    `cd -- ${shellQuote(o.cwd)} || { echo "RULZ_ERR=The run folder was not found."; exit 3; }`,
    '[ -n "$VAST_API_KEY" ] || { echo "RULZ_ERR=The vast.ai API key did not reach WSL."; exit 3; }',
    'export CUDA_VISIBLE_DEVICES=',
    'export PYTHONUNBUFFERED=1',
    `export PYTHONPATH=${shellQuote(o.installDir)}`,
    'export MQO_COMFY_ROOT="$RULZ_COMFY"',
    `RULZ_PY=${py}`
  ]
  if (o.dryRun) {
    lines.push(`exec "$RULZ_PY" -m mqo ${args}`, '')
    return lines.join('\n')
  }
  lines.push(
    `K="${SSH_KEY}"`,
    '[ -f "$K" ] || { echo "RULZ_ERR=The app SSH key is missing. Make it on the Quantize page first."; exit 3; }',
    'command -v ssh-agent >/dev/null 2>&1 && command -v ssh-add >/dev/null 2>&1 || { echo "RULZ_ERR=ssh-agent or ssh-add is not installed in WSL."; exit 3; }',
    `RULZ_START="${START_TIME_OF('$$')}"`,
    'echo "RULZ_PID=$$"',
    'echo "RULZ_START=$RULZ_START"',
    `exec ssh-agent -- bash -c 'ssh-add -q "$1" </dev/null >/dev/null 2>&1 || { echo "RULZ_ERR=The app SSH key could not be loaded into ssh-agent."; exit 3; }; shift; exec "$@"' rulz-agent "$K" "$RULZ_PY" -m mqo ${args}`,
    ''
  )
  return lines.join('\n')
}

// ---------------------------------------------------------------------------------------------------------------
// mqo's vast.ai lines

export type VastLine =
  | { kind: 'offer'; offer: QuantVastOffer }
  | { kind: 'created'; instanceId: number; label: string }
  | { kind: 'unclear'; label: string }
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
  m = /looking for instance labelled (mqo-[A-Za-z0-9._-]+)/.exec(line)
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

// ---------------------------------------------------------------------------------------------------------------
// rental check (destroy confirmation)

/** List folders with unconfirmed markers or an unconfirmed pending create. No API call or key. */
export function buildOpenRentalsScript(): string {
  return [
    'ERR=0',
    'for M in "$HOME"/.rulz-model-merger/quant/*/.mqo-*.state "$HOME"/.rulz-model-merger/quant/*/.rulz-rental-pending; do',
    '  [ -f "$M" ] || continue',
    '  D="$(cd -P -- "$(dirname -- "$M")" && pwd -P)" || { echo "RULZ_SCANERR|folder resolution failed"; ERR=1; continue; }',
    '  if [ "${M##*/}" = .rulz-rental-pending ]; then',
    '    [ -f "$D/.rulz-rental-pending-confirmed" ] || echo "RULZ_OPEN|$D"',
    '    continue',
    '  fi',
    '  R="${M##*/.mqo-}"; R="${R%.state}"',
    '  case "$R" in ""|*[!A-Za-z0-9._-]*) echo "RULZ_SCANERR|invalid run id"; ERR=1; continue;; esac',
    '  [ -f "$D/.rulz-rental-confirmed-$R" ] && continue',
    '  S="$(head -c 64 -- "$M")" || { echo "RULZ_SCANERR|marker read failed"; ERR=1; continue; }',
    '  S="$(printf "%s" "$S" | tr -d "[:space:]")"',
    '  [ "$S" = destroyed ] || echo "RULZ_OPEN|$D"',
    'done',
    'exit "$ERR"',
    ''
  ].join('\n')
}

export function parseOpenRentals(stdout: string): string[] {
  const out = new Set<string>()
  for (const raw of stdout.split('\n')) {
    const m = /^RULZ_OPEN\|(\/.*?)\r?$/.exec(raw)
    if (m) out.add(m[1])
  }
  return [...out]
}

/**
 * Asks vast.ai, with mqo's own code, whether the rentals of run folders (and explicit labels) are gone. For every
 * `<dir>/.mqo-<run>.state` marker: the label from mqo's `vast._label(job.json, run)`, the instances listed under it
 * (`vast._find_by_label`) and which of them are not gone (`reaper._gone`), and the instance id in remote_run.json
 * when its label matches (`reaper._gone` on that id). Never writes mqo's marker: "destroyed" there makes mqo's reaper
 * exit. It writes an app-owned confirmation per run. `always` asks the API even when the marker says destroyed.
 * Prints RULZ_RENTAL|<json> lines, then RULZ_RENTAL_END when every argument was handled (see rentalCheckComplete). A
 * row whose check raised carries `error` and no listed/alive data. The key comes from the environment.
 */
export function buildRentalCheckScript(s: OwnServerSettings, installDir: string, q: { dirs: string[]; labels: string[]; always: boolean }): string {
  const argv = [...q.dirs.map((d) => `dir=${d}`), ...q.labels.map((l) => `label=${l}`), ...(q.always ? ['always'] : [])].map(shellQuote).join(' ')
  return [
    `RULZ_COMFY="$(cd ${bashPath(s.comfyDir)} 2>/dev/null && pwd -P)" || RULZ_COMFY=""`,
    'export CUDA_VISIBLE_DEVICES=',
    `export PYTHONPATH=${shellQuote(installDir)}`,
    `${pythonExpr(s)} - ${argv} <<'RULZ_PY'`,
    'import glob, json, os, re, sys',
    'def emit(d):',
    '    print("RULZ_RENTAL|" + json.dumps(d), flush=True)',
    'try:',
    '    import requests',
    '    from mqo.remote import reaper, vast',
    'except Exception as exc:',
    '    emit({"error": "mqo or requests could not be loaded (" + type(exc).__name__ + ")"})',
    '    print("RULZ_RENTAL_END", flush=True)',
    '    sys.exit(0)',
    'key = os.environ.get("VAST_API_KEY", "")',
    'args = sys.argv[1:]',
    'always = "always" in args',
    'def ask(label, out):',
    '    if not key:',
    '        out["error"] = "no key"',
    '        return',
    '    found = vast._find_by_label(label, key)',
    '    out["listed"] = found',
    '    if found:',
    '        out["alive"] = [i for i in found if not reaper._gone(i, key, requests.request)]',
    '    elif found is not None:',
    '        out["alive"] = []',
    'def note_instance(out):',
    '    inst = out.get("instance")',
    '    if not key or isinstance(inst, bool) or not isinstance(inst, int) or inst <= 0:',
    '        return',
    '    out["instanceGone"] = bool(reaper._gone(inst, key, requests.request))',
    'def remember(d, out, filename):',
    '    # Positive evidence only. An empty label list is not proof, and mqo\'s marker is never written here.',
    '    if out.get("instanceGone") is False:',
    '        return',
    '    alive = out.get("alive")',
    '    if isinstance(alive, list) and len(alive) > 0:',
    '        return',
    '    # A gone instance id counts only when the label lookup itself worked (listed is a list): a failed lookup could',
    '    # have missed a second instance under the same label.',
    '    gone = out.get("state") == "destroyed" or (out.get("instanceGone") is True and isinstance(out.get("listed"), list))',
    '    listed = out.get("listed")',
    '    if isinstance(listed, list) and len(listed) > 0 and isinstance(alive, list) and len(alive) == 0:',
    '        gone = True',
    '    if not gone:',
    '        return',
    '    try:',
    '        with open(os.path.join(d, filename), "w", encoding="utf-8") as f:',
    '            f.write("confirmed")',
    '    except OSError:',
    '        pass',
    'def failed(out, exc):',
    '    # A partial answer is not evidence: the row is marked failed and never counts as gone.',
    '    out["listed"] = None',
    '    out["alive"] = None',
    '    out["error"] = "check failed (" + type(exc).__name__ + ")"',
    'for a in args:',
    '    if a.startswith("label="):',
    '        out = {"label": a[6:], "listed": None, "alive": None, "instance": None, "instanceGone": None}',
    '        try:',
    '            ask(a[6:], out)',
    '        except Exception as exc:',
    '            failed(out, exc)',
    '        emit(out)',
    '        continue',
    '    if not a.startswith("dir="):',
    '        continue',
    '    d = a[4:]',
    '    pending = os.path.join(d, ".rulz-rental-pending")',
    '    if os.path.exists(pending):',
    '        out = {"dir": d, "state": "pending", "label": None, "listed": None, "alive": None}',
    '        try:',
    '            with open(pending, encoding="utf-8") as f:',
    '                label = f.read().strip()',
    '            if re.fullmatch(r"mqo-[A-Za-z0-9._-]+", label):',
    '                out["label"] = label',
    '                ask(label, out)',
    '                # Empty lookup is unknown: the user must check the vast.ai console.',
    '                remember(d, out, ".rulz-rental-pending-confirmed")',
    '        except OSError:',
    '            out["listed"] = None',
    '            out["alive"] = None',
    '            out["error"] = "pending label could not be read"',
    '        except Exception as exc:',
    '            failed(out, exc)',
    '        emit(out)',
    '    for marker in sorted(glob.glob(os.path.join(glob.escape(d), ".mqo-*.state"))):',
    '        run_id = os.path.basename(marker)[len(".mqo-"):-len(".state")]',
    '        out = {"dir": d, "run": run_id, "state": "", "label": None, "listed": None, "alive": None, "instance": None, "instanceGone": None, "cost": None}',
    '        try:',
    '            valid_run = re.fullmatch(r"[A-Za-z0-9._-]+", run_id) is not None',
    '            try:',
    '                with open(marker, encoding="utf-8") as f:',
    '                    state = f.read().strip()',
    '            except OSError:',
    '                state = ""',
    '            out["state"] = state[:32]',
    '            try:',
    '                with open(os.path.join(d, "job.json"), encoding="utf-8-sig") as f:',
    '                    out["label"] = vast._label(json.load(f), run_id)',
    '            except Exception:',
    '                pass',
    '            try:',
    '                with open(os.path.join(d, "remote_run.json"), encoding="utf-8") as f:',
    '                    rr = json.load(f)',
    '                if isinstance(out["label"], str) and out["label"] and rr.get("label") == out["label"]:',
    '                    out["instance"] = rr.get("instance_id")',
    '                    out["cost"] = rr.get("cost_usd")',
    '            except Exception:',
    '                pass',
    '            if always or state != "destroyed":',
    '                if out["label"]:',
    '                    ask(out["label"], out)',
    '                note_instance(out)',
    '            if valid_run:',
    '                remember(d, out, ".rulz-rental-confirmed-" + run_id)',
    '        except Exception as exc:',
    '            failed(out, exc)',
    '        emit(out)',
    'print("RULZ_RENTAL_END", flush=True)',
    'RULZ_PY',
    ''
  ].join('\n')
}

export interface RentalCheckRow {
  dir: string | null
  run: string | null
  state: string | null
  label: string | null
  /** Instances listed under the label; null = the API could not be asked. */
  listed: number[] | null
  /** Listed instances that are not gone; null = unknown. An empty list is "all listed are gone" only when `listed` is non-empty. */
  alive: number[] | null
  instance: number | null
  /** `reaper._gone` on the instance id from remote_run.json; null = not checked. */
  instanceGone: boolean | null
  cost: number | null
  error: string | null
}

/**
 * Whether the rental check ran to its end: its last act is a `RULZ_RENTAL_END` line. Without it (a crash or a timeout
 * mid-loop) the rows are partial and must not be trusted. Looks at the raw stdout.
 */
export function rentalCheckComplete(stdout: string): boolean {
  return /^RULZ_RENTAL_END\r?$/m.test(stdout)
}

const ids = (v: unknown): number[] | null => (Array.isArray(v) ? v.filter((x): x is number => typeof x === 'number' && Number.isFinite(x)) : null)

export function parseRentalCheck(stdout: string): RentalCheckRow[] {
  const out: RentalCheckRow[] = []
  for (const raw of stdout.split('\n')) {
    const m = /^RULZ_RENTAL\|(\{.*\})\r?$/.exec(raw)
    if (!m) continue
    let o: Record<string, unknown>
    try {
      o = JSON.parse(m[1]) as Record<string, unknown>
    } catch {
      continue
    }
    const str = (k: string): string | null => (typeof o[k] === 'string' ? (o[k] as string) : null)
    out.push({
      dir: str('dir'),
      run: str('run'),
      state: str('state'),
      label: str('label'),
      listed: ids(o.listed),
      alive: ids(o.alive),
      instance: typeof o.instance === 'number' ? o.instance : null,
      instanceGone: o.instanceGone === true ? true : o.instanceGone === false ? false : null,
      cost: typeof o.cost === 'number' && Number.isFinite(o.cost) ? o.cost : null,
      error: str('error')
    })
  }
  return out
}

/** Hides keys in the text fields of a check row (label and error can come from files the remote run wrote). */
export function maskRentalFields(row: RentalCheckRow, mask: (text: string) => string): RentalCheckRow {
  const hide = (value: string | null): string | null => (value === null ? null : mask(value))
  return { ...row, label: hide(row.label), error: hide(row.error) }
}

/**
 * Whether a rental is confirmed gone. Positive evidence only: mqo's marker says "destroyed", a known instance id is
 * `_gone`, or the label lookup listed at least one instance and every listed one is `_gone`. A known instance that is
 * not `_gone` is alive. An empty label list with no known instance is unknown: false when a create was attempted,
 * null when it was not (nothing was rented).
 */
export function rentalVerdict(rows: RentalCheckRow[], createAttempted: boolean): { destroyed: boolean | null; alive: number[] | null } {
  if (rows.length === 0) return { destroyed: createAttempted ? false : null, alive: null }
  const alive: number[] = []
  let gone = false
  let required = 0
  let requiredGone = 0
  for (const r of rows) {
    const rowAlive: number[] = []
    if (typeof r.instance === 'number' && r.instanceGone === false) rowAlive.push(r.instance)
    if (r.listed && r.listed.length > 0 && r.alive && r.alive.length > 0) rowAlive.push(...r.alive)
    if (rowAlive.length) {
      alive.push(...rowAlive)
      continue
    }
    // A row whose check failed is never evidence, and it blocks "destroyed" for the whole answer.
    if (r.error !== null) {
      required++
      continue
    }
    // A gone instance id is proof only when the label lookup itself worked (listed not null).
    let rowGone = r.state === 'destroyed' || (r.instanceGone === true && r.listed !== null)
    if (r.listed && r.listed.length > 0 && r.alive && r.alive.length === 0) rowGone = true
    if (r.run !== null || r.state === 'pending') {
      required++
      if (rowGone) requiredGone++
    }
    if (rowGone) gone = true
  }
  if (alive.length) return { destroyed: false, alive: [...new Set(alive)] }
  if (required ? requiredGone === required : gone) return { destroyed: true, alive: [] }
  return { destroyed: createAttempted ? false : null, alive: null }
}
