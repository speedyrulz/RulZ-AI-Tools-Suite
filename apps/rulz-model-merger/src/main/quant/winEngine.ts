// Every run of the bundled engine (mqo) on Windows goes through this file: what is started, with which environment,
// how its output is read, and the memory-guard and GPU rules that decide whether a run counts at all.
//
// What runs: `<ComfyUI's python> <engine>\win\mqo_run.py <exactly the arguments of python -m mqo>`, in the job's folder,
// through the process host (engine/win/winhost.py: a job object that ends the whole tree with the app) WITHOUT a
// job-object memory limit. Memory is guarded by the engine's own memory guard (mqo's RamGuard, which mqo_run.py makes
// work on Windows): it stops the run with exit 86 before the PC runs out of memory. A stop is Ctrl+C, then closing the
// job, then ending the host (childRun.stopChild).
//
// Rules (common to quantize, mix builds and, later, measuring and verifying):
// - The wrapper is the authority on the guard: once mqo's guard has started it prints one line on STDERR,
//   "RULZ_GUARD_OK limit=<bytes> floor=<bytes>"; when the guard does not start (or a command that loads models ends
//   without having started it) the wrapper itself exits 88. Only that marker on stderr counts here: never a line on
//   stdout (model or node output) and never the engine's own wording.
// - A run fails ("The memory guard did not start, so the run was stopped.") when its stderr says "RAM guard is off",
//   or when a command that loads models (calibrate, measure, verify, build, run) shows a progress line on stderr, or
//   ends with exit 0, without the marker before it. Such a run is stopped at once.
// - Exit 86: the guard stopped it (the message names the limit the marker gave). Exit 87: the GPU the engine sees is
//   not the chosen one (expected and reported names). Exit 88: the wrapper refused an engine whose guard it does not
//   know, or the guard did not start.
// - Every run gets HF_HUB_OFFLINE=1 (no downloads), RULZ_MQO_USER_DIR=<job folder>\comfy-user (ComfyUI's user folder,
//   never the one in the ComfyUI install) and the ComfyUI folder. A CPU run hides every GPU. A GPU run sets
//   RULZ_EXPECT_GPU to the exact name the app lists for the chosen card and, when nvidia-smi gave it, the card's UUID in
//   RULZ_EXPECT_GPU_UUID (two cards of the same model have the same name: RULZ_GPU_NAME_SHARED=1, and then a run
//   without the UUID is refused); the wrapper compares them with what torch reports and exits 87 before any model loads.
import { createHash } from 'node:crypto'
import { createReadStream, promises as fs } from 'node:fs'
import { win32 } from 'node:path'
import type { OwnServerSettings } from '@shared/types'
import { hostedSpecOf, ranOutOfMemory, stopChild, type ChildContext, type ChildSpec, type ChildState, type Proc } from '../proc/childRun'
import { comfyDirOf, pythonOf } from '../server/launch'
import { withLpipsPath } from '../lpips/lpips'
import type { QuantKeyName } from '@shared/quant'
import { pythonEnv } from '../win/env'
import { startHostedProcess, type HostedProcess } from '../win/processHost'
import { LineSplitter, mqoErrorMessage } from './logic'
import type { EngineManifest } from './scripts'
import { opensshDir } from './sshKey'

/** The wrapper in the helpers folder (engine/win) that runs mqo's command line on Windows. */
export const MQO_WRAPPER = 'mqo_run.py'
/** The script that asks the engine whether a verification may reuse the linked file (engine/win). */
export const VERIFY_REUSE = 'verify_reuse.py'
/** The helpers every engine run needs (engine/win). */
export const ENGINE_HELPERS = [MQO_WRAPPER, 'winhost.py', 'ctrlc.py', VERIFY_REUSE] as const

export const GUARD_MISSING_MESSAGE = 'The memory guard did not start, so the run was stopped.'
/** The marker mqo_run.py prints on stderr once the engine's guard runs: "RULZ_GUARD_OK limit=<bytes> floor=<bytes>". */
export const GUARD_OK = 'RULZ_GUARD_OK'
const GUARD_OK_RE = /^RULZ_GUARD_OK limit=(\d+) floor=(\d+)$/
/** Part of the warning mqo prints when it cannot start the guard. */
export const GUARD_OFF = 'RAM guard is off'
/** The commands that load models: mqo starts its memory guard for these. */
export const GUARDED_COMMANDS: ReadonlySet<string> = new Set(['calibrate', 'measure', 'verify', 'build', 'run'])
export const EXIT_MEMORY_GUARD = 86
export const EXIT_WRONG_GPU = 87
export const EXIT_ENGINE_CHANGED = 88

/** `nameShared`: another card of this PC has the same name, so only the UUID tells which one the engine got. */
export type EngineDevice = { kind: 'cpu' } | { kind: 'gpu'; index: number; name: string; uuid?: string | null; nameShared?: boolean }

/** `nvidia-smi --query-gpu=index,uuid --format=csv,noheader` rows -> { index: 'GPU-...' }; bad rows are skipped. */
export function parseGpuUuids(csv: string): Record<number, string> {
  const out: Record<number, string> = {}
  for (const line of csv.split(/\r?\n/)) {
    const m = /^\s*(\d+)\s*,\s*(GPU-[0-9A-Fa-f-]{32,40})\s*$/.exec(line)
    if (m) out[Number(m[1])] = m[2]
  }
  return out
}

/**
 * The GPU device of a run: the card with this nvidia-smi index and its exact name. Fails closed: a card that is not in
 * the list (or has no name) is refused, never run without the name check.
 */
export function gpuDevice(index: number, gpus: ReadonlyArray<{ index: number; name: string }>, uuids: Record<number, string> = {}): EngineDevice {
  const g = Number.isInteger(index) ? gpus.find((x) => x.index === index) : undefined
  const name = g?.name?.trim()
  if (!g || !name) {
    throw new Error(`GPU ${index} is not in the list of this PC's NVIDIA cards, so the run was not started: its name is needed to check that the engine uses that very card.`)
  }
  const uuid = typeof uuids[index] === 'string' && uuids[index].trim() ? uuids[index].trim() : null
  const nameShared = gpus.some((x) => x.index !== index && x.name?.trim().toLowerCase() === name.toLowerCase())
  if (nameShared && !uuid) {
    throw new Error(`This PC has more than one ${name}, and the ID that tells them apart could not be read, so the run was not started: it could use the wrong card.`)
  }
  return { kind: 'gpu', index, name, uuid, nameShared }
}

export interface EngineSpecOptions {
  /** engine/win: holds mqo_run.py, winhost.py and ctrlc.py. */
  helpersDir: string
  /** The job's folder: the working folder of the run, and the parent of its ComfyUI user folder. */
  cwd: string
  /** Exactly the arguments of `python -m mqo`. */
  args: string[]
  device: EngineDevice
  /** A folder put at the END of PYTHONPATH (the app's own lpips folder for a verification), so nothing is shadowed. */
  extraPythonPath?: string | null
  /** `build` only: the checksum of the model the app just made (shaCacheText); `verify` finds its own in the run folder. */
  shaCache?: string | null
}

/** A variable of an environment, its name matched without regard to case (as Windows does). */
function envValue(env: NodeJS.ProcessEnv, name: string): string | undefined {
  const key = Object.keys(env).find((k) => k.toLowerCase() === name.toLowerCase())
  return key === undefined ? undefined : env[key]
}

/** The ComfyUI user folder of a run (RULZ_MQO_USER_DIR). */
export function comfyUserDir(cwd: string): string {
  return win32.join(cwd, 'comfy-user')
}

/** What the process host starts for one engine run. No memory limit: the engine's memory guard watches memory. */
export function engineSpec(s: Pick<OwnServerSettings, 'comfyDir' | 'python'>, o: EngineSpecOptions, base?: NodeJS.ProcessEnv): ChildSpec {
  if (!o.args.length) throw new Error('No engine command was given.')
  const gpu = o.device.kind === 'gpu' ? o.device : null
  if (gpu && (!Number.isInteger(gpu.index) || gpu.index < 0 || !gpu.name.trim())) throw new Error('The GPU of the run has no index or name, so the run was not started.')
  return {
    python: pythonOf(s),
    args: [win32.join(o.helpersDir, MQO_WRAPPER), ...o.args],
    cwd: o.cwd,
    env: pythonEnv(
      {
        HF_HUB_OFFLINE: '1',
        RULZ_MQO_USER_DIR: comfyUserDir(o.cwd),
        MQO_COMFY_ROOT: comfyDirOf(s),
        // A CPU run sees no GPU. A GPU run gets no inherited value: mqo's comfy_env picks the card by its index (PCI bus
        // order, CUDA_DEVICE_ORDER from pythonEnv, so the index is nvidia-smi's), and the wrapper checks its name.
        CUDA_VISIBLE_DEVICES: gpu ? undefined : '-1',
        // Only a GPU run asks the wrapper to check the card's name; an inherited value never reaches a CPU run.
        RULZ_EXPECT_GPU: gpu ? gpu.name.trim() : undefined,
        // Also the card's UUID when nvidia-smi gave it; never inherited (a CPU run or a card without one has none).
        RULZ_EXPECT_GPU_UUID: gpu?.uuid ? gpu.uuid : undefined,
        // Two cards with this name: the name alone proves nothing, so the wrapper must be able to read the UUID.
        RULZ_GPU_NAME_SHARED: gpu?.nameShared ? '1' : undefined,
        // Never inherited: only a build whose model was just checksummed by the app has one.
        RULZ_SHA_CACHE: o.args[0] === 'build' && o.shaCache ? o.shaCache : undefined,
        ...(o.extraPythonPath ? { PYTHONPATH: withLpipsPath(envValue(base ?? process.env, 'PYTHONPATH'), o.extraPythonPath) } : {})
      },
      base
    )
  }
}

/** The three cloud keys as a run gets them; null or missing = none. Main process only. */
export type KeyValues = Partial<Record<QuantKeyName, string | null>>

/**
 * The key variables of an engine run that may go online. All three names are always set: the engine takes a name that is
 * set, even to nothing, before any key file on this PC, so a blank value keeps a token the user did not confirm (or that
 * this app does not know about) from being picked up there and sent to a rented machine.
 */
export function keyEnv(keys: KeyValues): Record<QuantKeyName, string> {
  return { VAST_API_KEY: keys.VAST_API_KEY ?? '', HF_TOKEN: keys.HF_TOKEN ?? '', CIVITAI_TOKEN: keys.CIVITAI_TOKEN ?? '' }
}

/** PATH with Windows' own OpenSSH first: a Git ssh or scp found before it would read `C:\x` as a host name. */
export function sshFirstPath(path: string | undefined, sshDir: string): string {
  return path ? `${sshDir};${path}` : sshDir
}

export interface OnlineSpecOptions {
  helpersDir: string
  cwd: string
  /** The program: exactly the arguments of `python -m mqo` (through mqo_run.py), or `script` with its own arguments. */
  args: string[]
  /** A script of engine/win to run instead of mqo_run.py; it finds the engine through PYTHONPATH. */
  script?: string
  engineDir?: string
  keys: KeyValues
  /** A rental: the private key file for ssh and scp. */
  sshKeyFile?: string
}

/**
 * An engine run that goes online: a rental, its price check, the source and node-pack checks, the rental check. No GPU of
 * this PC, no HF_HUB_OFFLINE, and the keys only in the environment (never an argument or a file).
 */
export function onlineSpec(s: Pick<OwnServerSettings, 'comfyDir' | 'python'>, o: OnlineSpecOptions, base: NodeJS.ProcessEnv = process.env): ChildSpec {
  if (!o.args.length) throw new Error('No engine command was given.')
  return {
    python: pythonOf(s),
    args: [win32.join(o.helpersDir, o.script ?? MQO_WRAPPER), ...o.args],
    cwd: o.cwd,
    env: pythonEnv(
      {
        ...keyEnv(o.keys),
        // Another name for HF_TOKEN: the app has looked at it already, and a blank HF_TOKEN must stay blank.
        HUGGING_FACE_HUB_TOKEN: undefined,
        HF_HUB_OFFLINE: undefined,
        CUDA_VISIBLE_DEVICES: '-1',
        RULZ_EXPECT_GPU: undefined,
        RULZ_EXPECT_GPU_UUID: undefined,
        RULZ_GPU_NAME_SHARED: undefined,
        RULZ_SHA_CACHE: undefined,
        RULZ_MQO_USER_DIR: comfyUserDir(o.cwd),
        MQO_COMFY_ROOT: comfyDirOf(s),
        PATH: sshFirstPath(envValue(base, 'PATH'), opensshDir(base)),
        MQO_SSH_KEY: o.sshKeyFile,
        // A rental whose backup (the engine's reaper) could not outlive this app is refused by the engine.
        MQO_REAPER_MUST_OUTLIVE: '1',
        ...(o.engineDir ? { PYTHONPATH: o.engineDir } : {})
      },
      base
    )
  }
}

/**
 * Watches the lines of one run for the memory-guard rule (see the top of this file). `onViolation` is called once,
 * at the moment the run must be stopped.
 */
export class GuardWatch {
  /** The wrapper's RULZ_GUARD_OK marker, once seen on stderr. */
  guardLine: string | null = null
  failure: string | null = null

  constructor(
    private readonly command: string,
    private readonly isProgress: (line: string) => boolean,
    private readonly onViolation: (message: string) => void
  ) {}

  /** The command loads models, so mqo must start its guard. */
  get guarded(): boolean {
    return GUARDED_COMMANDS.has(this.command)
  }

  line(line: string, stream: 'out' | 'err'): void {
    if (this.failure) return
    // Everything the rule looks at comes on stderr: stdout carries model and node output, which could imitate it.
    // mqo_run.py exits 88 by itself when the guard does not start, so stdout progress needs no timing guess.
    if (stream !== 'err') return
    if (line.includes(GUARD_OFF)) return this.fail()
    if (!this.guardLine && GUARD_OK_RE.test(line.trim())) {
      this.guardLine = line.trim()
      return
    }
    // The marker comes on stderr: a progress line on the same pipe proves it was not printed first.
    if (this.guarded && !this.guardLine && this.isProgress(line)) this.fail()
  }

  /** After the process ended: a guarded command that exited 0 without the marker failed too. */
  end(code: number | null): string | null {
    if (!this.failure && this.guarded && code === 0 && !this.guardLine) this.failure = GUARD_MISSING_MESSAGE
    return this.failure
  }

  private fail(): void {
    if (this.failure) return
    this.failure = GUARD_MISSING_MESSAGE
    this.onViolation(this.failure)
  }
}

const lastMatch = (lines: string[], re: RegExp): RegExpExecArray | null => {
  for (let i = lines.length - 1; i >= 0; i--) {
    const m = re.exec(lines[i])
    if (m) return m
  }
  return null
}

const nonEmpty = (lines: string[]): string[] => lines.map((l) => l.trimEnd()).filter((l) => l.trim() !== '')

/**
 * What a failed engine run means, as a plain sentence. `lines` = the run's output lines (stdout and stderr, in order);
 * `guardLine` = the guard's "stop at" line when it was printed.
 */
export function engineExitMessage(code: number | null, lines: string[], guardLine: string | null): string {
  const text = lines.join('\n')
  if (code === EXIT_MEMORY_GUARD) {
    const breach = lastMatch(lines, /RAM guard stopped the run \(exit 86\):\s*(.*)$/)?.[1]?.trim()
    const m = guardLine ? GUARD_OK_RE.exec(guardLine.trim()) : null
    const gb = (n: string): string => `${(Number(n) / 1024 ** 3).toFixed(1)} GB`
    const limit = m ? `stop at ${gb(m[1])} used by mqo or under ${gb(m[2])} available` : null
    return limit
      ? `The memory guard stopped the run before this PC ran out of memory (its limit: ${limit}).${breach ? ` ${breach}.` : ''} Close other programs and try again.`
      : `The memory guard stopped the run before it began${breach ? `: ${breach}.` : '.'} Close other programs and try again.`
  }
  if (code === EXIT_WRONG_GPU) {
    const m = lastMatch(lines, /wrong GPU: expected (.*), got (.*)$/)
    return m
      ? `The run was stopped before any model was loaded: the engine sees the GPU "${m[2].trim()}", not the chosen "${m[1].trim()}".`
      : 'The run was stopped before any model was loaded: the engine could not confirm that it uses the chosen GPU.'
  }
  if (code === EXIT_ENGINE_CHANGED) {
    // mqo_run.py: the engine has no guard it knows, or the guard did not start.
    const why = lastMatch(lines, /mqo_run:\s*(.*)$/)?.[1]?.trim()
    // A checked engine error (a bad job file, say) ended the command before it started the guard: that is the problem.
    const checked = mqoErrorMessage(text)
    if (checked) return `mqo: ${checked}`
    return `The memory guard could not be set up, so the run was refused${why ? `: ${why}` : ''}. Reinstall the app if this happens again.`
  }
  const mqo = mqoErrorMessage(text)
  if (code === 2) return mqo ? `mqo: ${mqo}` : 'mqo stopped with a checked error.'
  if (code === 130) return 'The run was interrupted.'
  const rest = nonEmpty(lines)
  if (ranOutOfMemory(code, rest[rest.length - 1] ?? '')) return 'The run was stopped because this PC ran out of memory. Close other programs and try again.'
  const tail = rest.slice(-40).join('\n')
  const head = code === null ? 'mqo did not finish' : `mqo crashed (exit code ${code})`
  return tail ? `${head}. Last log lines:\n${tail}` : `${head}.`
}

/** The message of a failed short call (`mqo inspect`): mqo's own error, else the last lines. */
export function engineQuickFailure(code: number | null, lines: string[]): string {
  const mqo = mqoErrorMessage(lines.join('\n'))
  if (mqo) return mqo
  if (code === null) return 'The engine did not answer in time.'
  if (code === EXIT_ENGINE_CHANGED || code === EXIT_MEMORY_GUARD || code === EXIT_WRONG_GPU) return engineExitMessage(code, lines, null)
  const tail = nonEmpty(lines).slice(-6).join('\n')
  return tail ? `mqo stopped (exit code ${code}): ${tail}` : `mqo stopped (exit code ${code}).`
}

export interface EngineRunHooks {
  /** The mqo command (the first argument): decides whether the guard must be seen. */
  command: string
  /** Every output line (keys already masked), with its stream. */
  onLine?: (line: string, stream: 'out' | 'err') => void
  /** Whether a line is a progress line of this command. */
  isProgress?: (line: string) => boolean
  /** Hides secrets in each line before it is kept, logged or parsed. */
  mask?: (text: string) => string
  /** Stops the run after this long (then `timedOut`). */
  timeoutMs?: number
}

export interface EngineOutcome {
  code: number | null
  /** The process could not be ended, so it is not known whether it ended (keep its files). */
  lost: boolean
  /** Everything it printed on stdout (masked). */
  stdout: string
  /** The last lines of both streams, in order (masked). */
  lines: string[]
  guardLine: string | null
  /** Set when the memory-guard rule failed the run (it was stopped). */
  guardFailure: string | null
  timedOut: boolean
}

const MAX_STDOUT = 64 * 1024 * 1024
const MAX_LINES = 400

/**
 * Runs one engine command to its end through the process host. Like childRun.runChild, but both streams are read line
 * by line, and the memory-guard rule stops the run as soon as it fails. A cancel goes through stopChild(state) as
 * before; a run cancelled before it started starts nothing.
 */
export async function runEngine(state: ChildState, ctx: ChildContext, spec: ChildSpec, h: EngineRunHooks): Promise<EngineOutcome> {
  if (state.cancelled) return { code: null, lost: false, stdout: '', lines: [], guardLine: null, guardFailure: null, timedOut: false }
  let hosted: HostedProcess
  try {
    hosted = (ctx.start ?? ((s) => startHostedProcess(s)))(hostedSpecOf(spec, ctx.helpersDir))
  } catch (e) {
    throw new Error(`The engine could not be started: ${(e as Error).message}`)
  }
  let lost = false
  let giveUp: () => void = () => undefined
  const gaveUp = new Promise<void>((resolve) => {
    giveUp = () => {
      lost = true
      resolve()
    }
  })
  const proc: Proc = { hosted, exited: false, stopping: false, giveUp: () => giveUp() }
  state.proc = proc
  const mask = h.mask ?? ((t: string) => t)
  let stdout = ''
  const lines: string[] = []
  const guard = new GuardWatch(h.command, h.isProgress ?? (() => false), () => void stopChild(state, ctx))
  const handle = (raw: string, stream: 'out' | 'err'): void => {
    const line = mask(raw.replace(/\0/g, ''))
    if (stream === 'out' && stdout.length < MAX_STDOUT) stdout += `${line}\n`
    lines.push(line)
    if (lines.length > MAX_LINES) lines.splice(0, lines.length - MAX_LINES)
    guard.line(line, stream)
    h.onLine?.(line, stream)
  }
  const out = new LineSplitter()
  const err = new LineSplitter()
  // Attached in the same tick as the start: nothing is buffered before a listener exists.
  hosted.on('stdout', (text: string) => {
    for (const l of out.push(text)) handle(l, 'out')
  })
  hosted.on('stderr', (text: string) => {
    for (const l of err.push(text)) handle(l, 'err')
  })
  let timedOut = false
  const timer = h.timeoutMs
    ? setTimeout(() => {
        timedOut = true
        void stopChild(state, ctx)
      }, h.timeoutMs)
    : null
  const exit = await Promise.race([hosted.done, gaveUp.then(() => null)])
  if (timer) clearTimeout(timer)
  if (lost) {
    hosted.closeStdin()
    proc.exited = true
    state.proc = null
    guard.end(null)
    return { code: null, lost: true, stdout, lines, guardLine: guard.guardLine, guardFailure: guard.failure, timedOut }
  }
  for (const l of out.flush()) handle(l, 'out')
  for (const l of err.flush()) handle(l, 'err')
  proc.exited = true
  state.proc = null
  // The host could not start the program (its own message), unless the run was cancelled meanwhile.
  const startError = await hosted.started.then(
    () => null,
    (e: unknown) => e as Error
  )
  // A run this side stopped (the guard rule, the timeout) reports that instead.
  if (startError && !state.cancelled && !guard.failure && !timedOut) {
    guard.end(null)
    throw new Error(startError.message)
  }
  const code = exit ? exit.code : null
  const guardFailure = guard.end(code)
  return { code, lost: false, stdout, lines, guardLine: guard.guardLine, guardFailure, timedOut }
}

/** sha256 of a file, read in large pieces; stops (AbortError) when `signal` fires. */
export async function sha256File(path: string, signal?: AbortSignal): Promise<string> {
  const hash = createHash('sha256')
  const stream = createReadStream(path, { highWaterMark: 8 * 1024 * 1024 })
  const abort = (): void => {
    stream.destroy(Object.assign(new Error('The checksum was stopped.'), { name: 'AbortError' }))
  }
  if (signal?.aborted) abort()
  signal?.addEventListener('abort', abort, { once: true })
  try {
    for await (const chunk of stream) hash.update(chunk as Buffer)
  } finally {
    signal?.removeEventListener('abort', abort)
  }
  if (signal?.aborted) throw Object.assign(new Error('The checksum was stopped.'), { name: 'AbortError' })
  return hash.digest('hex')
}

/** The engine's own checksum file in a run folder (mqo pipeline.py build_all). */
export const SHA_CACHE_FILE = 'model.sha256.json'

/** What tells one state of a file from another; bigint, because a modification time in ns does not fit a number. */
export interface FileIdentity {
  dev: bigint
  ino: bigint
  size: bigint
  mtimeNs: bigint
  /** Moves with every write, also when a program puts the old modification time back. */
  ctimeNs: bigint
}

export async function fileIdentity(path: string): Promise<FileIdentity | null> {
  const st = await fs.stat(path, { bigint: true }).catch(() => null)
  return st?.isFile() ? { dev: st.dev, ino: st.ino, size: st.size, mtimeNs: st.mtimeNs, ctimeNs: st.ctimeNs } : null
}

export function sameIdentity(a: FileIdentity, b: FileIdentity): boolean {
  return a.dev === b.dev && a.ino === b.ino && a.size === b.size && a.mtimeNs === b.mtimeNs && a.ctimeNs === b.ctimeNs
}

/**
 * The text of the engine's checksum file (mqo inspect_model.file_sha256): it is used only while path, size and mtime_ns
 * all match. Null when `sha` is no sha256. Written by hand: JSON.stringify has no bigint, and a number loses digits.
 */
export function shaCacheText(path: string, id: Pick<FileIdentity, 'size' | 'mtimeNs'>, sha: string): string | null {
  if (!/^[0-9a-f]{64}$/i.test(sha)) return null
  return `{"path": ${JSON.stringify(win32.normalize(path))}, "size": ${id.size}, "mtime_ns": ${id.mtimeNs}, "sha256": "${sha.toLowerCase()}"}\n`
}

/** The sha256 in such a text (the app's or the engine's), when it is about this path and this state of the file; else null. */
export function readShaCacheText(text: string, path: string, id: Pick<FileIdentity, 'size' | 'mtimeNs'>): string | null {
  let o: { path?: unknown; size?: unknown; sha256?: unknown } | null
  try {
    o = JSON.parse(text)
  } catch {
    return null
  }
  if (o?.path !== win32.normalize(path) || o.size !== Number(id.size)) return null
  // From the text: a time in ns is too long for JSON.parse.
  if (/"mtime_ns": ?(\d+)/.exec(text)?.[1] !== String(id.mtimeNs)) return null
  return typeof o.sha256 === 'string' && /^[0-9a-f]{64}$/i.test(o.sha256) ? o.sha256 : null
}

/**
 * Checks the bundled engine in place: every file MQO_VERSION.json lists, byte for byte (the same hashes the manifest
 * test checks). No copy is made: mqo_run.py imports the engine from the app's own engine folder.
 */
export async function verifyEngineFiles(engineDir: string, manifest: EngineManifest, read: (path: string) => Promise<Buffer> = (p) => fs.readFile(p)): Promise<void> {
  for (const name of Object.keys(manifest.files).sort()) {
    const path = win32.join(engineDir, ...name.split('/'))
    let bytes: Buffer
    try {
      bytes = await read(path)
    } catch {
      throw new Error(`The bundled engine file ${name} is missing (${path}). Reinstall the app.`)
    }
    if (createHash('sha256').update(bytes).digest('hex') !== manifest.files[name]) {
      throw new Error(`The bundled engine file ${name} does not match its checksum. Reinstall the app.`)
    }
  }
}

/** Checks that the Windows helpers of an engine run are there (mqo_run.py, winhost.py, ctrlc.py). */
export async function checkEngineHelpers(helpersDir: string, statFile: (path: string) => Promise<{ isFile(): boolean }> = (p) => fs.stat(p)): Promise<void> {
  for (const name of ENGINE_HELPERS) {
    const path = win32.join(helpersDir, name)
    const st = await statFile(path).catch(() => null)
    if (!st?.isFile()) throw new Error(`The engine's Windows helper ${name} is missing from this app (${path}). Reinstall the app.`)
  }
}
