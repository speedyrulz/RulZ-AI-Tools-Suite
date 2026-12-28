// Converts a Hugging Face PEFT LoRA folder to a GGUF adapter with llama.cpp's convert_lora_to_gguf.py.
import { spawn, type ChildProcess } from 'node:child_process'
import { randomBytes } from 'node:crypto'
import { existsSync, promises as fs, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, isAbsolute, join } from 'node:path'
import type { AdapterConvertRequest, AdapterConvertResult, AdapterConverterStatus } from '@shared/types'
import type { CheckoutLock } from '../engine/checkoutLock'
import { killTree } from '../engine/process'
import type { PythonCommand } from '../re/python'
import { configModelType, fetchHfConfig, hfRepoId, isInklingType, renameInklingSafetensors, rewriteTargetModules } from './inklingAdapter'

const SCRIPT_NAME = 'convert_lora_to_gguf.py'
/** How many folders above llama-server.exe are searched for the script. */
const MAX_LEVELS = 6
const LOG_TAIL = 40

/** Finds the converter in the llama.cpp checkout the engine's llama-server.exe was built from. */
export function findConverterScript(exePath: string, exists: (p: string) => boolean = existsSync): string | null {
  let dir = dirname(exePath)
  for (let level = 0; level <= MAX_LEVELS; level++) {
    const candidate = join(dir, SCRIPT_NAME)
    if (exists(candidate)) return candidate
    const up = dirname(dir)
    if (up === dir) break
    dir = up
  }
  return null
}

/** A plain file name ending in .gguf: no folders, no '..', none of the characters Windows forbids. Empty when nothing is left. */
export function sanitizeOutName(name: string): string {
  const base = name
    .trim()
    .split(/[\\/]/)
    .pop()!
    // eslint-disable-next-line no-control-regex
    .replace(/[<>:"|?*{},\u0000-\u001f]/g, '')
    .replace(/\.{2,}/g, '.')
    .replace(/[. ]+$/, '')
    .trim()
  const stem = base.replace(/\.gguf$/i, '').replace(/^\.+/, '')
  if (!stem || /^(con|prn|aux|nul|com\d|lpt\d)$/i.test(stem)) return ''
  return `${stem}.gguf`
}

/** Arguments after the Python command's own: the script, then its options. */
export function buildConvertArgs(script: string, req: AdapterConvertRequest, outPath: string): string[] {
  const args = [script, req.peftDir, '--outfile', outPath, '--outtype', req.outType]
  if (req.baseDir.trim()) args.push('--base', req.baseDir)
  else if (req.baseModelId.trim()) args.push('--base-model-id', req.baseModelId.trim())
  return args
}

export interface ConverterDeps {
  /** The llama-server.exe the engine uses; throws when there is none. */
  resolveExe: () => Promise<string>
  getModelsDir: () => string
  findPython: () => Promise<PythonCommand | null>
  /** One output line, as it comes. */
  onLog: (line: string) => void
  /** After a successful conversion, so the library picks the new file up. */
  onConverted: () => void
  /** Starts the process; injectable for tests. */
  spawnProcess?: (command: string, args: string[], cwd: string) => ChildProcess
  /** Finds the script from the exe; injectable for tests. */
  findScript?: (exePath: string) => string | null
  /** For reading the base model's config.json from Hugging Face; without it nothing is fetched. */
  fetch?: typeof fetch
  /** The Hugging Face token, sent to huggingface.co only. */
  hfToken?: () => Promise<string | null>
  /** The folder temporary folders are made in; default is the system's temp folder. */
  tempDir?: () => string
  /** Shared with the llama.cpp updater's git steps (src/main/engine/checkoutLock.ts); without it nothing is checked. */
  checkoutLock?: CheckoutLock
}

const fail = (error: string, logTail: string[] = []): AdapterConvertResult => ({ ok: false, error, logTail })

/**
 * With neither a base folder nor a model id chosen, the base named in adapter_config.json becomes an explicit
 * `--base-model-id` (a plain owner/name id) or `--base` (a folder on a local drive), so convert_lora_to_gguf.py never reads
 * base_model_name_or_path itself: a UNC path there would make Windows hand the user's NTLM hash to that host. Anything else,
 * including a file this parser reads differently from Python's, stops the conversion (fail closed).
 */
export async function pinAdapterBase(req: AdapterConvertRequest): Promise<{ req: AdapterConvertRequest } | { error: string }> {
  if (req.baseDir.trim() || req.baseModelId.trim()) return { req }
  const ask = 'Choose the base model folder or give its Hugging Face model id.'
  let named: unknown
  try {
    const raw = await fs.readFile(join(req.peftDir, 'adapter_config.json'), 'utf8')
    named = (JSON.parse(raw.charCodeAt(0) === 0xfeff ? raw.slice(1) : raw) as { base_model_name_or_path?: unknown } | null)?.base_model_name_or_path
  } catch {
    return { error: `adapter_config.json could not be read to find the base model. ${ask}` }
  }
  if (typeof named !== 'string' || !named) return { error: `adapter_config.json does not name its base model. ${ask}` }
  if (hfRepoId(named) === named) return { req: { ...req, baseModelId: named } }
  if (named === named.trim() && isAbsolute(named) && isLocalDrivePath(named)) return { req: { ...req, baseDir: named } }
  return { error: `adapter_config.json names a base model that is neither a Hugging Face model id nor a folder on a local drive, so it is not used. ${ask}` }
}

/** A path on a local drive (`C:\...`, or `/...` outside Windows); never a UNC or device path. */
export function isLocalDrivePath(p: string, platform: NodeJS.Platform = process.platform): boolean {
  if (/^[\\/]{2}/.test(p)) return false
  if (platform === 'win32') return /^[A-Za-z]:[\\/]/.test(p)
  return p.startsWith('/')
}

/** Cuts a stream into lines; flush() gives the last, unterminated one. */
function lineSplitter(push: (line: string) => void): { feed: (chunk: Buffer | string) => void; flush: () => void } {
  let pending = ''
  return {
    feed: (chunk) => {
      pending += String(chunk)
      const parts = pending.split(/\r\n|\n|\r/)
      pending = parts.pop() ?? ''
      for (const l of parts) if (l.trim()) push(l)
    },
    flush: () => {
      if (pending.trim()) push(pending)
      pending = ''
    }
  }
}

export class AdapterConverter {
  private current: { proc: ChildProcess; cancelled: boolean; tmpPath: string } | null = null
  /** Set from the check for a running conversion until it ends, so two calls can't both pass it. */
  private busy = false
  /** A cancel that came before the process existed. */
  private cancelPending = false
  /** The temporary folder of the running conversion (renamed adapter, fetched base config); deleted when it ends. */
  private tempRoot: string | null = null

  constructor(private readonly deps: ConverterDeps) {}

  async status(): Promise<AdapterConverterStatus> {
    let script: string | null = null
    let exeError = ''
    try {
      script = (this.deps.findScript ?? findConverterScript)(await this.deps.resolveExe())
      if (!script) exeError = `${SCRIPT_NAME} was not found in the llama.cpp folder next to the llama-server the app uses.`
    } catch {
      exeError = 'llama-server was not found, so the converter next to it cannot be located. Set the engine path in Settings.'
    }
    const py = await this.deps.findPython()
    const python = py ? [py.command, ...py.args].join(' ') : null
    const problems = [exeError, py ? '' : 'Python 3.8 or newer was not found.'].filter(Boolean)
    return { available: !!script && !!py, python, script, ...(problems.length ? { error: problems.join(' ') } : {}) }
  }

  cancel(): void {
    if (!this.current) {
      if (this.busy) this.cancelPending = true
      return
    }
    this.current.cancelled = true
    killTree(this.current.proc.pid)
  }

  /** For app quit: kills the Python process tree now and deletes the temporary file this conversion owns. */
  disposeSync(): void {
    if (this.busy) this.cancelPending = true
    const cur = this.current
    if (cur) {
      cur.cancelled = true
      killTree(cur.proc.pid, true)
      try {
        // The killed process can hold the file for a moment.
        rmSync(cur.tmpPath, { force: true, maxRetries: 3, retryDelay: 100 })
      } catch {
        // still locked; the library ignores .part files
      }
    }
    this.removeTempRoot()
  }

  private removeTempRoot(): void {
    const root = this.tempRoot
    if (!root) return
    this.tempRoot = null
    try {
      rmSync(root, { recursive: true, force: true, maxRetries: 3, retryDelay: 100 })
    } catch {
      // best effort
    }
  }

  /** A fresh folder inside this conversion's temporary root. */
  private async tempFolder(name: string): Promise<string> {
    if (!this.tempRoot) this.tempRoot = await fs.mkdtemp(join(this.deps.tempDir?.() ?? tmpdir(), 'rulz-convert-'))
    const dir = join(this.tempRoot, name)
    await fs.mkdir(dir, { recursive: true })
    return dir
  }

  async convert(req: AdapterConvertRequest): Promise<AdapterConvertResult> {
    if (this.busy) return fail('Another conversion is still running.')
    const unlock = this.deps.checkoutLock?.take('convert') ?? (() => undefined)
    if (typeof unlock === 'string') return fail(unlock)
    this.busy = true
    this.cancelPending = false
    try {
      return await this.run(req)
    } finally {
      unlock()
      this.removeTempRoot()
      this.busy = false
      this.cancelPending = false
      this.current = null
    }
  }

  /**
   * Inkling 2 adapters trained with Transformers: fetches the base config when no base folder is given (Transformers cannot
   * load inkling2_loop) and renames the attention tensors to llama.cpp's names. Returns the request to convert, or an error.
   */
  private async prepareInkling(req: AdapterConvertRequest, push: (line: string) => void): Promise<{ req: AdapterConvertRequest } | { error: string }> {
    let modelType = ''
    let next = req
    if (req.baseDir.trim()) {
      try {
        modelType = configModelType(await fs.readFile(join(req.baseDir, 'config.json'), 'utf8'))
      } catch {
        modelType = ''
      }
    } else {
      const fetchFn = this.deps.fetch
      // run() has already pinned the adapter's own base name (pinAdapterBase), so this is a model id or path the user gave.
      const named = req.baseModelId.trim()
      if (named && isAbsolute(named)) {
        // Only a drive path is opened: a UNC or device path would make Windows sign in to that host.
        if (!isLocalDrivePath(named)) return { req }
        let localType = ''
        try {
          localType = configModelType(await fs.readFile(join(named, 'config.json'), 'utf8'))
        } catch {
          localType = ''
        }
        if (!isInklingType(localType)) return { req }
        modelType = localType
        next = { ...req, baseDir: named, baseModelId: '' }
        push(`Inkling 2 base config found in ${named}; passed to the converter as the base folder.`)
      } else {
        const id = named ? hfRepoId(named) : null
        if (!fetchFn || !id) return { req }
        const fetched = await this.fetchInklingBase(id, fetchFn, push)
        if ('error' in fetched || !fetched.baseDir) return 'error' in fetched ? fetched : { req }
        modelType = fetched.modelType
        next = { ...req, baseDir: fetched.baseDir, baseModelId: '' }
      }
    }
    return this.renameIfInkling(req, next, modelType, push)
  }

  /** Fetches config.json of an Inkling 2 base model into a temporary folder. No baseDir = not Inkling 2 or not fetched (logged). */
  private async fetchInklingBase(
    id: string,
    fetchFn: typeof fetch,
    push: (line: string) => void
  ): Promise<{ baseDir: string | null; modelType: string } | { error: string }> {
    let text: string
    try {
      const token = (await this.deps.hfToken?.().catch(() => null)) ?? null
      text = await fetchHfConfig(id, fetchFn, token)
    } catch (e) {
      if (this.cancelPending) return { error: 'The conversion was cancelled.' }
      push(`Base config not fetched (${(e as Error).message}); the converter loads it itself.`)
      return { baseDir: null, modelType: '' }
    }
    if (this.cancelPending) return { error: 'The conversion was cancelled.' }
    const modelType = configModelType(text)
    if (!isInklingType(modelType)) {
      push(`Base model type ${modelType || 'unknown'} is not Inkling 2; the converter loads the base config itself.`)
      return { baseDir: null, modelType }
    }
    const base = await this.tempFolder('base')
    await fs.writeFile(join(base, 'config.json'), text)
    push(`Inkling 2 base config fetched from Hugging Face (${id}); passed to the converter as the base folder.`)
    return { baseDir: base, modelType }
  }

  /** With an Inkling 2 base: a renamed copy of the adapter when it has Transformers' names. `req` = the user's request, `next` = with the base. */
  private async renameIfInkling(
    req: AdapterConvertRequest,
    next: AdapterConvertRequest,
    modelType: string,
    push: (line: string) => void
  ): Promise<{ req: AdapterConvertRequest } | { error: string }> {
    if (!isInklingType(modelType)) return { req: next }

    const src = join(req.peftDir, 'adapter_model.safetensors')
    if (!existsSync(src)) return { req: next }
    const peft = await this.tempFolder('adapter')
    const out = join(peft, 'adapter_model.safetensors')
    let count: number
    try {
      count = await renameInklingSafetensors(src, out, () => this.cancelPending || !!this.current?.cancelled)
    } catch (e) {
      return { error: (e as Error).message }
    }
    if (count === 0) {
      await fs.rm(peft, { recursive: true, force: true }).catch(() => undefined)
      return { req: next }
    }
    const cfgText = await fs.readFile(join(req.peftDir, 'adapter_config.json'), 'utf8')
    await fs.writeFile(join(peft, 'adapter_config.json'), rewriteTargetModules(cfgText))
    for (const extra of ['tokenizer_config.json', 'chat_template.jinja']) {
      if (existsSync(join(req.peftDir, extra))) await fs.copyFile(join(req.peftDir, extra), join(peft, extra)).catch(() => undefined)
    }
    push(`Inkling 2 adapter: renamed ${count} tensors to llama.cpp's names (a copy; your folder is not changed).`)
    return { req: { ...next, peftDir: peft } }
  }

  private async run(asked: AdapterConvertRequest): Promise<AdapterConvertResult> {
    const py = await this.deps.findPython()
    const status = await this.status()
    if (!status.available || !status.script || !py) return fail(status.error ?? 'The converter is not available.')

    if (!asked.peftDir || !existsSync(join(asked.peftDir, 'adapter_config.json'))) {
      return fail('The adapter folder has no adapter_config.json.')
    }
    const pinned = await pinAdapterBase(asked)
    if ('error' in pinned) return fail(pinned.error)
    const req = pinned.req
    // The script reads the base model's config.json, which a pack does not have.
    if ([req.baseDir, req.baseModelId].some((b) => /\.basalt[\\/]*$/i.test(b.trim()))) {
      return fail("The base model is a Basalt pack, which cannot be used for a conversion. Choose the original model's Hugging Face folder or give its model id.")
    }
    if (req.baseDir.trim() && !existsSync(join(req.baseDir, 'config.json'))) return fail('The base model folder has no config.json.')
    const outName = sanitizeOutName(req.outName)
    if (!outName) return fail('Give the result a file name.')
    const modelsDir = this.deps.getModelsDir()
    if (!modelsDir || !existsSync(modelsDir)) return fail('The models folder does not exist.')
    const outPath = join(modelsDir, outName)
    // Refusing instead of overwriting also means a partial file left by a failure is always ours to delete.
    if (existsSync(outPath)) return fail(`${outName} already exists in the models folder; choose another name.`)

    // Written under a name the library watcher ignores, then linked into place, so a file that appears
    // under the final name in the meantime is never overwritten or deleted.
    const tmpPath = join(modelsDir, `${outName}.${randomBytes(4).toString('hex')}.part`)
    const tail: string[] = []
    const push = (line: string): void => {
      tail.push(line)
      if (tail.length > LOG_TAIL) tail.shift()
      this.deps.onLog(line)
    }
    let effective = req
    try {
      const prepared = await this.prepareInkling(req, push)
      if ('error' in prepared) return fail(prepared.error, tail)
      effective = prepared.req
    } catch (e) {
      return fail(`Could not prepare the adapter: ${(e as Error).message}`, tail)
    }
    const args = [...py.args, ...buildConvertArgs(status.script, effective, tmpPath)]
    push(`$ ${py.command} ${args.join(' ')}`)
    if (this.cancelPending) return fail('The conversion was cancelled.', tail)

    const cwd = dirname(status.script)
    let proc: ChildProcess
    try {
      proc = this.deps.spawnProcess
        ? this.deps.spawnProcess(py.command, args, cwd)
        : spawn(py.command, args, {
            cwd,
            // UTF-8 so non-ASCII file names and messages survive Windows' code page.
            env: { ...process.env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8' },
            windowsHide: true,
            stdio: ['ignore', 'pipe', 'pipe']
          })
    } catch (err) {
      return fail(`Could not start Python: ${(err as Error).message}`, tail)
    }
    const run = { proc, cancelled: false, tmpPath }
    this.current = run

    const out = lineSplitter(push)
    const err = lineSplitter(push)
    proc.stdout?.setEncoding?.('utf8')
    proc.stderr?.setEncoding?.('utf8')
    proc.stdout?.on('data', out.feed)
    proc.stderr?.on('data', err.feed)

    const code = await new Promise<number | null | Error>((resolve) => {
      proc.once('error', (e) => resolve(e))
      proc.once('close', (c) => resolve(c))
    })
    out.flush()
    err.flush()

    const written = existsSync(tmpPath)
    if (code === 0 && written && !run.cancelled) {
      try {
        await fs.link(tmpPath, outPath)
      } catch (e) {
        const taken = (e as NodeJS.ErrnoException).code === 'EEXIST'
        // exFAT, FAT and some shares cannot hard-link: rename the file into place instead, unless the name is taken.
        let moved = false
        if (!taken && !existsSync(outPath)) {
          try {
            await fs.rename(tmpPath, outPath)
            moved = true
          } catch {
            // reported below
          }
        }
        if (!moved) {
          await fs.rm(tmpPath, { force: true }).catch(() => undefined)
          return fail(taken ? `${outName} appeared in the models folder during the conversion; choose another name.` : `Could not move the result into place: ${(e as Error).message}`, tail)
        }
        this.deps.onConverted()
        return { ok: true, outPath, logTail: tail }
      }
      await fs.rm(tmpPath, { force: true }).catch(() => undefined)
      this.deps.onConverted()
      return { ok: true, outPath, logTail: tail }
    }
    // Only our own temporary file is deleted, never the final name.
    if (written) await fs.rm(tmpPath, { force: true }).catch(() => undefined)
    if (run.cancelled) return fail('The conversion was cancelled.', tail)
    if (code instanceof Error) return fail(`Could not start Python: ${code.message}`, tail)
    if (code === 0) return fail('The converter finished without writing the file.', tail)
    return fail(`The converter stopped with exit code ${code}. The last output lines show why (a missing Python package is the usual cause).`, tail)
  }
}
