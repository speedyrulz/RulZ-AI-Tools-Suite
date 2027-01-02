// Voice in and out (0.81.0). Dictation: whisper.cpp's whisper-server, started on first use on this PC only and stopped
// after ten idle minutes. Read-aloud: llama.cpp's llama-tts (from the engine's folder) with OuteTTS and WavTokenizer,
// one run per sentence group, each part's WAV sent to the window as soon as it is made. Downloads of the whisper.cpp
// build and the models go to the app's data folder.
import { spawn, type ChildProcess } from 'node:child_process'
import { randomBytes } from 'node:crypto'
import { existsSync, promises as fs } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, dirname, join } from 'node:path'
import { cutAt } from '@shared/tools'
import {
  cleanTranscript,
  isWav,
  speakableText,
  speechParts,
  TTS_FILES,
  WHISPER_MODELS,
  WHISPER_REPO,
  type VoiceDownload,
  type VoiceGet,
  type VoiceSettings,
  type VoiceStatus
} from '@shared/voice'
import { engineEnv, freePort, killTree } from '../engine/process'
import { downloadFile, hfFileInfo, pickWhisperAsset } from './download'

const EXE = process.platform === 'win32' ? '.exe' : ''
const IDLE_MS = 10 * 60_000
const MAX_WAV_BYTES = 50 * 1024 * 1024
/** Names the folder of the whisper.cpp build downloaded last. */
const LAST_BUILD = 'last-build.txt'
const MAX_SPEAK_CHARS = 20_000

export interface VoiceDeps {
  dataDir: string
  settings: () => VoiceSettings
  /** llama-server of the engine (llama-tts is next to it); throws when there is none. */
  resolveEngineExe: () => Promise<string>
  onAudio: (e: { id: string; part: number; wav: Uint8Array; last: boolean }) => void
  onDownload: (d: VoiceDownload | null) => void
  fetch?: typeof fetch
  spawnProcess?: (cmd: string, args: string[], opts: { cwd?: string; env: NodeJS.ProcessEnv }) => ChildProcess
  /** Unpacks a zip into a folder (Windows: tar.exe). */
  unzip?: (zip: string, dir: string) => Promise<void>
}

/** whisper-server's arguments. */
export function whisperArgs(model: string, port: number, language: string, gpu: boolean): string[] {
  const a = ['-m', model, '--host', '127.0.0.1', '--port', String(port), '-l', language || 'auto']
  if (!gpu) a.push('-ng')
  return a
}

/** llama-tts's arguments for one part. */
export function ttsArgs(model: string, vocoder: string, text: string, out: string, gpuLayers: number): string[] {
  return ['-m', model, '-mv', vocoder, '-p', text, '-o', out, '--n-gpu-layers', String(gpuLayers)]
}

/** Finds a file by name under a folder (a few levels down), or null. */
export async function findFile(root: string, name: string, depth = 4): Promise<string | null> {
  let entries: import('node:fs').Dirent[]
  try {
    entries = await fs.readdir(root, { withFileTypes: true })
  } catch {
    return null
  }
  const hit = entries.find((e) => e.isFile() && e.name.toLowerCase() === name.toLowerCase())
  if (hit) return join(root, hit.name)
  if (depth <= 0) return null
  for (const e of entries.filter((x) => x.isDirectory()).sort((a, b) => b.name.localeCompare(a.name, undefined, { numeric: true }))) {
    const f = await findFile(join(root, e.name), name, depth - 1)
    if (f) return f
  }
  return null
}

function run(proc: ChildProcess): Promise<{ code: number | null; tail: string }> {
  return new Promise((resolve) => {
    const lines: string[] = []
    const keep = (d: Buffer | string): void => {
      for (const l of String(d).split(/\r?\n/)) if (l.trim()) lines.push(l)
      if (lines.length > 12) lines.splice(0, lines.length - 12)
    }
    proc.stdout?.on('data', keep)
    proc.stderr?.on('data', keep)
    proc.once('error', (e) => resolve({ code: null, tail: e.message }))
    proc.once('close', (code) => resolve({ code, tail: lines.slice(-3).join(' ') }))
  })
}

export class VoiceService {
  private whisper: { key: string; ready: Promise<string>; proc: ChildProcess | null } | null = null
  private idle: NodeJS.Timeout | null = null
  private speaking: { id: string; proc: ChildProcess | null; stopped: boolean } | null = null
  private download: { status: VoiceDownload; ctrl: AbortController } | null = null

  constructor(private readonly deps: VoiceDeps) {}

  private get modelsDir(): string {
    return join(this.deps.dataDir, 'models')
  }

  private async whisperServerPath(): Promise<string | null> {
    const s = this.deps.settings().whisperServer.trim()
    if (s) return existsSync(s) ? s : null
    const root = join(this.deps.dataDir, 'whisper')
    // The build downloaded last, also when it is an older or a CPU one; without a record, the newest by name.
    const last = (await fs.readFile(join(root, LAST_BUILD), 'utf8').catch(() => '')).trim()
    return (last && (await findFile(join(root, basename(last)), `whisper-server${EXE}`))) || findFile(root, `whisper-server${EXE}`)
  }

  /** The speech model set by hand, else the one downloaded last: getting another one is how a user changes models. */
  private async whisperModelPath(): Promise<string | null> {
    const s = this.deps.settings().whisperModel.trim()
    if (s) return existsSync(s) ? s : null
    let last: { path: string; at: number } | null = null
    for (const m of WHISPER_MODELS) {
      const path = join(this.modelsDir, m.file)
      const st = await fs.stat(path).catch(() => null)
      if (st?.isFile() && (!last || st.mtimeMs > last.at)) last = { path, at: st.mtimeMs }
    }
    return last?.path ?? null
  }

  private ttsPaths(): { model: string | null; vocoder: string | null } {
    const s = this.deps.settings()
    const pick = (set: string, file: string): string | null => {
      if (set.trim()) return existsSync(set.trim()) ? set.trim() : null
      const p = join(this.modelsDir, file)
      return existsSync(p) ? p : null
    }
    return { model: pick(s.ttsModel, TTS_FILES.model.file), vocoder: pick(s.ttsVocoder, TTS_FILES.vocoder.file) }
  }

  private async ttsTool(): Promise<string | null> {
    try {
      const p = join(dirname(await this.deps.resolveEngineExe()), `llama-tts${EXE}`)
      return existsSync(p) ? p : null
    } catch {
      return null
    }
  }

  async status(): Promise<VoiceStatus> {
    const tts = this.ttsPaths()
    return {
      whisperServer: await this.whisperServerPath(),
      whisperModel: await this.whisperModelPath(),
      ttsTool: await this.ttsTool(),
      ttsModel: tts.model,
      ttsVocoder: tts.vocoder,
      download: this.download ? { ...this.download.status } : null
    }
  }

  // ---- Dictation ----

  private spawn(cmd: string, args: string[], opts: { cwd?: string; env: NodeJS.ProcessEnv }): ChildProcess {
    return this.deps.spawnProcess ? this.deps.spawnProcess(cmd, args, opts) : spawn(cmd, args, { ...opts, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] })
  }

  private startWhisper(server: string, model: string): Promise<string> {
    const s = this.deps.settings()
    const key = `${server}|${model}|${s.language}|${s.whisperGpu}`
    if (this.whisper?.key === key) return this.whisper.ready
    this.stopWhisper()
    const entry: { key: string; ready: Promise<string>; proc: ChildProcess | null } = { key, ready: Promise.resolve(''), proc: null }
    entry.ready = (async () => {
      const port = await freePort()
      // Stopped or replaced meanwhile: a server spawned now would not be tracked, and would hold its memory until the app closes.
      if (this.whisper !== entry) throw new Error('The whisper-server start was cancelled: it was stopped or its settings changed. Try again.')
      const env = { ...engineEnv() }
      // -1 hides the GPUs; an empty value does not on Windows.
      if (!s.whisperGpu) env.CUDA_VISIBLE_DEVICES = '-1'
      const proc = this.spawn(server, whisperArgs(model, port, s.language, s.whisperGpu), { cwd: dirname(server), env })
      entry.proc = proc
      let ended: string | null = null
      void run(proc).then((r) => {
        ended = `whisper-server ended (exit code ${r.code}). ${r.tail}`.trim()
        if (this.whisper === entry) this.whisper = null
      })
      const base = `http://127.0.0.1:${port}`
      const f = this.deps.fetch ?? fetch
      const until = Date.now() + 120_000
      while (Date.now() < until) {
        if (ended) throw new Error(ended)
        try {
          // Any answer means it is listening (the root is its web page).
          await f(`${base}/`, { signal: AbortSignal.timeout(2000) })
          return base
        } catch {
          await new Promise((r) => setTimeout(r, 300))
        }
      }
      throw new Error('whisper-server did not start within 2 minutes.')
    })()
    this.whisper = entry
    entry.ready.catch(() => {
      if (this.whisper === entry) this.stopWhisper()
    })
    return entry.ready
  }

  private stopWhisper(sync = false): void {
    const w = this.whisper
    this.whisper = null
    if (w?.proc) killTree(w.proc.pid, sync)
  }

  /** Stops whisper-server and waits (5 seconds at most) until it has ended. */
  private async endWhisper(): Promise<void> {
    const proc = this.whisper?.proc
    this.stopWhisper()
    if (!proc || proc.exitCode !== null || proc.signalCode !== null) return
    await new Promise<void>((resolve) => {
      const t = setTimeout(resolve, 5000)
      proc.once('exit', () => {
        clearTimeout(t)
        resolve()
      })
    })
  }

  async transcribe(wav: Uint8Array): Promise<{ ok: true; text: string } | { ok: false; error: string }> {
    if (!(wav instanceof Uint8Array) || !isWav(wav)) return { ok: false, error: 'The recording is not a WAV file.' }
    if (wav.length > MAX_WAV_BYTES) return { ok: false, error: 'The recording is too long (about 25 minutes at most).' }
    const server = await this.whisperServerPath()
    if (!server) return { ok: false, error: 'whisper.cpp is not set up: download it in Settings ▸ Voice, or choose your whisper-server.' }
    const model = await this.whisperModelPath()
    if (!model) return { ok: false, error: 'No speech model: download one in Settings ▸ Voice, or choose a ggml .bin file.' }
    if (this.idle) clearTimeout(this.idle)
    try {
      const base = await this.startWhisper(server, model)
      const form = new FormData()
      form.append('file', new Blob([wav as Uint8Array<ArrayBuffer>], { type: 'audio/wav' }), 'speech.wav')
      form.append('response_format', 'json')
      form.append('temperature', '0.0')
      const f = this.deps.fetch ?? fetch
      const res = await f(`${base}/inference`, { method: 'POST', body: form, signal: AbortSignal.timeout(10 * 60_000) })
      const body = await res.text()
      if (!res.ok) return { ok: false, error: `whisper-server answered ${res.status}: ${body.slice(0, 200)}` }
      let text = ''
      try {
        const j = JSON.parse(body) as { text?: unknown; error?: unknown }
        if (typeof j.error === 'string') return { ok: false, error: `whisper-server: ${j.error}` }
        text = typeof j.text === 'string' ? j.text : ''
      } catch {
        text = body
      }
      return { ok: true, text: cleanTranscript(text) }
    } catch (e) {
      return { ok: false, error: (e as Error).message }
    } finally {
      this.idle = setTimeout(() => this.stopWhisper(), IDLE_MS)
      this.idle.unref?.()
    }
  }

  // ---- Read-aloud ----

  async speak(id: string, text: string): Promise<{ ok: true } | { ok: false; error: string }> {
    const tool = await this.ttsTool()
    if (!tool) return { ok: false, error: `llama-tts${EXE} is not next to llama-server${EXE} (build the llama-tts target too).` }
    const { model, vocoder } = this.ttsPaths()
    if (!model || !vocoder) return { ok: false, error: 'The read-aloud models are missing: download them in Settings ▸ Voice, or choose the OuteTTS and WavTokenizer files.' }
    const spoken = speakableText(text)
    const parts = speechParts(spoken.slice(0, cutAt(spoken, MAX_SPEAK_CHARS)))
    if (!parts.length) return { ok: false, error: 'There is nothing to read aloud.' }
    this.stopSpeaking()
    const me = { id, proc: null as ChildProcess | null, stopped: false }
    this.speaking = me
    const dir = await fs.mkdtemp(join(tmpdir(), 'rulz-tts-'))
    try {
      for (let i = 0; i < parts.length; i++) {
        if (me.stopped) break
        const out = join(dir, `part-${i}.wav`)
        const env = { ...engineEnv() }
        const gpu = this.deps.settings().ttsGpuLayers
        if (gpu === 0) env.CUDA_VISIBLE_DEVICES = '-1'
        let r = await this.runTts(me, tool, ttsArgs(model, vocoder, parts[i], out, gpu), dir, env)
        // A build without -o for llama-tts: run again without it (it then writes output.wav in the working folder).
        if (r.code !== 0 && !me.stopped && /(invalid|unknown) argument.*-o\b|error: invalid argument: -o/i.test(r.tail)) {
          const args = ttsArgs(model, vocoder, parts[i], out, gpu)
          args.splice(args.indexOf('-o'), 2)
          r = await this.runTts(me, tool, args, dir, env)
        }
        if (me.stopped) break
        // Older builds ignore -o and write output.wav in the working folder.
        const file = existsSync(out) ? out : existsSync(join(dir, 'output.wav')) ? join(dir, 'output.wav') : null
        if (r.code !== 0 || !file) return { ok: false, error: `llama-tts failed (exit code ${r.code})${r.tail ? `: ${r.tail.slice(0, 300)}` : '.'}` }
        const wav = new Uint8Array(await fs.readFile(file))
        await fs.rm(file, { force: true })
        this.deps.onAudio({ id, part: i, wav, last: i === parts.length - 1 })
      }
      return { ok: true }
    } finally {
      if (this.speaking === me) this.speaking = null
      await fs.rm(dir, { recursive: true, force: true }).catch(() => undefined)
    }
  }

  private async runTts(me: { proc: ChildProcess | null }, tool: string, args: string[], dir: string, env: NodeJS.ProcessEnv): Promise<{ code: number | null; tail: string }> {
    const proc = this.spawn(tool, args, { cwd: dir, env })
    me.proc = proc
    const r = await run(proc)
    me.proc = null
    return r
  }

  stopSpeaking(): void {
    const s = this.speaking
    if (!s) return
    s.stopped = true
    if (s.proc) killTree(s.proc.pid)
    this.speaking = null
  }

  // ---- Downloads ----

  async get(what: VoiceGet): Promise<{ ok: true } | { ok: false; error: string }> {
    if (this.download) return { ok: false, error: 'A download is already running.' }
    const ctrl = new AbortController()
    const status: VoiceDownload = { what: '', done: 0, total: null }
    this.download = { status, ctrl }
    const progress = (done: number, total: number | null): void => {
      status.done = done
      status.total = total
      this.deps.onDownload({ ...status })
    }
    const f = this.deps.fetch ?? fetch
    try {
      await fs.mkdir(this.modelsDir, { recursive: true })
      if (what?.kind === 'whisper-model') {
        const m = WHISPER_MODELS.find((x) => x.file === what.file)
        if (!m) throw new Error('Unknown speech model.')
        status.what = m.file
        const info = await hfFileInfo(WHISPER_REPO, m.file, f, ctrl.signal)
        await downloadFile({ url: info.url, dest: join(this.modelsDir, m.file), sha256: info.sha256, size: m.size, onProgress: progress, signal: ctrl.signal, fetch: f })
      } else if (what?.kind === 'tts') {
        for (const spec of [TTS_FILES.model, TTS_FILES.vocoder]) {
          const dest = join(this.modelsDir, spec.file)
          if (existsSync(dest)) continue
          status.what = spec.file
          const info = await hfFileInfo(spec.repo, spec.file, f, ctrl.signal)
          await downloadFile({ url: info.url, dest, sha256: info.sha256, size: spec.size, onProgress: progress, signal: ctrl.signal, fetch: f })
        }
      } else if (what?.kind === 'whisper-build') {
        if (process.platform !== 'win32' && !this.deps.unzip) throw new Error('The whisper.cpp download is for Windows.')
        status.what = 'whisper.cpp'
        const res = await f('https://api.github.com/repos/ggml-org/whisper.cpp/releases/latest', { signal: ctrl.signal, headers: { Accept: 'application/vnd.github+json', 'User-Agent': 'RulZ-LLM-Suite' } })
        if (!res.ok) throw new Error(`GitHub answered ${res.status} for the whisper.cpp release.`)
        const rel = (await res.json()) as { tag_name?: string; assets?: { name: string; browser_download_url: string; size: number; digest?: string | null }[] }
        const gpu = what.gpu === true
        const asset = pickWhisperAsset(rel.assets ?? [], gpu)
        if (!asset) throw new Error(`The latest whisper.cpp release has no ${gpu ? 'CUDA' : 'CPU'} build for Windows.`)
        const tag = String(rel.tag_name ?? 'latest').replace(/[^\w.-]/g, '')
        const root = join(this.deps.dataDir, 'whisper')
        await fs.mkdir(root, { recursive: true })
        const zip = join(root, asset.name)
        status.what = asset.name
        await downloadFile({ url: asset.url, dest: zip, sha256: asset.sha256, size: asset.size, onProgress: progress, signal: ctrl.signal, fetch: f })
        const into = join(root, `${tag}-${gpu ? 'cuda' : 'cpu'}`)
        const tmp = `${into}.${randomBytes(3).toString('hex')}.tmp`
        await fs.mkdir(tmp, { recursive: true })
        try {
          await (this.deps.unzip ?? tarUnzip)(zip, tmp)
          if (!(await findFile(tmp, `whisper-server${EXE}`))) throw new Error('The whisper.cpp download has no whisper-server.')
          // The new build replaces the one that may be running, and Windows does not delete a running program.
          await this.endWhisper()
          await fs.rm(into, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 })
          await fs.rename(tmp, into)
          await fs.writeFile(join(root, LAST_BUILD), basename(into))
        } finally {
          await fs.rm(tmp, { recursive: true, force: true }).catch(() => undefined)
          await fs.rm(zip, { force: true }).catch(() => undefined)
        }
      } else throw new Error('Unknown download.')
      this.download = null
      this.deps.onDownload(null)
      return { ok: true }
    } catch (e) {
      const error = ctrl.signal.aborted ? 'The download was stopped.' : (e as Error).message
      this.download = null
      this.deps.onDownload({ ...status, error })
      return { ok: false, error }
    }
  }

  cancelGet(): void {
    this.download?.ctrl.abort()
  }

  dispose(): void {
    this.stopWhisper(true)
    this.stopSpeaking()
    this.download?.ctrl.abort()
  }
}

/** Unpacks a zip with Windows' own tar.exe (bsdtar, Windows 10 1803 and later). */
async function tarUnzip(zip: string, dir: string): Promise<void> {
  const tar = join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'tar.exe')
  const r = await run(spawn(tar, ['-xf', zip, '-C', dir], { windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] }))
  if (r.code !== 0) throw new Error(`Could not unpack ${zip}: ${r.tail}`)
}
