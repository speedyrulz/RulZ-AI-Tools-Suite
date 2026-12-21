// Turns llama-server's (and ninfer-serve's) startup log into a progress value and a human-readable stage.

export interface LoadProgress {
  progress: number
  stage: string
}

const STAGES: [RegExp, number, string][] = [
  [/llama_model_loader: loaded meta data/i, 0.05, 'Reading model'],
  [/load_tensors:/i, 0.1, 'Loading weights'],
  [/llama_context:/i, 0.86, 'Allocating context'],
  [/clip_model_loader|mtmd_|loading mmproj/i, 0.9, 'Loading vision projector'],
  [/warming up|warmup/i, 0.94, 'Warming up'],
  [/server is listening|all slots are idle|model loaded/i, 0.98, 'Starting server']
]

/**
 * ninfer-serve's start log (src/product/logging/startup_log.cpp at the pinned commit): spdlog lines like
 * `2026-12-21 16:54:06.619  INFO  loading weights | 20.2 GiB`, optionally with `[rank r/node n] ` and `[attempt n] `
 * before the text. The values follow the times of a Qwen4 load on a rented RTX 5090 (plan, section 5.4): weights about
 * 6 s, then about 20 s of GPU setup without a line, then runtime, host memory and the draft's calibration.
 */
const NINFER = (text: string): RegExp => new RegExp(`\\bINFO\\s+(?:\\[[^\\]]*\\]\\s*)*${text}`)
const NINFER_STAGES: [RegExp, number, string][] = [
  [NINFER('starting engine'), 0.03, 'Starting NInfer'],
  [NINFER('loading weights'), 0.05, 'Loading weights'],
  [NINFER('weights ready'), 0.3, 'Preparing the GPU'],
  [NINFER('(?:preparing CUDA graphs|CUDA graphs ready|calibrating CUDA graph memory|CUDA graph memory calibrated)'), 0.82, 'Preparing the GPU'],
  [NINFER('initializing runtime'), 0.85, 'Starting the runtime'],
  [NINFER('pinning host context'), 0.87, 'Reserving host memory'],
  [NINFER('runtime initialized'), 0.92, 'Starting the runtime'],
  [NINFER('calibrating speculative execution'), 0.94, 'Calibrating the draft'],
  [NINFER('engine ready'), 0.97, 'Starting server'],
  [NINFER('listening on http://'), 0.98, 'Starting server']
]
/** The share of the weights NInfer has loaded, from its periodic `loading weights 45.0% | ...` line (non-interactive logs). */
const NINFER_WEIGHTS = new RegExp(`${NINFER('loading weights').source}\\s+(\\d{1,3}(?:\\.\\d+)?)%`)

/** Weight loading is reported by llama.cpp as up to 100 dots; map them onto 0.1–0.85. */
export function progressFromDots(dots: number): number {
  return 0.1 + 0.75 * Math.min(1, dots / 100)
}

export function nextProgress(current: LoadProgress, line: string): LoadProgress {
  const weights = NINFER_WEIGHTS.exec(line)
  if (weights) {
    const value = 0.05 + 0.25 * Math.min(1, Number(weights[1]) / 100)
    return value > current.progress ? { progress: value, stage: 'Loading weights' } : current
  }
  for (const [re, value, stage] of [...STAGES, ...NINFER_STAGES]) {
    if (re.test(line) && value > current.progress) return { progress: value, stage }
  }
  return current
}

/**
 * Splits raw output into complete lines while tracking the in-progress dot line, which llama.cpp
 * prints without newlines while weights load.
 */
export class LogLineSplitter {
  private partial = ''

  /** Returns completed lines and the number of dots on the current dot line (if any). */
  push(chunk: string): { lines: string[]; dots: number | null } {
    this.partial += chunk.replace(/\x1b\[[0-9;]*m/g, '').replace(/\r(?!\n)/g, '\n')
    const parts = this.partial.split(/\r?\n/)
    this.partial = parts.pop() ?? ''
    let dots: number | null = null
    const lines: string[] = []
    for (const l of parts) {
      if (/^\.+$/.test(l)) dots = l.length
      else if (l.trim()) lines.push(l)
    }
    if (/^\.+$/.test(this.partial)) dots = this.partial.length
    return { lines, dots }
  }

  flush(): string[] {
    const rest = this.partial.trim()
    this.partial = ''
    return rest && !/^\.+$/.test(rest) ? [rest] : []
  }
}
