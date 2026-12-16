// Pure builders for the bash scripts of "Extract a LoRA" and the parser of what extract_lora.py prints. Every path is
// quoted with shellQuote/bashPath; scripts are LF only.
import type { ExtractKept } from '@shared/extract'
import type { MergeSourceKind } from '@shared/merge'
import type { OwnServerSettings } from '@shared/types'
import { subfolderOf } from '../merge/wslFiles'
import { pythonExpr, START_TIME_OF } from '../quant/scripts'
import { bashPath } from '../server/scripts'
import { shellQuote } from '../server/wsl'

/** Lists `<models>/<checkpoints|diffusion_models>/**.safetensors` (symlinks followed) as `RULZ_MODEL|<relative path>`
 *  lines, which parseListModels reads. */
export function buildListSourcesScript(modelsAbs: string, kind: MergeSourceKind): string {
  return [
    `cd ${shellQuote(`${modelsAbs.replace(/\/+$/, '')}/${subfolderOf(kind)}`)} 2>/dev/null || exit 0`,
    'find -L . -type f -name "*.safetensors" -print0 2>/dev/null | while IFS= read -r -d "" f; do',
    '  case "$f" in *[[:cntrl:]]*) continue;; esac',
    '  echo "RULZ_MODEL|${f#./}"',
    'done',
    'true',
    ''
  ].join('\n')
}

/** Free bytes of the models folder and of the folder the job writes to first (its nearest folder that exists):
 *  one RULZ_AVAIL=<bytes> line each. */
export function buildFreeSpaceScript(modelsAbs: string, baseDir: string): string {
  return [
    'RULZ_DF() {',
    '  local d="$1"',
    '  while [ ! -d "$d" ] && [ "$d" != / ] && [ "$d" != . ]; do d="$(dirname -- "$d")"; done',
    `  df -B1 --output=avail -- "$d" 2>/dev/null | tail -n 1 | tr -d ' ' | sed -n 's/^\\([0-9][0-9]*\\)$/RULZ_AVAIL=\\1/p'`,
    '}',
    `RULZ_DF ${shellQuote(modelsAbs)}`,
    `RULZ_DF ${bashPath(baseDir)}`,
    'true',
    ''
  ].join('\n')
}

/** The smaller of the two: the file is written in one folder and then moved to the other. */
export function parseFreeSpace(stdout: string): number | null {
  const found = [...stdout.matchAll(/^RULZ_AVAIL=(\d+)\r?$/gm)].map((m) => Number(m[1]))
  return found.length ? Math.min(...found) : null
}

export interface ExtractScriptOptions {
  /** Absolute WSL folder of the job (holds the Python script and the job file). */
  jobDir: string
  scriptPath: string
  jobPath: string
  /** Memory limit of the process, when systemd-run works in the distro. */
  memCapBytes: number
}

/** Starts extract_lora.py on the CPU, niced. Every step is an `exec`, so RULZ_PID stays the Python process. */
export function buildExtractScript(s: OwnServerSettings, o: ExtractScriptOptions): string {
  const cmd = `nice -n 10 ${pythonExpr(s)} ${shellQuote(o.scriptPath)} ${shellQuote(o.jobPath)} "$RULZ_COMFY"`
  return [
    `RULZ_COMFY="$(cd ${bashPath(s.comfyDir)} 2>/dev/null && pwd -P)" || { echo "RULZ_ERR=The ComfyUI folder was not found."; exit 3; }`,
    `cd -- ${shellQuote(o.jobDir)} || { echo "RULZ_ERR=The job folder was not found."; exit 3; }`,
    `RULZ_START="${START_TIME_OF('$$')}"`,
    'echo "RULZ_PID=$$"',
    'echo "RULZ_START=$RULZ_START"',
    // -1, not empty: an empty value still shows the GPUs to torch on some systems.
    'export CUDA_VISIBLE_DEVICES=-1',
    'export PYTHONUNBUFFERED=1',
    // Nothing is written into the ComfyUI folder, not even __pycache__.
    'export PYTHONDONTWRITEBYTECODE=1',
    'if systemd-run --user --scope -q -p MemoryMax=1G -p MemorySwapMax=0 true >/dev/null 2>&1; then',
    `  exec systemd-run --user --scope -q -p MemoryMax=${Math.ceil(o.memCapBytes / 1024 ** 2)}M -p MemorySwapMax=0 -- ${cmd}`,
    'fi',
    `exec ${cmd}`,
    ''
  ].join('\n')
}

/** What extract_lora.py reports at the end (RULZ_RESULT). */
export interface ExtractSummary {
  bytes: number
  layers: number
  diffs: number
  unchanged: number
  unmatched: number
  unmatchedSample: string[]
  kept: ExtractKept | null
  quantized: boolean
  /** Fixed tables of the model that differ; ComfyUI's LoRA loader cannot change those. */
  tables: number
}

export type ExtractLine =
  | { type: 'pid'; pid: number }
  | { type: 'start'; start: string }
  | { type: 'progress'; done: number; total: number }
  | { type: 'error'; message: string }
  | { type: 'result'; summary: ExtractSummary | null }

const isCount = (v: unknown): v is number => Number.isSafeInteger(v) && (v as number) >= 0
const isShare = (v: unknown): v is number => typeof v === 'number' && v >= 0 && v <= 1

export function parseSummary(text: string): ExtractSummary | null {
  let raw: unknown
  try {
    raw = JSON.parse(text)
  } catch {
    return null
  }
  if (raw === null || typeof raw !== 'object') return null
  const r = raw as Record<string, unknown>
  if (![r.bytes, r.layers, r.diffs, r.unchanged, r.unmatched, r.tables].every(isCount)) return null
  if (typeof r.quantized !== 'boolean') return null
  if (!Array.isArray(r.unmatchedSample) || !r.unmatchedSample.every((x) => typeof x === 'string')) return null
  const k = r.kept as Record<string, unknown> | null
  if (k !== null && (typeof k !== 'object' || !isShare(k.overall) || !isShare(k.min) || typeof k.minLayer !== 'string')) return null
  // A pair without a kept share (or the other way round) is not a result of this script.
  if ((k === null) !== (r.layers === 0)) return null
  return {
    bytes: r.bytes as number,
    layers: r.layers as number,
    diffs: r.diffs as number,
    unchanged: r.unchanged as number,
    unmatched: r.unmatched as number,
    unmatchedSample: r.unmatchedSample as string[],
    kept: k === null ? null : { overall: k.overall as number, min: k.min as number, minLayer: k.minLayer as string },
    quantized: r.quantized,
    tables: r.tables as number
  }
}

/** One line of the script's stdout, or null when it is ComfyUI's own output. */
export function parseExtractLine(line: string): ExtractLine | null {
  let m = /^RULZ_PID=(\d+)$/.exec(line)
  if (m) return { type: 'pid', pid: Number(m[1]) }
  m = /^RULZ_START=(\d+)$/.exec(line)
  if (m) return { type: 'start', start: m[1] }
  m = /^RULZ_PROGRESS=(\d+)\/(\d+)$/.exec(line)
  if (m) return { type: 'progress', done: Number(m[1]), total: Number(m[2]) }
  m = /^RULZ_ERR=(.+)$/.exec(line)
  if (m) return { type: 'error', message: m[1] }
  m = /^RULZ_RESULT=(.+)$/.exec(line)
  if (m) return { type: 'result', summary: parseSummary(m[1]) }
  return null
}
