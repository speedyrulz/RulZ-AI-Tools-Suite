// Looks whether a Basalt can run here: `basalt doctor --json`, read with care, and what it means in the app's words.
import { isBlackwellName, type BasaltCheck, type BasaltGpu } from '@shared/basalt'
import type { RunResult } from './run'

export interface DoctorReport {
  checks: BasaltCheck[]
  gpus: BasaltGpu[]
  /** The version of the Python that ran the second half of the checks; null = none ran. */
  python: string | null
  cublas: boolean
}

/** The arguments of a look. The port is only there because the doctor tests one: 8080, its default, may well be taken. */
export const doctorArgs = (port: number): string[] => ['doctor', '--json', '--port', String(port)]

const object = (v: unknown): Record<string, unknown> => (v !== null && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : {})
const text = (v: unknown): string | null => (typeof v === 'string' && v.trim() ? v.trim() : null)

/** The main card must be of compute capability 12.x. A card whose capability is not known is judged by its name. */
const canBeMain = (arch: string | null, name: string): boolean => (arch ? /^12\./.test(arch) : isBlackwellName(name))

/** The report in the output of `basalt doctor --json`, or null when there is none. Every part of it may be missing. */
export function parseDoctor(stdout: string): DoctorReport | null {
  // The report is one JSON object; a warning of some library may stand before or after it.
  const start = stdout.search(/^\{/m)
  if (start < 0) return null
  let doc: Record<string, unknown>
  try {
    doc = object(JSON.parse(stdout.slice(start, stdout.lastIndexOf('}') + 1)))
  } catch {
    return null
  }
  if (!Array.isArray(doc.checks)) return null
  const checks: BasaltCheck[] = doc.checks.map(object).flatMap((c) => {
    const id = text(c.id)
    const status = c.status
    return id && (status === 'ok' || status === 'warn' || status === 'fail') ? [{ id, status, message: text(c.message) ?? '' }] : []
  })
  // The place in the list is the app's number of the card: engineEnv gives CUDA the cards in the app's order. The
  // report's own `index` is nvidia-smi's number, which only --vision needs.
  const gpus: BasaltGpu[] = (Array.isArray(doc.gpus) ? doc.gpus : []).map(object).map((g, index) => {
    const name = text(g.name) ?? 'Unknown GPU'
    const arch = text(g.arch)
    const smi = typeof g.index === 'number' && Number.isInteger(g.index) && g.index >= 0 ? { smi: g.index } : {}
    return { index, ...smi, name, arch, vramMiB: typeof g.vram_mib === 'number' && g.vram_mib > 0 ? g.vram_mib : null, main: canBeMain(arch, name) }
  })
  return { checks, gpus, python: text(object(doc.python).version), cublas: object(object(doc.cuda).cublas).found === true }
}

/** Checks about a model, a port or a folder: they say nothing about the engine, and the app chooses those itself. */
const NOT_THE_ENGINE = new Set(['model', 'config', 'port', 'web_port', 'disk', 'arguments'])
const SET_UP = 'Press Set up in Settings, under Basalt.'
const NEEDS_CARD = 'It needs an RTX 50-series or RTX PRO Blackwell card.'

export const failedCheck = (checks: readonly BasaltCheck[], id: string): BasaltCheck | undefined => checks.find((c) => c.id === id && c.status === 'fail')

/** Basalt's own words as a sentence. */
function sentence(message: string): string {
  const s = message.charAt(0).toUpperCase() + message.slice(1)
  return /[.!?]$/.test(s) ? s : `${s}.`
}

/**
 * Why no model can be loaded, in one sentence or two, or null when one can. The driver and the card come first: without
 * them the rest does not help. `cublasThere`: the app has downloaded cuBLAS, so doing it again is no answer.
 */
export function problemOf(report: DoctorReport, cublasThere = false): string | null {
  const { checks, gpus } = report
  const driver = failedCheck(checks, 'driver')
  if (driver) return sentence(driver.message)
  const gpu = failedCheck(checks, 'gpu')
  if (gpu) return gpus.length && !gpus.some((g) => g.main) ? `Basalt cannot use the graphics cards of this PC (${gpus.map((g) => g.name).join(', ')}). ${NEEDS_CARD}` : sentence(gpu.message)
  const python = failedCheck(checks, 'python')
  const cublas = failedCheck(checks, 'cublas')
  if (python && cublas) return `Basalt's Python environment and the cuBLAS library are missing. ${SET_UP}`
  if (python) return `Basalt's Python environment is missing or out of date. ${SET_UP}`
  if (cublas) return cublasThere ? sentence(cublas.message) : `The cuBLAS library that Basalt needs is missing. ${SET_UP}`
  const other = checks.find((c) => c.status === 'fail' && !NOT_THE_ENGINE.has(c.id))
  return other ? sentence(other.message) : null
}

/** Why the doctor gave no report at all. */
export function noReport(r: RunResult): string {
  const again = 'then try again.'
  if (r.timedOut) return `Basalt did not answer in time when the app checked it. Wait until the PC is less busy, ${again}`
  if (r.error) return `Basalt could not be started (${r.error.message}). A virus scanner may have blocked it. Allow it, ${again}`
  // Windows' own code for a missing DLL; there is no output with it.
  if (r.code !== null && r.code >>> 0 === 0xc0000135) return `Basalt could not be started because a Windows library it needs is missing. Install the Microsoft Visual C++ Redistributable (x64), ${again}`
  const last = r.lines.at(-1)
  return `Basalt's own check (basalt doctor) gave no result${r.code === null ? '' : ` (exit code ${r.code})`}${last ? `: ${last}` : '.'}`
}

/** The version in the output of `basalt --version`: "v0.11.0 (14a54d7236)". */
export const parseVersion = (stdout: string): string | null => /^v(\d+\.\d+\.\d+[^\s]*)/m.exec(stdout)?.[1] ?? null
