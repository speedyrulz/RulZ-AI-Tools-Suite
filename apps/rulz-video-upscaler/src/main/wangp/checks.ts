// What the PC needs for the engine, each as one sentence. The ids 'driver' and 'vcredist' are also the ids of the links
// that help with them.
import type { Check } from '@shared/types'
import { MAX_ENGINE_PATH } from '../folders'
import type { Card } from './gpus'

const GB = 1e9
/** Measured on Windows: 7.6 GB for an RTX 20, 9 GB for an RTX 40 or 50. */
export const PROGRAM_BYTES = 12 * GB
/** The program and the models of the first render. */
export const ALL_BYTES = 55 * GB
export const MODELS_TEXT = 'about 43 GB'

export interface Facts {
  /** null: nvidia-smi does not work. */
  cards: Card[] | null
  card: Card | null
  /** The card the person picked is not in the PC any more. */
  pickedIsGone: boolean
  /** The oldest driver, as its major number. */
  minDriver: number
  engineDir: string
  freeBytes: number | null
  /** The app's own copy is what is used or will be installed. */
  ownCopy: boolean
  installed: boolean
  /** Files of the Visual C++ runtime that are not there. */
  missingRuntime: string[]
}

const gb = (bytes: number): string => `${Math.floor(bytes / GB)} GB`

function gpuCheck(f: Facts): Check {
  const id = 'gpu'
  if (!f.cards) return { id, status: 'fail', text: 'No NVIDIA driver was found. The engine needs an NVIDIA RTX card and its driver from nvidia.com.' }
  if (!f.card) return { id, status: 'fail', text: 'No NVIDIA card was found. The engine needs an NVIDIA RTX card.' }
  const name = `${f.card.name} with ${Math.round(f.card.memoryMb / 1024)} GB of memory`
  if (!f.card.generation) return { id, status: 'fail', text: `${name} is too old for the engine, which needs an RTX 20 card or newer.` }
  if (f.pickedIsGone) return { id, status: 'warn', text: `The card you picked is not in this PC any more, so the engine uses ${name}.` }
  return { id, status: 'ok', text: `${name}.` }
}

function driverCheck(f: Facts): Check[] {
  if (!f.card) return []
  const major = Number.parseInt(f.card.driver, 10)
  if (major >= f.minDriver) return [{ id: 'driver', status: 'ok', text: `NVIDIA driver ${f.card.driver}.` }]
  return [{ id: 'driver', status: 'fail', text: `The NVIDIA driver ${f.card.driver || 'version'} is too old. Install version ${f.minDriver} or newer from nvidia.com, then check again.` }]
}

function spaceCheck(f: Facts): Check[] {
  if (f.freeBytes === null) return []
  const drive = /^[A-Za-z]:/.exec(f.engineDir)?.[0].toUpperCase() ?? f.engineDir
  const free = `${gb(f.freeBytes)} are free on ${drive}`
  const check = (status: Check['status'], text: string): Check[] => [{ id: 'space', status, text }]
  if (f.ownCopy && !f.installed) {
    if (f.freeBytes < PROGRAM_BYTES) return check('fail', `Only ${free}. The engine needs ${gb(PROGRAM_BYTES)}, and the models need ${MODELS_TEXT} more. Free some space or choose a folder on another drive.`)
    if (f.freeBytes < ALL_BYTES) return check('warn', `${free}. That is enough for the engine, but the models of the first render need ${MODELS_TEXT} more.`)
  }
  if (f.freeBytes < 5 * GB) return check('warn', `Only ${free}. Kept parts and models need more. Free some space or choose a folder on another drive.`)
  return check('ok', `${free}.`)
}

export function preflight(f: Facts): Check[] {
  const checks: Check[] = [gpuCheck(f), ...driverCheck(f), ...spaceCheck(f)]
  if (f.engineDir.length > MAX_ENGINE_PATH)
    checks.push({ id: 'path', status: f.ownCopy && !f.installed ? 'fail' : 'warn', text: `The path of the engine folder is ${f.engineDir.length} characters long, and Windows limits long paths. Choose a shorter one.` })
  checks.push(
    f.missingRuntime.length === 0
      ? { id: 'vcredist', status: 'ok', text: 'The Visual C++ runtime is installed.' }
      : { id: 'vcredist', status: 'fail', text: `The Visual C++ runtime from Microsoft is missing (${f.missingRuntime.join(', ')}). Install it, then check again.` }
  )
  return checks
}
