// The state of the engine and of the models in one sentence each.
import type { Check, EngineState, Gpu, LinkId } from '@shared/types'
import { missingBytes } from './jobtext'
import { bytesText } from './format'

export type Tone = 'ok' | 'warn' | 'error' | 'wait'

export interface Sentence {
  tone: Tone
  text: string
}

export function engineSentence(engine: EngineState): Sentence {
  switch (engine.status) {
    case 'installing':
      return { tone: 'wait', text: engine.install ? `The engine is being installed. Step ${engine.install.step} of ${engine.install.steps}.` : 'The engine is being installed.' }
    case 'missing':
      return { tone: 'warn', text: engine.source === 'own' ? 'Not ready yet. Choose the folder of your WanGP.' : 'Not set up yet. The app can install everything it needs by itself.' }
    case 'broken':
      return { tone: 'error', text: engine.problem ?? 'The engine is set up, but it cannot be used. Look at the checks below.' }
    default: {
      const version = engine.version ? `WanGP ${engine.version}` : 'WanGP'
      return engine.tested
        ? { tone: 'ok', text: `Ready. ${version} is set up, the version this app was made for.` }
        : { tone: 'warn', text: `Ready, but this app was made for another version than ${version}. If a render fails, let the app install its own.` }
    }
  }
}

function hdrRest(missing: EngineState['hdrMissing']): string {
  if (missing?.length === 0) return ''
  const bytes = missing ? missingBytes(missing) : null
  return missing ? `, except one for HDR${bytes === null ? '' : ` (${bytesText(bytes)})`}. The first HDR render downloads it` : '. The first HDR render may download one more'
}

function taomateRest({ taomateMissing: missing, taomateFits }: Pick<EngineState, 'taomateMissing' | 'taomateFits'>): string {
  if (taomateFits === false) return ' This WanGP has no TaoMate that fits this app.'
  if (missing?.length === 0) return ''
  const bytes = missing ? missingBytes(missing) : null
  return missing ? ` TaoMate needs ${bytes === null ? 'more' : `${bytesText(bytes)} more`}, which its first render downloads.` : ' The first TaoMate render may download about 42 GB more.'
}

export function modelsSentence(engine: Pick<EngineState, 'models' | 'modelsMissing' | 'hdrMissing' | 'taomateMissing' | 'taomateFits'>): Sentence {
  switch (engine.models) {
    case 'checking':
      return { tone: 'wait', text: 'Looking for the models. The first time this takes a minute or two.' }
    case 'missing':
    case 'partial': {
      const bytes = missingBytes(engine.modelsMissing)
      const size = bytes === null ? '' : ` (${bytesText(bytes)})`
      const what = engine.models === 'missing' ? 'The models are not on this PC yet' : 'Some of the models are still missing'
      return { tone: 'warn', text: `${what}${size}. They are downloaded when you start your first render.` }
    }
    case 'ready':
      return { tone: 'ok', text: `${engine.taomateMissing?.length === 0 ? 'All' : 'The LTX'} models are on this PC${hdrRest(engine.hdrMissing)}.${taomateRest(engine)}` }
    default:
      return { tone: 'wait', text: 'Not looked for yet. The first render downloads what is missing.' }
  }
}

/** What the button that sets the engine up is called, or null when the app installs nothing. */
export function installLabel(engine: Pick<EngineState, 'status' | 'source' | 'updateReady'>): string | null {
  if (engine.source !== 'app' || engine.status === 'installing') return null
  if (engine.status === 'missing') return 'Install the engine'
  return engine.status === 'ready' && engine.updateReady ? 'Update the engine' : 'Install it again'
}

/** Where to get what a check misses, or null. */
export function checkLink(check: Check): { link: LinkId; text: string } | null {
  if (check.status === 'ok') return null
  if (check.id === 'driver' || (check.id === 'gpu' && /driver/i.test(check.text))) return { link: 'driver', text: 'Get the driver from NVIDIA' }
  return check.id === 'vcredist' ? { link: 'vcredist', text: 'Get it from Microsoft' } : null
}

export const gpuText = (gpu: Gpu): string => `${gpu.name}, ${Math.round(gpu.memoryMb / 1024)} GB`

/** The card the engine takes when none was chosen: the one with the most memory. */
export const biggestGpu = (gpus: readonly Gpu[]): Gpu | null => gpus.reduce<Gpu | null>((best, g) => (best === null || g.memoryMb > best.memoryMb ? g : best), null)

export const KEEP_CHOICES = [
  { value: 0, label: 'Not at all' },
  { value: 5, label: '5 minutes' },
  { value: 15, label: '15 minutes' },
  { value: 60, label: '1 hour' }
] as const
