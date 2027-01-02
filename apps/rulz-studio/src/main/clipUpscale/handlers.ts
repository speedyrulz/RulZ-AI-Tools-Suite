// The window's calls about upscaled clips, on 'studio:clipUpscale.<name>'. Registered for the window only, like the likeness
// calls: none of them is in PHONE_INVOKE.
import { CLIP_UPSCALE_MAX, type ClipUpscaleApi } from '@shared/clipUpscale'
import type { ClipUpscaleHow } from '@shared/types'
import type { Handler } from '../ipc'
import { id, isRecord } from '../validate'

function how(v: unknown): ClipUpscaleHow {
  if (!isRecord(v)) throw new Error('The size and speed are missing.')
  const { size, speed } = v
  if (size !== 'fullhd' && size !== '2k') throw new Error('That size is not valid.')
  if (speed !== 'fast' && speed !== 'full') throw new Error('That speed is not valid.')
  return { size, speed }
}

function clipIds(v: unknown): string[] {
  if (!Array.isArray(v) || v.length === 0 || v.length > CLIP_UPSCALE_MAX) throw new Error(`Pick 1 to ${CLIP_UPSCALE_MAX} clips.`)
  return v.map((x) => id(x, 'The clip id'))
}

export function createClipUpscaleHandlers(svc: ClipUpscaleApi): Record<string, Handler> {
  return {
    'clipUpscale.state': () => svc.state(),
    'clipUpscale.list': () => svc.list(),
    'clipUpscale.add': (itemIds, given) => svc.add(clipIds(itemIds), how(given)),
    'clipUpscale.cancel': (upscaleId) => svc.cancel(id(upscaleId)),
    'clipUpscale.retry': (upscaleId) => svc.retry(id(upscaleId)),
    'clipUpscale.clearFinished': () => svc.clearFinished(),
    'clipUpscale.getSettings': () => svc.getSettings(),
    'clipUpscale.setSettings': (given) => {
      const next = how(given)
      const { auto } = given as Record<string, unknown>
      if (typeof auto !== 'boolean') throw new Error('The switch for new clips is not valid.')
      return svc.setSettings({ ...next, auto })
    }
  }
}
