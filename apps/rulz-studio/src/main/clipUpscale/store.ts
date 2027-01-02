// The list of upscaled clips on disk: <appDataDir>/clip-upscales.json. It only says what was asked for; the clips
// themselves are in the library.
import { existsSync, readFileSync, renameSync } from 'node:fs'
import { join } from 'node:path'
import { CLIP_UPSCALE_MAX, type ClipUpscale } from '@shared/clipUpscale'
import { writeAtomicSync } from '../atomicFile'
import { isRecord } from '../validate'

/** Ended ones that are kept in the list. */
export const ENDED_MAX = 100

export interface StoredUpscale extends ClipUpscale {
  /** The clip was opened in the upscaler for this. After a restart a render of it there is taken for ours. */
  begun?: boolean
  /** The upscaler's id of its render. */
  renderId?: string
  /** The render that was there before it, the number of its opening, and the running app that has it (StatusView.app). */
  before?: string
  turn?: number
  app?: string
  /** That app was started from here. */
  ownApp?: boolean
}

export const isEnded = (u: ClipUpscale): boolean => u.state === 'done' || u.state === 'failed' || u.state === 'cancelled'

const ID = /^[A-Za-z0-9._-]{1,120}$/
const STATES: readonly unknown[] = ['waiting', 'running', 'done', 'failed', 'cancelled']

function readOne(v: unknown): StoredUpscale | null {
  if (!isRecord(v) || !isRecord(v.how)) return null
  const { size, speed } = v.how
  const isId = (x: unknown): x is string => typeof x === 'string' && ID.test(x)
  if (!isId(v.id) || !isId(v.itemId) || !STATES.includes(v.state) || typeof v.addedAt !== 'number') return null
  if ((size !== 'fullhd' && size !== '2k') || (speed !== 'fast' && speed !== 'full')) return null
  const out: StoredUpscale = {
    id: v.id,
    itemId: v.itemId,
    title: typeof v.title === 'string' ? v.title.slice(0, 200) : '',
    how: { size, speed },
    // what ran when the app was closed is looked for, or done again
    state: v.state === 'running' ? 'waiting' : (v.state as ClipUpscale['state']),
    auto: v.auto === true,
    addedAt: v.addedAt
  }
  if (typeof v.finishedAt === 'number') out.finishedAt = v.finishedAt
  if (typeof v.startedAt === 'number' && isEnded(out)) out.startedAt = v.startedAt
  if (typeof v.error === 'string' && v.state === 'failed') out.error = v.error
  if (isId(v.resultId) && v.state === 'done') out.resultId = v.resultId
  if (v.begun === true) out.begun = true
  for (const key of ['renderId', 'before', 'app'] as const) {
    const text = v[key]
    if (typeof text === 'string') out[key] = text
  }
  if (Number.isSafeInteger(v.turn)) out.turn = v.turn as number
  if (v.ownApp === true) out.ownApp = true
  return out
}

/** Oldest first. */
export function createUpscaleStore(appDataDir: string): { load(): StoredUpscale[]; save(list: readonly StoredUpscale[]): void } {
  const file = join(appDataDir, 'clip-upscales.json')
  return {
    load() {
      if (!existsSync(file)) return []
      try {
        const read: unknown = JSON.parse(readFileSync(file, 'utf8'))
        const items = isRecord(read) && Array.isArray(read.items) ? read.items : []
        const ids = new Set<string>()
        return items
          .slice(0, CLIP_UPSCALE_MAX + ENDED_MAX)
          .flatMap((v) => readOne(v) ?? [])
          .filter((u) => !ids.has(u.id) && ids.add(u.id))
      } catch {
        try {
          renameSync(file, `${file}.bad`)
        } catch {
          // it is written over at the next change
        }
        return []
      }
    },
    save(list) {
      try {
        // what it does and how far it is changes every second and is not kept
        const items = list.map(({ doing: _doing, progress: _progress, left: _left, ...u }) => u)
        writeAtomicSync(file, `${JSON.stringify({ version: 1, items }, null, 2)}\n`)
      } catch (e) {
        console.error('RulZ Render: the list of upscaled clips could not be saved:', e instanceof Error ? e.message : e)
      }
    }
  }
}
