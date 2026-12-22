// Model A alone: the recipe of a reference image, and how a finished set of them replaces the old one. Used by the scorer (a
// render asked for on the Results page) and by a sweep on two cards (which renders them itself, each on its page's card).
import { readdir, unlink } from 'node:fs/promises'
import { join } from 'node:path'
import type { GridJob } from '@shared/grid'
import type { MergeRecipe } from '@shared/merge'
import { PURE_A_NAME, type PureARender } from '@shared/scores'
import { renameWithRetry } from '../win/retry'
import type { ScoreStore } from './scoreStore'

/** The recipe of the pure A image: model A alone, loaded with the recipe's weight type, no LoRAs. */
export function pureARecipe(recipe: MergeRecipe): MergeRecipe {
  return { ...recipe, mode: 'bake', loras: [], clip: 'a', vae: 'a' }
}

/** File names of a page's reference: while the set is not complete, and once it is. */
export const referenceTempName = (page: number, ext: string): string => `ref-a-new-p${page}.${ext}`
export const referenceName = (page: number, ext: string): string => `ref-a-p${page}.${ext}`

export async function quietly(fn: () => Promise<unknown>): Promise<void> {
  try {
    await fn()
  } catch {
    /* already gone */
  }
}

/**
 * Puts a complete set of new images (`temps`, in page order) in place of the old one. The old scores go FIRST, then the images
 * are swapped, then the new render is recorded: a failure or a crash at any point leaves "no Model A alone scores", never old
 * scores next to new images.
 */
export async function placeReferences(store: ScoreStore, dir: string, job: GridJob, temps: string[], render: PureARender): Promise<void> {
  await store.update(job, (f) => {
    delete f.entries.pureA
    delete f.pureARender
  })
  try {
    for (const name of await readdir(dir)) if (PURE_A_NAME.test(name)) await unlink(join(dir, name))
    for (let page = 0; page < temps.length; page++) await renameWithRetry(join(dir, temps[page]), join(dir, render.files[page]))
  } catch (e) {
    for (const name of await readdir(dir).catch(() => [] as string[])) if (PURE_A_NAME.test(name)) await quietly(() => unlink(join(dir, name)))
    throw new Error(`The new reference images could not be put in place, so Model A alone has no reference now: ${(e as Error).message}`)
  }
  await store.update(job, (f) => {
    f.pureARender = render
  })
}
