// Extending a clip: the window's channels inputs.clipFromItem and inputs.clipInfo (src/main/ipc.ts), over a real clip
// store in a temp folder. The refusals are plain words, and the joins of an extended clip come from its library item.
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createHandlers, type IpcDeps } from '../src/main/ipc'
import { createInputStore } from '../src/main/inputs'
import type { ClipInfo, LibraryItem, Recipe, StudioSettings } from '../src/shared/types'
import { makeFactsMp4 } from './helpers/mp4'

let root: string
beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'studio-clip-ipc-'))
})
afterEach(() => rmSync(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 }))

const RECIPES: Record<string, Partial<Recipe>> = {
  'minimax-h3-video-t2v': { id: 'minimax-h3-video-t2v', task: 'text-to-video' },
  'minimax-h3-video-r2v': { id: 'minimax-h3-video-r2v', task: 'reference-to-video' },
  'minimax-h3-video-extend': { id: 'minimax-h3-video-extend', task: 'extend-video' },
  'krea2-t2i': { id: 'krea2-t2i', task: 'text-to-image' }
}

function setup() {
  const inputs = createInputStore({ getSettings: () => ({ libraryDir: join(root, 'lib') }) as StudioSettings, decodeImage: () => null, toPng: () => null })
  const files = new Map<string, string>()
  const items = new Map<string, Partial<LibraryItem>>()
  /** A library video: a file with these facts, and the library's own figure for its length. */
  const add = (id: string, o: { frames: number; libFrames?: number | null; recipeId?: string; kind?: 'video' | 'image'; joins?: number[]; fps?: number; size?: number }): void => {
    const p = join(root, `${id}.mp4`)
    writeFileSync(p, makeFactsMp4({ width: o.size ?? 1024, height: o.size ?? 1024, frames: o.frames, fps: o.fps, marker: items.size + 1 }))
    files.set(id, p)
    items.set(id, {
      id,
      kind: o.kind ?? 'video',
      settings: { recipeId: o.recipeId ?? 'minimax-h3-video-t2v' } as never,
      ...(o.libFrames === null ? {} : { video: { fps: 24, frames: o.libFrames ?? o.frames, durationS: 1 } }),
      ...(o.joins ? { clip: { joins: o.joins } } : {})
    })
  }
  const deps = {
    library: { get: (id: string) => items.get(id) ?? null, filePath: (id: string) => files.get(id) ?? null },
    recipes: { list: () => [], get: (id: string) => RECIPES[id] },
    inputs,
    settings: { get: () => ({}), set: vi.fn() }
  }
  const h = createHandlers(deps as unknown as IpcDeps)
  return { h, add, inputs }
}

describe('inputs.clipFromItem', () => {
  it('stores the clip of a library item and answers its facts, with no joins for an original', async () => {
    const { h, add, inputs } = setup()
    add('a-1', { frames: 124 })
    const info = (await h['inputs.clipFromItem']('a-1')) as ClipInfo
    expect(info).toMatchObject({ width: 1024, height: 1024, frames: 124, joins: [] })
    expect(info.ref).toMatch(/^clip:[0-9a-f]{64}$/)
    expect(inputs.clipInfo(info.ref)).toEqual(info)
    expect(h['inputs.clipInfo'](info.ref)).toEqual(info)
    expect(h['inputs.clipInfo'](`clip:${'a'.repeat(64)}`)).toBeNull()
    expect(() => h['inputs.clipInfo'](5)).toThrow()
  })

  it('takes the joins of an extended clip from its item, so a clip can be extended again', async () => {
    const { h, add } = setup()
    add('b-1', { frames: 226, joins: [124], fps: 24.003 })
    expect(await h['inputs.clipFromItem']('b-1')).toMatchObject({ frames: 226, joins: [124] })
  })

  it('refuses in plain words: not in the library, not a clip, a workflow or another model, no length, too short, at the limit', async () => {
    const { h, add } = setup()
    const no = async (id: string, message: RegExp): Promise<void> => {
      await expect(Promise.resolve().then(() => h['inputs.clipFromItem'](id)), id).rejects.toThrow(message)
    }
    await no('zzz', /not in the library/)
    await no('../x', /./)
    add('pic-1', { frames: 124, kind: 'image' })
    await no('pic-1', /Only a clip can be extended/)
    add('wf-1', { frames: 124, recipeId: 'workflow' })
    await no('wf-1', /not one made with a workflow or another model|not a clip made with a workflow|workflow or another model/)
    add('img-model', { frames: 124, recipeId: 'krea2-t2i' })
    await no('img-model', /workflow or another model/)
    add('gone-recipe', { frames: 124, recipeId: 'deleted-recipe' })
    await no('gone-recipe', /workflow or another model/)
    add('nolen', { frames: 124, libFrames: null })
    await no('nolen', /length of this clip is not known/)
    add('short', { frames: 55 })
    await no('short', /too short to extend/)
    add('full', { frames: 1440 })
    await no('full', /already at the 60-second limit/)
  })

  it('also trusts the length of the file over the library\'s figure', async () => {
    const { h, add } = setup()
    add('liar', { frames: 40, libFrames: 124 })
    await expect(Promise.resolve().then(() => h['inputs.clipFromItem']('liar'))).rejects.toThrow(/too short to extend/)
  })

  it('takes a clip made by an extension, and the extend recipe itself counts as a video task', async () => {
    const { h, add } = setup()
    add('ext-1', { frames: 226, recipeId: 'minimax-h3-video-extend', joins: [124] })
    expect(await h['inputs.clipFromItem']('ext-1')).toMatchObject({ frames: 226, joins: [124] })
    add('r2v', { frames: 124, recipeId: 'minimax-h3-video-r2v' })
    expect(await h['inputs.clipFromItem']('r2v')).toMatchObject({ frames: 124 })
  })
})
