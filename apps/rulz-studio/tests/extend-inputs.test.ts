// Extending a clip: the clip store (src/main/inputs.ts). A clip is kept as '<sha256>.mp4' + '<sha256>.json' beside the
// pictures, found by its own kind of reference only, copied with them when the library folder changes, and its facts
// come from the file itself (never its frame rate: a joined clip reads 24.003).
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { clipRefFromMediaUrl, createInputStore, inputRefFromMediaUrl } from '../src/main/inputs'
import type { StudioSettings } from '../src/shared/types'
import { makeFactsMp4 } from './helpers/mp4'

const SIG = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
function png(w: number, h: number, salt = 0): Uint8Array {
  return Uint8Array.from([...SIG, w >> 8, w & 255, h >> 8, h & 255, salt])
}
const fakeDecode = (b: Uint8Array): { width: number; height: number } | null =>
  b.length < 13 ? null : { width: (b[8] << 8) | b[9], height: (b[10] << 8) | b[11] }

let root: string
let libraryDir: string
const store = (appDataDir?: string) =>
  createInputStore({
    getSettings: () => ({ libraryDir }) as StudioSettings,
    decodeImage: fakeDecode,
    toPng: () => null,
    ...(appDataDir ? { appDataDir } : {})
  })

/** Writes an .mp4 to a file outside the store and returns its path (a clip comes from the library by path). */
function clipFile(name: string, o: Parameters<typeof makeFactsMp4>[0]): string {
  const p = join(root, name)
  writeFileSync(p, makeFactsMp4(o))
  return p
}

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'studio-clips-'))
  libraryDir = join(root, 'lib')
})
afterEach(() => rmSync(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 }))

describe('the clip store', () => {
  it('keeps a clip once, by its own hash, with its facts, and finds it by its clip reference', async () => {
    const s = store()
    const file = clipFile('a.mp4', { width: 1024, height: 576, frames: 124 })
    const a = await s.addClip(file, [])
    const b = await s.addClip(file, [])
    expect(b).toEqual(a)
    expect(a.ref).toMatch(/^clip:[0-9a-f]{64}$/)
    expect(a).toMatchObject({ width: 1024, height: 576, frames: 124, joins: [] })
    const stem = a.ref.slice('clip:'.length)
    expect(readdirSync(join(libraryDir, 'Inputs')).sort()).toEqual([`${stem}.json`, `${stem}.mp4`])
    expect(JSON.parse(readFileSync(join(libraryDir, 'Inputs', `${stem}.json`), 'utf8'))).toEqual({ kind: 'clip', width: 1024, height: 576, frames: 124, joins: [] })
    expect(s.clipInfo(a.ref)).toEqual(a)
    expect(s.path(a.ref)).toBe(join(libraryDir, 'Inputs', `${stem}.mp4`))
    expect(Array.from((await s.read(a.ref))!)).toEqual(Array.from(makeFactsMp4({ width: 1024, height: 576, frames: 124 })))
    expect(a.bytes).toBe(makeFactsMp4({ width: 1024, height: 576, frames: 124 }).length)
  })

  it('writes a damaged stored clip again when the clip is opened once more', async () => {
    const s = store()
    const file = clipFile('d.mp4', { width: 640, height: 640, frames: 124 })
    const good = readFileSync(file)
    const a = await s.addClip(file, [])
    const kept = s.path(a.ref)!
    writeFileSync(kept, good.subarray(0, 40)) // cut off
    expect((await s.addClip(file, [])).bytes).toBe(good.length)
    expect(readFileSync(kept).equals(good)).toBe(true)
    const flipped = Buffer.from(good)
    flipped[good.length - 1] ^= 1 // the right size, one wrong bit
    writeFileSync(kept, flipped)
    await s.addClip(file, [])
    expect(readFileSync(kept).equals(good)).toBe(true)
  })

  it('takes an extension of the original and an extension of an extension, at 24.003 fps like a joined file', async () => {
    const s = store()
    const first = await s.addClip(clipFile('first.mp4', { width: 1024, height: 1024, frames: 124 }), [])
    expect(first.joins).toEqual([])
    // the joined clip: 124 + 141 - 39 = 226 frames, its index says 24.003
    const second = await s.addClip(clipFile('second.mp4', { width: 1024, height: 1024, frames: 226, fps: 24.003, marker: 1 }), [124])
    expect(second).toMatchObject({ frames: 226, joins: [124] })
    // and once more: 226 + 141 - 39 = 328
    const third = await s.addClip(clipFile('third.mp4', { width: 1024, height: 1024, frames: 328, fps: 24.003, marker: 2 }), [124, 226])
    expect(third).toMatchObject({ frames: 328, joins: [124, 226] })
    expect(new Set([first.ref, second.ref, third.ref]).size).toBe(3)
    expect(s.clipInfo(third.ref)?.joins).toEqual([124, 226])
  })

  it('refuses what is not an mp4, an mp4 without width, height or frames, a bad join list and a file over the limit', async () => {
    const s = store()
    writeFileSync(join(root, 'p.mp4'), png(10, 10))
    await expect(s.addClip(join(root, 'p.mp4'), [])).rejects.toThrow(/not an mp4/)
    // the first bytes of an mp4 and nothing else: no index
    writeFileSync(join(root, 'bare.mp4'), Uint8Array.from([0, 0, 0, 24, 0x66, 0x74, 0x79, 0x70, 0x69, 0x73, 0x6f, 0x6d, 0, 0, 0, 0]))
    await expect(s.addClip(join(root, 'bare.mp4'), [])).rejects.toThrow(/could not be read/)
    const ok = clipFile('ok.mp4', { width: 640, height: 480, frames: 100 })
    for (const joins of [[0], [-5], [1.5], [101], [50, 50], [60, 50], 'x' as never, [Number.NaN]]) {
      await expect(s.addClip(ok, joins), JSON.stringify(joins)).rejects.toThrow(/joined/)
    }
    await expect(s.addClip(join(root, 'missing.mp4'), [])).rejects.toThrow()
    await expect(s.addClip(root, [])).rejects.toThrow(/not a file/)
    await expect(s.addClip('', [])).rejects.toThrow()
    await expect(s.addClip(clipFile('wide.mp4', { width: 9000, height: 10, frames: 60 }), [])).rejects.toThrow(/too large/)
    expect(existsSync(join(libraryDir, 'Inputs')) ? readdirSync(join(libraryDir, 'Inputs')) : []).toEqual([])
  })

  it('never lets a picture reference open a clip, or a clip reference open a picture', async () => {
    const s = store()
    const pic = await s.add(png(64, 48), 'image')
    const clip = await s.addClip(clipFile('c.mp4', { width: 64, height: 48, frames: 80 }), [])
    const picStem = pic.ref.slice('input:'.length)
    const clipStem = clip.ref.slice('clip:'.length)
    // the same hash written the other way round is not the file
    expect(s.info(`input:${clipStem}`)).toBeNull()
    expect(s.path(`input:${clipStem}`)).toBeNull()
    expect(await s.read(`input:${clipStem}`)).toBeNull()
    expect(s.clipInfo(`clip:${picStem}`)).toBeNull()
    expect(s.path(`clip:${picStem}`)).toBeNull()
    expect(await s.read(`clip:${picStem}`)).toBeNull()
    // each kind of reference only gives its own facts
    expect(s.info(clip.ref)).toBeNull()
    expect(s.clipInfo(pic.ref)).toBeNull()
    expect(s.info(pic.ref)).toMatchObject({ kind: 'image' })
    expect(s.path(pic.ref)).toMatch(/\.png$/)
    expect(s.path(clip.ref)).toMatch(/\.mp4$/)
    // bad references
    const good = 'f'.repeat(64)
    for (const bad of ['clip:../x', `clip:${'F'.repeat(64)}`, `clip:${good}.mp4`, `clip:${good.slice(1)}`, 'clip:', '', 5, null]) {
      expect(s.clipInfo(bad as never)).toBeNull()
      expect(s.path(bad as never)).toBeNull()
      expect(await s.read(bad as never)).toBeNull()
    }
    expect(s.clipInfo(`clip:${good}`)).toBeNull() // valid reference, no file
  })

  it('does not take a clip whose description is not a clip description, or is gone', async () => {
    const s = store()
    const clip = await s.addClip(clipFile('c.mp4', { width: 64, height: 48, frames: 80 }), [])
    const stem = clip.ref.slice('clip:'.length)
    const json = join(libraryDir, 'Inputs', `${stem}.json`)
    writeFileSync(json, JSON.stringify({ kind: 'image', width: 64, height: 48 }))
    expect(s.clipInfo(clip.ref)).toBeNull()
    expect(s.path(clip.ref)).toBeNull()
    writeFileSync(json, JSON.stringify({ kind: 'clip', width: 64, height: 48, frames: 80, joins: [0] }))
    expect(s.clipInfo(clip.ref)).toBeNull()
    rmSync(json)
    expect(s.clipInfo(clip.ref)).toBeNull()
    expect(await s.read(clip.ref)).toBeNull()
  })

  it('writes the description again when the same file is added with other joins, and leaves no temporary file', async () => {
    const s = store()
    const file = clipFile('c.mp4', { width: 64, height: 48, frames: 226, fps: 24.003 })
    await s.addClip(file, [])
    const again = await s.addClip(file, [124])
    expect(again.joins).toEqual([124])
    expect(s.clipInfo(again.ref)?.joins).toEqual([124])
    expect(readdirSync(join(libraryDir, 'Inputs')).filter((n) => n.endsWith('.tmp'))).toEqual([])
  })

  it('copies the .mp4 with its description when the library folder changes, and finds it in the old folder until then', async () => {
    const appData = join(root, 'appdata')
    mkdirSync(appData, { recursive: true })
    const s = store(appData)
    const pic = await s.add(png(64, 48), 'image')
    const clip = await s.addClip(clipFile('c.mp4', { width: 640, height: 480, frames: 150 }), [124])
    const old = libraryDir
    libraryDir = join(root, 'new')
    // before the copy has run, the old folder still answers
    expect(s.clipInfo(clip.ref)).toMatchObject({ frames: 150, joins: [124] })
    expect(s.path(clip.ref)).toBe(join(old, 'Inputs', `${clip.ref.slice('clip:'.length)}.mp4`))
    s.libraryChanged()
    await s.whenCopied()
    const names = readdirSync(join(libraryDir, 'Inputs')).sort()
    expect(names).toEqual([clip.ref.slice('clip:'.length), pic.ref.slice('input:'.length)].flatMap((x) => [`${x}.json`, `${x}.${x === clip.ref.slice('clip:'.length) ? 'mp4' : 'png'}`]).sort())
    expect(s.path(clip.ref)).toBe(join(libraryDir, 'Inputs', `${clip.ref.slice('clip:'.length)}.mp4`))
    expect(s.clipInfo(clip.ref)).toMatchObject({ frames: 150, joins: [124] })
    expect(Array.from((await s.read(clip.ref))!)).toEqual(Array.from(makeFactsMp4({ width: 640, height: 480, frames: 150 })))
    // the old folder is left as it was: nothing of Studio's is moved or deleted
    expect(existsSync(join(old, 'Inputs', `${clip.ref.slice('clip:'.length)}.mp4`))).toBe(true)
  })

  it('names the media addresses apart: studio-media://clip/<sha> is a clip, studio-media://input/<sha> a picture', () => {
    const sha = 'a'.repeat(64)
    expect(clipRefFromMediaUrl(new URL(`studio-media://clip/${sha}`))).toBe(`clip:${sha}`)
    expect(inputRefFromMediaUrl(new URL(`studio-media://clip/${sha}`))).toBeNull()
    expect(clipRefFromMediaUrl(new URL(`studio-media://input/${sha}`))).toBeNull()
    expect(inputRefFromMediaUrl(new URL(`studio-media://input/${sha}`))).toBe(`input:${sha}`)
    for (const bad of [`studio-media://clip/${sha}?x=1`, `studio-media://clip/${sha}#x`, `studio-media://clip/${sha.slice(1)}`, `studio-media://clip/${'G'.repeat(64)}`, 'studio-media://clip/', `studio-media://clip:80/${sha}`]) {
      expect(clipRefFromMediaUrl(new URL(bad)), bad).toBeNull()
    }
  })
})
