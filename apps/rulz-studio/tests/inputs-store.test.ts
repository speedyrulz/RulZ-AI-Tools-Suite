import { copyFileSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, existsSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { createInputStore, inputRefFromMediaUrl } from '../src/main/inputs'
import type { StudioSettings } from '../src/shared/types'

const SIG = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
/** Fake PNG: signature, width and height as 16-bit numbers, then a salt. */
function png(w: number, h: number, salt = 0): Uint8Array {
  return Uint8Array.from([...SIG, w >> 8, w & 255, h >> 8, h & 255, salt])
}
const jpeg = (): Uint8Array => Uint8Array.from([0xff, 0xd8, 0xff, 0xe0, 1, 2, 3])
const fakeDecode = (b: Uint8Array): { width: number; height: number } | null =>
  b.length < 13 ? null : { width: (b[8] << 8) | b[9], height: (b[10] << 8) | b[11] }

let root: string
let libraryDir: string
const store = () =>
  createInputStore({
    getSettings: () => ({ libraryDir }) as StudioSettings,
    decodeImage: fakeDecode,
    toPng: (b) => (b[0] === 0xff ? png(40, 30, 9) : null)
  })

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'studio-inputs-'))
  libraryDir = join(root, 'lib')
})
afterEach(() => rmSync(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 }))

describe('input store', () => {
  it('keeps the same bytes once and gives the same ref', async () => {
    const s = store()
    const a = await s.add(png(64, 48), 'image')
    const b = await s.add(png(64, 48), 'image')
    expect(b.ref).toBe(a.ref)
    expect(a.ref).toMatch(/^input:[0-9a-f]{64}$/)
    expect(a).toMatchObject({ kind: 'image', width: 64, height: 48 })
    expect(readdirSync(join(libraryDir, 'Inputs')).sort()).toEqual([`${a.ref.slice(6)}.json`, `${a.ref.slice(6)}.png`])
    expect(s.info(a.ref)).toEqual(a)
    expect(s.path(a.ref)).toBe(join(libraryDir, 'Inputs', `${a.ref.slice(6)}.png`))
    expect(Array.from((await s.read(a.ref))!)).toEqual(Array.from(png(64, 48)))
  })

  it('returns the asked kind when a stored picture is asked for as a mask', async () => {
    const s = store()
    const a = await s.add(png(10, 10), 'image')
    const m = await s.add(png(10, 10), 'mask')
    expect(m.ref).toBe(a.ref)
    expect(m.kind).toBe('mask')
    expect(readdirSync(join(libraryDir, 'Inputs'))).toHaveLength(2)
  })

  it('refuses non-PNG, unreadable, oversized and bad-kind input', async () => {
    const s = store()
    await expect(s.add(jpeg(), 'image')).rejects.toThrow(/not a PNG/)
    await expect(s.add(Uint8Array.from([...SIG]), 'image')).rejects.toThrow(/could not be read/)
    await expect(s.add(png(8193, 10), 'image')).rejects.toThrow(/too large/)
    await expect(s.add(png(10, 8193), 'mask')).rejects.toThrow(/too large/)
    await s.add(png(8192, 8192), 'image')
    await expect(s.add(png(10, 10), 'other' as never)).rejects.toThrow()
    await expect(s.add('x' as never, 'image')).rejects.toThrow()
  })

  it('gives null for bad refs and never touches the disk outside Inputs', async () => {
    const s = store()
    await s.add(png(10, 10), 'image')
    const good = 'f'.repeat(64)
    for (const bad of ['input:../x', `input:${'F'.repeat(64)}`, good, `input:${good}.png`, `input:${good.slice(1)}`, 'input:', '', 5, null]) {
      expect(s.info(bad as never)).toBeNull()
      expect(s.path(bad as never)).toBeNull()
      expect(await s.read(bad as never)).toBeNull()
    }
    expect(s.info(`input:${good}`)).toBeNull() // valid ref, no file
    expect(await s.read(`input:${good}`)).toBeNull()
    expect(readdirSync(root).sort()).toEqual(['lib'])
  })

  it('leaves no temporary file behind', async () => {
    const s = store()
    await s.add(png(12, 12, 1), 'image')
    await s.add(png(12, 12, 2), 'mask')
    expect(readdirSync(join(libraryDir, 'Inputs')).filter((f) => f.endsWith('.tmp'))).toEqual([])
  })

  it('follows a changed library folder at the next call', async () => {
    const s = store()
    const a = await s.add(png(10, 10), 'image')
    const other = join(root, 'moved')
    libraryDir = other
    const b = await s.add(png(11, 10), 'image') // new inputs go to the new folder
    expect(existsSync(join(other, 'Inputs', `${b.ref.slice(6)}.png`))).toBe(true)
    expect(existsSync(join(root, 'lib', 'Inputs', `${b.ref.slice(6)}.png`))).toBe(false)
    await s.whenCopied()
    expect(existsSync(join(other, 'Inputs', `${a.ref.slice(6)}.png`))).toBe(true)
  })

  it('copies stored inputs to a new library folder and finds them in the old one meanwhile', async () => {
    const errors: string[] = []
    const s = createInputStore({
      getSettings: () => ({ libraryDir }) as StudioSettings,
      decodeImage: fakeDecode,
      toPng: () => null,
      onCopyError: (m) => errors.push(m)
    })
    const a = await s.add(png(30, 20, 1), 'image')
    const m = await s.add(png(30, 20, 2), 'mask')
    const old = libraryDir
    libraryDir = join(root, 'new')
    // before the copy has run, the old folder still answers
    expect(s.info(a.ref)).toMatchObject({ width: 30, height: 20 })
    expect(s.path(a.ref)).toBe(join(old, 'Inputs', `${a.ref.slice(6)}.png`))
    expect(await s.read(a.ref)).not.toBeNull()
    await s.whenCopied()
    expect(s.path(a.ref)).toBe(join(libraryDir, 'Inputs', `${a.ref.slice(6)}.png`))
    expect(s.path(m.ref)).toBe(join(libraryDir, 'Inputs', `${m.ref.slice(6)}.png`))
    expect(s.info(m.ref)).toMatchObject({ kind: 'mask' })
    // nothing is moved or deleted
    expect(readdirSync(join(old, 'Inputs'))).toHaveLength(4)
    expect(readdirSync(join(libraryDir, 'Inputs'))).toHaveLength(4)
    expect(errors).toEqual([])
  })

  it('copies on a library change nobody asked the store about, and does not fail when the old folder is gone', async () => {
    const errors: string[] = []
    const s = createInputStore({ getSettings: () => ({ libraryDir }) as StudioSettings, decodeImage: fakeDecode, toPng: () => null, onCopyError: (m) => errors.push(m) })
    libraryDir = join(root, 'never-used')
    await s.add(png(5, 5), 'image') // first call after the change
    await s.whenCopied()
    expect(errors).toEqual([])
    expect(readdirSync(join(libraryDir, 'Inputs'))).toHaveLength(2)
  })

  it('does not use a new folder that has the picture but not yet its description', async () => {
    const s = store()
    const a = await s.add(png(30, 20, 1), 'mask')
    const old = libraryDir
    libraryDir = join(root, 'new')
    mkdirSync(join(libraryDir, 'Inputs'), { recursive: true })
    copyFileSync(join(old, 'Inputs', `${a.ref.slice(6)}.png`), join(libraryDir, 'Inputs', `${a.ref.slice(6)}.png`))
    expect(s.info(a.ref)).toMatchObject({ kind: 'mask', width: 30, height: 20 })
    expect(s.path(a.ref)).toBe(join(old, 'Inputs', `${a.ref.slice(6)}.png`))
    await s.whenCopied()
    expect(s.path(a.ref)).toBe(join(libraryDir, 'Inputs', `${a.ref.slice(6)}.png`))
    expect(s.info(a.ref)).toMatchObject({ kind: 'mask' })
  })

  it('starts the copy when told, without another store call', async () => {
    const s = store()
    const a = await s.add(png(9, 9), 'image')
    libraryDir = join(root, 'new')
    s.libraryChanged()
    await s.whenCopied()
    expect(existsSync(join(libraryDir, 'Inputs', `${a.ref.slice(6)}.json`))).toBe(true)
  })

  it('remembers earlier folders across a restart, resumes the copy and then forgets them', async () => {
    const appData = join(root, 'appdata')
    const make = () =>
      createInputStore({ getSettings: () => ({ libraryDir }) as StudioSettings, decodeImage: fakeDecode, toPng: () => null, appDataDir: appData })
    const s1 = make()
    const a = await s1.add(png(30, 20, 5), 'image')
    const old = libraryDir
    libraryDir = join(root, 'new')
    s1.libraryChanged()
    expect(JSON.parse(readFileSync(join(appData, 'inputs-folders.json'), 'utf8')).folders).toEqual([old])
    // The app quits before the copy ran. s1's copy has already been scheduled and cannot be cancelled, and a second
    // store copying the same files at the same time is not something the app ever does (on Windows two renames onto one
    // file can refuse each other, which failed this test now and then). So s1's copy is let finish and its result is
    // undone: the folder list is written back and the copied files are removed, which is the disk of a quit at that point.
    await s1.whenCopied()
    rmSync(join(libraryDir, 'Inputs'), { recursive: true, force: true, maxRetries: 10, retryDelay: 50 })
    writeFileSync(join(appData, 'inputs-folders.json'), JSON.stringify({ folders: [old] }), 'utf8')
    const s2 = make() // the next start
    expect(s2.info(a.ref)).toMatchObject({ width: 30, height: 20 })
    await s2.whenCopied()
    expect(s2.path(a.ref)).toBe(join(libraryDir, 'Inputs', `${a.ref.slice(6)}.png`))
    expect(JSON.parse(readFileSync(join(appData, 'inputs-folders.json'), 'utf8')).folders).toEqual([])
  })

  it('keeps an earlier folder in the list while its copy failed', async () => {
    const appData = join(root, 'appdata')
    const errors: string[] = []
    const s = createInputStore({
      getSettings: () => ({ libraryDir }) as StudioSettings, decodeImage: fakeDecode, toPng: () => null, appDataDir: appData, onCopyError: (m) => errors.push(m)
    })
    const a = await s.add(png(8, 8), 'image')
    const old = libraryDir
    writeFileSync(join(root, 'file'), 'x')
    libraryDir = join(root, 'file', 'sub') // cannot be created: a file is in the way
    s.libraryChanged()
    await s.whenCopied()
    expect(errors.length).toBeGreaterThan(0)
    expect(JSON.parse(readFileSync(join(appData, 'inputs-folders.json'), 'utf8')).folders).toEqual([old])
    expect(s.info(a.ref)).toMatchObject({ width: 8 })
  })

  it('converts a JPEG file with toPng and stores a PNG file as it is', async () => {
    const s = store()
    const jpg = join(root, 'a.jpg')
    writeFileSync(jpg, jpeg())
    const a = await s.addFile(jpg, 'image')
    expect(a).toMatchObject({ width: 40, height: 30 })
    const p = join(root, 'b.png')
    writeFileSync(p, png(7, 5))
    const b = await s.addFile(p, 'image')
    expect(b).toMatchObject({ width: 7, height: 5 })
    expect(Array.from((await s.read(b.ref))!)).toEqual(Array.from(png(7, 5)))
    const txt = join(root, 'c.txt')
    writeFileSync(txt, 'hello hello hello')
    await expect(s.addFile(txt, 'image')).rejects.toThrow(/PNG and JPEG/)
    await expect(s.addFile(join(root, 'missing.png'), 'image')).rejects.toThrow()
  })

  it('rewrites a missing description file for an existing picture', async () => {
    const s = store()
    const a = await s.add(png(20, 10), 'image')
    rmSync(join(libraryDir, 'Inputs', `${a.ref.slice(6)}.json`))
    expect(s.info(a.ref)).toBeNull()
    const b = await s.add(png(20, 10), 'image')
    expect(b).toEqual(a)
    expect(s.info(a.ref)).toEqual(a)
  })
})

describe('studio-media://input route', () => {
  const sha = 'a'.repeat(64)
  it('accepts only 64 lowercase hex on the input host', () => {
    expect(inputRefFromMediaUrl(new URL(`studio-media://input/${sha}`))).toBe(`input:${sha}`)
    for (const bad of [
      `studio-media://input/${'A'.repeat(64)}`, `studio-media://input/${sha}.png`, `studio-media://input/${sha}?x=1`,
      `studio-media://input/${sha}/extra`, `studio-media://input/..%2Fx`, 'studio-media://input/', `studio-media://item/${sha}`,
      `studio-media://u:p@input/${sha}`, `studio-media://input:5/${sha}`, `studio-media://input/${sha}#h`
    ]) expect(inputRefFromMediaUrl(new URL(bad))).toBeNull()
  })
})
