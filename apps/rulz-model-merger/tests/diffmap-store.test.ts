import { promises as fsp } from 'node:fs'
import { mkdtemp, readdir, readFile, rm, utimes, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DIFF_FORMAT, type DiffIdentity, type DiffLayer, type DiffResult } from '../src/shared/diffmap'
import { parseDiffLine, parseLayer, parseSummary } from '../src/main/diffmap/scripts'
import { DiffStore, fileNameOf } from '../src/main/diffmap/store'

const layer = (n: string, over: Partial<DiffLayer> = {}): DiffLayer => ({ n, s: [2, 3], d2: 1.5, a2: 100, b2: 101, ab: 99, f2: 0.25, ...over })
const result = (): DiffResult => ({
  summary: { layers: 2, unchanged: 0, unmatched: 1, unmatchedSample: ['only.weight'], quantized: false, tables: 0, bothInt8: false },
  layers: [layer('blocks.0.w'), layer('blocks.1.w', { f2: null })]
})
const identity = (over: Partial<DiffIdentity> = {}): DiffIdentity => ({
  format: DIFF_FORMAT,
  appVersion: '1.0.0',
  kind: 'diffusion',
  a: { name: 'a.safetensors', size: 100, mtimeMs: 1000, headerSha256: 'same' },
  b: { name: 'b.safetensors', size: 200, mtimeMs: 2000, headerSha256: 'same' },
  ...over
})

let dir: string
beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), 'diffmap-store-'))
})
afterEach(async () => {
  await rm(dir, { recursive: true, force: true })
})

describe('the stored result', () => {
  it('is read back for the same files and only for them', async () => {
    const store = new DiffStore(dir)
    expect(await store.read(identity())).toBeNull()
    await store.write(identity(), result(), 5)
    const got = await store.read(identity())
    expect(got).toMatchObject({ createdAt: 5, appVersion: '1.0.0', recipe: { kind: 'diffusion', a: 'a.safetensors', b: 'b.safetensors' } })
    expect(got?.result).toEqual(result())
  })

  it('is not current when a file changed: the same headers do not make the same files', async () => {
    const store = new DiffStore(dir)
    await store.write(identity(), result(), 5)
    const mtime = identity({ b: { ...identity().b, mtimeMs: 2001 } })
    const size = identity({ a: { ...identity().a, size: 101 } })
    const header = identity({ b: { ...identity().b, headerSha256: 'other' } })
    const version = identity({ appVersion: '1.0.1' })
    const swapped = identity({ a: identity().b, b: identity().a })
    for (const other of [mtime, size, header, version, swapped, identity({ kind: 'checkpoint' })]) {
      expect(fileNameOf(other)).not.toBe(fileNameOf(identity()))
      expect(await store.read(other)).toBeNull()
    }
    expect(await store.read(identity())).not.toBeNull()
  })

  it('does not trust the file name: a file whose identity differs reads as no result', async () => {
    const store = new DiffStore(dir)
    await store.write(identity(), result(), 5)
    const name = fileNameOf(identity())
    const body = JSON.parse(await readFile(join(dir, name), 'utf8'))
    body.identity.b.mtimeMs = 9
    await writeFile(join(dir, name), JSON.stringify(body))
    expect(await store.read(identity())).toBeNull()
  })

  it('a damaged, truncated, newer-version or wrongly shaped file counts as no result', async () => {
    const store = new DiffStore(dir)
    const name = join(dir, fileNameOf(identity()))
    await store.write(identity(), result(), 5)
    const good = await readFile(name, 'utf8')
    const bad: string[] = [good.slice(0, 40), 'not json', '[]', '{}', good.replace('"version":1', '"version":2'), good.replace('"version":1', '"version":"1"')]
    const wrong = JSON.parse(good)
    wrong.result.layers[0].d2 = 'x'
    bad.push(JSON.stringify(wrong))
    const count = JSON.parse(good)
    count.result.summary.layers = 5
    bad.push(JSON.stringify(count))
    for (const text of bad) {
      await writeFile(name, text)
      expect(await store.read(identity())).toBeNull()
    }
  })

  it('only a missing file means "not there": another read error is reported', async () => {
    const store = new DiffStore(dir)
    // A folder where the file should be: reading it fails with EISDIR, not ENOENT.
    await import('node:fs/promises').then((fs) => fs.mkdir(join(dir, fileNameOf(identity()))))
    await expect(store.read(identity())).rejects.toThrow(/could not be read/)
  })

  it('never replaces a file of a newer version, and leaves no temporary file behind', async () => {
    const store = new DiffStore(dir)
    const name = join(dir, fileNameOf(identity()))
    await writeFile(name, JSON.stringify({ version: 2, future: true }))
    await expect(store.write(identity(), result(), 5)).rejects.toThrow(/newer version/)
    expect(JSON.parse(await readFile(name, 'utf8'))).toEqual({ version: 2, future: true })
    expect(await readdir(dir)).toEqual([fileNameOf(identity())])
    // a damaged file is written over
    await writeFile(name, 'garbage')
    await store.write(identity(), result(), 6)
    expect((await store.read(identity()))?.createdAt).toBe(6)
    expect((await readdir(dir)).filter((n) => n.endsWith('.tmp'))).toEqual([])
  })

  it('keeps the newest ones and nothing else is deleted', async () => {
    const store = new DiffStore(dir, 3)
    await writeFile(join(dir, 'notes.txt'), 'mine')
    const ids = [1, 2, 3, 4, 5].map((i) => identity({ b: { ...identity().b, size: i } }))
    for (const [i, id] of ids.entries()) {
      await store.write(id, result(), i)
      const t = new Date(1_000_000 + i * 1000)
      await utimes(join(dir, fileNameOf(id)), t, t)
    }
    const names = (await readdir(dir)).sort()
    expect(names).toEqual([...ids.slice(2).map(fileNameOf), 'notes.txt'].sort())
    expect(await store.read(ids[0])).toBeNull()
    expect(await store.read(ids[4])).not.toBeNull()
  })

  it('a rename that Windows refuses while the file is in use is tried again; another error is not', async () => {
    const real = fsp.rename.bind(fsp)
    let busy = 2
    const spy = vi.spyOn(fsp, 'rename').mockImplementation(async (from, to) => {
      if (busy-- > 0) throw Object.assign(new Error('EBUSY: resource busy or locked'), { code: 'EBUSY' })
      return real(from, to)
    })
    try {
      const store = new DiffStore(dir, undefined, { attempts: 5, delayMs: 1 })
      await store.write(identity(), result(), 5)
      expect(spy).toHaveBeenCalledTimes(3)
      expect((await store.read(identity()))?.result).toEqual(result())
      expect((await readdir(dir)).filter((n) => n.includes('.tmp'))).toEqual([])
      spy.mockImplementation(async () => {
        throw Object.assign(new Error('ENOSPC'), { code: 'ENOSPC' })
      })
      spy.mockClear()
      await expect(store.write(identity({ appVersion: '2.0.0' }), result(), 6)).rejects.toThrow('ENOSPC')
      expect(spy).toHaveBeenCalledTimes(1)
      expect((await readdir(dir)).filter((n) => n.includes('.tmp'))).toEqual([])
    } finally {
      spy.mockRestore()
    }
  })

  it('writes are queued, so two at once both land', async () => {
    const store = new DiffStore(dir)
    const a = identity()
    const b = identity({ b: { ...identity().b, size: 7 } })
    await Promise.all([store.write(a, result(), 1), store.write(b, result(), 2)])
    expect((await store.read(a))?.createdAt).toBe(1)
    expect((await store.read(b))?.createdAt).toBe(2)
  })
})

describe('what the script prints', () => {
  it('parses a layer, and refuses one that is not one', () => {
    const text = JSON.stringify(layer('a.b'))
    expect(parseLayer(text)).toEqual(layer('a.b'))
    expect(parseLayer(JSON.stringify(layer('a.b', { f2: null })))?.f2).toBeNull()
    for (const bad of [{ n: '' }, { d2: -1 }, { d2: 'x' }, { s: [1.5] }, { s: 'x' }, { f2: -1 }, { f2: 'x' }, { a2: null }]) {
      expect(parseLayer(JSON.stringify({ ...layer('a.b'), ...bad }))).toBeNull()
    }
    expect(parseLayer('{broken')).toBeNull()
    expect(parseLayer('[]')).toBeNull()
  })

  it('parses the summary', () => {
    expect(parseSummary(JSON.stringify(result().summary))).toEqual(result().summary)
    expect(parseSummary(JSON.stringify({ ...result().summary, layers: -1 }))).toBeNull()
    expect(parseSummary(JSON.stringify({ ...result().summary, bothInt8: 1 }))).toBeNull()
    expect(parseSummary(JSON.stringify({ ...result().summary, unmatchedSample: [1] }))).toBeNull()
  })

  it('reads lines, and leaves ComfyUI output alone', () => {
    expect(parseDiffLine('RULZ_PROGRESS=3/10')).toEqual({ type: 'progress', done: 3, total: 10 })
    expect(parseDiffLine('RULZ_ERR=The layer x is bad.')).toEqual({ type: 'error', message: 'The layer x is bad.' })
    expect(parseDiffLine(`RULZ_LAYER=${JSON.stringify(layer('q'))}`)).toEqual({ type: 'layer', layer: layer('q') })
    expect(parseDiffLine('RULZ_LAYER={"n":1}')).toEqual({ type: 'layer', layer: null })
    expect(parseDiffLine(`RULZ_RESULT=${JSON.stringify(result().summary)}`)).toEqual({ type: 'result', summary: result().summary })
    expect(parseDiffLine('RULZ_RESULT={}')).toEqual({ type: 'result', summary: null })
    expect(parseDiffLine('got prompt')).toBeNull()
  })
})
