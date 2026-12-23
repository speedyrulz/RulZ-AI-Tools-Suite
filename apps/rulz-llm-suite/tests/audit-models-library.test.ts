// The model library: a file that arrives during a scan, a file that is locked for a moment, and a cache that cannot be written.
import { mkdirSync, mkdtempSync, promises as fsp, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { ModelLibrary } from '../src/main/models/library'
import { buildGguf, LLAMA_KV } from './helpers/discoverFakes'

const dirs: string[] = []
const libs: ModelLibrary[] = []
afterEach(() => {
  vi.restoreAllMocks()
  for (const l of libs.splice(0)) l.dispose()
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})
function setup(cacheName = 'cache.json') {
  const root = mkdtempSync(join(tmpdir(), 'rulz-audit-lib-'))
  dirs.push(root)
  const models = join(root, 'models')
  mkdirSync(models)
  writeFileSync(join(models, 'a.gguf'), buildGguf(LLAMA_KV))
  const make = (): ModelLibrary => {
    const l = new ModelLibrary(join(root, cacheName), () => models, () => undefined)
    libs.push(l)
    return l
  }
  return { root, models, make }
}
/** Runs `hook` when the header of `name` is opened, before it is read. */
function onOpen(name: string, hook: () => void): void {
  const real = fsp.open.bind(fsp)
  vi.spyOn(fsp, 'open').mockImplementation(async (path, ...rest) => {
    if (String(path).endsWith(name)) hook()
    return real(path, ...rest)
  })
}

describe('ModelLibrary.scan', () => {
  it('finds a file that a scan was asked for while another scan was running', async () => {
    const { models, make } = setup()
    const lib = make()
    let second: Promise<unknown> | null = null
    onOpen('a.gguf', () => {
      if (second) return
      // The running scan has already listed the folder; a download finishes now and asks for a scan.
      writeFileSync(join(models, 'b.gguf'), buildGguf(LLAMA_KV))
      second = lib.scan()
    })
    await lib.scan()
    await second
    expect(lib.list().map((m) => m.id)).toEqual(['a.gguf', 'b.gguf'])
  })

  it('reads a file again that was locked during the scan before', async () => {
    const { make } = setup()
    let locked = true
    onOpen('a.gguf', () => {
      if (locked) throw Object.assign(new Error('EBUSY: resource busy or locked'), { code: 'EBUSY' })
    })
    const lib = make()
    await lib.scan()
    locked = false
    await lib.scan()
    expect(lib.list()[0]).toMatchObject({ id: 'a.gguf', info: { architecture: 'llama' } })
    expect(lib.list()[0].error).toBeUndefined()
  })

  it('reads a shard again that was locked during the scan before', async () => {
    const { models, make } = setup()
    const tensors = [['blk.0.attn_q.weight', 0]] as [string, number][]
    for (const n of [1, 2]) writeFileSync(join(models, `s-0000${n}-of-00002.gguf`), buildGguf(LLAMA_KV, tensors, 128))
    let locked = true
    onOpen('s-00002-of-00002.gguf', () => {
      if (locked) throw Object.assign(new Error('EBUSY: resource busy or locked'), { code: 'EBUSY' })
    })
    const lib = make()
    await lib.scan()
    locked = false
    await lib.scan()
    expect(lib.list().find((m) => m.files.length === 2)?.info?.tensorSizes).toBeDefined()
  })

  it('lists the models when its cache file cannot be written', async () => {
    const { root, make } = setup('cache')
    // A folder in the place of the file: reading and replacing it both fail.
    mkdirSync(join(root, 'cache'))
    writeFileSync(join(root, 'cache', 'x'), '')
    const lib = make()
    await lib.scan().catch(() => undefined)
    expect(lib.list().map((m) => m.id)).toEqual(['a.gguf'])
  })
})
