// Quantize: two starts at once, shards that already exist, sources in a type the picker does not offer, files another
// program holds open at the final move, and work folders a crash left behind.
import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, promises as fsp, readdirSync, readFileSync, rmSync, symlinkSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { QuantizeService } from '../src/main/models/quantize'
import type { QuantizeJob } from '../src/shared/quantize'
import type { ModelEntry } from '../src/shared/types'

// Refuses to requantize without the flag, as llama-quantize does; writes two shards with --keep-split.
const FAKE = `
const fs = require('fs'), a = process.argv.slice(2)
const output = a[a.length - 2]
if (/-Q\\d_\\d/.test(a[a.length - 3]) && !a.includes('--allow-requantize')) { console.error('error: requantizing from type q4_0 is disabled'); process.exit(1) }
if (a.includes('--keep-split')) for (const n of [1, 2]) fs.writeFileSync(output.replace(/\\.gguf$/, '-0000' + n + '-of-00002.gguf'), 'new')
else fs.writeFileSync(output, 'new')
`
// Writes only the matrix.
const FAKE_IMATRIX = `
const a = process.argv.slice(2)
require('fs').writeFileSync(a[a.indexOf('-o') + 1], 'matrix')
`
let root: string
let models: string
let logs: string[]
let svc: QuantizeService
let list: ModelEntry[]

const add = (name: string, quantization: string): void => {
  const path = join(models, name)
  writeFileSync(path, 'source')
  list.push({ id: name, name, folder: '', path, files: [path], sizeBytes: 6, info: { architecture: 'llama', quantization, hasChatTemplate: true }, modifiedAt: 0 } as ModelEntry)
}
const job = (modelId: string, types = ['Q3_K_M']): QuantizeJob => ({
  source: { kind: 'gguf', modelId }, types, imatrix: { kind: 'none' }, outputTensorType: '', embeddingType: '', outFolder: '', baseName: '', threads: null, measure: null
})
const ended = (): Promise<void> => expect.poll(() => svc.active(), { timeout: 15_000 }).toBeNull()

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'rulz-audit-quant-'))
  models = join(root, 'models')
  mkdirSync(models)
  writeFileSync(join(root, 'quantize.cjs'), FAKE)
  writeFileSync(join(root, 'imatrix.cjs'), FAKE_IMATRIX)
  logs = []
  list = []
  svc = new QuantizeService({
    resolveExe: async () => join(root, 'llama-server'),
    findPython: async () => null,
    models: () => list,
    modelsDir: () => models,
    onProgress: () => undefined,
    onLog: (l) => logs.push(l),
    onWritten: () => undefined,
    freeBytes: async () => null,
    lockWaitMs: 400,
    findTool: (_exe, name) => (name === 'llama-quantize' ? join(root, 'quantize.cjs') : name === 'llama-imatrix' ? join(root, 'imatrix.cjs') : null),
    findConverter: () => null,
    spawnProcess: (cmd, args, cwd) => spawn(process.execPath, [cmd, ...args], { cwd, stdio: ['ignore', 'pipe', 'pipe'] })
  })
})
afterEach(async () => {
  await ended()
  vi.restoreAllMocks()
  // Give a second job, if one was wrongly started, the time to end before its folder goes.
  await new Promise((r) => setTimeout(r, 300))
  rmSync(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

describe('the quantize service', () => {
  it('starts one job when two starts arrive together', async () => {
    add('M-BF16.gguf', 'BF16')
    const r = await Promise.all([svc.start(job('M-BF16.gguf', ['Q8_0'])), svc.start(job('M-BF16.gguf', ['Q6_K']))])
    expect(r.filter((x) => x.ok)).toHaveLength(1)
  })

  it('refuses before the run when the shards it would write are already there', async () => {
    add('M-BF16-00001-of-00002.gguf', 'BF16')
    writeFileSync(join(models, 'M-Q3_K_M-00001-of-00002.gguf'), 'mine')
    writeFileSync(join(models, 'M-Q3_K_M-00002-of-00002.gguf'), 'mine')
    expect(await svc.start(job('M-BF16-00001-of-00002.gguf'))).toMatchObject({ ok: false, error: expect.stringContaining('already exist') })
    expect(logs).toEqual([])
  })

  it('lets a quantized source of any type be quantized again', async () => {
    add('M-Q4_0.gguf', 'Q4_0')
    expect((await svc.start(job('M-Q4_0.gguf'))).ok).toBe(true)
    await ended()
    expect(svc.last()).toMatchObject({ state: 'done' })
    expect(readdirSync(models)).toContain(basename(svc.last()!.outputs[0]))
  })
})

/** Moving `name` fails the first `times` times, as while an antivirus holds the new file open. */
function lock(name: string, times: number): void {
  const real = fsp.rename.bind(fsp)
  let left = times
  vi.spyOn(fsp, 'rename').mockImplementation(async (from, to) => {
    if (basename(String(to)) === name && left-- > 0) throw Object.assign(new Error('EBUSY: resource busy or locked, rename'), { code: 'EBUSY' })
    return real(from, to)
  })
}

describe('a finished file that another program holds open', () => {
  it('is moved into the library when the lock ends', async () => {
    add('M-BF16.gguf', 'BF16')
    lock('M-Q8_0.gguf', 2)
    expect((await svc.start(job('M-BF16.gguf', ['Q8_0']))).ok).toBe(true)
    await ended()
    expect(svc.last()).toMatchObject({ state: 'done' })
    expect(readdirSync(models).sort()).toEqual(['M-BF16.gguf', 'M-Q8_0.gguf'])
  })

  it('never leaves half of a split model when the lock stays, and says why it failed', async () => {
    add('M-BF16-00001-of-00002.gguf', 'BF16')
    lock('M-Q8_0-00002-of-00002.gguf', Infinity)
    expect((await svc.start(job('M-BF16-00001-of-00002.gguf', ['Q8_0']))).ok).toBe(true)
    await ended()
    expect(svc.last()).toMatchObject({ state: 'failed', error: expect.stringMatching(/M-Q8_0-00002-of-00002\.gguf was finished but could not be moved .*another program/) })
    expect(readdirSync(models)).toEqual(['M-BF16-00001-of-00002.gguf'])
  })

  it('does not replace a file that appears under the same name while waiting', async () => {
    add('M-BF16.gguf', 'BF16')
    const real = fsp.rename.bind(fsp)
    vi.spyOn(fsp, 'rename').mockImplementationOnce(async (_from, to) => {
      writeFileSync(String(to), 'mine')
      throw Object.assign(new Error('EBUSY'), { code: 'EBUSY' })
    }).mockImplementation(real)
    expect((await svc.start(job('M-BF16.gguf', ['Q8_0']))).ok).toBe(true)
    await ended()
    expect(svc.last()).toMatchObject({ state: 'failed', error: expect.stringContaining('it was not replaced') })
    expect(readFileSync(join(models, 'M-Q8_0.gguf'), 'utf8')).toBe('mine')
  })

  it('takes the shards already moved out again when the app quits while waiting', async () => {
    add('M-BF16-00001-of-00002.gguf', 'BF16')
    lock('M-Q8_0-00002-of-00002.gguf', Infinity)
    expect((await svc.start(job('M-BF16-00001-of-00002.gguf', ['Q8_0']))).ok).toBe(true)
    await expect.poll(() => existsSync(join(models, 'M-Q8_0-00001-of-00002.gguf')), { timeout: 15_000, interval: 5 }).toBe(true)
    svc.disposeSync()
    expect(readdirSync(models)).toEqual(['M-BF16-00001-of-00002.gguf'])
  })

  it('keeps a made importance matrix too, or says in the log that it could not', async () => {
    add('M-BF16.gguf', 'BF16')
    const calibration = join(root, 'text.txt')
    writeFileSync(calibration, 'text')
    const withMatrix = (type: string): QuantizeJob => ({ ...job('M-BF16.gguf', [type]), imatrix: { kind: 'make', calibration, gpuLayers: null, chunks: null } })
    lock('M.imatrix.gguf', Infinity)
    expect((await svc.start(withMatrix('Q8_0'))).ok).toBe(true)
    await ended()
    expect(svc.last()).toMatchObject({ state: 'done' })
    expect(logs.join('\n')).toContain('importance matrix M.imatrix.gguf could not be kept')
    vi.restoreAllMocks()
    lock('M.imatrix.gguf', 1)
    expect((await svc.start(withMatrix('Q6_K'))).ok).toBe(true)
    await ended()
    expect(readdirSync(models)).toContain('M.imatrix.gguf')
  })
})

describe('work folders left by a crash', () => {
  const old = new Date(Date.now() - 25 * 60 * 60 * 1000)
  const folder = (name: string, fileTime: Date, folderTime = old): string => {
    const dir = join(models, name)
    mkdirSync(dir)
    writeFileSync(join(dir, 'part.gguf'), 'part')
    utimesSync(join(dir, 'part.gguf'), fileTime, fileTime)
    utimesSync(dir, folderTime, folderTime)
    return dir
  }

  it('are removed before a new job when nothing in them changed for a day', async () => {
    add('M-BF16.gguf', 'BF16')
    const stale = folder('.rulz-quantize-deadbeef', old)
    const keep = [
      folder('.rulz-quantize-00000001', new Date()), // a file still being written
      folder('.rulz-quantize-00000002', old, new Date()), // a file just added or removed
      folder('.rulz-quantize-mine', old),
      folder('x.rulz-quantize-deadbeef', old)
    ]
    const file = join(models, '.rulz-quantize-00000003')
    writeFileSync(file, 'a file')
    utimesSync(file, old, old)
    expect((await svc.start(job('M-BF16.gguf', ['Q8_0']))).ok).toBe(true)
    await ended()
    expect(existsSync(stale)).toBe(false)
    expect([...keep, file].filter((p) => !existsSync(p))).toEqual([])
    expect(logs.join('\n')).toContain('deadbeef, left by a quantization that was cut off')
  })

  it('are left alone when they are links to another folder', async () => {
    add('M-BF16.gguf', 'BF16')
    const target = join(root, 'elsewhere')
    mkdirSync(target)
    writeFileSync(join(target, 'mine.txt'), 'mine')
    utimesSync(join(target, 'mine.txt'), old, old)
    utimesSync(target, old, old)
    symlinkSync(target, join(models, '.rulz-quantize-0000000a'), 'junction')
    expect((await svc.start(job('M-BF16.gguf', ['Q8_0']))).ok).toBe(true)
    await ended()
    expect(readdirSync(models)).toContain('.rulz-quantize-0000000a')
    expect(readdirSync(target)).toEqual(['mine.txt'])
  })
})
