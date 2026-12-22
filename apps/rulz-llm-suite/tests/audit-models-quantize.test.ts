// Quantize: two starts at once, shards that already exist, and sources in a type the picker does not offer.
import { spawn } from 'node:child_process'
import { mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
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
    findTool: (_exe, name) => (name === 'llama-quantize' ? join(root, 'quantize.cjs') : null),
    findConverter: () => null,
    spawnProcess: (cmd, args, cwd) => spawn(process.execPath, [cmd, ...args], { cwd, stdio: ['ignore', 'pipe', 'pipe'] })
  })
})
afterEach(async () => {
  await ended()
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
