// deadJobs.ts on a real temp folder: what jobs of a killed session left behind goes at the next start, a finished model stays.
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, symlinkSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { clearDeadJobs, type DeadJobsResult } from '../src/main/deadJobs'

const HOUR = 3_600_000
/** This session began now; the jobs are from a day before. */
const START = Date.now()
const OLD = START - 24 * HOUR
const id = (what: string, at = OLD): string => `${what}-${at.toString(36)}-ab12cd`

let base: string
beforeEach(() => {
  base = mkdtempSync(join(tmpdir(), 'rulz-dead-'))
})
afterEach(() => rmSync(base, { recursive: true, force: true }))

/** A safetensors file whose header announces `data` bytes and that holds `written` of them. */
function model(data: number, written = data): Buffer {
  const head = Buffer.from(JSON.stringify({ w: { dtype: 'U8', shape: [data], data_offsets: [0, data] } }))
  const len = Buffer.alloc(8)
  len.writeBigUInt64LE(BigInt(head.length))
  return Buffer.concat([len, head, Buffer.alloc(written)])
}

function job(root: 'lora-merge' | 'quant', name: string, files: Record<string, string | Buffer>, at = OLD): string {
  const dir = join(base, root, name)
  mkdirSync(dir, { recursive: true })
  for (const [f, data] of Object.entries(files)) {
    writeFileSync(join(dir, f), data)
    utimesSync(join(dir, f), at / 1000, at / 1000)
  }
  utimesSync(dir, at / 1000, at / 1000)
  return dir
}

const logged: string[] = []
const clear = (): Promise<DeadJobsResult> => {
  logged.length = 0
  return clearDeadJobs(base, { before: START, log: (t) => logged.push(t) })
}

describe('clearDeadJobs', () => {
  it('removes the partial model, the scripts and the folder of a combine and an extract that were killed', async () => {
    const a = job('lora-merge', id('combine'), { 'm.safetensors.partial': 'x', 'combine_models.py': 'x', 'job.json': '{}' })
    const b = job('lora-merge', id('extract'), { 'l.safetensors.partial': 'x', 'extract_lora.py': 'x', 'job.json': '{}' })
    const c = job('lora-merge', id('diff'), { 'diff_models.py': 'x', 'extract_lora.py': 'x', 'job.json': '{}' })
    const r = await clear()
    expect([a, b, c].map(existsSync)).toEqual([false, false, false])
    expect(r.removed.sort()).toEqual([join(a, 'm.safetensors.partial'), join(b, 'l.safetensors.partial')].sort())
    expect(r.kept).toEqual([])
  })

  it('removes a model the app was killed over before it was checked', async () => {
    const a = job('lora-merge', id('combine'), { 'm.safetensors': model(40), 'combine_models.py': 'x', 'job.json': '{}' })
    await clear()
    expect(existsSync(a)).toBe(false)
  })

  it('removes a LoRA merge that was cut off while it was written', async () => {
    const a = job('lora-merge', id('lora'), { 'm.safetensors': model(4000, 100) })
    await clear()
    expect(existsSync(a)).toBe(false)
  })

  it('keeps a finished model whose move failed, with its recipe file', async () => {
    const files = { 'm.safetensors': model(40), 'm.safetensors.recipe.json': '{}' }
    const dirs = [job('lora-merge', id('lora'), files), job('lora-merge', id('combine'), files), job('lora-merge', id('extract'), { 'm.safetensors': model(40) })]
    const r = await clear()
    expect(dirs.map((d) => readdirSync(d).sort())).toEqual([Object.keys(files), Object.keys(files), ['m.safetensors']])
    // The user was told when the move failed.
    expect(r).toEqual({ removed: [], kept: [] })
    expect(logged.join('\n')).toContain(join(dirs[0], 'm.safetensors'))
  })

  it('names a checked model whose move was cut off, once', async () => {
    const dir = job('lora-merge', id('combine'), { 'm.safetensors': model(40), 'm.safetensors.recipe.json': '{}', 'combine_models.py': 'x', 'job.json': '{}' })
    expect((await clear()).kept).toEqual([join(dir, 'm.safetensors')])
    expect(readdirSync(dir).sort()).toEqual(['m.safetensors', 'm.safetensors.recipe.json'])
    utimesSync(dir, OLD / 1000, OLD / 1000)
    expect((await clear()).kept).toEqual([])
    expect(readFileSync(join(dir, 'm.safetensors'))).toEqual(model(40))
  })

  it('leaves alone what this session made, what is still being written, and folders and files that are not the jobs’ own', async () => {
    const partial = { 'm.safetensors.partial': 'x' }
    const mine = job('lora-merge', id('combine', START + 1000), partial)
    const busy = job('lora-merge', id('extract'), partial, Date.now())
    const starting = job('lora-merge', id('lora'), {}, Date.now() - 10 * 60_000)
    const other = job('lora-merge', 'my backups', partial)
    const withNote = job('lora-merge', id('score'), { 'job.json': '{}', 'score_images.py': 'x', 'notes.txt': 'mine' })
    const r = await clear()
    expect(r.removed).toEqual([])
    for (const d of [mine, busy, other]) expect(readdirSync(d)).toEqual(['m.safetensors.partial'])
    expect(existsSync(starting)).toBe(true)
    expect(readdirSync(withNote)).toEqual(['notes.txt'])
  })

  it('does not follow a link that has the name of a job', async () => {
    const real = job('quant', 'elsewhere', { 'm.safetensors.partial': 'x' })
    mkdirSync(join(base, 'lora-merge'))
    symlinkSync(real, join(base, 'lora-merge', id('combine')), 'junction')
    await clear()
    expect(readdirSync(real)).toEqual(['m.safetensors.partial'])
  })

  it('removes only the unfinished file of a killed quantize build, and nothing of a rental or verification', async () => {
    const build = job('quant', id('q'), { 'recipe.json': '{}', 'm.safetensors.partial': 'x' })
    const verify = job('quant', `q-${OLD.toString(36)}-zz`, { 'job.json': '{}', 'recipe.json': '{}', 'r.safetensors.partial': 'x' })
    const r = await clear()
    expect(r.removed).toEqual([join(build, 'm.safetensors.partial')])
    expect(readdirSync(build)).toEqual(['recipe.json'])
    expect(readdirSync(verify)).toHaveLength(3)
  })

  it('does nothing when there is no base folder yet', async () => {
    expect(await clearDeadJobs(join(base, 'nowhere'), { before: START })).toEqual({ removed: [], kept: [] })
  })
})

describe('index.ts', () => {
  it('clears dead jobs at the start of the app', () => {
    const src = readFileSync(join(__dirname, '../src/main/index.ts'), 'utf8')
    expect(src).toMatch(/^ {2}clearOldJobs\(\)$/m)
  })
})
