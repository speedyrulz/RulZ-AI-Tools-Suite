// merge/modelFiles.ts on real temp folders: the models folder, the output listing and the never-overwrite move.
import { spawn, spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, symlinkSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/types'
import {
  listOutputCandidates,
  modelsPath,
  moveNoOverwrite,
  MoveUnfinishedError,
  partFileName,
  resolveModelsDir,
  sourcePath,
  subfolderOf,
  toUncPath
} from '../src/main/merge/modelFiles'

let dir: string
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-mf-'))
})
afterEach(() => rmSync(dir, { recursive: true, force: true }))

const fast = { attempts: 3, delayMs: 1 }
const settings = (p: Partial<typeof DEFAULT_SETTINGS.ownServer>) => ({ ...DEFAULT_SETTINGS.ownServer, ...p })
const crossVolume = { volumeOf: async (d: string) => (d.toLowerCase().includes('dst') ? 2 : 1) }

function file(p: string, text = 'x'): string {
  mkdirSync(join(p, '..'), { recursive: true })
  writeFileSync(p, text)
  return p
}

describe('models folder and names', () => {
  it('uses the models folder setting, else <ComfyUI>\\models, and plain Windows paths', () => {
    expect(modelsPath(settings({ comfyDir: 'C:\\ai\\ComfyUI', modelsDir: '' }))).toBe('C:\\ai\\ComfyUI\\models')
    expect(modelsPath(settings({ modelsDir: 'E:\\models ' }))).toBe('E:\\models')
    expect(toUncPath('C:\\a\\b')).toBe('C:\\a\\b')
    expect(subfolderOf('checkpoint')).toBe('checkpoints')
    expect(subfolderOf('diffusion')).toBe('diffusion_models')
    expect(subfolderOf('lora')).toBe('loras')
    expect(sourcePath('C:\\m', 'lora', 'sub/x.safetensors')).toBe('C:\\m\\loras\\sub\\x.safetensors')
    expect(() => sourcePath('C:\\m', 'lora', '../evil')).toThrow(/not a name inside/)
    expect(() => sourcePath('C:\\m', 'lora', 'C:\\evil')).toThrow()
  })
  it('resolves the models folder to its real path, and says when it is missing or a file', async () => {
    const real = join(dir, 'real-models')
    mkdirSync(real)
    symlinkSync(real, join(dir, 'models-link'), 'junction')
    expect((await resolveModelsDir(settings({ modelsDir: join(dir, 'models-link') }))).toLowerCase()).toBe(real.toLowerCase())
    await expect(resolveModelsDir(settings({ modelsDir: join(dir, 'nope') }))).rejects.toThrow(/was not found/)
    file(join(dir, 'f'))
    await expect(resolveModelsDir(settings({ modelsDir: join(dir, 'f') }))).rejects.toThrow(/is not a folder/)
  })
})

describe('listOutputCandidates', () => {
  it('lists <stem>_*_.safetensors with exact case, skipping folders and links', async () => {
    const out = join(dir, 'output')
    const sub = join(out, 'diffusion_models')
    file(join(sub, 'merged_00001_.safetensors'), '12345')
    file(join(sub, 'merged_00002_.safetensors'))
    file(join(sub, 'Merged_00003_.safetensors'))
    file(join(sub, 'merged_00004_.safetensors.recipe.json'))
    file(join(sub, 'merged-x_00001_.safetensors'))
    file(join(sub, 'merged_00005.safetensors'))
    mkdirSync(join(sub, 'merged_00006_.safetensors'))
    mkdirSync(join(dir, 'elsewhere'))
    symlinkSync(join(dir, 'elsewhere'), join(sub, 'merged_00007_.safetensors'), 'junction')
    utimesSync(join(sub, 'merged_00001_.safetensors'), 1_700_000_000, 1_700_000_000)
    const got = (await listOutputCandidates(out, 'diffusion_models', 'merged')).sort((a, b) => a.name.localeCompare(b.name))
    expect(got.map((c) => c.name)).toEqual(['merged_00001_.safetensors', 'merged_00002_.safetensors'])
    expect(got[0]).toEqual({ path: join(sub, 'merged_00001_.safetensors'), name: 'merged_00001_.safetensors', sizeBytes: 5, mtime: 1_700_000_000 })
    expect(await listOutputCandidates(out, 'checkpoints', 'merged')).toEqual([])
    expect((await listOutputCandidates(out, 'diffusion_models', 'merged.x')).length).toBe(0)
    await expect(listOutputCandidates(out, '../x', 'merged')).rejects.toThrow()
  })
})

describe('moveNoOverwrite', () => {
  const src = (): string => file(join(dir, 'src', 'output', 'merged_00001_.safetensors'), 'MODEL')
  const dst = (): string => join(dir, 'dst', 'models', 'diffusion_models', 'merged')

  it('same drive: puts the file under its name and moves the recipe file along', async () => {
    const s = src()
    file(`${s}.recipe.json`, '{"r":1}')
    const r = await moveNoOverwrite(s, dst())
    expect(r).toEqual({ path: join(dst(), 'merged_00001_.safetensors'), sidecar: join(dst(), 'merged_00001_.safetensors.recipe.json'), sourceKept: null })
    expect(readFileSync(r.path, 'utf8')).toBe('MODEL')
    expect(readFileSync(r.sidecar!, 'utf8')).toBe('{"r":1}')
    expect(existsSync(s)).toBe(false)
    expect(existsSync(`${s}.recipe.json`)).toBe(false)
  })

  it('never overwrites: a taken name (or a taken recipe name) moves on to x-2, x-3', async () => {
    const s = src()
    file(join(dst(), 'merged_00001_.safetensors'), 'OLD')
    file(join(dst(), 'merged_00001_-2.safetensors.recipe.json'), 'OLD RECIPE')
    const r = await moveNoOverwrite(s, dst())
    expect(r.path).toBe(join(dst(), 'merged_00001_-3.safetensors'))
    expect(readFileSync(join(dst(), 'merged_00001_.safetensors'), 'utf8')).toBe('OLD')
    expect(readFileSync(join(dst(), 'merged_00001_-2.safetensors.recipe.json'), 'utf8')).toBe('OLD RECIPE')
    expect(existsSync(join(dst(), 'merged_00001_-2.safetensors'))).toBe(false)
    expect(readFileSync(r.path, 'utf8')).toBe('MODEL')
  })

  it('a name taken between the check and the link (EEXIST) is never replaced either', async () => {
    const s = src()
    let first = true
    const r = await moveNoOverwrite(s, dst(), {
      fs: {
        link: async (a, b) => {
          if (first) {
            first = false
            writeFileSync(b, 'RACE')
            throw Object.assign(new Error('exists'), { code: 'EEXIST' })
          }
          const { promises } = await import('node:fs')
          await promises.link(a, b)
        }
      }
    })
    expect(readFileSync(join(dst(), 'merged_00001_.safetensors'), 'utf8')).toBe('RACE')
    expect(r.path).toBe(join(dst(), 'merged_00001_-2.safetensors'))
  })

  it('other drive: copies through a hidden part file, then publishes it; no part file is left', async () => {
    const s = src()
    file(`${s}.recipe.json`, 'R')
    file(join(dst(), 'merged_00001_.safetensors'), 'OLD')
    const r = await moveNoOverwrite(s, dst(), { fs: crossVolume })
    expect(r.path).toBe(join(dst(), 'merged_00001_-2.safetensors'))
    expect(readFileSync(r.path, 'utf8')).toBe('MODEL')
    expect(readFileSync(r.sidecar!, 'utf8')).toBe('R')
    expect(existsSync(s)).toBe(false)
    expect(readdirSync(dst()).filter((n) => n.startsWith('.rulz-part-'))).toEqual([])
  })

  it('other drive: a leftover part file of an earlier, killed move is replaced, not published', async () => {
    const s = src()
    file(join(dst(), partFileName(s)), 'HALF')
    const r = await moveNoOverwrite(s, dst(), { fs: crossVolume })
    expect(readFileSync(r.path, 'utf8')).toBe('MODEL')
    expect(readdirSync(dst()).sort()).toEqual(['merged_00001_.safetensors'])
  })

  it('a stopped copy leaves no part file and keeps the source', async () => {
    const big = file(join(dir, 'src', 'big_00001_.safetensors'), '')
    writeFileSync(big, Buffer.alloc(64 * 1024 * 1024, 7))
    const ac = new AbortController()
    ac.abort()
    await expect(moveNoOverwrite(big, dst(), { fs: crossVolume, signal: ac.signal })).rejects.toBeInstanceOf(MoveUnfinishedError)
    expect(existsSync(big)).toBe(true)
    expect(readdirSync(dst())).toEqual([])
    // stopped while copying (out of time after 1 ms)
    const e = await moveNoOverwrite(big, dst(), { fs: crossVolume, timeoutMs: 1 }).catch((x: unknown) => x)
    expect(e).toBeInstanceOf(MoveUnfinishedError)
    expect((e as MoveUnfinishedError).source).toBe(big)
    expect(existsSync(big)).toBe(true)
    expect(readdirSync(dst())).toEqual([])
  })

  it('a source that stays locked is kept beside the moved file, and the move says so', async () => {
    const s = src()
    let tries = 0
    const r = await moveNoOverwrite(s, dst(), {
      retry: fast,
      fs: {
        unlink: async (p) => {
          if (p === s) {
            tries++
            throw Object.assign(new Error('busy'), { code: 'EBUSY' })
          }
          const { promises } = await import('node:fs')
          await promises.unlink(p)
        }
      }
    })
    expect(tries).toBe(3)
    expect(readFileSync(r.path, 'utf8')).toBe('MODEL')
    expect(existsSync(s)).toBe(true)
    expect(r.sourceKept).toContain('could not be deleted (EBUSY)')
    expect(r.sourceKept).toContain(s)
  })

  const python = process.env.RULZ_TEST_PYTHON || 'python'
  const pythonWorks = process.platform === 'win32' && spawnSync(python, ['-c', 'print(1)'], { windowsHide: true }).status === 0
  it.runIf(pythonWorks)('a source a program really holds open: moved, both kept, nothing overwritten', async () => {
    const s = src()
    // Python opens files without FILE_SHARE_DELETE, so Windows refuses to delete this one while it is open.
    const holder = spawn(python, ['-c', 'import sys,time\nf=open(sys.argv[1],"rb")\nprint("open",flush=True)\ntime.sleep(30)', s], { windowsHide: true })
    try {
      await new Promise<void>((res) => holder.stdout.once('data', () => res()))
      const r = await moveNoOverwrite(s, dst(), { retry: fast })
      expect(readFileSync(r.path, 'utf8')).toBe('MODEL')
      expect(existsSync(s)).toBe(true)
      expect(r.sourceKept).toMatch(/could not be deleted \((EBUSY|EPERM|EACCES)\)/)
    } finally {
      // The temp folder can only be removed once the holder has really ended.
      const ended = holder.exitCode !== null ? Promise.resolve() : new Promise((r) => holder.once('exit', r))
      holder.kill()
      await ended
    }
  }, 20_000)

  it('a missing source and a source already in the target folder', async () => {
    await expect(moveNoOverwrite(join(dir, 'none.safetensors'), dst())).rejects.toThrow('The file is no longer there.')
    const s = src()
    const same = await moveNoOverwrite(s, join(dir, 'src', 'output'))
    expect(same).toEqual({ path: s, sidecar: null, sourceKept: null })
    expect(existsSync(s)).toBe(true)
  })
})
