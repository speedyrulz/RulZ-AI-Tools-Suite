// merge/modelFiles.ts on real temp folders: the models folder, the output listing and the never-overwrite move.
import { spawn, spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, promises, readdirSync, readFileSync, rmSync, symlinkSync, utimesSync, writeFileSync } from 'node:fs'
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
  sidecarKeptNote,
  sourcePath,
  subfolderOf,
  toUncPath
} from '../src/main/merge/modelFiles'

let dir: string
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-mf-'))
})
afterEach(() => rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }))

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

  it('part file names are unique per move, with the source in their first part', () => {
    const a = partFileName('C:\\x\\m.safetensors')
    const b = partFileName('C:\\x\\m.safetensors')
    expect(a).not.toBe(b)
    expect(a).toMatch(/^\.rulz-part-[0-9a-f]{16}-[0-9a-f]{16}$/)
    expect(a.slice(0, 27)).toBe(b.slice(0, 27))
    expect(partFileName('C:\\X\\M.safetensors', 'id')).toBe(partFileName('c:\\x\\m.safetensors', 'id'))
  })

  it('other drive: a part file of another move of the same source (or a killed one) is not touched, not published', async () => {
    const s = src()
    const other = join(dst(), partFileName(s, 'aaaaaaaaaaaaaaaa'))
    file(other, 'HALF')
    const r = await moveNoOverwrite(s, dst(), { fs: crossVolume })
    expect(readFileSync(r.path, 'utf8')).toBe('MODEL')
    expect(readFileSync(other, 'utf8')).toBe('HALF')
    expect(readdirSync(dst()).sort()).toEqual([partFileName(s, 'aaaaaaaaaaaaaaaa'), 'merged_00001_.safetensors'].sort())
  })

  it('other drive: the part file is created exclusively; a name that is taken is never written or deleted', async () => {
    const s = src()
    const taken = join(dst(), partFileName(s, 'fixed'))
    file(taken, 'OTHER MOVE')
    await expect(moveNoOverwrite(s, dst(), { fs: crossVolume, partId: () => 'fixed' })).rejects.toThrow(/copy into the models folder failed/)
    expect(readFileSync(taken, 'utf8')).toBe('OTHER MOVE')
    expect(readFileSync(s, 'utf8')).toBe('MODEL')
    expect(readdirSync(dst())).toEqual([partFileName(s, 'fixed')])
  })

  it('a drive without hard links is refused, never renamed onto a final name (same drive)', async () => {
    const s = src()
    const r = moveNoOverwrite(s, dst(), {
      fs: {
        link: async () => {
          throw Object.assign(new Error('not supported'), { code: 'ENOTSUP' })
        }
      }
    })
    await expect(r).rejects.toThrow(/does not support hard links/)
    expect(readFileSync(s, 'utf8')).toBe('MODEL')
    expect(readdirSync(dst())).toEqual([])
  })

  it('a drive without hard links is refused before the copy to another drive, and its part file removed', async () => {
    const s = src()
    const linked: string[] = []
    const r = moveNoOverwrite(s, dst(), {
      fs: {
        ...crossVolume,
        link: async (_a, b) => {
          linked.push(b)
          throw Object.assign(new Error('not supported'), { code: 'EINVAL' })
        }
      }
    })
    await expect(r).rejects.toThrow(/does not support hard links/)
    expect(linked).toHaveLength(1) // only the check, before any data was copied
    expect(linked[0]).toMatch(/\.rulz-part-[0-9a-f]{16}-[0-9a-f]{16}-link$/)
    expect(readFileSync(s, 'utf8')).toBe('MODEL')
    expect(readdirSync(dst())).toEqual([])
  })

  it('a part file that cannot be removed after the move is named in the result', async () => {
    const s = src()
    const { promises } = await import('node:fs')
    const r = await moveNoOverwrite(s, dst(), {
      fs: {
        ...crossVolume,
        unlink: async (p) => {
          if (/\.rulz-part-[0-9a-f-]+$/.test(p)) throw Object.assign(new Error('busy'), { code: 'EBUSY' })
          await promises.unlink(p)
        }
      },
      retry: fast
    })
    expect(readFileSync(r.path, 'utf8')).toBe('MODEL')
    const left = readdirSync(dst()).filter((n) => n.startsWith('.rulz-part-'))
    expect(left).toHaveLength(1)
    expect(r.leftover).toContain('could not be removed (EBUSY)')
    expect(r.leftover).toContain(join(dst(), left[0]))
  })

  it('a part file that cannot be removed after a failed copy is named in the error', async () => {
    const big = file(join(dir, 'src', 'big_00001_.safetensors'), '')
    writeFileSync(big, Buffer.alloc(64 * 1024 * 1024, 7))
    const { promises } = await import('node:fs')
    const e = await moveNoOverwrite(big, dst(), {
      fs: {
        ...crossVolume,
        unlink: async (p) => {
          if (/\.rulz-part-[0-9a-f]{16}-[0-9a-f]{16}$/.test(p)) throw Object.assign(new Error('busy'), { code: 'EBUSY' })
          await promises.unlink(p)
        }
      },
      retry: fast,
      timeoutMs: 1
    }).catch((x: unknown) => x)
    expect(e).toBeInstanceOf(MoveUnfinishedError)
    const left = readdirSync(dst()).filter((n) => n.startsWith('.rulz-part-'))
    expect(left).toHaveLength(1)
    expect((e as Error).message).toContain('could not be removed (EBUSY)')
    expect((e as Error).message).toContain(join(dst(), left[0]))
    expect(existsSync(big)).toBe(true)
  })

  it('other drive: the recipe is copied to a part file and published with a link; a failed copy leaves nothing under its name', async () => {
    const s = src()
    file(`${s}.recipe.json`, '{"r":1}')
    const copiedTo: string[] = []
    const r = await moveNoOverwrite(s, dst(), {
      fs: {
        ...crossVolume,
        copyFile: async (_a, b) => {
          copiedTo.push(b)
          writeFileSync(b, '{"r"') // half a recipe, then the copy fails
          throw Object.assign(new Error('disk error'), { code: 'EIO' })
        }
      }
    })
    expect(readFileSync(r.path, 'utf8')).toBe('MODEL')
    expect(r.sidecar).toBeNull()
    expect(copiedTo).toHaveLength(1)
    expect(copiedTo[0]).toMatch(/\\\.rulz-part-[0-9a-f]{16}-[0-9a-f]{16}$/)
    expect(existsSync(`${r.path}.recipe.json`)).toBe(false)
    expect(readdirSync(dst())).toEqual(['merged_00001_.safetensors'])
    expect(readFileSync(`${s}.recipe.json`, 'utf8')).toBe('{"r":1}')
  })

  it('other drive: a recipe name taken while it was copied is never replaced', async () => {
    const s = src()
    file(`${s}.recipe.json`, '{"r":1}')
    const { promises } = await import('node:fs')
    let target = ''
    const r = await moveNoOverwrite(s, dst(), {
      fs: {
        ...crossVolume,
        copyFile: async (a, b) => {
          await promises.copyFile(a, b)
          writeFileSync(`${target}.recipe.json`, 'RACE')
        },
        link: async (a, b) => {
          if (!b.endsWith('.recipe.json') && !b.endsWith('-link')) target = b
          await promises.link(a, b)
        }
      }
    })
    expect(r.sidecar).toBeNull()
    expect(readFileSync(`${r.path}.recipe.json`, 'utf8')).toBe('RACE')
    expect(readFileSync(`${s}.recipe.json`, 'utf8')).toBe('{"r":1}')
    expect(readdirSync(dst()).filter((n) => n.startsWith('.rulz-part-'))).toEqual([])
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

describe('a recipe file that did not move is reported (MoveResult.sidecarKept)', () => {
  const src = (): string => file(join(dir, 'src', 'output', 'merged_00001_.safetensors'), 'MODEL')
  const dst = (): string => join(dir, 'dst', 'models', 'diffusion_models', 'merged')

  it('no recipe file at the source: nothing was left behind, nothing is said', async () => {
    const s = src()
    const r = await moveNoOverwrite(s, dst())
    expect(r.sidecar).toBeNull()
    expect(r.sidecarKept).toBeUndefined()
    expect(sidecarKeptNote(r)).toBeNull()
  })

  it('a recipe that moved along is not reported', async () => {
    const s = src()
    file(`${s}.recipe.json`, '{"r":1}')
    const r = await moveNoOverwrite(s, dst())
    expect(r.sidecar).toBe(join(dst(), 'merged_00001_.safetensors.recipe.json'))
    expect(r.sidecarKept).toBeUndefined()
    expect(sidecarKeptNote(r)).toBeNull()
  })

  it('the recipe name taken at the last moment: the recipe stays at the source and the result names it', async () => {
    const s = src()
    file(`${s}.recipe.json`, '{"r":1}')
    const r = await moveNoOverwrite(s, dst(), {
      fs: {
        link: async (a, b) => {
          await promises.link(a, b)
          if (!b.endsWith('.recipe.json')) writeFileSync(`${b}.recipe.json`, 'RACE')
        }
      }
    })
    expect(r.sidecar).toBeNull()
    expect(r.sidecarKept).toBe(`${s}.recipe.json`)
    expect(readFileSync(`${s}.recipe.json`, 'utf8')).toBe('{"r":1}')
    expect(readFileSync(`${r.path}.recipe.json`, 'utf8')).toBe('RACE')
    expect(sidecarKeptNote(r)).toBe(`The recipe file could not be moved next to the model (the name was taken or the copy failed), so it is still at ${s}.recipe.json.`)
  })

  it('other drive: a failed copy of the recipe is reported', async () => {
    const s = src()
    file(`${s}.recipe.json`, '{"r":1}')
    const r = await moveNoOverwrite(s, dst(), {
      fs: {
        ...crossVolume,
        copyFile: async () => {
          throw Object.assign(new Error('disk error'), { code: 'EIO' })
        }
      }
    })
    expect(r.sidecar).toBeNull()
    expect(r.sidecarKept).toBe(`${s}.recipe.json`)
  })

  it('a link that fails for the recipe (same drive) is reported', async () => {
    const s = src()
    file(`${s}.recipe.json`, '{"r":1}')
    const r = await moveNoOverwrite(s, dst(), {
      retry: fast,
      fs: {
        link: async (a, b) => {
          if (b.endsWith('.recipe.json')) throw Object.assign(new Error('nope'), { code: 'EIO' })
          await promises.link(a, b)
        }
      }
    })
    expect(r.sidecar).toBeNull()
    expect(r.sidecarKept).toBe(`${s}.recipe.json`)
  })

  it('a recipe placed under its final name whose original cannot be deleted: both exist, and the result says so', async () => {
    const s = src()
    file(`${s}.recipe.json`, '{"r":1}')
    const r = await moveNoOverwrite(s, dst(), {
      retry: fast,
      fs: {
        unlink: async (p) => {
          if (p.endsWith('.recipe.json')) throw Object.assign(new Error('busy'), { code: 'EBUSY' })
          await promises.unlink(p)
        }
      }
    })
    expect(r.sidecar).toBe(`${r.path}.recipe.json`)
    expect(r.sidecarKept).toBe(`${s}.recipe.json`)
    expect(existsSync(`${s}.recipe.json`)).toBe(true)
    expect(sidecarKeptNote(r)).toBe(`The recipe file was copied next to the model, but the original could not be deleted, so it is still at ${s}.recipe.json as well.`)
  })
})
