// loras/files.ts on a real temp folder: the LoRA listing (with junctions and loops) and the staging folder.
import { existsSync, mkdirSync, symlinkSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { listLoras, resolveStagingDir } from '../src/main/loras/files'
import { makeLoraEnv, type LoraEnv } from './lora-env'

let env: LoraEnv
beforeEach(() => {
  env = makeLoraEnv()
})
afterEach(() => env.cleanup())

function file(p: string): string {
  mkdirSync(join(p, '..'), { recursive: true })
  writeFileSync(p, 'x')
  return p
}

describe('listLoras', () => {
  it('lists .safetensors files with "/" separators, sorted, with spaces and sub-folders', async () => {
    file(join(env.loras, 'zeta.safetensors'))
    file(join(env.loras, 'Alpha Beta.safetensors'))
    file(join(env.loras, 'sub', 'dir', 'b.safetensors'))
    file(join(env.loras, 'sub', 'notes.txt'))
    file(join(env.loras, 'sub', 'a.safetensors.recipe.json'))
    file(join(env.loras, 'model.ckpt'))
    expect(await listLoras(env.models)).toEqual(['Alpha Beta.safetensors', 'sub/dir/b.safetensors', 'zeta.safetensors'])
  })

  it('counts the ending in any letter case (Windows names do not care, and ComfyUI compares in lower case)', async () => {
    file(join(env.loras, 'Big.SafeTensors'))
    expect(await listLoras(env.models)).toEqual(['Big.SafeTensors'])
  })

  it('skips a folder that only looks like a file, and a file that is only the ending', async () => {
    mkdirSync(join(env.loras, 'folder.safetensors'))
    file(join(env.loras, '.safetensors'))
    expect(await listLoras(env.models)).toEqual([])
  })

  it('gives [] when the loras folder is missing', async () => {
    expect(await listLoras(join(env.dir, 'nowhere'))).toEqual([])
  })

  it('follows a junction to another folder and lists its files under the junction name', async () => {
    const other = join(env.dir, 'elsewhere')
    file(join(other, 'style', 'x.safetensors'))
    symlinkSync(other, join(env.loras, 'linked'), 'junction')
    file(join(env.loras, 'a.safetensors'))
    expect(await listLoras(env.models)).toEqual(['a.safetensors', 'linked/style/x.safetensors'])
  })

  it('ends when a junction points back up (a loop) and lists every file once', async () => {
    file(join(env.loras, 'a.safetensors'))
    file(join(env.loras, 'sub', 'b.safetensors'))
    symlinkSync(env.loras, join(env.loras, 'sub', 'back'), 'junction')
    symlinkSync(env.models, join(env.loras, 'up'), 'junction')
    const names = await listLoras(env.models)
    expect(names).toEqual(['a.safetensors', 'sub/b.safetensors'])
  })

  it('works when the loras folder itself is a junction', async () => {
    const other = join(env.dir, 'real-loras')
    file(join(other, 'one.safetensors'))
    const models = join(env.dir, 'models2')
    mkdirSync(models)
    symlinkSync(other, join(models, 'loras'), 'junction')
    expect(await listLoras(models)).toEqual(['one.safetensors'])
  })
})

describe('resolveStagingDir', () => {
  it('makes <base>\\lora-merge and returns its real path', async () => {
    const got = await resolveStagingDir(env.base)
    expect(got).toBe(env.staging)
    expect(existsSync(got)).toBe(true)
    // asked again, it is the same folder and nothing breaks
    expect(await resolveStagingDir(env.base + '\\')).toBe(env.staging)
  })

  it('makes missing parent folders and resolves a junction', async () => {
    const real = join(env.dir, 'real-base')
    mkdirSync(real)
    symlinkSync(real, join(env.dir, 'base-link'), 'junction')
    expect((await resolveStagingDir(join(env.dir, 'base-link', 'deeper'))).toLowerCase()).toBe(join(real, 'deeper', 'lora-merge').toLowerCase())
  })

  it('says so when the folder cannot be made', async () => {
    file(join(env.dir, 'a-file'))
    await expect(resolveStagingDir(join(env.dir, 'a-file'))).rejects.toThrow(/Could not create the staging folder/)
  })
})
