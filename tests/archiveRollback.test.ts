import { existsSync } from 'node:fs'
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { listFiles, removeListedFiles } from '../src/main/archive'

let dir: string
afterEach(async () => {
  if (dir) await rm(dir, { recursive: true, force: true })
})

async function put(rel: string, text = 'x'): Promise<void> {
  await mkdir(join(dir, rel, '..'), { recursive: true })
  await writeFile(join(dir, rel), text)
}

describe('listFiles', () => {
  it('lists files below a folder with "/" paths', async () => {
    dir = await mkdtemp(join(tmpdir(), 'rulz-list-'))
    await put('a.py')
    await put('sub/deep/b.py')
    expect((await listFiles(dir)).sort()).toEqual(['a.py', 'sub/deep/b.py'])
  })
})

describe('removeListedFiles', () => {
  it('deletes the listed files and the folders they leave empty, and nothing else', async () => {
    dir = await mkdtemp(join(tmpdir(), 'rulz-remove-'))
    await put('keep.py', 'mine')
    await put('added/one.py')
    await put('added/deeper/two.py')
    await put('shared/new.py')
    await put('shared/venv-file.txt', 'made by the app')
    await removeListedFiles(dir, ['added/one.py', 'added/deeper/two.py', 'shared/new.py', 'missing/none.py'])
    expect(existsSync(join(dir, 'added'))).toBe(false)
    expect(existsSync(join(dir, 'shared', 'new.py'))).toBe(false)
    // A folder that still holds something not listed stays, with it.
    expect(await readFile(join(dir, 'shared', 'venv-file.txt'), 'utf8')).toBe('made by the app')
    expect(await readFile(join(dir, 'keep.py'), 'utf8')).toBe('mine')
    expect(existsSync(dir)).toBe(true)
  })

  it('never follows a path out of the folder', async () => {
    dir = await mkdtemp(join(tmpdir(), 'rulz-remove-'))
    const outside = join(dir, '..', `rulz-outside-${process.pid}.txt`)
    await writeFile(outside, 'x')
    await removeListedFiles(join(dir, 'inner'), [`../../${outside.split(/[\\/]/).pop()}`]).catch(() => undefined)
    expect(existsSync(outside)).toBe(true)
    await rm(outside, { force: true })
  })
})
