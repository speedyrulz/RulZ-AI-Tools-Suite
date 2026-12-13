import { existsSync } from 'node:fs'
import { mkdir, mkdtemp, readFile, rm, symlink, unlink, writeFile } from 'node:fs/promises'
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

  it('keeps a file that differs from its copy in the installed archive, and says so', async () => {
    dir = await mkdtemp(join(tmpdir(), 'rulz-remove-'))
    const ref = await mkdtemp(join(tmpdir(), 'rulz-ref-'))
    try {
      await put('added/same.py', 'as installed')
      await put('added/edited.py', 'the user changed this')
      await put('added/gone.py', 'no reference copy')
      await mkdir(join(ref, 'added'), { recursive: true })
      await writeFile(join(ref, 'added', 'same.py'), 'as installed')
      await writeFile(join(ref, 'added', 'edited.py'), 'as it was installed')
      const log: string[] = []
      await removeListedFiles(dir, ['added/same.py', 'added/edited.py', 'added/gone.py'], { reference: ref, log: (l) => log.push(l) })
      expect(existsSync(join(dir, 'added', 'same.py'))).toBe(false)
      expect(await readFile(join(dir, 'added', 'edited.py'), 'utf8')).toBe('the user changed this')
      expect(existsSync(join(dir, 'added', 'gone.py'))).toBe(true)
      expect(log).toContain('kept, changed since install: added/edited.py')
    } finally {
      await rm(ref, { recursive: true, force: true })
    }
  })

  it('never deletes through a folder link (a junction to another drive): the file outside stays', async () => {
    dir = await mkdtemp(join(tmpdir(), 'rulz-remove-'))
    const outside = await mkdtemp(join(tmpdir(), 'rulz-outside-'))
    try {
      await writeFile(join(outside, 'model.bin'), 'big')
      await mkdir(join(outside, 'sub'), { recursive: true })
      await writeFile(join(outside, 'sub', 'deep.bin'), 'big')
      // A junction needs no rights on Windows; on other systems it is a plain symlink.
      await symlink(outside, join(dir, 'models'), 'junction')
      const log: string[] = []
      await removeListedFiles(dir, ['models/model.bin', 'models/sub/deep.bin'], { log: (l) => log.push(l) })
      expect(existsSync(join(outside, 'model.bin'))).toBe(true)
      expect(existsSync(join(outside, 'sub', 'deep.bin'))).toBe(true)
      expect(existsSync(join(outside, 'sub'))).toBe(true)
      expect(log).toHaveLength(2)
    } finally {
      await unlink(join(dir, 'models')).catch(() => undefined)
      await rm(outside, { recursive: true, force: true })
    }
  })

  it('never deletes a file that is itself a link', async () => {
    dir = await mkdtemp(join(tmpdir(), 'rulz-remove-'))
    const outside = await mkdtemp(join(tmpdir(), 'rulz-outside-'))
    try {
      await writeFile(join(outside, 'target.txt'), 'x')
      await mkdir(join(dir, 'added'), { recursive: true })
      let linked = true
      try {
        await symlink(join(outside, 'target.txt'), join(dir, 'added', 'link.txt'), 'file')
      } catch {
        linked = false // a file symlink needs a privilege on Windows
      }
      await removeListedFiles(dir, ['added/link.txt'])
      expect(existsSync(join(outside, 'target.txt'))).toBe(true)
      if (linked) expect(existsSync(join(dir, 'added', 'link.txt'))).toBe(true)
    } finally {
      await rm(outside, { recursive: true, force: true })
    }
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
