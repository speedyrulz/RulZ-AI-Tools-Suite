// Copy, move, rename and new folder on real temporary folders. The numbers are the rules of docs/design.md.
import * as fs from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { failure, leftovers, World } from './helpers'

const small = { largeFile: 1000, pieceSize: 100 }

describe('copy', () => {
  it('copies files and folders, answers with what was made, and leaves nothing temporary', async () => {
    const w = new World()
    w.write(join(w.c, 'a.txt'))
    w.write(join(w.c, 'dir', 'sub', 'b.txt'))
    fs.mkdirSync(join(w.c, 'dir', 'empty'))
    const r = await w.paste('copy', [join(w.c, 'a.txt'), join(w.c, 'dir')], w.d)
    expect(r).toEqual({ created: [join(w.d, 'a.txt'), join(w.d, 'dir')], problems: [], cancelled: false })
    expect(w.tree(w.d)).toEqual({ 'a.txt': 'a.txt', 'dir/': '', 'dir/sub/': '', 'dir/sub/b.txt': 'b.txt', 'dir/empty/': '' })
    expect(w.tree(w.c)).toEqual(w.tree(w.d))
    expect(w.trashed).toEqual([])
    expect(w.progress.at(-1)).toMatchObject({ doneBytes: 10, doneFiles: 2 })
  })

  it('into its own folder makes "- Copy" names', async () => {
    const w = new World()
    const a = w.write(join(w.c, 'a.txt'))
    const dir = join(w.c, 'v1.5')
    w.write(join(dir, 'x'))
    await w.paste('copy', [a, dir], w.c)
    const r = await w.paste('copy', [a, dir], w.c)
    expect(r.created.map((p) => p.slice(w.c.length + 1))).toEqual(['a - Copy (2).txt', 'v1.5 - Copy (2)'])
    expect(w.names(w.c)).toEqual(['a - Copy (2).txt', 'a - Copy.txt', 'a.txt', 'v1.5', 'v1.5 - Copy', 'v1.5 - Copy (2)'])
  })

  it('keeps the modified time and the internet mark of a large file', async () => {
    const w = new World()
    Object.assign(w.deps, small)
    const a = w.write(join(w.c, 'big.bin'), Buffer.alloc(5050, 7))
    fs.writeFileSync(`${a}:Zone.Identifier`, '[ZoneTransfer]\r\nZoneId=3\r\n')
    fs.utimesSync(a, 1_600_000_000, 1_600_000_000)
    expect((await w.paste('copy', [a], w.d)).problems).toEqual([])
    const copy = join(w.d, 'big.bin')
    expect(fs.readFileSync(copy).equals(fs.readFileSync(a))).toBe(true)
    expect(fs.statSync(copy).mtimeMs).toBe(1_600_000_000_000)
    expect(fs.readFileSync(`${copy}:Zone.Identifier`, 'utf8')).toContain('ZoneId=3')
  })

  it('works with paths over 260 characters', async () => {
    const w = new World()
    let deep = join(w.c, 'deep')
    for (let i = 0; i < 6; i++) deep = join(deep, 'n'.repeat(60))
    w.write(join(deep, 'file.txt'), 'far down')
    expect((await w.paste('copy', [join(w.c, 'deep')], w.d)).problems).toEqual([])
    expect(w.read(join(deep.replace(w.c, w.d), 'file.txt'))).toBe('far down')
  })

  it('goes on after a problem and names the file and the reason (rule 9)', async () => {
    const w = new World()
    for (const n of ['a', 'b', 'c']) w.write(join(w.c, 'dir', n))
    w.patch({
      copyFile: async (from, to) => {
        if (from.endsWith('\\b')) throw failure('EBUSY')
        return w.real.copyFile(from, to)
      }
    })
    const r = await w.paste('copy', [join(w.c, 'gone.txt'), join(w.c, 'dir')], w.d)
    expect(w.names(join(w.d, 'dir'))).toEqual(['a', 'c'])
    expect(r.problems.map((p) => p.path)).toEqual([join(w.c, 'gone.txt'), join(w.c, 'dir', 'b')])
    expect(r.problems[1].reason).toBe('It is in use by another program.')
  })

  it('removes its unfinished copy when the drive is full', async () => {
    const w = new World()
    Object.assign(w.deps, small)
    const a = w.write(join(w.c, 'small'), 'x')
    const b = w.write(join(w.c, 'large'), Buffer.alloc(5000))
    w.patch({
      copyFile: async (_from, to) => {
        fs.writeFileSync(to, 'half')
        throw failure('ENOSPC')
      },
      utimes: async () => Promise.reject(failure('ENOSPC'))
    })
    const r = await w.paste('copy', [a, b], w.d)
    expect(r.problems.map((p) => p.reason)).toEqual(Array(2).fill('There is not enough free space on the drive.'))
    expect(r.created).toEqual([])
    expect(w.names(w.d)).toEqual([])
  })
})

describe('nothing is replaced without a question (rules 2 and 10)', () => {
  it('leaves out a clash that was not in the question, whatever the choice', async () => {
    for (const choice of ['replace', 'keep-both', 'skip'] as const) {
      for (const mode of ['copy', 'move'] as const) {
        const w = new World()
        const a = w.write(join(w.c, 'a.txt'), 'new')
        w.write(join(w.d, 'a.txt'), 'old')
        const r = await w.paste(mode, [a], w.d, choice, [])
        expect(r.problems[0].reason).toContain('already exists there')
        expect(w.tree(w.d)).toEqual({ 'a.txt': 'old' })
        expect(w.read(a)).toBe('new')
        expect(w.trashed).toEqual([])
      }
    }
  })

  it('a file that appears between the check and the act stays (link)', async () => {
    const w = new World()
    const a = w.write(join(w.c, 'a.txt'), 'new')
    w.patch({
      copyFile: async (from, to) => {
        await w.real.copyFile(from, to)
        w.write(join(w.d, 'a.txt'), 'someone else')
      }
    })
    const r = await w.paste('copy', [a], w.d)
    expect(r.problems).toHaveLength(1)
    expect(w.tree(w.d)).toEqual({ 'a.txt': 'someone else' })
  })

  it('and where the drive has no links (look-up and rename)', async () => {
    const w = new World()
    const a = w.write(join(w.c, 'a.txt'), 'new')
    w.patch({ link: async () => Promise.reject(failure('EISDIR')) })
    expect((await w.paste('copy', [a], w.d)).created).toEqual([join(w.d, 'a.txt')])
    expect(w.tree(w.d)).toEqual({ 'a.txt': 'new' })

    fs.unlinkSync(join(w.d, 'a.txt'))
    w.patch({
      link: async () => {
        w.write(join(w.d, 'a.txt'), 'someone else')
        throw failure('EISDIR')
      }
    })
    expect((await w.paste('copy', [a], w.d)).problems).toHaveLength(1)
    expect(w.tree(w.d)).toEqual({ 'a.txt': 'someone else' })
  })

  it('a folder that appears meanwhile is not merged into', async () => {
    const w = new World()
    w.write(join(w.c, 'dir', 'new'))
    w.patch({
      mkdir: async (path) => {
        w.write(join(path, 'theirs'))
        return w.real.mkdir(path)
      }
    })
    const r = await w.paste('copy', [join(w.c, 'dir')], w.d)
    expect(r.problems).toHaveLength(1)
    expect(w.tree(w.d)).toEqual({ 'dir/': '', 'dir/theirs': 'theirs' })
  })

  it('a move on the same drive looks the target up right before the rename, also when it tries again', async () => {
    const w = new World()
    const a = w.write(join(w.c, 'a.txt'), 'new')
    let tries = 0
    w.patch({
      rename: async () => {
        tries++
        w.write(join(w.d, 'a.txt'), 'someone else')
        throw failure('EBUSY')
      }
    })
    const r = await w.paste('move', [a], w.d)
    expect(tries).toBe(1)
    expect(r.problems[0].reason).toContain('already exists there')
    expect([w.read(a), w.read(join(w.d, 'a.txt'))]).toEqual(['new', 'someone else'])
  })

  it('a target that cannot be looked up is not taken for free', async () => {
    const w = new World()
    const a = w.write(join(w.c, 'a.txt'))
    w.write(join(w.d, 'a.txt'), 'old')
    w.patch({ lstat: async (p) => (p === join(w.d, 'a.txt') ? Promise.reject(failure('EPERM')) : w.real.lstat(p)) })
    const r = await w.paste('move', [a], w.d, 'replace')
    expect(r.problems).toHaveLength(1)
    expect(w.read(join(w.d, 'a.txt'))).toBe('old')
  })

  it('two sources with the same name: the second one never replaces the first', async () => {
    const w = new World()
    const one = w.write(join(w.c, '1', 'a.txt'), 'one')
    const two = w.write(join(w.c, '2', 'a.txt'), 'two')
    w.write(join(w.d, 'a.txt'), 'old')
    const r = await w.paste('move', [one, two], w.d, 'replace')
    expect(w.read(join(w.d, 'a.txt'))).toBe('one')
    expect(w.read(two)).toBe('two')
    expect(r.problems.map((p) => p.path)).toEqual([two])
    expect(w.trashed).toEqual([join(w.d, 'a.txt')])
  })

  it('"Keep both" takes the next free number, "Skip" leaves both alone', async () => {
    const w = new World()
    const a = w.write(join(w.c, 'a.txt'), 'new')
    w.write(join(w.d, 'a.txt'), 'old')
    w.write(join(w.d, 'a (2).txt'), 'older')
    expect((await w.paste('copy', [a], w.d, 'keep-both')).created).toEqual([join(w.d, 'a (3).txt')])
    expect((await w.paste('move', [a], w.d, 'skip')).created).toEqual([])
    expect(w.read(a)).toBe('new')
    expect((await w.paste('move', [a], w.d, 'keep-both')).created).toEqual([join(w.d, 'a (4).txt')])
    expect(w.tree(w.d)).toEqual({ 'a.txt': 'old', 'a (2).txt': 'older', 'a (3).txt': 'new', 'a (4).txt': 'new' })
    expect(w.names(w.c)).toEqual([])
  })
})

describe('rename and new folder', () => {
  it('never replaces, but may change capitals', async () => {
    const w = new World()
    const a = w.write(join(w.c, 'a.txt'))
    w.write(join(w.c, 'b.txt'), 'b')
    await expect(w.engine().rename(a, 'b.txt')).rejects.toThrow('already exists')
    await expect(w.engine().rename(a, 'B.TXT')).rejects.toThrow('already exists')
    expect(await w.engine().rename(a, 'A.txt')).toBe(join(w.c, 'A.txt'))
    expect(w.names(w.c)).toEqual(['A.txt', 'b.txt'])
    expect(await w.engine().rename(join(w.c, 'A.txt'), 'c.txt')).toBe(join(w.c, 'c.txt'))
    expect(w.read(join(w.c, 'b.txt'))).toBe('b')
  })

  it('a second name of the same file (a hard link) is taken too', async () => {
    const w = new World()
    const a = w.write(join(w.c, 'a.txt'))
    fs.linkSync(a, join(w.c, 'b.txt'))
    await expect(w.engine().rename(a, 'b.txt')).rejects.toThrow('already exists')
    expect(w.names(w.c)).toEqual(['a.txt', 'b.txt'])
  })

  it('where capitals matter (a folder of WSL), a file that differs only in them is not replaced', async () => {
    const w = new World()
    const a = w.write(join(w.c, 'a.txt'))
    const [entry] = fs.readdirSync(w.c, { withFileTypes: true })
    const other = Object.assign(Object.create(entry), { name: 'A.txt' }) as fs.Dirent
    w.patch({ readdir: async () => [entry, other], rename: async () => Promise.reject(new Error('must not run')) })
    await expect(w.engine().rename(a, 'A.txt')).rejects.toThrow('already exists')
  })

  it('refuses names Windows does not allow and drive roots (rule 11)', async () => {
    const w = new World()
    const a = w.write(join(w.c, 'a.txt'))
    for (const bad of ['', ' ', '.', '..', 'x\\y', 'x/y', 'a:b', 'a?', 'con', 'NUL.txt', 'x.', 'x ', 'x\u0001']) {
      await expect(w.engine().rename(a, bad)).rejects.toThrow()
    }
    await expect(w.engine().rename('C:\\', 'x')).rejects.toThrow('whole drive')
    await expect(w.engine().rename('\\\\server\\share\\', 'x')).rejects.toThrow('whole drive')
    await expect(w.engine().rename('a.txt', 'x')).rejects.toThrow('full path')
    expect(w.names(w.c)).toEqual(['a.txt'])
  })

  it('lets go of the watchers in the folder and takes them up again', async () => {
    const w = new World()
    fs.mkdirSync(join(w.c, 'dir'))
    await w.engine().rename(join(w.c, 'dir'), 'dir2')
    expect(w.released).toEqual([join(w.c, 'dir'), `back ${join(w.c, 'dir')}`])
  })

  it('makes New folder, New folder (2)', async () => {
    const w = new World()
    w.write(join(w.c, 'New folder'), 'a file with this name')
    expect(await w.engine().newFolder(w.c)).toBe(join(w.c, 'New folder (2)'))
    expect(await w.engine().newFolder(w.c)).toBe(join(w.c, 'New folder (3)'))
    await expect(w.engine().newFolder(join(w.c, 'none'))).rejects.toThrow()
  })
})

describe('links (rule 6)', () => {
  function withLink(): { w: World; dir: string; outside: string } {
    const w = new World()
    const outside = join(w.root, 'outside')
    w.write(join(outside, 'precious.txt'))
    const dir = join(w.c, 'dir')
    w.write(join(dir, 'a.txt'))
    fs.symlinkSync(outside, join(dir, 'junction'), 'junction')
    return { w, dir, outside }
  }

  it('a copy leaves them out and says so', async () => {
    const { w, dir } = withLink()
    const r = await w.paste('copy', [dir, join(dir, 'junction')], w.d)
    expect(w.tree(w.d)).toEqual({ 'dir/': '', 'dir/a.txt': 'a.txt' })
    expect(r.problems.map((p) => p.path)).toEqual([join(dir, 'junction'), join(dir, 'junction')])
  })

  it('a move on the same drive moves the link itself', async () => {
    const { w, dir, outside } = withLink()
    const r = await w.paste('move', [join(dir, 'junction')], w.d)
    expect(r.problems).toEqual([])
    expect(fs.lstatSync(join(w.d, 'junction')).isSymbolicLink()).toBe(true)
    expect(w.names(outside)).toEqual(['precious.txt'])
  })

  it('a move to another drive leaves the link and its folder, and never goes through it', async () => {
    const { w, dir, outside } = withLink()
    w.twoDrives()
    const r = await w.paste('move', [dir, join(dir, 'junction')], w.d)
    expect(w.tree(w.c)).toEqual({ 'dir/': '', 'dir/junction': '<link>' })
    expect(w.tree(w.d)).toEqual({ 'dir/': '', 'dir/a.txt': 'a.txt' })
    expect(w.names(outside)).toEqual(['precious.txt'])
    expect(r.problems).toHaveLength(2)
  })
})

describe('a folder cannot go into itself (rule 7)', () => {
  it('also not through a junction or with other capitals', async () => {
    const w = new World()
    const dir = join(w.c, 'Dir')
    w.write(join(dir, 'sub', 'a.txt'))
    fs.symlinkSync(join(dir, 'sub'), join(w.d, 'way in'), 'junction')
    const before = w.tree(w.root)
    for (const target of [dir, join(dir, 'sub'), join(w.c, 'dIR', 'SUB'), join(w.d, 'way in')]) {
      for (const mode of ['copy', 'move'] as const) {
        const r = await w.paste(mode, [dir], target)
        expect(r.problems[0].reason).toContain('into itself')
      }
    }
    expect(w.tree(w.root)).toEqual(before)
  })

  it('a neighbour whose name starts the same is fine', async () => {
    const w = new World()
    w.write(join(w.c, 'dir', 'a'))
    fs.mkdirSync(join(w.c, 'dir2'))
    expect((await w.paste('move', [join(w.c, 'dir')], join(w.c, 'dir2'))).problems).toEqual([])
  })
})

describe('move to another drive (rule 5)', () => {
  it('moves everything and removes the source from the inside out', async () => {
    const w = new World().twoDrives()
    w.write(join(w.c, 'dir', 'sub', 'a.txt'), 'a')
    w.write(join(w.c, 'dir', 'b.txt'), 'b')
    const single = w.write(join(w.c, 'c.txt'), 'c')
    fs.chmodSync(single, 0o444) // a read-only file can be flushed too
    const r = await w.paste('move', [join(w.c, 'dir'), single], w.d)
    expect(r).toEqual({ created: [join(w.d, 'dir'), join(w.d, 'c.txt')], problems: [], cancelled: false })
    expect(w.names(w.c)).toEqual([])
    expect(w.tree(w.d)).toEqual({ 'dir/': '', 'dir/sub/': '', 'dir/sub/a.txt': 'a', 'dir/b.txt': 'b', 'c.txt': 'c' })
    expect(fs.statSync(join(w.d, 'c.txt')).mode & 0o222).toBe(0)
    expect(w.progress.some((p) => p.totalFiles === 3 && p.totalBytes === 3)).toBe(true)
  })

  const steps = {
    copyFile: async () => Promise.reject(failure('EIO')),
    open: async () => Promise.reject(failure('EIO')), // the flush
    mkdir: async () => Promise.reject(failure('EPERM')),
    unlink: async () => Promise.reject(failure('EPERM')),
    rmdir: async () => Promise.reject(failure('EPERM'))
  }
  for (const [name, broken] of Object.entries(steps)) {
    it(`loses nothing when ${name} fails`, async () => {
      const w = new World().twoDrives()
      const a = w.write(join(w.c, 'dir', 'a.txt'), 'a')
      w.patch({ [name]: broken })
      const r = await w.paste('move', [join(w.c, 'dir')], w.d)
      expect(r.problems.length).toBeGreaterThan(0)
      const kept = fs.existsSync(a) ? w.read(a) : w.read(join(w.d, 'dir', 'a.txt'))
      expect(kept).toBe('a')
      if (name !== 'rmdir') expect(fs.existsSync(a)).toBe(true)
    })
  }

  it('keeps the source when neither link nor rename gives the copy its name', async () => {
    const w = new World().twoDrives()
    const a = w.write(join(w.c, 'a.txt'))
    w.patch({ link: async () => Promise.reject(failure('EIO')), rename: async (f) => Promise.reject(failure(f === a ? 'EXDEV' : 'EIO')) })
    const r = await w.paste('move', [a], w.d)
    expect(r.problems[0].reason).toContain('error while reading or writing')
    expect(w.names(w.c)).toEqual(['a.txt'])
    expect(w.names(w.d)).toEqual([])
  })

  it('keeps a source that changed during the copy, and throws the copy away', async () => {
    const w = new World().twoDrives()
    const a = w.write(join(w.c, 'a.txt'), 'one')
    w.patch({
      copyFile: async (from, to) => {
        await w.real.copyFile(from, to)
        fs.writeFileSync(from, 'one and more')
      }
    })
    const r = await w.paste('move', [a], w.d)
    expect(r.problems[0].reason).toContain('changed while it was being copied')
    expect([w.read(a), w.names(w.d).length]).toEqual(['one and more', 0])
  })

  it('keeps a source that changed right before it would be removed, with the same size', async () => {
    const w = new World().twoDrives()
    const a = w.write(join(w.c, 'a.txt'), 'one')
    w.patch({
      link: async (from, to) => {
        await w.real.link(from, to)
        fs.writeFileSync(a, 'two')
        fs.utimesSync(a, 1, 1)
      }
    })
    const r = await w.paste('move', [a], w.d)
    expect(r.problems[0].reason).toContain('changed while it was being moved')
    expect([w.read(a), w.read(join(w.d, 'a.txt'))]).toEqual(['two', 'one'])
  })

  it('keeps the source when the copy is not there with the right size', async () => {
    const w = new World().twoDrives()
    const a = w.write(join(w.c, 'a.txt'), 'one')
    w.patch({
      link: async (from, to) => {
        await w.real.link(from, to)
        fs.unlinkSync(to)
        fs.writeFileSync(to, 'x')
      }
    })
    expect((await w.paste('move', [a], w.d)).problems[0].reason).toContain('could not be confirmed')
    expect(w.read(a)).toBe('one')
  })

  it('keeps a source folder in which something new appeared', async () => {
    const w = new World().twoDrives()
    const a = w.write(join(w.c, 'dir', 'a.txt'))
    w.patch({
      unlink: async (path) => {
        if (path === a) w.write(join(w.c, 'dir', 'new.txt'), 'new')
        return w.real.unlink(path)
      }
    })
    const r = await w.paste('move', [join(w.c, 'dir')], w.d)
    expect(r.problems[0].reason).toContain('something is still in it')
    expect(w.tree(w.c)).toEqual({ 'dir/': '', 'dir/new.txt': 'new' })
  })

  it('does not remove a source folder that became a link', async () => {
    const w = new World().twoDrives()
    const dir = join(w.c, 'dir')
    const a = w.write(join(dir, 'a.txt'))
    const other = join(w.root, 'other')
    fs.mkdirSync(other)
    w.patch({
      unlink: async (path) => {
        await w.real.unlink(path)
        if (path !== a) return
        fs.rmdirSync(dir)
        fs.symlinkSync(other, dir, 'junction')
      }
    })
    expect((await w.paste('move', [dir], w.d)).problems).toHaveLength(1)
    expect(fs.lstatSync(dir).isSymbolicLink()).toBe(true)
  })

  it('a clash inside the new folder keeps both files', async () => {
    const w = new World().twoDrives()
    const a = w.write(join(w.c, 'dir', 'a.txt'), 'mine')
    w.patch({
      mkdir: async (path) => {
        await w.real.mkdir(path)
        w.write(join(path, 'a.txt'), 'theirs')
      }
    })
    const r = await w.paste('move', [join(w.c, 'dir')], w.d)
    expect(r.problems).toHaveLength(1)
    expect([w.read(a), w.read(join(w.d, 'dir', 'a.txt'))]).toEqual(['mine', 'theirs'])
    expect(leftovers(w)).toEqual([])
  })
})

describe('cancel (rule 8)', () => {
  it('stops inside a large file and removes only the unfinished copy', async () => {
    for (const mode of ['copy', 'move'] as const) {
      const w = new World().twoDrives()
      Object.assign(w.deps, small)
      const a = w.write(join(w.c, 'a.txt'), 'a')
      const big = w.write(join(w.c, 'big.bin'), Buffer.alloc(100_000))
      const report = w.report()
      const plain = report.progress
      report.progress = (change) => {
        plain(change)
        if ((change.doneBytes ?? 0) > 5000) w.stop.abort()
      }
      const r = await w.engine().transfer({ mode, sources: [a, big], target: w.d, conflicts: [], choice: 'skip' }, report)
      expect(r).toEqual({ created: [join(w.d, 'a.txt')], problems: [], cancelled: true })
      expect(w.tree(w.d)).toEqual({ 'a.txt': 'a' })
      expect(fs.statSync(big).size).toBe(100_000)
      expect(Math.max(...w.progress.map((p) => Number(p.doneBytes ?? 0)))).toBeLessThan(6000)
    }
  })

  it('stops between files', async () => {
    const w = new World()
    const files = ['1', '2', '3'].map((n) => w.write(join(w.c, n)))
    w.patch({
      copyFile: async (from, to) => {
        await w.real.copyFile(from, to)
        if (from === files[1]) w.stop.abort()
      }
    })
    const r = await w.paste('copy', files, w.d)
    expect(r.cancelled).toBe(true)
    expect(w.names(w.d)).toEqual(['1'])
  })
})

describe('odd sources', () => {
  it('a drive, a relative path and the folder it is already in are refused (rule 11)', async () => {
    const w = new World()
    const a = w.write(join(w.c, 'a.txt'))
    const r = await w.paste('move', ['C:\\', '\\\\server\\share\\', 'a.txt', a], w.c)
    expect(r.problems).toHaveLength(4)
    expect(r.problems[3].reason).toBe('It is already in this folder.')
    await expect(w.paste('copy', [a], join(w.c, 'none'))).rejects.toThrow()
    await expect(w.paste('copy', [a], a)).rejects.toThrow('not a folder')
  })

  it('a file inside a folder that was just moved is not a problem', async () => {
    const w = new World()
    const a = w.write(join(w.c, 'dir', 'a.txt'))
    const r = await w.paste('move', [join(w.c, 'dir'), a], w.d)
    expect(r.problems).toEqual([])
  })
})
