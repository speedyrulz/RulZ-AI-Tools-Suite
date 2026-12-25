// "Bring it back" after Undo, the restore-point part: exactly what the undo took away comes back, and nothing
// that restore points do not hold (or that changed since) is ever written over, deleted or moved.
import { execFileSync } from 'node:child_process'
import { chmodSync, existsSync, lstatSync, mkdirSync, mkdtempSync, promises, readFileSync, readdirSync, readlinkSync, renameSync, rmSync, statSync, symlinkSync, truncateSync, unlinkSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { afterAll, afterEach, describe, expect, it, vi } from 'vitest'
import { notAsAfterUndo } from '../src/main/project/bringBack'
import { CopySnapshots, GitSnapshots, gitInstalled, type UndonePoint } from '../src/main/project/snapshots'

/** A file that another program has open: it can't be read. */
const heldOpen = vi.hoisted(() => ({ path: '' }))
vi.mock('node:fs', async (original) => {
  const real = await original<typeof import('node:fs')>()
  const createReadStream = (path: string, ...rest: []): unknown => {
    if (path === heldOpen.path) throw Object.assign(new Error('EBUSY: made up'), { code: 'EBUSY' })
    return real.createReadStream(path, ...rest)
  }
  return { ...real, createReadStream }
})

const base = mkdtempSync(join(tmpdir(), 'rulz-bring-back-'))
afterAll(() => rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 }), 120_000)
afterEach(() => void vi.restoreAllMocks())
const onWindows = process.platform === 'win32'
/** More of them on demand: BRING_BACK_SEEDS=300. */
const SEEDS = Number(process.env.BRING_BACK_SEEDS ?? 12)
let n = 0

interface Project {
  root: string
  gitDir: string
  snaps: GitSnapshots
}
function project(files: Record<string, string> = {}): Project {
  const root = join(base, `p${++n}`)
  const gitDir = join(base, `p${n}.git`)
  mkdirSync(root)
  for (const [rel, text] of Object.entries(files)) put(root, rel, text)
  return { root, gitDir, snaps: new GitSnapshots(gitDir, root) }
}
const put = (root: string, rel: string, text: string | Buffer): void => {
  mkdirSync(dirname(join(root, rel)), { recursive: true })
  writeFileSync(join(root, rel), text)
}
const drop = (root: string, rel: string): void => rmSync(join(root, rel), { recursive: true, force: true, maxRetries: 10, retryDelay: 200 })
const big = (root: string, rel: string, mb = 51): void => {
  put(root, rel, '')
  truncateSync(join(root, rel), mb * 1024 * 1024)
}
const git = (p: Project, ...args: string[]): string => execFileSync('git', ['--git-dir', p.gitDir, ...args], { cwd: p.root, encoding: 'utf8' }).trim()

/** Everything in the project apart from .git folders: content (size of a big file), links, empty folders, executable bits. */
function tree(root: string, dir = ''): Record<string, string> {
  const out: Record<string, string> = {}
  for (const name of readdirSync(join(root, dir))) {
    const rel = dir ? `${dir}/${name}` : name
    const abs = join(root, rel)
    const st = lstatSync(abs)
    if (name === '.git') continue
    if (st.isSymbolicLink()) out[rel] = `link to ${readlinkSync(abs)}`
    else if (st.isDirectory()) {
      const inside = tree(root, rel)
      if (Object.keys(inside).length) Object.assign(out, inside)
      else out[`${rel}/`] = 'empty folder'
    } else out[rel] = `${!onWindows && st.mode & 0o100 ? 'executable ' : ''}${st.size > 1e6 ? `${st.size} bytes` : readFileSync(abs).toString('latin1')}`
  }
  return out
}

/** The files waiting in the hidden folder: their content by path. */
const waiting = (root: string): Record<string, string> => Object.fromEntries(Object.entries(tree(root)).filter(([f]) => f.startsWith('.rulz-bring-back/')))

/** Makes git take an edit that keeps the size and the date for none, as it can on Windows (no "status changed" date there). */
function blindGit(p: Project, rel: string): { edit: (text: string) => void } {
  const old = new Date('2020-01-01T00:00:00Z')
  git(p, 'config', 'core.trustctime', 'false')
  utimesSync(join(p.root, rel), old, old)
  git(p, '--work-tree', p.root, 'update-index', '-q', '--refresh')
  return {
    edit: (text) => {
      expect(text.length).toBe(statSync(join(p.root, rel)).size)
      writeFileSync(join(p.root, rel), text)
      utimesSync(join(p.root, rel), old, old)
    }
  }
}

/** Undoes a made-up task; returns its point and what the project looked like before the undo. */
async function undone(p: Project, task: () => void | Promise<void>): Promise<{ point: UndonePoint; made: Record<string, string>; after: Record<string, string> }> {
  const snap = await p.snaps.begin('t', 'task')
  await task()
  const made = tree(p.root)
  const point = await p.snaps.restore(snap, 'task')
  expect(point).not.toBeNull()
  return { point: point!, made, after: tree(p.root) }
}

/** Both ways of asking say no, and nothing in the project changed. */
async function refuses(p: Project, point: UndonePoint, reason: string, files: string[], words: RegExp): Promise<void> {
  const before = tree(p.root)
  expect(await p.snaps.whyNotBringBack(point)).toEqual({ reason, files })
  await expect(p.snaps.bringBack(point)).rejects.toThrow(words)
  expect(tree(p.root)).toEqual(before)
}

// On Windows its longest tests do over a minute of work with files, more on a slow computer.
describe.runIf(await gitInstalled())('Bring it back', { timeout: 300_000 }, () => {
  describe('never loses a file that restore points leave out', () => {
    it('a video over 50 MB that now sits where a file would come back', async () => {
      const p = project({ 'a.txt': 'a' })
      const { point } = await undone(p, () => put(p.root, 'media/movie.mp4', 'small'))
      big(p.root, 'media/movie.mp4')
      await refuses(p, point, 'in-the-way', ['media/movie.mp4'], /media\/movie\.mp4/)
    })

    it('an excluded file (*.log) where a folder would come back, and a folder where a file would', async () => {
      const p = project({ 'a.txt': 'a' })
      const { point } = await undone(p, () => {
        put(p.root, 'run.log/part.txt', 'x')
        put(p.root, 'notes/run/part.txt', 'x')
        put(p.root, 'dist', 'a file called dist')
      })
      // "run.log/" is itself left out, so only the two others were removed.
      drop(p.root, 'run.log')
      big(p.root, 'notes')
      put(p.root, 'dist/app.js', 'built')
      await refuses(p, point, 'in-the-way', ['dist/app.js', 'notes'], /Nothing was changed/)
    })

    it('left-out files inside a folder that a file would replace', async () => {
      const p = project({ 'tool/readme.txt': 'r', 'tool/sub/x.txt': 'x' })
      const { point } = await undone(p, () => {
        drop(p.root, 'tool')
        put(p.root, 'tool', 'one file')
      })
      put(p.root, 'tool/node_modules/m.js', 'm')
      big(p.root, 'tool/sub/clip.mp4')
      mkdirSync(join(p.root, 'tool/empty'))
      await refuses(p, point, 'in-the-way', ['tool/empty', 'tool/node_modules', 'tool/sub/clip.mp4'], /tool\/node_modules/)
    })

    it('a repository of its own where a file would come back', async () => {
      const p = project({ 'a.txt': 'a' })
      const { point } = await undone(p, () => put(p.root, 'lib', 'one file'))
      mkdirSync(join(p.root, 'lib'))
      execFileSync('git', ['init', '-q'], { cwd: join(p.root, 'lib') })
      await refuses(p, point, 'in-the-way', ['lib/.git'], /lib\/\.git/)
      expect(existsSync(join(p.root, 'lib/.git/HEAD'))).toBe(true)
    })

    it('left-out neighbours of files that come back or go stay as they are', async () => {
      const p = project({ '.gitignore': 'photos/\n', 'old/a.txt': 'a', 'web/i.html': 'i' })
      execFileSync('git', ['init', '-q'], { cwd: join(p.root, 'web') })
      for (let i = 0; i < 1050; i++) put(p.root, `photos/${i}.jpg`, `${i}`)
      big(p.root, 'old/clip.mp4')
      put(p.root, 'old/node_modules/m.js', 'm')
      const { point, made } = await undone(p, () => {
        drop(p.root, 'old/a.txt')
        put(p.root, 'node_modules/n.js', 'n')
        put(p.root, 'web/new.js', 'new')
        big(p.root, 'new/film.mp4')
        put(p.root, 'new/film.txt', 't')
      })
      expect(existsSync(join(p.root, 'new/film.txt'))).toBe(false)
      expect(await p.snaps.whyNotBringBack(point)).toBeNull()
      await p.snaps.bringBack(point)
      expect(tree(p.root)).toEqual(made)
      expect(existsSync(join(p.root, 'web/.git/HEAD'))).toBe(true)
    })

    it('a left-out file the undo kept is not in its own way, until it changes', async () => {
      const p = project({ 'a.txt': 'a' })
      big(p.root, 'v.mp4')
      const first = await p.snaps.begin('t1', 't1')
      put(p.root, 'v.mp4', 'small')
      await p.snaps.begin('t2', 't2')
      big(p.root, 'v.mp4', 52)
      put(p.root, 'a.txt', 'b')
      const made = tree(p.root)
      const point = (await p.snaps.restore(first, 't1'))!
      expect(tree(p.root)['v.mp4']).toBe(made['v.mp4'])
      expect(await p.snaps.whyNotBringBack(point)).toBeNull()
      big(p.root, 'v.mp4', 53)
      await refuses(p, point, 'in-the-way', ['v.mp4'], /v\.mp4/)
      big(p.root, 'v.mp4', 52)
      await p.snaps.bringBack(point)
      expect(tree(p.root)).toEqual(made)
    })

    it('says no when the undo wrote over a big file it could not save', async () => {
      const p = project({ 'x.bin': 'first', 'a.txt': 'a' })
      const first = await p.snaps.begin('t1', 't1')
      drop(p.root, 'x.bin')
      await p.snaps.begin('t2', 't2')
      big(p.root, 'x.bin')
      put(p.root, 'a.txt', 'b')
      const point = (await p.snaps.restore(first, 't1'))!
      await refuses(p, point, 'missing', ['x.bin'], /x\.bin/)
    })

    it('a big folder the task told git to ignore: the undo left it alone, so the rest can come back', async () => {
      const p = project({ 'a.txt': 'a' })
      const { point, made, after } = await undone(p, () => {
        put(p.root, '.gitignore', 'data/\n')
        for (let i = 0; i < 1050; i++) put(p.root, `data/${i}.txt`, `${i}`)
        put(p.root, 'a.txt', 'A')
      })
      expect(after['data/5.txt']).toBe('5')
      expect(await p.snaps.whyNotBringBack(point)).toBeNull()
      await p.snaps.bringBack(point)
      expect(tree(p.root)).toEqual(made)
      // And the next task and its undo leave it alone too.
      const next = await p.snaps.begin('t2', 't2')
      expect(await p.snaps.changedSince(next)).toEqual([])
      put(p.root, 'a.txt', 'B')
      await p.snaps.restore(next, 't2')
      expect(tree(p.root)).toEqual(made)
    })

    it('but not when the undo wrote over a file in such a folder', async () => {
      const p = project({ 'a.txt': 'a', 'data/5.txt': 'first' })
      const first = await p.snaps.begin('t1', 't1')
      drop(p.root, 'data')
      await p.snaps.begin('t2', 't2')
      put(p.root, '.gitignore', 'data/\n')
      for (let i = 0; i < 1050; i++) put(p.root, `data/${i}.txt`, `${i}`)
      const point = (await p.snaps.restore(first, 't1'))!
      expect(tree(p.root)['data/5.txt']).toBe('first')
      await refuses(p, point, 'missing', ['data/5.txt'], /data\/5\.txt/)
    })
  })

  describe('never writes through a link', () => {
    it.each([['the folder a file comes back to'], ['a folder above it']])('%s is now a link (junction) out of the project', async (which) => {
      const p = project({ 'src/keep.txt': 'k', 'a.txt': 'a' })
      const outside = join(base, `outside${n}`)
      mkdirSync(join(outside, 'deep'), { recursive: true })
      writeFileSync(join(outside, 'keep.txt'), 'k')
      const rel = which === 'a folder above it' ? 'src/deep/new.txt' : 'src/new.txt'
      const { point } = await undone(p, () => put(p.root, rel, 'new'))
      drop(p.root, 'src')
      symlinkSync(outside, join(p.root, 'src'), 'junction')
      const why = await p.snaps.whyNotBringBack(point)
      expect(why).toEqual({ reason: 'in-the-way', files: ['src'] })
      await expect(p.snaps.bringBack(point)).rejects.toThrow(/src/)
      expect(readdirSync(outside).sort()).toEqual(['deep', 'keep.txt'])
      expect(readdirSync(join(outside, 'deep'))).toEqual([])
    })

    it('a folder with files that would change or go is now a link to a copy of itself', async () => {
      const p = project({ 'src/a.txt': 'a', 'src/b.txt': 'b' })
      const { point } = await undone(p, () => {
        put(p.root, 'src/a.txt', 'A')
        drop(p.root, 'src/b.txt')
      })
      const outside = join(base, `outside${n}`)
      await promises.cp(join(p.root, 'src'), outside, { recursive: true })
      drop(p.root, 'src')
      symlinkSync(outside, join(p.root, 'src'), 'junction')
      expect((await p.snaps.whyNotBringBack(point))?.reason).toBe('changed')
      await expect(p.snaps.bringBack(point)).rejects.toThrow(/src\/a\.txt/)
      expect(readFileSync(join(outside, 'a.txt'), 'utf8')).toBe('a')
      expect(readFileSync(join(outside, 'b.txt'), 'utf8')).toBe('b')
    })

    it('a folder that becomes a link while files are written: nothing is moved out of it or written there', async () => {
      const p = project({ 'a.txt': 'a', 'src/b.txt': 'b' })
      const { point } = await undone(p, () => {
        put(p.root, 'a.txt', 'A')
        put(p.root, 'src/b.txt', 'B')
      })
      const outside = join(base, `outside${n}`)
      const rename = promises.rename
      let swapped = false
      vi.spyOn(promises, 'rename').mockImplementation(async (from, to) => {
        await rename(from, to)
        if (swapped) return
        swapped = true
        // The very same file is there, so its content alone doesn't tell.
        renameSync(join(p.root, 'src'), outside)
        symlinkSync(outside, join(p.root, 'src'), 'junction')
      })
      const touched = vi.spyOn(promises, 'copyFile')
      await expect(p.snaps.bringBack(point)).rejects.toThrow(/"src" changed just now/)
      expect(swapped).toBe(true)
      expect(touched.mock.calls.filter(([, to]) => String(to).startsWith(join(p.root, 'src')) || String(to) === join(p.root, 'a.txt'))).toEqual([])
      expect(vi.mocked(promises.rename).mock.calls.map(([from]) => String(from))).not.toContain(join(p.root, 'src', 'b.txt'))
      expect(readFileSync(join(outside, 'b.txt'), 'utf8')).toBe('b')
      expect(readFileSync(join(p.root, 'a.txt'), 'utf8')).toBe('a')
    })

    it('the same file behind a link does not pass for the one from after the undo', async () => {
      const p = project({ 'real/a.txt': 'a' })
      symlinkSync(join(p.root, 'real'), join(p.root, 'src'), 'junction')
      const from = { mode: '100644', id: '2e65efe2a145dda7ee51d1741299f848e5bf752e' }
      expect(await notAsAfterUndo(p.root, [{ path: 'real/a.txt', from, to: null }])).toEqual([])
      expect(await notAsAfterUndo(p.root, [{ path: 'src/a.txt', from, to: null }])).toEqual(['src/a.txt'])
    })

    it.skipIf(onWindows)('links come back as links, a link that was replaced by a folder too (not on Windows: making links needs rights there)', async () => {
      const p = project({ 'real/a.txt': 'a' })
      symlinkSync('real', join(p.root, 'was-link'))
      const { point, made } = await undone(p, () => {
        symlinkSync('../nowhere', join(p.root, 'dangling'))
        symlinkSync('real/a.txt', join(p.root, 'to-file'))
        rmSync(join(p.root, 'was-link'))
        put(p.root, 'was-link/b.txt', 'b')
      })
      expect(lstatSync(join(p.root, 'was-link')).isSymbolicLink()).toBe(true)
      await p.snaps.bringBack(point)
      expect(tree(p.root)).toEqual(made)
    })
  })

  describe('says no when the files changed since the undo', () => {
    it('edited (same size, same second), deleted and new files, whether or not they would come back', async () => {
      const p = project({ 'a.txt': 'a', 'b.txt': 'b', 'c.txt': 'c', '.gitignore': '.env\n' })
      const { point } = await undone(p, () => put(p.root, 'a.txt', 'A'))
      put(p.root, 'a.txt', 'x')
      drop(p.root, 'b.txt')
      put(p.root, 'c.txt', 'y')
      put(p.root, '.env', 'KEY')
      put(p.root, 'sub/new.txt', 'n')
      await refuses(p, point, 'changed', ['.env', 'a.txt', 'b.txt', 'c.txt', 'sub/new.txt'], /changed after the undo/)
    })

    it('an edit that kept the size and the dates of the file', async () => {
      const p = project({ 'a.txt': 'aaaa' })
      const { point } = await undone(p, () => put(p.root, 'a.txt', 'AAAA'))
      const st = statSync(join(p.root, 'a.txt'))
      writeFileSync(join(p.root, 'a.txt'), 'bbbb')
      utimesSync(join(p.root, 'a.txt'), st.atime, st.mtime)
      await refuses(p, point, 'changed', ['a.txt'], /a\.txt/)
    })

    it('an edit git can not see, in a file that would change and in one that would not', async () => {
      const p = project({ 'a.txt': 'aaaa', 'same.txt': 'same' })
      const { point } = await undone(p, () => put(p.root, 'a.txt', 'AAAA'))
      const a = blindGit(p, 'a.txt')
      a.edit('bbbb')
      await refuses(p, point, 'changed', ['a.txt'], /a\.txt/)
      a.edit('aaaa')
      expect(await p.snaps.whyNotBringBack(point)).toBeNull()
      // As when the file was saved in the very second git last looked: only the date of git's own list tells.
      const same = blindGit(p, 'same.txt')
      const second = statSync(join(p.root, 'same.txt')).mtime
      utimesSync(join(p.gitDir, 'index'), second, second)
      same.edit('SAME')
      await refuses(p, point, 'changed', ['same.txt'], /same\.txt/)
    })

    it('but not for a video that was too big for the restore points and is made smaller', async () => {
      const p = project({ 'a.txt': 'a' })
      big(p.root, 'film.mp4')
      const { point } = await undone(p, () => put(p.root, 'a.txt', 'A'))
      put(p.root, 'film.mp4', 'cut')
      expect(await p.snaps.whyNotBringBack(point)).toBeNull()
      await p.snaps.bringBack(point)
      expect(tree(p.root)).toEqual({ 'a.txt': 'A', 'film.mp4': 'cut' })
    })

    it('but not for what restore points leave out: installed packages, logs, a new video', async () => {
      const p = project({ 'a.txt': 'a' })
      const { point } = await undone(p, () => put(p.root, 'a.txt', 'A'))
      put(p.root, 'node_modules/x.js', 'x')
      put(p.root, 'run.log', 'x')
      big(p.root, 'film.mp4')
      expect(await p.snaps.whyNotBringBack(point)).toBeNull()
      await p.snaps.bringBack(point)
      expect(tree(p.root)).toMatchObject({ 'a.txt': 'A', 'node_modules/x.js': 'x', 'run.log': 'x', 'film.mp4': `${51 * 1024 * 1024} bytes` })
    })

    it('asking writes nothing in the project and leaves the restore points as they were', async () => {
      const p = project({ 'a.txt': 'a' })
      const { point } = await undone(p, () => put(p.root, 'a.txt', 'A'))
      const state = (): unknown => [git(p, 'rev-parse', 'HEAD'), git(p, 'for-each-ref'), readFileSync(join(p.gitDir, 'index')).toString('hex'), readFileSync(join(p.gitDir, 'info/exclude'), 'utf8'), readdirSync(p.gitDir).filter((f) => f !== 'rulz-tmp')]
      big(p.root, 'film.mp4')
      const times = (): number[] => ['.', 'a.txt', 'film.mp4'].map((f) => statSync(join(p.root, f)).mtimeMs)
      const before = [state(), times()]
      expect(await p.snaps.whyNotBringBack(point)).toBeNull()
      expect([state(), times()]).toEqual(before)
    })
  })

  describe('puts back exactly what the undo took away', () => {
    it('new, changed and deleted files, bytes and all: CRLF, binary, empty, odd names', async () => {
      const p = project({ '.gitattributes': '* text=auto eol=lf\n*.txt ident\n', 'crlf.txt': 'one\r\ntwo\n$Id$\r\n', 'gone/deep/x.txt': 'x', 'same.txt': 'same', 'empty-now.txt': 'text' })
      const { point, made, after } = await undone(p, () => {
        put(p.root, 'crlf.txt', 'one\ntwo\r\n$Id$\n\r')
        put(p.root, 'binary.dat', Buffer.from([0, 13, 10, 255, 254, 0, 10]))
        put(p.root, 'empty', '')
        put(p.root, 'empty-now.txt', '')
        put(p.root, '-rf', 'dash')
        put(p.root, '--help/-x y.txt', 'dash folder')
        put(p.root, 'with space/ünï côdé 文件 😀.txt', 'unicode')
        put(p.root, ":(top)'quote' [a] #!$.txt".replace(onWindows ? /[:]/g : /$^/, ''), 'odd')
        put(p.root, '.hidden/.env', 'KEY=1')
        drop(p.root, 'gone')
      })
      expect(after['crlf.txt']).toBe('one\r\ntwo\n$Id$\r\n')
      const untouched = statSync(join(p.root, 'same.txt')).mtimeMs
      expect(await p.snaps.whyNotBringBack(point)).toBeNull()
      await p.snaps.bringBack(point)
      expect(tree(p.root)).toEqual(made)
      expect(statSync(join(p.root, 'same.txt')).mtimeMs).toBe(untouched)
    })

    it('a folder that became a file, and a file that became a folder', async () => {
      const p = project({ 'x/a.txt': 'a', 'x/b/c.txt': 'c', y: 'file' })
      const { point, made } = await undone(p, () => {
        drop(p.root, 'x')
        put(p.root, 'x', 'file now')
        drop(p.root, 'y')
        put(p.root, 'y/z/deep.txt', 'folder now')
      })
      expect(await p.snaps.whyNotBringBack(point)).toBeNull()
      await p.snaps.bringBack(point)
      expect(tree(p.root)).toEqual(made)
    })

    it('the first task in an empty project', async () => {
      const p = project()
      const { point, made, after } = await undone(p, () => put(p.root, 'a.txt', 'a'))
      expect(after).toEqual({})
      await p.snaps.bringBack(point)
      expect(tree(p.root)).toEqual(made)
    })

    it('empty folders of the owner stay, also next to files that go', async () => {
      const p = project({ 'x/a.txt': 'a', 'b.txt': 'b' })
      const { point } = await undone(p, () => drop(p.root, 'x'))
      mkdirSync(join(p.root, 'x/mine'))
      mkdirSync(join(p.root, 'other'))
      await p.snaps.bringBack(point)
      expect(tree(p.root)).toEqual({ 'x/mine/': 'empty folder', 'other/': 'empty folder', 'b.txt': 'b' })
    })

    it.skipIf(onWindows)('executable files, and a change of only that (not on Windows, which has no such mark)', async () => {
      const p = project({ 'run.sh': 'r', 'plain.sh': 'p' })
      const { point, made } = await undone(p, () => {
        chmodSync(join(p.root, 'run.sh'), 0o755)
        put(p.root, 'new.sh', 'n')
        chmodSync(join(p.root, 'new.sh'), 0o755)
      })
      expect(statSync(join(p.root, 'run.sh')).mode & 0o111).toBe(0)
      await p.snaps.bringBack(point)
      expect(tree(p.root)).toEqual(made)
    })

    it('a rename of only capital letters', async () => {
      const p = project({ 'readme.md': 'text', 'lib/a.js': 'a' })
      const { point, made } = await undone(p, () => {
        renameSync(join(p.root, 'readme.md'), join(p.root, 'README.md'))
        put(p.root, 'README.md', 'TEXT')
      })
      expect(await p.snaps.whyNotBringBack(point)).toBeNull()
      await p.snaps.bringBack(point)
      const now = tree(p.root)
      // Git on Windows keeps the first spelling of a name, so only the content is sure there.
      if (onWindows) expect(now[Object.keys(now).find((f) => f.toLowerCase() === 'readme.md')!]).toBe('TEXT')
      else expect(now).toEqual(made)
      expect(Object.keys(now).length).toBe(2)
    })

    it.skipIf(onWindows)('names that differ only in capital letters (not on Windows, where they are one file)', async () => {
      const p = project({ 'a.txt': 'a' })
      const { point, made } = await undone(p, () => {
        put(p.root, 'A.txt', 'A')
        put(p.root, 'Dir/x', '1')
        put(p.root, 'dir/x', '2')
      })
      await p.snaps.bringBack(point)
      expect(tree(p.root)).toEqual(made)
    })

    it.runIf(onWindows)('a left-out file whose name differs only in capital letters is in the way (Windows only)', async () => {
      const p = project({ 'a.txt': 'a' })
      const { point } = await undone(p, () => put(p.root, 'movie.mp4', 'small'))
      big(p.root, 'Movie.MP4')
      await refuses(p, point, 'in-the-way', ['movie.mp4'], /movie\.mp4/)
    })

    it('an undo across several tasks', async () => {
      const p = project({ 'a.txt': '0' })
      const first = await p.snaps.begin('t1', 't1')
      put(p.root, 'a.txt', '1')
      put(p.root, 'one.txt', '1')
      await p.snaps.begin('t2', 't2')
      put(p.root, 'a.txt', '2')
      put(p.root, 'two/two.txt', '2')
      await p.snaps.begin('t3', 't3')
      drop(p.root, 'one.txt')
      const made = tree(p.root)
      const point = (await p.snaps.restore(first, 't1'))!
      expect(tree(p.root)).toEqual({ 'a.txt': '0' })
      await p.snaps.bringBack(point)
      expect(tree(p.root)).toEqual(made)
    })

    it('several undos in a row, newest first; an older one waits for the newer, also in a new run of the app', async () => {
      const p = project({ '.gitignore': 'data/\n', 'a.txt': '0' })
      const points: UndonePoint[] = []
      const states = [tree(p.root)]
      const befores = []
      for (const i of [1, 2, 3]) {
        befores.push(await p.snaps.begin(`t${i}`, `t${i}`))
        put(p.root, 'a.txt', `${i}`)
        put(p.root, `data/${i}.txt`, `${i}`)
        states.push(tree(p.root))
      }
      for (const i of [2, 1, 0]) {
        points.push((await p.snaps.restore(befores[i], 't'))!)
        expect(tree(p.root)).toEqual(states[i])
      }
      expect(new Set(points.map((x) => x.id)).size).toBe(3)
      const again = new GitSnapshots(p.gitDir, p.root)
      const saved = JSON.parse(JSON.stringify(points)) as UndonePoint[]
      expect((await again.whyNotBringBack(saved[0]))?.reason).toBe('changed')
      for (const i of [2, 1, 0]) {
        expect(await again.whyNotBringBack(saved[i])).toBeNull()
        await again.bringBack(saved[i])
        await again.forgetUndone(saved[i])
        expect(tree(p.root)).toEqual(states[3 - i])
      }
    })

    it('tasks after it: right restore points, right changed files, and the same undo again', async () => {
      const p = project({ '.gitignore': '.env\n', 'a.txt': 'a', 'b.txt': 'b' })
      const start = tree(p.root)
      const snap = await p.snaps.begin('t', 't')
      put(p.root, 'a.txt', 'A')
      put(p.root, '.env', 'KEY')
      put(p.root, 'new/n.txt', 'n')
      drop(p.root, 'b.txt')
      const made = tree(p.root)
      const changed = await p.snaps.changedSince(snap)
      const point = (await p.snaps.restore(snap, 't'))!
      expect(await p.snaps.changedSince(snap)).toEqual([])
      await p.snaps.bringBack(point)
      expect(await p.snaps.changedSince(snap)).toEqual(changed)

      const next = await p.snaps.begin('t2', 't2')
      expect(await p.snaps.changedSince(next)).toEqual([])
      put(p.root, '.env', 'OTHER')
      put(p.root, 'more.txt', 'm')
      expect(await p.snaps.changedSince(next)).toEqual([
        { path: '.env', change: 'changed' },
        { path: 'more.txt', change: 'created' }
      ])
      await p.snaps.restore(next, 't2')
      expect(tree(p.root)).toEqual(made)
      const second = (await p.snaps.restore(snap, 't'))!
      expect(tree(p.root)).toEqual(start)
      await p.snaps.bringBack(second)
      expect(tree(p.root)).toEqual(made)
    })

    it('an undo leaves the next restore points as it always did: a file it kept that grows large stays out', async () => {
      const p = project({ 'a.txt': 'a' })
      big(p.root, 'v.bin')
      const snap = await p.snaps.begin('t', 't')
      put(p.root, 'v.bin', 'small')
      put(p.root, 'a.txt', 'A')
      await p.snaps.restore(snap, 't')
      expect(git(p, 'rev-parse', 'HEAD')).toBe((snap as { commit: string }).commit)
      expect(git(p, 'ls-files')).toBe('a.txt')
      big(p.root, 'v.bin', 60)
      const next = (await p.snaps.begin('t2', 't2')) as { commit: string }
      expect(git(p, 'ls-tree', '-r', '--name-only', next.commit)).toBe('a.txt')
    })

    it('after made-up tasks (the same ones every time)', async () => {
      for (let seed = 1; seed <= SEEDS; seed++) {
        let x = seed * 7919
        const random = (max: number): number => (((x = (Math.imul(x, 1103515245) + 12345) & 0x7fffffff) >> 8) % max)
        const p = project({ '.gitignore': 'photos/\n.env\n', '.env': 'K', 'src/a.js': 'a', 'src/b/c.js': 'c', 'src/b/empty': '', 'photos/1.jpg': '1' })
        big(p.root, 'v.mp4')
        const log: string[] = []
        const firsts = []
        for (let t = 1 + random(3); t > 0; t--) {
          firsts.push(await p.snaps.begin('t', 't'))
          for (let k = 1 + random(5); k > 0; k--) {
            const files = Object.keys(tree(p.root)).filter((f) => !f.endsWith('/') && f !== 'v.mp4')
            const file = files[random(files.length)] ?? '.env'
            const step = random(6)
            log.push(`${step} ${file}`)
            if (step === 0) put(p.root, `new${random(4)}/${k}.txt`, `${seed}${k}`)
            else if (step === 1) drop(p.root, file)
            else if (step === 2) put(p.root, file, `edit${k}`)
            else if (step === 3) {
              drop(p.root, '.gitignore')
              put(p.root, '.gitignore', random(2) ? '' : '*.txt\n')
            }
            else if (step === 4) {
              drop(p.root, file)
              put(p.root, `${file}/inside.txt`, 'i')
            } else if (file.includes('/')) {
              drop(p.root, dirname(file))
              put(p.root, dirname(file), 'a file now')
            }
          }
        }
        // Undo leaves no empty folders of its own behind, so those say nothing here.
        const files = (): Record<string, string> => Object.fromEntries(Object.entries(tree(p.root)).filter(([f]) => !f.endsWith('/')))
        const made = files()
        const point = (await p.snaps.restore(firsts[random(firsts.length)], 't'))!
        expect(await p.snaps.whyNotBringBack(point), `seed ${seed}: ${log.join(', ')}`).toBeNull()
        await p.snaps.bringBack(point)
        expect(files(), `seed ${seed}: ${log.join(', ')}`).toEqual(made)
      }
    })
  })

  describe('when writing fails half way', () => {
    const files = { 'a.txt': 'a', 'b.txt': 'b', 'old/c.txt': 'c', 'z.txt': 'z' }
    const task = (p: Project) => (): void => {
      put(p.root, 'a.txt', 'A')
      put(p.root, 'b.txt', 'B')
      drop(p.root, 'old')
      put(p.root, 'new/deep/d.txt', 'd')
      put(p.root, 'new/e.txt', 'e')
    }
    const fail = (code: string): Error => Object.assign(new Error(`${code}: made up`), { code })

    it('a file open in another program (as Windows refuses it): everything is as after the undo', async () => {
      const p = project(files)
      const { point, made, after } = await undone(p, task(p))
      const rename = promises.rename
      const spy = vi.spyOn(promises, 'rename').mockImplementation(async (from, to) => {
        if (String(from) === join(p.root, 'b.txt')) throw fail('EBUSY')
        return rename(from, to)
      })
      await expect(p.snaps.bringBack(point)).rejects.toThrow(/^Nothing was brought back: "b\.txt".*open in another program.*Your files are as they were/)
      spy.mockRestore()
      expect(tree(p.root)).toEqual(after)
      // And it still works once the file is closed.
      expect(await p.snaps.whyNotBringBack(point)).toBeNull()
      await p.snaps.bringBack(point)
      expect(tree(p.root)).toEqual(made)
    })

    it('a full disk at the last file: everything is as after the undo', async () => {
      const p = project(files)
      const { point, after } = await undone(p, task(p))
      const copy = promises.copyFile
      vi.spyOn(promises, 'copyFile').mockImplementation(async (from, to, mode) => {
        if (String(to) === join(p.root, 'new', 'e.txt')) throw fail('ENOSPC')
        return copy(from, to, mode)
      })
      await expect(p.snaps.bringBack(point)).rejects.toThrow(/disk is full/)
      expect(tree(p.root)).toEqual(after)
      expect(await p.snaps.whyNotBringBack(point)).toBeNull()
    })

    it('a file edited between the check and the write is kept, and nothing comes back', async () => {
      const p = project(files)
      const { point, after } = await undone(p, task(p))
      const rename = promises.rename
      vi.spyOn(promises, 'rename').mockImplementation(async (from, to) => {
        if (String(from) === join(p.root, 'b.txt')) writeFileSync(from as string, 'typed just now')
        return rename(from, to)
      })
      await expect(p.snaps.bringBack(point)).rejects.toThrow(/"b\.txt" changed/)
      expect(tree(p.root)).toEqual({ ...after, 'b.txt': 'typed just now' })
    })

    it('a file that appears between the check and the write is kept, and nothing comes back', async () => {
      const p = project(files)
      const { point, after } = await undone(p, task(p))
      const copy = promises.copyFile
      vi.spyOn(promises, 'copyFile').mockImplementation(async (from, to, mode) => {
        if (String(to) === join(p.root, 'new', 'e.txt')) writeFileSync(to as string, 'made just now')
        return copy(from, to, mode)
      })
      await expect(p.snaps.bringBack(point)).rejects.toThrow(/new\/e\.txt/)
      expect(tree(p.root)).toEqual({ ...after, 'new/e.txt': 'made just now' })
    })

    it('a link that appears on the way between the check and the write is not followed', async () => {
      const p = project(files)
      const { point, after } = await undone(p, task(p))
      const outside = join(base, `outside${n}`)
      mkdirSync(outside)
      const copy = promises.copyFile
      vi.spyOn(promises, 'copyFile').mockImplementation(async (from, to, mode) => {
        if (String(to) === join(p.root, 'b.txt')) symlinkSync(outside, join(p.root, 'new'), 'junction')
        return copy(from, to, mode)
      })
      const mkdir = vi.spyOn(promises, 'mkdir')
      await expect(p.snaps.bringBack(point)).rejects.toThrow(/"new"/)
      expect(mkdir.mock.calls.map(([dir]) => String(dir))).not.toContain(join(p.root, 'new', 'deep'))
      expect(readdirSync(outside)).toEqual([])
      unlinkSync(join(p.root, 'new'))
      expect(tree(p.root)).toEqual(after)
    })

    it('says which files are not as they were when it can not go back, and what the undo took is still kept', async () => {
      const p = project(files)
      const { point, after } = await undone(p, task(p))
      const copy = promises.copyFile
      vi.spyOn(promises, 'copyFile').mockImplementation(async (from, to, mode) => {
        if (String(to) !== join(p.root, 'new', 'e.txt')) return copy(from, to, mode)
        // Someone saves over a file that just came back, then the disk is full.
        writeFileSync(join(p.root, 'a.txt'), 'typed just now')
        throw fail('ENOSPC')
      })
      const error = await p.snaps.bringBack(point).then(() => '', (e: Error) => e.message)
      expect(error).toMatch(/stopped half way/)
      expect(error).toMatch(/a\.txt/)
      expect(error).not.toMatch(/b\.txt|Your files are as they were/)
      expect(error).toMatch(/still saved/)
      const now = tree(p.root)
      expect(now['a.txt']).toBe('typed just now')
      // The file from after the undo was moved aside, and is kept there.
      expect(Object.entries(now).filter(([f]) => f.startsWith('.rulz-bring-back/')).map(([, text]) => text)).toEqual(['a'])
      expect(Object.fromEntries(Object.entries(now).filter(([f]) => !f.startsWith('.rulz-bring-back/')))).toEqual({ ...after, 'a.txt': 'typed just now' })
      expect(git(p, 'show', `refs/rulz/undone/${point.id}:new/e.txt`)).toBe('e')
    })

    it('trying again never loses a file an earlier try had to leave in the hidden folder', async () => {
      const p = project(files)
      const { point, made } = await undone(p, task(p))
      const rename = promises.rename
      const spy = vi.spyOn(promises, 'rename').mockImplementation(async (from, to) => {
        if (String(from) !== join(p.root, 'b.txt')) return rename(from, to)
        // Another program saves just before the file is moved aside, and again right after.
        writeFileSync(from as string, 'the only copy')
        await rename(from, to)
        writeFileSync(from as string, 'saved again')
      })
      const error = await p.snaps.bringBack(point).then(() => '', (e: Error) => e.message)
      spy.mockRestore()
      const left = waiting(p.root)
      expect(Object.values(left)).toEqual(['the only copy'])
      // The folder it names is the one the file is in.
      expect(error).toContain(`"${dirname(Object.keys(left)[0])}"`)
      put(p.root, 'b.txt', 'b')
      expect(await p.snaps.whyNotBringBack(point)).toBeNull()
      await p.snaps.bringBack(point)
      expect(tree(p.root)).toEqual({ ...made, ...left })
    })

    it('does not name a folder that is back as it was, where a file would have come', async () => {
      const p = project({ 'x/a.txt': 'a', 'z.txt': 'z' })
      const { point, after } = await undone(p, () => {
        drop(p.root, 'x')
        put(p.root, 'x', 'one file')
        put(p.root, 'z.txt', 'Z')
      })
      const copy = promises.copyFile
      vi.spyOn(promises, 'copyFile').mockImplementation(async (from, to, mode) => {
        if (String(to) === join(p.root, 'z.txt')) throw fail('ENOSPC')
        return copy(from, to, mode)
      })
      await expect(p.snaps.bringBack(point)).rejects.toThrow(/^Nothing was brought back: the disk is full\. Your files are as they were/)
      expect(tree(p.root)).toEqual(after)
    })

    it('nor a file whose new name differs only in capital letters, where that is one file (made up here)', async () => {
      const root = join(base, `case${++n}`)
      put(root, 'readme.md', 'a')
      const system = Object.getOwnPropertyDescriptor(process, 'platform')!
      Object.defineProperty(process, 'platform', { ...system, value: 'darwin' })
      try {
        vi.resetModules()
        const { putBack } = await import('../src/main/project/bringBack')
        const lstat = promises.lstat
        vi.spyOn(promises, 'lstat').mockImplementation(((path: string) => lstat(String(path).replace(/README\.md$/, 'readme.md'))) as typeof promises.lstat)
        vi.spyOn(promises, 'copyFile').mockRejectedValue(fail('ENOSPC'))
        const held = { mode: '100644', id: '2e65efe2a145dda7ee51d1741299f848e5bf752e' }
        const changes = [
          { path: 'README.md', from: null, to: held },
          { path: 'readme.md', from: held, to: null }
        ]
        await expect(putBack(root, changes, new Map([['README.md', 'unused']]), '1', [])).rejects.toThrow(/^Nothing was brought back: the disk is full/)
      } finally {
        Object.defineProperty(process, 'platform', system)
        vi.restoreAllMocks()
      }
      expect(tree(root)).toEqual({ 'readme.md': 'a' })
    })

    it('a file another program holds for only a moment does not stop it', async () => {
      const p = project(files)
      const { point, made } = await undone(p, task(p))
      const rename = promises.rename
      let held = 2
      vi.spyOn(promises, 'rename').mockImplementation(async (from, to) => {
        if (String(from) === join(p.root, 'b.txt') && held-- > 0) throw fail('EBUSY')
        return rename(from, to)
      })
      await p.snaps.bringBack(point)
      expect(tree(p.root)).toEqual(made)
    })

    // The app is ended (or the power goes) in the middle: nothing after that step runs, taking back included.
    it.each([
      ['while files are moved aside', 'rename', 'old/c.txt'],
      ['before the first file comes back', 'copyFile', 'a.txt'],
      ['between the files that come back', 'copyFile', 'new/e.txt'],
      ['before the hidden folder is emptied', 'unlink', '']
    ] as const)('cut off %s: it can be finished later', async (_when, fn, rel) => {
      const p = project(files)
      const { point, made } = await undone(p, task(p))
      const real = promises[fn] as (...args: unknown[]) => Promise<void>
      await new Promise<void>((cut) => {
        vi.spyOn(promises, fn).mockImplementation(((...args: unknown[]) => {
          const path = String(args[fn === 'copyFile' ? 1 : 0])
          if (rel ? path !== join(p.root, rel) : !path.includes('.rulz-bring-back')) return real(...args)
          cut()
          return new Promise(() => undefined)
        }) as never)
        void p.snaps.bringBack(point)
      })
      vi.restoreAllMocks()
      expect(Object.keys(waiting(p.root)).length).toBeGreaterThan(0)
      const again = new GitSnapshots(p.gitDir, p.root)
      // What was changed since still counts.
      put(p.root, 'z.txt', 'mine')
      await refuses(p, point, 'changed', ['z.txt'], /z\.txt/)
      put(p.root, 'z.txt', 'z')
      if (rel === 'old/c.txt') {
        // Gone from its place, but not because it waits in the hidden folder.
        drop(p.root, rel)
        await refuses(p, point, 'changed', [rel], /old\/c\.txt/)
        put(p.root, rel, 'c')
      }
      expect(await again.whyNotBringBack(point)).toBeNull()
      await again.bringBack(point)
      // A folder that was empty at that moment may stay.
      expect(Object.fromEntries(Object.entries(tree(p.root)).filter(([f]) => f !== 'old/'))).toEqual(made)
    })

    /** Brings it back, and the app is ended before write number `k` in the project. Whether it came that far. */
    async function cutOffAt(p: Project, point: UndonePoint, k: number): Promise<boolean> {
      let writes = 0
      const cut = new Promise<boolean>((resolve) => {
        for (const fn of ['rename', 'copyFile', 'mkdir', 'mkdtemp', 'rmdir', 'unlink', 'link'] as const) {
          const real = promises[fn] as (...args: unknown[]) => Promise<unknown>
          vi.spyOn(promises, fn).mockImplementation(((...args: unknown[]) => {
            const path = String(args[fn === 'copyFile' || fn === 'link' ? 1 : 0])
            if (!path.startsWith(join(p.root, '/')) || writes++ < k) return real(...args)
            resolve(true)
            return new Promise(() => undefined)
          }) as never)
        }
      })
      const came = await Promise.race([cut, p.snaps.bringBack(point).then(() => false)])
      vi.restoreAllMocks()
      return came
    }

    it.each<[string, Record<string, string>, (root: string) => void]>([
      [
        'a file that a folder replaces',
        { x: 'old', 'keep.txt': 'k', 'z.txt': 'z' },
        (root) => {
          drop(root, 'x')
          put(root, 'x/a.txt', 'a')
          put(root, 'x/b/deep/c.txt', 'c')
          put(root, 'z.txt', 'Z')
        }
      ],
      [
        'a folder that a file replaces',
        { 'x/a.txt': 'a', 'x/b/deep/c.txt': 'c', 'x/d/e.txt': 'e', 'gone/f.txt': 'f', 'keep.txt': 'k' },
        (root) => {
          drop(root, 'x')
          drop(root, 'gone')
          put(root, 'x', 'new')
        }
      ],
      [
        'both at once, inside a folder',
        { 'in/x/a.txt': 'a', 'in/x/b/c.txt': 'c', 'in/y': 'old', 'in/keep.txt': 'k' },
        (root) => {
          drop(root, 'in/x')
          drop(root, 'in/y')
          put(root, 'in/x', 'new')
          put(root, 'in/y/b/d.txt', 'd')
        }
      ]
    ])('cut off before any write, %s: refuses while something else is in there, and a second press finishes', async (_what, before, change) => {
      const spots = Object.keys(before).some((f) => f.startsWith('in/')) ? ['in/x', 'in/y'] : ['x']
      let k = 0
      for (let came = true; came; k++) {
        const p = project(before)
        const { point, made } = await undone(p, () => change(p.root))
        came = await cutOffAt(p, point, k)
        const again = { ...p, snaps: new GitSnapshots(p.gitDir, p.root) }
        for (const spot of came ? spots : []) {
          const there = lstatSync(join(p.root, spot), { throwIfNoEntry: false })
          if (there?.isFile()) continue
          const allBack = JSON.stringify(Object.entries(tree(p.root)).filter(([f]) => !f.startsWith('.rulz-bring-back'))) === JSON.stringify(Object.entries(made))
          for (const mine of ['mine.txt', 'node_modules/m.js', 'empty']) {
            // Next to files that are all back it is only a new file, and left-out ones may be there.
            if (allBack && mine !== 'mine.txt') continue
            if (mine === 'empty') mkdirSync(join(p.root, spot, mine), { recursive: true })
            else put(p.root, `${spot}/${mine}`, 'my own')
            const now = tree(p.root)
            const named = `${spot}/${mine.split('/')[0]}`
            expect(await again.snaps.whyNotBringBack(point), `step ${k}`).toEqual({ reason: allBack ? 'changed' : 'in-the-way', files: [named] })
            await expect(again.snaps.bringBack(point)).rejects.toThrow(named)
            expect(tree(p.root)).toEqual(now)
            drop(p.root, there ? named : spot)
          }
        }
        expect(await again.snaps.whyNotBringBack(point), `step ${k}`).toBeNull()
        await again.snaps.bringBack(point)
        expect(tree(p.root), `step ${k}`).toEqual(made)
      }
      expect(k).toBeGreaterThan(8)
    })

    it('a second press that fails leaves the folders an earlier try emptied as they were', async () => {
      const p = project({ 'x/a.txt': 'a', 'x/b/c.txt': 'c' })
      const { point, made } = await undone(p, () => {
        drop(p.root, 'x')
        put(p.root, 'x', 'new')
      })
      // Two folders of its own and two files moved aside.
      expect(await cutOffAt(p, point, 4)).toBe(true)
      const now = tree(p.root)
      expect(now).toMatchObject({ 'x/b/': 'empty folder' })
      vi.spyOn(promises, 'copyFile').mockRejectedValue(fail('ENOSPC'))
      await expect(p.snaps.bringBack(point)).rejects.toThrow(/^Nothing was brought back: the disk is full\. Your files are as they were/)
      vi.restoreAllMocks()
      expect(tree(p.root)).toEqual(now)
      await p.snaps.bringBack(point)
      expect(tree(p.root)).toEqual(made)
    })

    it('a file where the folder with the files should come back, that was not moved aside by us, still counts as changed', async () => {
      const p = project({ x: 'old' })
      const { point } = await undone(p, () => {
        drop(p.root, 'x')
        put(p.root, 'x/a.txt', 'a')
      })
      mkdirSync(join(p.root, '.rulz-bring-back', `${point.id}-abc`), { recursive: true })
      drop(p.root, 'x')
      mkdirSync(join(p.root, 'x'))
      await refuses(p, point, 'changed', ['x'], /changed after the undo: x/)
    })

    it('a second press never deletes the only copy when two names differ only in capital letters (one file, made up here)', async () => {
      const root = join(base, `case${++n}`)
      put(root, 'readme.md', 'a')
      put(root, '.rulz-bring-back/1-abc/0', 'of an earlier try')
      const outside = join(base, `case${n}-saved`)
      writeFileSync(outside, 'a')
      const system = Object.getOwnPropertyDescriptor(process, 'platform')!
      Object.defineProperty(process, 'platform', { ...system, value: 'darwin' })
      /** The name on the disk, whatever capitals are asked for. */
      const real = (path: unknown): string => {
        const dir = dirname(String(path))
        const name = existsSync(dir) ? readdirSync(dir).find((f) => f.toLowerCase() === String(path).slice(dir.length + 1).toLowerCase()) : undefined
        return name ? join(dir, name) : String(path)
      }
      vi.doMock('node:fs', async (original) => {
        const fs = await original<typeof import('node:fs')>()
        const { lstat, rename, unlink, copyFile } = fs.promises
        return {
          ...fs,
          createReadStream: (path: string) => fs.createReadStream(real(path)),
          promises: {
            ...fs.promises,
            lstat: (path: string) => lstat(real(path)),
            unlink: (path: string) => unlink(real(path)),
            rename: (from: string, to: string) => rename(real(from), real(to)),
            copyFile: (from: string, to: string, mode: number) => copyFile(from, real(to), mode)
          }
        }
      })
      try {
        vi.resetModules()
        const { putBack, stillToDo } = await import('../src/main/project/bringBack')
        const held = { mode: '100644', id: '2e65efe2a145dda7ee51d1741299f848e5bf752e' }
        const all = [
          { path: 'README.md', from: null, to: held },
          { path: 'readme.md', from: held, to: null }
        ]
        const left = await stillToDo(root, all, '1')
        await putBack(root, left.changes, new Map([['README.md', outside]]), '1', left.emptied)
        expect(tree(root)).toEqual({ 'README.md': 'a', '.rulz-bring-back/1-abc/0': 'of an earlier try' })
        // Now it is back, and the other name is not still to go.
        put(root, '.rulz-bring-back/1-abc/1', 'a')
        expect(await stillToDo(root, all, '1')).toMatchObject({ changes: [], strays: [] })
      } finally {
        vi.doUnmock('node:fs')
        vi.resetModules()
        Object.defineProperty(process, 'platform', system)
      }
    })

    // The app is ended after the last file, but before the project was saved: only that is left to do.
    it('all is back already: it can be finished, writes nothing, and a file changed since still counts', async () => {
      const p = project({ ...files, x: 'a file', 'y/in.txt': 'i', 'run.sh': 'r' })
      const { point, made } = await undone(p, () => {
        task(p)()
        drop(p.root, 'x')
        put(p.root, 'x/in.txt', 'i')
        drop(p.root, 'y')
        put(p.root, 'y', 'a file')
        chmodSync(join(p.root, 'run.sh'), 0o755)
      })
      await p.snaps.bringBack(point)
      const again = new GitSnapshots(p.gitDir, p.root)
      expect(await again.whyNotBringBack(point)).toBeNull()
      put(p.root, 'z.txt', 'mine')
      put(p.root, 'new.txt', 'mine')
      await refuses(p, point, 'changed', ['new.txt', 'z.txt'], /z\.txt/)
      put(p.root, 'z.txt', 'z')
      drop(p.root, 'new.txt')
      // One of the files itself was edited since: that is no finished bringing back.
      put(p.root, 'a.txt', 'typed since')
      expect((await again.whyNotBringBack(point))?.files).toContain('a.txt')
      await expect(again.bringBack(point)).rejects.toThrow(/a\.txt/)
      expect(tree(p.root)).toEqual({ ...made, 'a.txt': 'typed since' })
      put(p.root, 'a.txt', 'A')
      const copy = vi.spyOn(promises, 'copyFile')
      const rename = vi.spyOn(promises, 'rename')
      await again.bringBack(point)
      expect(copy.mock.calls.filter(([, to]) => String(to).startsWith(p.root + '/'))).toEqual([])
      expect(rename.mock.calls.filter(([from]) => String(from).startsWith(p.root + '/'))).toEqual([])
      expect(tree(p.root)).toEqual(made)
    })

    it('a name that differs only in capital letters is not back yet, where that is one file (made up here)', async () => {
      const root = join(base, `case${++n}`)
      put(root, 'readme.md', 'a')
      const system = Object.getOwnPropertyDescriptor(process, 'platform')!
      Object.defineProperty(process, 'platform', { ...system, value: 'darwin' })
      try {
        vi.resetModules()
        const { allBack } = await import('../src/main/project/bringBack')
        let there = 'readme.md'
        const real = (path: unknown): string => String(path).replace(/readme\.md$/i, there)
        const { lstat } = promises
        vi.spyOn(promises, 'lstat').mockImplementation(((path: string) => lstat(real(path))) as typeof promises.lstat)
        const held = { mode: '100644', id: '2e65efe2a145dda7ee51d1741299f848e5bf752e' }
        const changes = [
          { path: 'README.md', from: null, to: held },
          { path: 'readme.md', from: held, to: null }
        ]
        expect(await allBack(root, changes)).toBe(false)
        renameSync(join(root, 'readme.md'), join(root, 'README.md'))
        there = 'README.md'
        expect(await allBack(root, changes)).toBe(true)
      } finally {
        Object.defineProperty(process, 'platform', system)
        vi.restoreAllMocks()
      }
    })

    it('a link this computer does not let the app make: nothing is touched', async () => {
      const p = project(files)
      const { point, after } = await undone(p, task(p))
      // As if "new/e.txt" had been a link: made with git alone, so this runs on Windows too.
      const link = execFileSync('git', ['--git-dir', p.gitDir, 'hash-object', '-w', '--stdin'], { input: 'a.txt', encoding: 'utf8' }).trim()
      const env = { ...process.env, GIT_INDEX_FILE: join(p.gitDir, 'made-up-index') }
      const run = (...args: string[]): string => execFileSync('git', ['--git-dir', p.gitDir, '-c', 'user.name=t', '-c', 'user.email=t@t', ...args], { env, encoding: 'utf8' }).trim()
      run('read-tree', point.before)
      run('update-index', '--cacheinfo', `120000,${link},new/e.txt`)
      const before = run('commit-tree', run('write-tree'), '-m', 'made up')
      run('update-ref', `refs/rulz/undone/${point.id}`, before)
      renameSync(join(p.gitDir, 'rulz-left-out', `${point.before}.json`), join(p.gitDir, 'rulz-left-out', `${before}.json`))
      vi.spyOn(promises, 'symlink').mockRejectedValue(fail('EPERM'))
      await expect(p.snaps.bringBack({ ...point, before })).rejects.toThrow(/^Nothing was brought back: "new\/e\.txt" is a link/)
      expect(tree(p.root)).toEqual(after)
    })

    it('no room for the copies it makes first: nothing is touched', async () => {
      const p = project(files)
      const { point, after } = await undone(p, task(p))
      vi.spyOn(promises, 'mkdir').mockRejectedValueOnce(fail('ENOSPC'))
      await expect(p.snaps.bringBack(point)).rejects.toThrow(/Nothing was brought back/)
      vi.restoreAllMocks()
      expect(tree(p.root)).toEqual(after)
    })
  })

  describe('what is kept', () => {
    it('both states by ref, through a git clean-up, until they are forgotten', async () => {
      const p = project({ 'a.txt': 'a' })
      const { point, made } = await undone(p, () => put(p.root, 'a.txt', 'A'))
      expect(git(p, 'for-each-ref', '--format=%(objectname)', 'refs/rulz').split('\n').sort()).toEqual([point.before, point.after].sort())
      await p.snaps.begin('later', 'later')
      git(p, 'reflog', 'expire', '--expire=now', '--all')
      git(p, 'gc', '--prune=now', '--quiet')
      expect(await p.snaps.whyNotBringBack(point)).toBeNull()
      await p.snaps.bringBack(point)
      expect(tree(p.root)).toEqual(made)
      expect(git(p, 'for-each-ref', 'refs/rulz')).toContain(point.before)
      await p.snaps.forgetUndone(point)
      expect(git(p, 'for-each-ref', 'refs/rulz')).toBe('')
      await p.snaps.forgetUndone(point)
      await refuses(p, point, 'missing', [], /no longer/)
    })

    it('no point when the state after the undo could not be saved; the undo itself still succeeds', async () => {
      const p = project({ 'a.txt': 'a' })
      const snap = await p.snaps.begin('t', 't')
      put(p.root, 'a.txt', 'A')
      const inside = p.snaps as unknown as { commitAll: (m: string) => Promise<unknown> }
      const commitAll = inside.commitAll.bind(p.snaps)
      vi.spyOn(inside, 'commitAll').mockImplementation(async (m) => {
        if (m.startsWith('After undo')) throw new Error('made up')
        return commitAll(m)
      })
      expect(await p.snaps.restore(snap, 't')).toBeNull()
      expect(tree(p.root)).toEqual({ 'a.txt': 'a' })
      expect(git(p, 'for-each-ref', 'refs/rulz/undone')).not.toBe('')
      vi.restoreAllMocks()
      expect(await p.snaps.changedSince(await p.snaps.begin('t2', 't2'))).toEqual([])
    })

    it('a saved file that is gone, a point from elsewhere and a damaged one', async () => {
      const p = project({ 'a.txt': 'a' })
      const { point } = await undone(p, () => put(p.root, 'lost.txt', 'only here'))
      const id = git(p, 'rev-parse', `${point.before}:lost.txt`)
      const saved = join(p.gitDir, 'objects', id.slice(0, 2), id.slice(2))
      chmodSync(saved, 0o666)
      rmSync(saved)
      await refuses(p, point, 'missing', ['lost.txt'], /lost\.txt/)
      for (const bad of [{ ...point, id: '1' }, { ...point, before: point.after }, { ...point, after: '--output=x' }, { ...point, id: '../../heads/x' }, {} as UndonePoint]) {
        expect(await p.snaps.whyNotBringBack(bad)).toEqual({ reason: 'missing', files: [] })
      }
    })

    it('a saved record that can not be read now is not called gone; one that is gone or damaged is', async () => {
      const p = project({ 'a.txt': 'a', 'in/b.txt': 'b' })
      const { point, after } = await undone(p, () => {
        put(p.root, 'lost.txt', 'only here')
        put(p.root, 'in/b.txt', 'B')
      })
      const object = (name: string): string => {
        const id = git(p, 'rev-parse', name)
        return join(p.gitDir, 'objects', id.slice(0, 2), id.slice(2))
      }
      const locked = (path: string): void => {
        for (const fn of ['open', 'readFile'] as const) {
          const real = promises[fn] as (...args: unknown[]) => Promise<never>
          vi.spyOn(promises, fn).mockImplementation(((...args: unknown[]) => (String(args[0]) === path ? Promise.reject(Object.assign(new Error('EBUSY: made up'), { code: 'EBUSY' })) : real(...args))) as never)
        }
      }
      const notNow = async (): Promise<void> => {
        await expect(p.snaps.whyNotBringBack(point)).rejects.toThrow()
        await expect(p.snaps.bringBack(point)).rejects.toThrow(/^Nothing was brought back: .*could not be looked at now \(.*\)\. Your files are as they were/)
        expect(tree(p.root)).toEqual(after)
        vi.restoreAllMocks()
      }
      const records = [point.before, point.after].map((c) => join(p.gitDir, 'rulz-left-out', `${c}.json`))
      const refs = ['undone', 'after-undo'].map((r) => join(p.gitDir, 'refs/rulz', r, point.id))
      const objects = [`${point.before}:lost.txt`, `${point.before}:in`, `${point.before}^{tree}`, `${point.after}^{tree}`].map(object)
      for (const path of [...records, ...refs, ...objects]) {
        const saved = readFileSync(path)
        chmodSync(path, 0o666)
        // Git, which no test can lock out, is shown a file that is not there or damaged instead.
        for (const spoil of [() => rmSync(path), () => writeFileSync(path, 'junk')]) {
          spoil()
          locked(path)
          await notNow()
          const why = await p.snaps.whyNotBringBack(point)
          expect(why, path).toEqual({ reason: 'missing', files: path === objects[0] ? ['lost.txt'] : [] })
          writeFileSync(path, saved)
        }
      }
      // Git itself fails for a moment, and nothing is wrong with what it saved.
      const inside = p.snaps as unknown as { git: (args: string[], opts?: object) => Promise<unknown> }
      const run = inside.git.bind(p.snaps)
      vi.spyOn(inside, 'git').mockImplementation((args, opts) => (args[0] === 'diff-tree' ? Promise.reject(new Error('git diff-tree failed: made up')) : run(args, opts)))
      await notNow()
      expect(await p.snaps.whyNotBringBack(point)).toBeNull()
    })

    it('an undo that finishes one that failed halfway has none: part of the work was taken away before', async () => {
      const p = project({ 'a.txt': 'a', 'b.txt': 'b' })
      const snap = await p.snaps.begin('t', 't')
      put(p.root, 'a.txt', 'A')
      put(p.root, 'b.txt', 'B')
      const inside = p.snaps as unknown as { git: (args: string[], opts?: object) => Promise<unknown> }
      const run = inside.git.bind(p.snaps)
      vi.spyOn(inside, 'git').mockImplementation(async (args, opts) => {
        if (args[0] !== 'reset') return run(args, opts)
        put(p.root, 'a.txt', 'a') // got this far
        throw new Error('git reset failed: made up')
      })
      await expect(p.snaps.restore(snap, 't')).rejects.toThrow('made up')
      vi.restoreAllMocks()
      // Also when the app was closed in between.
      const later = new GitSnapshots(p.gitDir, p.root)
      expect(await later.restore(snap, 't')).toBeNull()
      expect(tree(p.root)).toEqual({ 'a.txt': 'a', 'b.txt': 'b' })
      // It counts for that one only.
      put(p.root, 'a.txt', 'A')
      expect(await later.restore(snap, 't')).not.toBeNull()
    })

    it('also when a new task has run in between, whose own undo can be brought back', async () => {
      const p = project({ 'a.txt': 'a', 'b.txt': 'b' })
      const first = await p.snaps.begin('t0', 't0')
      const snap = await p.snaps.begin('t', 't')
      put(p.root, 'a.txt', 'A')
      put(p.root, 'b.txt', 'B')
      const inside = p.snaps as unknown as { git: (args: string[], opts?: object) => Promise<unknown> }
      const run = inside.git.bind(p.snaps)
      const fail = async (): Promise<void> => {
        vi.spyOn(inside, 'git').mockImplementation(async (args, opts) => {
          if (args[0] !== 'reset') return run(args, opts)
          put(p.root, 'a.txt', 'a')
          throw new Error('git reset failed: made up')
        })
        await expect(p.snaps.restore(snap, 't')).rejects.toThrow('made up')
        vi.restoreAllMocks()
      }
      await fail()
      await p.snaps.begin('checks', 'changes nothing')
      const next = await p.snaps.begin('t2', 't2')
      put(p.root, 'c.txt', 'C')
      expect(await p.snaps.restore(next, 't2')).not.toBeNull()
      expect(tree(p.root)).toEqual({ 'a.txt': 'a', 'b.txt': 'B' })
      expect(await p.snaps.restore(snap, 't')).toBeNull()
      // Going back further than the failed one includes it.
      put(p.root, 'a.txt', 'A')
      await fail()
      expect(await p.snaps.restore(first, 't0')).toBeNull()
      put(p.root, 'a.txt', 'A')
      expect(await p.snaps.restore(first, 't0')).not.toBeNull()
    })

    it('a file another program has open is not said to have changed', async () => {
      const p = project({ 'a.txt': 'a' })
      const snap = await p.snaps.begin('t', 't')
      put(p.root, 'a.txt', 'A')
      const point = (await p.snaps.restore(snap, 't'))!
      heldOpen.path = join(p.root, 'a.txt')
      await expect(p.snaps.bringBack(point)).rejects.toThrow(/^Nothing was brought back: "a\.txt" can't be read now\. It may be open in another program/)
      heldOpen.path = ''
      await p.snaps.bringBack(point)
      expect(tree(p.root)).toEqual({ 'a.txt': 'A' })
    })

    it('copied restore points (no git) have none', async () => {
      const root = join(base, `c${++n}`)
      put(root, 'a.txt', 'a')
      const snaps = new CopySnapshots(join(base, `c${n}-backup`), root, async (abs) => rmSync(abs, { recursive: true }))
      const snap = await snaps.begin('t')
      await snaps.beforeChange(snap, 'a.txt')
      put(root, 'a.txt', 'A')
      expect(await snaps.restore(snap)).toBeNull()
      expect(tree(root)).toEqual({ 'a.txt': 'a' })
    })
  })
})
