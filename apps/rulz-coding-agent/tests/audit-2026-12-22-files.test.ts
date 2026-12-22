// Fixes of 22 December 2026: the file tools (encodings, line endings, searches), restore points and the syntax check.
import { execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, truncateSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { afterAll, describe, expect, it, vi } from 'vitest'
import { deletePath, editFile, fileContentText, findFiles, readFile, searchText, writeFile } from '../src/main/agent/fileTools'
import { checkSyntax } from '../src/main/agent/syntaxCheck'
import { CopySnapshots, GitSnapshots, gitInstalled } from '../src/main/project/snapshots'

const base = mkdtempSync(join(tmpdir(), 'rulz-agent-files22-'))
afterAll(() => rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 }))
let n = 0
const newRoot = (): string => {
  const root = join(base, `p${++n}`)
  mkdirSync(root)
  return root
}
const put = (root: string, rel: string, data: string | Buffer): void => {
  mkdirSync(dirname(join(root, rel)), { recursive: true })
  writeFileSync(join(root, rel), data)
}
const bytes = (root: string, rel: string): Buffer => readFileSync(join(root, rel))
const latin1 = (s: string): Buffer => Buffer.from(s, 'latin1')
const utf16 = (s: string): Buffer => Buffer.concat([Buffer.from([0xff, 0xfe]), Buffer.from(s, 'utf16le')])

describe('files1: an edit leaves the bytes around it alone', () => {
  const root = newRoot()

  it('in an ANSI file, which is also read as it is meant', async () => {
    put(root, 'a.ini', latin1('title = "Café Zoë \x80"\r\nprice = 1\r\n'))
    expect((await readFile(root, { path: 'a.ini' })).text).toContain('Café Zoë €')
    expect((await editFile(root, { path: 'a.ini', old_text: 'price = 1', new_text: 'price = 2' })).isError).toBe(false)
    expect(bytes(root, 'a.ini')).toEqual(latin1('title = "Café Zoë \x80"\r\nprice = 2\r\n'))
    // The accented text itself can be matched, and new accents and signs are written the file's way.
    expect((await editFile(root, { path: 'a.ini', old_text: 'Zoë', new_text: 'Chloë – €' })).isError).toBe(false)
    expect(bytes(root, 'a.ini')).toEqual(latin1('title = "Café Chloë \x96 \x80 \x80"\r\nprice = 2\r\n'))
  })

  it('and is refused when the ANSI file cannot hold the new text', async () => {
    const before = latin1('name = "Zoë"\n')
    put(root, 'b.ini', before)
    const r = await editFile(root, { path: 'b.ini', old_text: 'name', new_text: 'имя' })
    expect(r.isError).toBe(true)
    expect(r.text).toMatch(/not a UTF-8 file.*Nothing was changed.*write_file/)
    expect(bytes(root, 'b.ini')).toEqual(before)
  })

  it('in a UTF-8 file with a few broken or ANSI bytes', async () => {
    const mix = (v: string): Buffer => Buffer.concat([Buffer.from('é😀\n'), latin1('ë\xff\xe2\x82'), Buffer.from(`\n→ value = ${v}\n`), latin1('\xc3')])
    put(root, 'mix.txt', mix('1'))
    expect((await editFile(root, { path: 'mix.txt', old_text: '→ value = 1', new_text: '→ value = ü' })).text).toBe('Edited mix.txt at line 3.')
    expect(bytes(root, 'mix.txt')).toEqual(mix('ü'))
  })

  it('in an ANSI file where two characters together look like UTF-8', async () => {
    // DF 93: the end of „Spaß“, and also a character of UTF-8.
    put(root, 'de.txt', latin1('Der \x84Spa\xdf\x93 f\xfcr alle\r\nEnde\r\n'))
    expect((await readFile(root, { path: 'de.txt' })).text).toContain('„Spaß“ für')
    expect((await editFile(root, { path: 'de.txt', old_text: 'Ende', new_text: 'Schöner' })).isError).toBe(false)
    expect(bytes(root, 'de.txt')).toEqual(latin1('Der \x84Spa\xdf\x93 f\xfcr alle\r\nSch\xf6ner\r\n'))
  })

  it('in a UTF-8 file with a BOM and a real U+FFFD in it', async () => {
    put(root, 'bom.txt', '\ufeff\ufffd é 1\n')
    expect((await editFile(root, { path: 'bom.txt', old_text: '1', new_text: '2' })).isError).toBe(false)
    expect(bytes(root, 'bom.txt')).toEqual(Buffer.from('\ufeff\ufffd é 2\n'))
  })

  it('never cuts an emoji in half', async () => {
    put(root, 'emoji.txt', 'a😀b')
    expect((await editFile(root, { path: 'emoji.txt', old_text: '\ude00b', new_text: 'c' })).isError).toBe(true)
    expect(bytes(root, 'emoji.txt')).toEqual(Buffer.from('a😀b'))
  })
})

describe('files2: line endings', () => {
  const root = newRoot()
  const edit = async (before: string, old_text: string, new_text: string): Promise<string> => {
    put(root, 'e.js', before)
    const r = await editFile(root, { path: 'e.js', old_text, new_text })
    return r.isError ? r.text : bytes(root, 'e.js').toString()
  }

  it('matches several lines in the LF part of a file with a CRLF line', async () => {
    expect(await edit('function a() {\n  return 1\n}\nmodule.exports = a\r\n', 'function a() {\n  return 1\n}', 'function a() {\n  return 2\n  // x\n}')).toBe(
      'function a() {\n  return 2\n  // x\n}\nmodule.exports = a\r\n'
    )
  })

  it('matches across both kinds, and the lines that stay the same keep theirs', async () => {
    expect(await edit('a\nb\r\nc\nd\r\n', 'a\nb\nc\nd', 'a\nB\nc\nd')).toBe('a\nB\r\nc\nd\r\n')
    expect(await edit('a\nb\r\nc\n', 'a\r\nb\r\nc', 'a\r\nb\r\nc2')).toBe('a\nb\r\nc2\n')
  })

  it('gives new lines the ending used where they go', async () => {
    expect(await edit('a\nb\nc\r\nd\r\n', 'b', 'b1\nb2')).toBe('a\nb1\nb2\nc\r\nd\r\n')
    expect(await edit('a\nb\nc\r\nd\r\n', 'd', 'd1\nd2')).toBe('a\nb\nc\r\nd1\r\nd2\r\n')
    expect(await edit('a\r\nb', 'b', 'b\nc')).toBe('a\r\nb\r\nc')
    expect(await edit('a\r\nb\r\nc\r\n', '\nb', '')).toBe('a\r\nc\r\n')
  })

  it('counts the same text with other endings as a second place', async () => {
    expect(await edit('a\nb\n-\na\r\nb\r\n', 'a\nb', 'x')).toMatch(/appears 2 times .*lines 1, 4/)
  })
})

describe('files3: write_file keeps a BOM', () => {
  it('except in JSON', async () => {
    const root = newRoot()
    put(root, 'b.ps1', '\ufeffWrite-Host "é"\r\n')
    await writeFile(root, { path: 'b.ps1', content: 'Write-Host "é – ok"\n' })
    expect(bytes(root, 'b.ps1').toString()).toBe('\ufeffWrite-Host "é – ok"\r\n')
    put(root, 'package.json', '\ufeff{}')
    await writeFile(root, { path: 'package.json', content: '{"a":1}' })
    expect(bytes(root, 'package.json').toString()).toBe('{"a":1}')
    await writeFile(root, { path: 'new.ps1', content: 'x' })
    expect(bytes(root, 'new.ps1').toString()).toBe('x')
  })
})

describe('files4 and files5: search_text and read_file', () => {
  const root = newRoot()

  it('shows the match in a very long line', async () => {
    put(root, 'min.js', 'a'.repeat(150_000) + 'function needleFn(){return 1}' + 'b'.repeat(1000))
    const r = await searchText(root, { query: 'needleFn', path: 'min.js' })
    expect(r.text).toMatch(/^min\.js:1: …a+function needleFn\(\)\{return 1\}b+…$/)
    expect(r.text.length).toBeLessThan(330)
    expect((await searchText(root, { query: 'aaa', path: 'min.js' })).text).toBe(`min.js:1: ${'a'.repeat(300)}…`)
  })

  it('reads, searches and edits UTF-16, and still refuses binaries', async () => {
    put(root, 'requirements.txt', utf16('flask==3.0\r\nnaïve==1\r\n'))
    expect((await readFile(root, { path: 'requirements.txt' })).text).toMatch(/2 lines[^]*1\| flask==3\.0\n2\| naïve==1$/)
    expect((await searchText(root, { query: 'flask' })).text).toBe('requirements.txt:1: flask==3.0')
    expect((await editFile(root, { path: 'requirements.txt', old_text: 'naïve==1', new_text: 'naïve==2\nrich' })).isError).toBe(false)
    expect(bytes(root, 'requirements.txt')).toEqual(utf16('flask==3.0\r\nnaïve==2\r\nrich\r\n'))
    const be = (s: string): Buffer => utf16(s).swap16()
    put(root, 'be.txt', be('one é'))
    await editFile(root, { path: 'be.txt', old_text: 'one', new_text: 'two' })
    expect(bytes(root, 'be.txt')).toEqual(be('two é'))
    put(root, 'x.bin', Buffer.from([0xff, 0xfe, 0, 0, 1, 0, 0, 0]))
    expect((await readFile(root, { path: 'x.bin' })).text).toMatch(/not a text file/)
  })
})

describe('files6: delete_path and repositories deeper in the folder', () => {
  it('refuses, naming the folder, but not for installed packages', async () => {
    const root = newRoot()
    put(root, 'vendor/lib/.git/HEAD', 'ref')
    put(root, 'node_modules/x/.git/HEAD', 'ref')
    const trashed: string[] = []
    const trash = async (abs: string): Promise<void> => void trashed.push(abs)
    const r = await deletePath(root, { path: 'vendor' }, trash)
    expect(r.isError).toBe(true)
    expect(r.text).toMatch(/repository of its own in vendor\/lib\//)
    expect(trashed).toEqual([])
    expect((await deletePath(root, { path: 'node_modules' }, trash)).isError).toBe(false)
  })
})

describe('files7: find_files with a path', () => {
  it('matches the path, and says when the folder is not there', async () => {
    const root = newRoot()
    put(root, 'src/app.js', 'x')
    put(root, 'top.js', 'x')
    for (const pattern of ['src/*.js', 'src/app.js', 'src\\app.js', './src/app.js', 'src/ap']) expect((await findFiles(root, { pattern })).text).toBe('src/app.js')
    expect((await findFiles(root, { pattern: '**/*.js' })).text.split('\n').sort()).toEqual(['src/app.js', 'top.js'])
    expect((await findFiles(root, { pattern: 'src/' })).text).toBe('src/')
    expect((await findFiles(root, { pattern: '*.js', path: 'scr' })).text).toBe('"scr" does not exist.')
    expect((await findFiles(root, { pattern: 'app', path: 'src/app.js' })).text).toMatch(/is a file/)
  })
})

describe('files8 to files10', () => {
  it('gives the text write_file will write', () => {
    expect(fileContentText({ a: 1 })).toBe('{\n  "a": 1\n}\n')
    expect(fileContentText('x')).toBe('x')
    expect(fileContentText(5)).toBeNull()
  })

  it('refuses old_text that matches at two overlapping places', async () => {
    const root = newRoot()
    put(root, 'o.txt', '0,\n0,\n0,\n')
    expect((await editFile(root, { path: 'o.txt', old_text: '0,\n0,\n', new_text: '1,\n0,\n' })).text).toMatch(/appears 2 times .*lines 1, 2/)
    expect(bytes(root, 'o.txt').toString()).toBe('0,\n0,\n0,\n')
  })

  it("passes Qt's translation files, and still checks TypeScript", async () => {
    const root = newRoot()
    put(root, 'app_de.ts', '<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE TS>\n<TS version="2.1" language="de_DE">\n</TS>\n')
    put(root, 'bad.ts', 'const = 1\n')
    expect(await checkSyntax(join(root, 'app_de.ts'), 'app_de.ts', { root })).toBeNull()
    expect(await checkSyntax(join(root, 'bad.ts'), 'bad.ts', { root })).toMatch(/Syntax check/)
  })
})

describe('session7: a change that failed is not listed (copied files)', () => {
  it('compares files and folders with their copies', async () => {
    const root = newRoot()
    put(root, 'a.txt', 'same')
    put(root, 'b.txt', 'one')
    put(root, 'dir/x.txt', 'x')
    const cs = new CopySnapshots(join(base, `copy${n}`), root, async () => undefined)
    const snap = await cs.begin('t')
    for (const rel of ['a.txt', 'b.txt', 'dir', 'new.txt']) await cs.beforeChange(snap, rel)
    expect(await cs.changedSince(snap)).toEqual([])
    put(root, 'b.txt', 'two')
    put(root, 'dir/x.txt', 'y')
    put(root, 'new.txt', 'n')
    expect(await cs.changedSince(snap)).toEqual([
      { path: 'b.txt', change: 'changed' },
      { path: 'dir', change: 'changed' },
      { path: 'new.txt', change: 'created' }
    ])
  })
})

describe.runIf(await gitInstalled())('git restore points', { timeout: 120_000 }, () => {
  const project = (): { root: string; gitDir: string; snaps: GitSnapshots } => {
    const root = newRoot()
    const gitDir = join(base, `snap${n}.git`)
    return { root, gitDir, snaps: new GitSnapshots(gitDir, root) }
  }
  const many = (root: string, dir: string, count: number): void => {
    mkdirSync(join(root, dir), { recursive: true })
    for (let i = 0; i < count; i++) writeFileSync(join(root, dir, `f${i}.jpg`), `x${i}`)
  }
  const big = (root: string, rel: string): void => {
    put(root, rel, '')
    truncateSync(join(root, rel), 51 * 1024 * 1024)
  }
  const count = (root: string, dir: string): number => (existsSync(join(root, dir)) ? readdirSync(join(root, dir)).length : 0)
  /** As an older version left it: without the record of what was left out. */
  const forgetLeftOut = (gitDir: string): void => rmSync(join(gitDir, 'rulz-left-out'), { recursive: true, force: true })
  // Commit times are in whole seconds: a file has to be older than that to count as older.
  const nextSecond = (): Promise<void> => new Promise((r) => setTimeout(r, 1100))

  it('project1: a very large file the task made small stays, what the task created goes', async () => {
    const { root, snaps } = project()
    big(root, 'media/Video.mp4')
    put(root, 'a.txt', 'a')
    const snap = await snaps.begin('t', 't')
    put(root, 'media/Video.mp4', 'compressed')
    put(root, 'media/notes.txt', 'new')
    put(root, 'a.txt', 'b')
    expect(await snaps.changedSince(snap)).toEqual([
      { path: 'a.txt', change: 'changed' },
      { path: 'media/notes.txt', change: 'created' }
    ])
    await snaps.restore(snap, 't')
    expect(bytes(root, 'media/Video.mp4').toString()).toBe('compressed')
    expect(existsSync(join(root, 'media/notes.txt'))).toBe(false)
    expect(bytes(root, 'a.txt').toString()).toBe('a')
  })

  it('project1: a big ignored folder stays when it shrinks or is no longer ignored, over several tasks', async () => {
    const { root, snaps } = project()
    put(root, '.gitignore', 'photos/\nsheets/*.png\n*.log\n!keep.log\n')
    many(root, 'photos', 1050)
    // Only a pattern leaves these out, so they are in the restore point, and new ones are the task's.
    mkdirSync(join(root, 'sheets'))
    for (let i = 0; i < 1001; i++) writeFileSync(join(root, 'sheets', `s${i}.png`), `${i}`)
    put(root, 'debug.log', 'log')
    put(root, 'dist/app.js', 'built')
    const first = await snaps.begin('t1', 't1')
    for (let i = 0; i < 100; i++) rmSync(join(root, 'photos', `f${i}.jpg`))
    put(root, 'one.txt', '1')
    put(root, 'sheets/new.png', 'new')
    expect((await snaps.changedSince(first)).map((f) => f.path)).toEqual(['one.txt', 'sheets/new.png'])
    const second = await snaps.begin('t2', 't2')
    put(root, '.gitignore', '!dist/\n!*.log\n')
    put(root, 'two.txt', '2')
    put(root, 'photos/f200.jpg', 'edited')
    const changed = (await snaps.changedSince(second)).map((f) => f.path)
    expect(changed).toContain('two.txt')
    expect(changed).not.toContain('dist/app.js')
    expect(changed).not.toContain('debug.log')
    // The second restore point holds the photos (950 of them by then), so its Undo is complete.
    await snaps.restore(second, 't2')
    expect(bytes(root, 'photos/f200.jpg').toString()).toBe('x200')
    expect(existsSync(join(root, 'two.txt'))).toBe(false)
    // Done again, then back to before both.
    await snaps.begin('t2b', 't2')
    put(root, '.gitignore', '!dist/\n!*.log\n')
    await snaps.restore(first, 't1')
    expect(count(root, 'photos')).toBe(950)
    expect(count(root, 'sheets')).toBe(1001)
    expect(bytes(root, 'dist/app.js').toString()).toBe('built')
    expect(bytes(root, 'debug.log').toString()).toBe('log')
    expect(existsSync(join(root, 'one.txt'))).toBe(false)
  })

  it('project1: a big ignored folder the task moved stays, a moved file that is in the restore point goes back', async () => {
    const { root, snaps } = project()
    put(root, '.gitignore', 'photos/\n')
    many(root, 'photos', 1050)
    put(root, 'main.js', 'main')
    put(root, 'util.js', 'util')
    await nextSecond()
    const snap = await snaps.begin('t', 't')
    renameSync(join(root, 'photos'), join(root, 'pictures'))
    mkdirSync(join(root, 'src'))
    renameSync(join(root, 'main.js'), join(root, 'src/main.js'))
    renameSync(join(root, 'util.js'), join(root, 'src/util.js'))
    put(root, 'src/util.js', 'util, edited')
    await snaps.restore(snap, 't')
    expect(count(root, 'pictures')).toBe(1050)
    expect(bytes(root, 'main.js').toString()).toBe('main')
    expect(bytes(root, 'util.js').toString()).toBe('util')
    expect(count(root, 'src')).toBe(0)
  })

  it('project1: a repository that appears in a left-out folder, and one that goes away', async () => {
    const { root, snaps } = project()
    const init = (rel: string): void => void execFileSync('git', ['init', '-q'], { cwd: join(root, rel) })
    put(root, '.gitignore', 'photos/\n')
    many(root, 'photos', 1001)
    put(root, 'web/index.html', 'web')
    put(root, 'web/dist/app.js', 'built')
    big(root, 'web/clip.mp4')
    mkdirSync(join(root, 'empty'))
    init('web')
    init('empty')
    const snap = await snaps.begin('t', 't')
    init('photos')
    rmSync(join(root, 'web/.git'), { recursive: true, force: true, maxRetries: 10, retryDelay: 200 })
    put(root, '.gitignore', '!dist/\n')
    put(root, 'web/clip.mp4', 'small')
    put(root, 'web/new.js', 'new')
    put(root, 'empty/new.js', 'new')
    await snaps.restore(snap, 't')
    // The photos and their new .git.
    expect(count(root, 'photos')).toBe(1002)
    expect(bytes(root, 'web/clip.mp4').toString()).toBe('small')
    expect(bytes(root, 'web/dist/app.js').toString()).toBe('built')
    expect(bytes(root, 'web/index.html').toString()).toBe('web')
    expect(existsSync(join(root, 'web/new.js'))).toBe(false)
    expect(existsSync(join(root, 'empty/new.js'))).toBe(false)
  })

  it('project1: a restore point of an older version, which has no record of what was left out', async () => {
    const { root, gitDir, snaps } = project()
    put(root, '.gitignore', 'photos/\n')
    many(root, 'photos', 1050)
    big(root, 'video.mp4')
    put(root, 'a.txt', 'a')
    await nextSecond()
    const snap = await snaps.begin('t', 't')
    forgetLeftOut(gitDir)
    put(root, '.gitignore', '')
    put(root, 'video.mp4', 'compressed')
    put(root, 'a.txt', 'b')
    put(root, 'new.txt', 'new')
    await snaps.restore(snap, 't')
    expect(count(root, 'photos')).toBe(1050)
    expect(bytes(root, 'video.mp4').toString()).toBe('compressed')
    expect(bytes(root, 'a.txt').toString()).toBe('a')
    expect(existsSync(join(root, 'new.txt'))).toBe(false)
  })

  it('review: what was left out is still there after it was moved and then edited', async () => {
    const { root, snaps } = project()
    put(root, '.gitignore', 'photos/\n')
    many(root, 'photos', 1050)
    big(root, 'video.mp4')
    put(root, 'dist/app.js', 'built')
    put(root, 'util.js', 'util')
    await nextSecond()
    const snap = await snaps.begin('t', 't')
    renameSync(join(root, 'photos'), join(root, 'pictures'))
    put(root, 'pictures/f1.jpg', 'edited')
    renameSync(join(root, 'dist'), join(root, 'site'))
    put(root, 'site/app.js', 'built, edited')
    renameSync(join(root, 'video.mp4'), join(root, 'clip.mp4'))
    truncateSync(join(root, 'clip.mp4'), 1000)
    renameSync(join(root, 'util.js'), join(root, 'helpers.js'))
    put(root, 'helpers.js', 'util, edited')
    await snaps.restore(snap, 't')
    expect(count(root, 'pictures')).toBe(1050)
    expect(bytes(root, 'pictures/f1.jpg').toString()).toBe('edited')
    expect(bytes(root, 'site/app.js').toString()).toBe('built, edited')
    expect(bytes(root, 'clip.mp4').length).toBe(1000)
    expect(bytes(root, 'util.js').toString()).toBe('util')
    expect(existsSync(join(root, 'helpers.js'))).toBe(false)
  })

  it('review: a left-out file with the same content as one in the restore point is not deleted', async () => {
    const { root, gitDir, snaps } = project()
    put(root, '.gitignore', 'photos/\n')
    many(root, 'photos', 1050)
    put(root, 'photos/__init__.py', '')
    put(root, 'src/__init__.py', '')
    put(root, 'main.js', 'main')
    await nextSecond()
    const snap = await snaps.begin('t', 't')
    renameSync(join(root, 'photos/__init__.py'), join(root, 'taken.py'))
    renameSync(join(root, 'main.js'), join(root, 'moved.js'))
    await snaps.restore(snap, 't')
    expect(existsSync(join(root, 'taken.py'))).toBe(true)
    expect(existsSync(join(root, 'moved.js'))).toBe(false)
    expect(bytes(root, 'main.js').toString()).toBe('main')
    // And with a restore point of an older version, where the folder is only no longer ignored.
    renameSync(join(root, 'taken.py'), join(root, 'photos/__init__.py'))
    const old = await snaps.begin('t2', 't2')
    forgetLeftOut(gitDir)
    put(root, '.gitignore', '')
    await snaps.restore(old, 't2')
    expect(count(root, 'photos')).toBe(1051)
  })

  it('review: files the task brought in with old dates are removed again', async () => {
    const { root, snaps } = project()
    put(root, 'a.txt', 'a')
    const snap = await snaps.begin('t', 't')
    // As npm, tar and Copy-Item do: the date of the original.
    put(root, 'lib/old.js', 'unpacked')
    utimesSync(join(root, 'lib/old.js'), 1e9, 1e9)
    put(root, 'copy.txt', 'a')
    utimesSync(join(root, 'copy.txt'), 1e9, 1e9)
    await snaps.restore(snap, 't')
    expect(existsSync(join(root, 'lib'))).toBe(false)
    expect(existsSync(join(root, 'copy.txt'))).toBe(false)
  })

  it('review: a repository in a folder the project ignores does not stop restore points', async () => {
    const { root, snaps } = project()
    put(root, '.gitignore', 'vendor/\n/tools\n')
    for (const dir of ['vendor/lib', 'tools']) {
      put(root, `${dir}/r.txt`, 'r')
      execFileSync('git', ['init', '-q'], { cwd: join(root, dir) })
    }
    const snap = await snaps.begin('t', 't')
    put(root, 'vendor/lib/r.txt', 'edited')
    rmSync(join(root, 'tools/r.txt'))
    put(root, 'tools/new.txt', 'new')
    await snaps.restore(snap, 't')
    expect(bytes(root, 'vendor/lib/r.txt').toString()).toBe('r')
    expect(bytes(root, 'tools/r.txt').toString()).toBe('r')
    expect(existsSync(join(root, 'tools/new.txt'))).toBe(false)
  })

  it('review: a file, or a bare link of an older version, that is a folder with a repository now', async () => {
    const { root, gitDir, snaps } = project()
    put(root, 'tool', 'one file')
    put(root, 'sub/r.txt', 'r')
    const git = (args: string[], cwd: string): string => execFileSync('git', ['-c', 'user.name=a', '-c', 'user.email=a@a', ...args], { cwd, encoding: 'utf8' }).trim()
    git(['init', '-q'], join(root, 'sub'))
    git(['add', '.'], join(root, 'sub'))
    git(['commit', '-qm', 'x'], join(root, 'sub'))
    const snap = await snaps.begin('t', 't')
    git(['--git-dir', gitDir, 'rm', '-r', '-q', '--cached', 'sub'], root)
    git(['--git-dir', gitDir, 'update-index', '--add', '--cacheinfo', `160000,${git(['rev-parse', 'HEAD'], join(root, 'sub'))},sub`], root)
    rmSync(join(root, 'tool'))
    put(root, 'tool/r.txt', 'cloned')
    git(['init', '-q'], join(root, 'tool'))
    const next = await snaps.begin('t2', 't2')
    put(root, 'tool/r.txt', 'edited')
    put(root, 'sub/r.txt', 'edited')
    await snaps.restore(next, 't2')
    expect(bytes(root, 'tool/r.txt').toString()).toBe('cloned')
    expect(bytes(root, 'sub/r.txt').toString()).toBe('r')
    // The one file can't come back while the folder still holds the .git, which is never touched.
    rmSync(join(root, 'tool/.git'), { recursive: true, force: true, maxRetries: 10, retryDelay: 200 })
    await snaps.restore(snap, 't')
    expect(bytes(root, 'tool').toString()).toBe('one file')
  })

  it('project2: lock files of a git that was killed are cleared once the app starts again', async () => {
    const { root, gitDir, snaps } = project()
    put(root, 'a.txt', 'a')
    const snap = await snaps.begin('t', 't')
    put(root, 'a.txt', 'b')
    for (const f of ['index.lock', 'HEAD.lock', 'refs/heads/x.lock']) put(gitDir, f, '')
    // A new run of the app: the module is loaded afresh.
    vi.resetModules()
    const fresh = await import('../src/main/project/snapshots')
    const again = new fresh.GitSnapshots(gitDir, root)
    await again.restore(snap, 't')
    expect(bytes(root, 'a.txt').toString()).toBe('a')
    expect(await again.begin('t2', 't2')).toHaveProperty('commit')
    // A lock that appears later is a running git's, and stays.
    put(gitDir, 'index.lock', '')
    await expect(new fresh.GitSnapshots(gitDir, root).begin('t3', 't3')).rejects.toThrow(/index\.lock/)
  })
})
