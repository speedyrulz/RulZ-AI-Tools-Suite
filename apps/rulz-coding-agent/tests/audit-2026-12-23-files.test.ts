// Fixes of 23 December 2026: restore points (which git is run, locked files, git hooks, damaged backups), the file
// tools (quotes, globs, a full disk, very big folders), names never shown on the phone, and network files on a checked page.
import { chmodSync, existsSync, mkdirSync, mkdtempSync, promises as fs, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, isAbsolute, join, sep } from 'node:path'
import { pathToFileURL } from 'node:url'
import { afterAll, afterEach, describe, expect, it, vi } from 'vitest'
import { deletePath, editFile, findFiles, globMatcher, readFile, searchText, writeFile } from '../src/main/agent/fileTools'
import { runReadPdf, type PdfTools } from '../src/main/agent/readPdf'
import { looksLikeModule } from '../src/main/agent/syntaxCheck'
import { readPdfTool } from '../src/main/pdf/tool'
import { checkPageInWindow } from '../src/main/project/pageWindow'
import { isBlockedName } from '../src/main/project/projectFiles'
import { CopySnapshots, GitSnapshots, gitInstalled } from '../src/main/project/snapshots'

const started = vi.hoisted(() => [] as string[])
/** A file git can't read (see "only a part is locked"): its `add` leaves it out and fails. */
const partLocked = vi.hoisted(() => ({ file: '' }))
vi.mock('node:child_process', async (original) => {
  const real = await original<typeof import('node:child_process')>()
  const { renameSync } = await import('node:fs')
  const addWithout = (program: string, args: string[], opts: unknown, done: (...a: unknown[]) => void): unknown => {
    const { file } = partLocked
    const away = `${dirname(file)}-away`
    renameSync(file, away)
    return (real.execFile as (...a: unknown[]) => unknown)(program, args, opts, (_e: unknown, out: unknown, err: unknown) => {
      renameSync(away, file)
      done(new Error('error: unable to index file'), out, err)
    })
  }
  return {
    ...real,
    execFile: ((program: string, ...rest: unknown[]) => (started.push(program), partLocked.file && (rest[0] as string[]).includes('add') ? addWithout(program, ...(rest as [string[], unknown, () => void])) : (real.execFile as (...a: unknown[]) => unknown)(program, ...rest))) as never,
    spawn: ((program: string, ...rest: unknown[]) => (started.push(program), (real.spawn as (...a: unknown[]) => unknown)(program, ...rest))) as never
  }
})

type Request = { url: string; resourceType: string; method: string }
const web = vi.hoisted(() => ({ urls: [] as string[], filter: undefined as undefined | ((d: never, cb: (r: { cancel?: boolean }) => void) => void), onLoad: async (): Promise<void> => undefined }))
vi.mock('electron', async () => {
  const { EventEmitter } = await import('node:events')
  class WebContents extends EventEmitter {
    debugger = { attach: (): void => undefined, on: (): void => undefined, sendCommand: async (): Promise<unknown> => ({}), isAttached: (): boolean => false }
    setAudioMuted(): void {}
    setWebRTCIPHandlingPolicy(): void {}
    setWindowOpenHandler(): void {}
    async executeJavaScript(): Promise<unknown> {
      return { title: 'My app', text: 'Hello', controls: [], visuals: 0 }
    }
  }
  class BrowserWindow {
    webContents = new WebContents()
    async loadURL(url: string): Promise<void> {
      if (url !== 'about:blank') await web.onLoad()
    }
    isDestroyed(): boolean {
      return false
    }
    destroy(): void {}
  }
  const ses = Object.assign(new EventEmitter(), {
    clearStorageData: async () => undefined,
    clearCache: async () => undefined,
    setPermissionRequestHandler: () => undefined,
    webRequest: {
      onBeforeRequest: (f: { urls: string[] }, l: typeof web.filter) => ((web.urls = f.urls), (web.filter = l)),
      onCompleted: () => undefined,
      onErrorOccurred: () => undefined
    }
  })
  return { BrowserWindow, session: { fromPartition: () => ses } }
})

const base = mkdtempSync(join(tmpdir(), 'rulz-agent-files23-'))
// The 50,001 files of files-10 take Windows more than vitest's 10 s for a hook to delete on a busy PC.
afterAll(() => rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 }), 120_000)
afterEach(() => void vi.restoreAllMocks())
let n = 0
const newRoot = (): string => {
  const root = join(base, `p${++n}`)
  mkdirSync(root)
  return root
}
const put = (root: string, rel: string, data: string): void => {
  mkdirSync(dirname(join(root, rel)), { recursive: true })
  writeFileSync(join(root, rel), data)
}
const text = (root: string, rel: string): string => readFileSync(join(root, rel), 'utf8')
/** Whether a file mode can keep this user from reading a file. */
const modesCount = ((): boolean => {
  const probe = join(base, 'probe')
  writeFileSync(probe, '', { mode: 0o000 })
  try {
    readFileSync(probe)
    return false
  } catch {
    return true
  }
})()
const noTrash = async (): Promise<void> => undefined
const remove = async (abs: string): Promise<void> => rmSync(abs, { recursive: true })

describe.runIf(await gitInstalled())('git restore points', { timeout: 60_000 }, () => {
  const project = (): { root: string; snaps: GitSnapshots } => {
    const root = newRoot()
    return { root, snaps: new GitSnapshots(join(base, `snap${n}.git`), root) }
  }

  it('files-1: git is always started by its full path, from outside the project', async () => {
    const { root, snaps } = project()
    put(root, 'a.txt', 'a')
    started.length = 0
    const snap = await snaps.begin('t', 't')
    put(root, 'a.txt', 'b')
    await snaps.changedSince(snap)
    expect(String(await snaps.fileBefore(snap, 'a.txt', 10))).toBe('a')
    await snaps.restore(snap, 't')
    expect(started.length).toBeGreaterThan(5)
    expect(started.filter((p) => !isAbsolute(p) || p.startsWith(root + sep))).toEqual([])
  })

  it("files-3: the owner's own git hooks are not run", async () => {
    const { root, snaps } = project()
    const hooks = join(base, 'hooks')
    for (const [name, body] of [
      ['prepare-commit-msg', 'echo need ticket >&2; exit 1'],
      ['post-commit', `echo ran > "${join(base, 'hook-ran').replace(/\\/g, '/')}"`]
    ]) {
      put(hooks, name, `#!/bin/sh\n${body}\n`)
      chmodSync(join(hooks, name), 0o755)
    }
    writeFileSync(join(base, 'gitconfig'), `[core]\n\thooksPath = ${hooks.replace(/\\/g, '/')}\n`)
    const before = process.env.GIT_CONFIG_GLOBAL
    process.env.GIT_CONFIG_GLOBAL = join(base, 'gitconfig')
    try {
      put(root, 'a.txt', 'a')
      const snap = await snaps.begin('t', 't')
      put(root, 'a.txt', 'b')
      await snaps.restore(snap, 't')
    } finally {
      if (before === undefined) delete process.env.GIT_CONFIG_GLOBAL
      else process.env.GIT_CONFIG_GLOBAL = before
    }
    expect(text(root, 'a.txt')).toBe('a')
    expect(existsSync(join(base, 'hook-ran'))).toBe(false)
  })

  // A file mode stands in for the lock of another program; it doesn't stop the administrator (root), and Windows has none.
  it('files-2: a file of which only a part is locked (it opens, but reading it fails) is left out too', async () => {
    const { root, snaps } = project()
    put(root, 'a.txt', 'a')
    put(root, 'app.db', 'mine')
    partLocked.file = join(root, 'app.db')
    const open = fs.open
    vi.spyOn(fs, 'open').mockImplementation(async (...args) => {
      const file = await open(...args)
      if (args[0] === partLocked.file) file.read = () => Promise.reject(Object.assign(new Error('EBUSY: resource busy or locked, read'), { code: 'EBUSY' }))
      return file
    })
    const snap = await snaps.begin('t', 't').finally(() => (partLocked.file = ''))
    put(root, 'a.txt', 'b')
    // Still locked during the undo: it has nothing to do with that one, which can come back.
    partLocked.file = join(root, 'app.db')
    const point = await snaps.restore(snap, 't').finally(() => (partLocked.file = ''))
    vi.restoreAllMocks()
    expect([text(root, 'a.txt'), text(root, 'app.db')]).toEqual(['a', 'mine'])
    await snaps.bringBack(point!)
    expect([text(root, 'a.txt'), text(root, 'app.db')]).toEqual(['b', 'mine'])
  })

  it('an undo that can’t save a file it would write over does nothing and names it', async () => {
    const { root, snaps } = project()
    put(root, 'a.txt', 'a')
    put(root, 'app.db', 'old')
    const snap = await snaps.begin('t', 't')
    put(root, 'a.txt', 'b')
    put(root, 'app.db', 'new data')
    partLocked.file = join(root, 'app.db')
    const open = fs.open
    vi.spyOn(fs, 'open').mockImplementation(async (...args) => {
      const file = await open(...args)
      if (args[0] === partLocked.file) file.read = () => Promise.reject(Object.assign(new Error('EBUSY: resource busy or locked, read'), { code: 'EBUSY' }))
      return file
    })
    await expect(snaps.restore(snap, 't').finally(() => (partLocked.file = ''))).rejects.toThrow(/^Nothing was undone: .*app\.db\. Another program/)
    vi.restoreAllMocks()
    expect([text(root, 'a.txt'), text(root, 'app.db')]).toEqual(['b', 'new data'])
    // Once it can be read, all of it is undone and can come back.
    const point = await snaps.restore(snap, 't')
    expect([text(root, 'a.txt'), text(root, 'app.db')]).toEqual(['a', 'old'])
    await snaps.bringBack(point!)
    expect([text(root, 'a.txt'), text(root, 'app.db')]).toEqual(['b', 'new data'])
  })

  describe.runIf(modesCount)('files-2: files that can’t be read', () => {
    const lock = (root: string, rel: string): void => chmodSync(join(root, rel), 0o000)
    const unlock = (root: string, rel: string): void => chmodSync(join(root, rel), 0o644)

    it('new, ignored and nested ones are left out, and the rest can be undone', async () => {
      const { root, snaps } = project()
      put(root, '.gitignore', 'secret/\n')
      put(root, 'a.txt', 'a')
      const files = ['.vs/x.vsidx', 'secret/key.txt', 'lib/own.txt']
      for (const f of files) put(root, f, 'mine')
      put(root, 'secret/other.txt', 'old')
      mkdirSync(join(root, 'lib/.git'))
      for (const f of files) lock(root, f)
      const snap = await snaps.begin('t', 't')
      expect(await snaps.changedSince(snap)).toEqual([])
      put(root, 'a.txt', 'b')
      put(root, 'secret/other.txt', 'new')
      put(root, 'made.txt', 'made')
      // Once while they are still locked, once when they are not.
      await snaps.restore(snap, 't')
      expect(text(root, 'a.txt')).toBe('a')
      expect(text(root, 'secret/other.txt')).toBe('old')
      expect(existsSync(join(root, 'made.txt'))).toBe(false)
      for (const f of files) unlock(root, f)
      put(root, 'a.txt', 'c')
      await snaps.restore(snap, 't')
      expect(text(root, 'a.txt')).toBe('a')
      for (const f of files) expect(text(root, f), f).toBe('mine')
    })

    it('a file an earlier restore point has is not put back to that older version', async () => {
      const { root, snaps } = project()
      put(root, 'db.txt', 'one')
      put(root, 'a.txt', 'a')
      await snaps.begin('t1', 't1')
      put(root, 'db.txt', 'two, longer')
      lock(root, 'db.txt')
      const snap = await snaps.begin('t2', 't2')
      unlock(root, 'db.txt')
      put(root, 'a.txt', 'b')
      expect(await snaps.changedSince(snap)).toEqual([{ path: 'a.txt', change: 'changed' }])
      await snaps.restore(snap, 't2')
      expect(text(root, 'a.txt')).toBe('a')
      expect(text(root, 'db.txt')).toBe('two, longer')
    })

    it('a locked file the task made is named, not passed over as undone', async () => {
      const { root, snaps } = project()
      put(root, 'a.txt', 'a')
      const snap = await snaps.begin('t', 't')
      put(root, 'a.txt', 'b')
      put(root, 'app.db', 'data')
      lock(root, 'app.db')
      await expect(snaps.restore(snap, 't')).rejects.toThrow(/other files were put back.*app\.db/)
      expect(text(root, 'a.txt')).toBe('a')
      unlock(root, 'app.db')
      await snaps.restore(snap, 't')
      expect(existsSync(join(root, 'app.db'))).toBe(false)
    })
  })
})

describe('restore points without git', () => {
  const setup = async (): Promise<{ root: string; dir: string; cs: CopySnapshots; snap: Awaited<ReturnType<CopySnapshots['begin']>> }> => {
    const root = newRoot()
    const cs = new CopySnapshots(join(base, `copy${n}`), root, remove)
    put(root, 'b.txt', 'ORIG')
    put(root, 'c.txt', 'ORIG')
    const snap = await cs.begin('t')
    for (const f of ['c.txt', 'b.txt']) {
      await cs.beforeChange(snap, f)
      put(root, f, 'NEW')
    }
    return { root, dir: join(base, `copy${n}`, 't'), cs, snap }
  }

  it('files-5: a missing or damaged backup is an error, and nothing is moved away', async () => {
    const cut = await setup()
    writeFileSync(join(cut.dir, 'manifest.json'), '{"fi')
    await expect(cut.cs.restore(cut.snap, 'My task')).rejects.toThrow(/backup of the task "My task" is missing or damaged/)
    await expect(cut.cs.beforeChange(cut.snap, 'd.txt')).rejects.toThrow(/"d\.txt" was not changed.*damaged/)
    expect(readFileSync(join(cut.dir, 'manifest.json'), 'utf8')).toBe('{"fi')
    writeFileSync(join(cut.dir, 'manifest.json'), '{}')
    await expect(cut.cs.restore(cut.snap, 'My task')).rejects.toThrow(/damaged/)

    const gone = await setup()
    rmSync(gone.dir, { recursive: true })
    await expect(gone.cs.restore(gone.snap, 'My task')).rejects.toThrow(/missing or damaged/)

    // One copy is missing: no file is touched, also not the ones that come before it.
    const one = await setup()
    rmSync(join(one.dir, 'files', 'c.txt'))
    await expect(one.cs.restore(one.snap, 'My task')).rejects.toThrow(/missing or damaged/)
    expect([text(one.root, 'b.txt'), text(one.root, 'c.txt')]).toEqual(['NEW', 'NEW'])
  })

  it.runIf(process.platform !== 'win32')('files-5: a link whose file the task removed too is no missing backup', async () => {
    const root = newRoot()
    const cs = new CopySnapshots(join(base, `copy${n}`), root, remove)
    put(root, 'real.txt', 'REAL')
    put(root, 'other.txt', 'ORIG')
    symlinkSync('real.txt', join(root, 'link.txt'))
    const snap = await cs.begin('t')
    for (const f of ['other.txt', 'link.txt', 'real.txt']) await cs.beforeChange(snap, f)
    put(root, 'other.txt', 'NEW')
    for (const f of ['link.txt', 'real.txt']) rmSync(join(root, f))
    await cs.restore(snap, 't')
    expect(['other.txt', 'link.txt', 'real.txt'].map((f) => text(root, f))).toEqual(['ORIG', 'REAL', 'REAL'])
  })

  it('files-12: a file named like something every object has is backed up too', async () => {
    const root = newRoot()
    const cs = new CopySnapshots(join(base, `copy${n}`), root, remove)
    const names = ['constructor', 'toString', '__proto__']
    for (const f of names) put(root, f, 'ORIG')
    const snap = await cs.begin('t')
    expect(await cs.fileBefore(snap, 'constructor')).toBeUndefined()
    for (const f of names) {
      await cs.beforeChange(snap, f)
      put(root, f, 'NEW')
    }
    await cs.restore(snap, 't')
    for (const f of names) expect(text(root, f), f).toBe('ORIG')
  })
})

describe('file tools', () => {
  it('files-4: an apostrophe that is part of the name stays, quotes around a path go', async () => {
    const root = newRoot()
    put(root, "'draft'.txt", 'quoted')
    put(root, "draft'.txt", 'other')
    put(root, "it's/a.txt", 'a')
    expect((await readFile(root, { path: "'draft'.txt" })).text).toContain('quoted')
    for (const path of ['"it\'s/a.txt"', "'it's/a.txt'", '"it\'s/a.txt', 'it\'s/a.txt"', ' "it\'s/a.txt" ']) expect((await readFile(root, { path })).text, path).toContain('1| a')
    const trashed: string[] = []
    await deletePath(root, { path: "'draft'.txt" }, async (abs) => void trashed.push(abs))
    expect(trashed).toEqual([join(root, "'draft'.txt")])

    put(root, "'a'.pdf", '')
    const asked = await runReadPdf(root, { path: "'a'.pdf" }, { reader: {}, attachments: {} } as unknown as PdfTools, new AbortController().signal)
    expect(asked.text).not.toMatch(/does not exist|no such/i)
    expect(asked.text).toContain("'a'.pdf")
  })

  it('files-6: search_text takes the globs find_files takes, and says when none of the files match', async () => {
    const root = newRoot()
    put(root, 'src/a.js', 'needle')
    put(root, 'src/sub/b.js', 'needle')
    put(root, 'src/c.css', 'needle')
    const files = async (args: Record<string, unknown>): Promise<string[]> => (await searchText(root, { query: 'needle', ...args })).text.split('\n').map((l) => l.split(':')[0])
    for (const glob of ['src/*.js', './src/*.js', '/src/*.js', '.\\src\\*.js']) expect(await files({ glob }), glob).toEqual(['src/a.js'])
    for (const glob of ['src/', 'src', './src', '/src/', './', '.', 'src/**']) expect((await files({ glob })).sort(), glob).toEqual(['src/a.js', 'src/c.css', 'src/sub/b.js'])
    expect(await files({ glob: 'lib/, ./src/*.{css,md}' })).toEqual(['src/c.css'])
    expect(await files({ path: 'src', glob: 'sub/*.js' })).toEqual(['src/sub/b.js'])
    expect(await files({ path: 'src/a.js', glob: 'src/*.js' })).toEqual(['src/a.js'])
    expect((await searchText(root, { query: 'needle', glob: 'lib/*.js' })).text).toMatch(/no file matches the glob "lib\/\*\.js"/)
    expect((await searchText(root, { query: 'absent', glob: './src/*.js' })).text).toBe('"absent" was not found.')
    // find_files keeps its own meaning of a name in braces.
    expect(globMatcher('src/{a,sub}')('src/sub/b.js')).toBe(false)
  })

  describe('files-9: a disk that fills up while a file is written', () => {
    const real = { open: fs.open.bind(fs), writeFile: fs.writeFile.bind(fs) }
    /** The next `times` writes of a file put down half of it and then fail. */
    const fullDisk = (times: number): void => {
      const half = (d: unknown): Buffer => Buffer.from(d as Buffer).subarray(0, 5)
      const full = (): Error => Object.assign(new Error('ENOSPC: no space left on device, write'), { code: 'ENOSPC' })
      vi.spyOn(fs, 'writeFile').mockImplementation((async (path: string, data: unknown, enc: never) => {
        if (times-- <= 0) return real.writeFile(path, data as string, enc)
        await real.writeFile(path, half(data))
        throw full()
      }) as never)
      vi.spyOn(fs, 'open').mockImplementation((async (path: string, flags: string) => {
        const file = await real.open(path, flags)
        if (flags === 'w' && times-- > 0) {
          file.writeFile = async (data: unknown) => {
            await file.write(half(data))
            throw full()
          }
        }
        return file
      }) as never)
    }

    it('gets its old content back', async () => {
      const root = newRoot()
      put(root, 'a.txt', 'one two three')
      fullDisk(1)
      const edited = await editFile(root, { path: 'a.txt', old_text: 'two', new_text: '2' })
      expect(edited).toMatchObject({ isError: true, text: expect.stringMatching(/not enough disk space.*put back as it was/) })
      expect(text(root, 'a.txt')).toBe('one two three')
      vi.restoreAllMocks()
      fullDisk(1)
      expect((await writeFile(root, { path: 'a.txt', content: 'something else' })).text).toMatch(/put back as it was/)
      expect(text(root, 'a.txt')).toBe('one two three')
      vi.restoreAllMocks()
      fullDisk(1)
      expect((await writeFile(root, { path: 'new.txt', content: 'something else' })).text).toMatch(/was not created/)
      expect(existsSync(join(root, 'new.txt'))).toBe(false)
    })

    it('or it is said that the file is incomplete', async () => {
      const root = newRoot()
      put(root, 'a.txt', 'one two three')
      fullDisk(2)
      expect((await editFile(root, { path: 'a.txt', old_text: 'two', new_text: '2' })).text).toMatch(/now incomplete.*Undo last task/)
    })

    it('a file that could not be opened at all is not said to be put back', async () => {
      const root = newRoot()
      put(root, 'a.txt', 'one')
      const locked = async (): Promise<never> => Promise.reject(Object.assign(new Error('busy'), { code: 'EBUSY' }))
      vi.spyOn(fs, 'open').mockImplementation(locked)
      vi.spyOn(fs, 'writeFile').mockImplementation(locked)
      expect((await editFile(root, { path: 'a.txt', old_text: 'one', new_text: '2' })).text).toBe('"a.txt" is locked or access is denied (is it open in another program?).')
    })
  })

  it('files-10: a walk that stops is told, and a repository deep in a huge folder is still found', { timeout: 120_000 }, async () => {
    const root = newRoot()
    put(root, 'top/a/b/target.js', '')
    mkdirSync(join(root, 'top/a/b/.git'))
    mkdirSync(join(root, 'top/many'))
    for (let i = 0; i < 50_001; i++) writeFileSync(join(root, 'top/many', `f${i}`), '')
    expect((await findFiles(root, { pattern: 'target.js' })).text).toMatch(/were found\.\n\(The search stopped after 50,000/)
    expect((await findFiles(root, { pattern: 'top' })).text).toMatch(/^top\/\n\(The search stopped after 50,000/)
    expect((await findFiles(root, { pattern: 'target.js', path: 'top/a' })).text).toBe('top/a/b/target.js')
    expect(await deletePath(root, { path: 'top' }, noTrash)).toMatchObject({ isError: true, text: expect.stringMatching(/repository of its own in top\/a\/b\//) })
  })

  it('files-13: read_pdf on a folder names the tool there is', async () => {
    const out = await readPdfTool(newRoot(), {}, {} as never)
    expect(out.text).toMatch(/is a folder, not a PDF; use list_files\./)
  })
})

describe('names and pages', () => {
  it('files-7: more key and secret files are never opened from the phone', () => {
    const secret = ['prod.env', '.envrc', '.dev.vars', 'a.ppk', 'a.kdbx', 'a.jks', 'a.keystore', '.pypirc', 'Service-Account.json', 'service-account-prod.json', 'terraform.tfvars', 'terraform.tfstate', 'terraform.tfstate.backup', 'AuthKey.P8', '.yarnrc.yml', '.env']
    expect(secret.filter((f) => !isBlockedName(f))).toEqual([])
    expect(['app.js', 'environment.ts', 'env.d.ts', 'service.json', 'vars.css', 'main.tf', 'data.db'].filter(isBlockedName)).toEqual([])
  })

  it('files-8: a broken script with very many blank lines is looked at in no time', () => {
    const at = performance.now()
    expect(looksLikeModule(`let x = ;${'\n'.repeat(60_000)}`)).toBe(false)
    expect(performance.now() - at).toBeLessThan(1000)
    for (const s of ['\n\n  import a from "a"', '\t\u00a0export default 1', 'x\r\n  const a = await b()', '\n await x']) expect(looksLikeModule(s), s).toBe(true)
  })

  it('ui-6: a checked page never asks another computer for a file, and still loads its own', async () => {
    const root = newRoot()
    const own = `${pathToFileURL(root).href}/`
    const answers = new Map<string, boolean>()
    const ask = (url: string, resourceType = 'image'): Promise<void> =>
      new Promise((done) => web.filter!({ url, resourceType, method: 'GET' } satisfies Request as never, (r) => (answers.set(url, !r.cancel), done())))
    const fine = [`${own}index.html`, `${own}app.js`, pathToFileURL(join(base, 'shared', '100%.css')).href, 'file://localhost/C:/shared/a.css']
    const network = ['file://attacker.example/share/x.png', 'file:////attacker.example/share/x.png', 'file:///%5C%5Cattacker.example/share/x.png']
    web.onLoad = async () => {
      for (const u of [...fine, ...network]) await ask(u)
      await ask('file://attacker.example/frame.html', 'subFrame')
    }
    const report = await checkPageInWindow({ url: `${own}index.html`, allowedPrefix: own }, 1)
    expect(web.urls).toEqual(expect.arrayContaining(['file:///*', 'file://*/*']))
    for (const u of fine) expect(answers.get(u), u).toBe(true)
    for (const u of network) expect(answers.get(u), u).toBe(false)
    expect(report.blocked?.map((b) => [b.kind, b.url])).toEqual([...network.map((u) => ['request', u]), ['frame', 'file://attacker.example/frame.html']])

    // A project that is on a network share itself.
    web.onLoad = () => ask('file://nas/share/app/a.css', 'stylesheet')
    await checkPageInWindow({ url: 'file://nas/share/app/index.html', allowedPrefix: 'file://nas/share/app/' }, 1)
    expect(answers.get('file://nas/share/app/a.css')).toBe(true)
  })
})
