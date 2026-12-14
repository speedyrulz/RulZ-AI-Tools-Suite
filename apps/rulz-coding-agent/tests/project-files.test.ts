// The phone's read-only Files tab (files:list, files:read): every guard, on real temp folders.
import { execFileSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, parse, resolve } from 'node:path'
import { afterAll, beforeEach, describe, expect, it, vi } from 'vitest'
import type { FileDiff } from '@shared/types'
import { checkPhoneDiff, type DiffSession, isBlockedName, MAX_LIST_ENTRIES, MAX_READ_BYTES, phoneDiff, projectFileHandlers } from '../src/main/project/projectFiles'
import { ProjectStore } from '../src/main/project/store'

const base = realpathSync.native(mkdtempSync(join(tmpdir(), 'rulz-pfiles-')))
afterAll(() => rmSync(base, { recursive: true, force: true }))

/** A home folder of the test's own: the real one (and tmpdir, which is in AppData) must not matter. */
const home = join(base, 'home')
const code = join(home, 'code')
mkdirSync(code, { recursive: true })
const outside = join(base, 'outside')
mkdirSync(outside, { recursive: true })
writeFileSync(join(outside, 'private.txt'), 'not yours')

let n = 0
const newRoot = (name = `proj${++n}`): string => {
  const root = join(code, name)
  mkdirSync(root, { recursive: true })
  return root
}

const isWindows = process.platform === 'win32'

/** A link to a folder: a junction on Windows (no privilege needed); null when the OS refuses. */
function linkFolder(target: string, link: string): boolean {
  try {
    symlinkSync(target, link, isWindows ? 'junction' : 'dir')
    return true
  } catch {
    return false
  }
}

describe('files:list and files:read', () => {
  let open: { root: string }
  let here: boolean
  const handlers = () =>
    projectFileHandlers({
      session: (p) => {
        if (resolve(p).toLowerCase() !== resolve(open.root).toLowerCase()) throw new Error('That project is not open.')
        return { root: open.root }
      },
      openedHere: async () => here,
      home: () => home
    })
  let h: ReturnType<typeof handlers>
  let root: string

  beforeEach(() => {
    root = newRoot()
    open = { root }
    here = true
    h = handlers()
  })

  it('lists folders first, then files, by name regardless of case, with sizes', async () => {
    mkdirSync(join(root, 'src'))
    mkdirSync(join(root, 'Assets'))
    writeFileSync(join(root, 'b.txt'), 'bb')
    writeFileSync(join(root, 'A.txt'), 'a')
    writeFileSync(join(root, 'src', 'main.ts'), 'x')
    const l = await h.list(root, '')
    expect(l.dir).toBe('')
    expect(l.entries).toEqual([
      { name: 'Assets', kind: 'folder' },
      { name: 'src', kind: 'folder' },
      { name: 'A.txt', kind: 'file', size: 1 },
      { name: 'b.txt', kind: 'file', size: 2 }
    ])
    expect(l.truncated).toBeUndefined()
    expect((await h.list(root, 'src')).entries).toEqual([{ name: 'main.ts', kind: 'file', size: 1 }])
    const r = await h.read(root, 'src\\main.ts')
    expect(r).toEqual({ path: 'src/main.ts', size: 1, kind: 'text', text: 'x' })
  })

  it('refuses ".." and absolute paths', async () => {
    await expect(h.list(root, '..')).rejects.toThrow(/outside the project/)
    await expect(h.read(root, '../../outside/private.txt')).rejects.toThrow(/outside the project/)
    await expect(h.read(root, 'src/../../x.txt')).rejects.toThrow(/outside the project/)
    await expect(h.read(root, join(outside, 'private.txt'))).rejects.toThrow(/not a full path/)
    await expect(h.read(root, join(root, 'a.txt'))).rejects.toThrow(/not a full path/)
    await expect(h.list(root, '/')).rejects.toThrow(/not a full path/)
    await expect(h.list(root, '\\Windows')).rejects.toThrow(/not a full path/)
    await expect(h.read(root, 'C:private.txt')).rejects.toThrow(/not a full path/)
    await expect(h.read(root, 42)).rejects.toThrow(/must be text/)
    await expect(h.read(root, 'a\0b')).rejects.toThrow(/not valid/)
  })

  it('refuses links that lead out of the project, and shows them without a size', async (ctx) => {
    if (!linkFolder(outside, join(root, 'out'))) return ctx.skip()
    await expect(h.list(root, 'out')).rejects.toThrow(/through a link/)
    await expect(h.read(root, 'out/private.txt')).rejects.toThrow(/through a link/)
    const l = await h.list(root, '')
    expect(l.entries).toEqual([{ name: 'out', kind: 'file' }])
  })

  it('refuses a file link that leads out (when the OS lets the test make one)', async (ctx) => {
    try {
      symlinkSync(join(outside, 'private.txt'), join(root, 'p.txt'), 'file')
    } catch {
      return ctx.skip()
    }
    await expect(h.read(root, 'p.txt')).rejects.toThrow(/through a link/)
  })

  it('follows a link that stays inside the project', async (ctx) => {
    mkdirSync(join(root, 'real'))
    writeFileSync(join(root, 'real', 'a.txt'), 'in')
    writeFileSync(join(root, 'a-file.txt'), 'f')
    if (!linkFolder(join(root, 'real'), join(root, 'alias'))) return ctx.skip()
    // Resolved after sorting, the link still goes with the folders.
    expect((await h.list(root, '')).entries).toEqual([
      { name: 'alias', kind: 'folder' },
      { name: 'real', kind: 'folder' },
      { name: 'a-file.txt', kind: 'file', size: 1 }
    ])
    expect((await h.read(root, 'alias/a.txt')).kind).toBe('text')
  })

  it('refuses a project that is not the open one', async () => {
    const other = newRoot()
    writeFileSync(join(other, 'a.txt'), 'a')
    await expect(h.list(other, '')).rejects.toThrow('That project is not open.')
    await expect(h.read(other, 'a.txt')).rejects.toThrow('That project is not open.')
    await expect(h.list('', '')).rejects.toThrow(/not valid/)
    await expect(h.list(7, '')).rejects.toThrow(/not valid/)
  })

  it('refuses a project not opened on this computer', async () => {
    writeFileSync(join(root, 'a.txt'), 'a')
    here = false
    await expect(h.list(root, '')).rejects.toThrow('Open this project once on the computer')
    await expect(h.read(root, 'a.txt')).rejects.toThrow('Open this project once on the computer')
  })

  it('refuses drive roots, the home folder, folders above it, its well-known folders and AppData', async () => {
    const refused = [
      home,
      base,
      parse(base).root,
      join(home, 'Desktop'),
      join(home, 'documents'),
      join(home, 'Downloads'),
      join(home, 'Pictures'),
      join(home, 'Music'),
      join(home, 'Videos'),
      join(home, 'OneDrive'),
      join(home, 'OneDrive - Work'),
      join(home, 'OneDrive', 'Documents'),
      join(home, 'AppData'),
      join(home, 'AppData', 'Local', 'proj'),
      join(home, 'appdata', 'Roaming', 'x', 'y')
    ]
    for (const r of refused) {
      open = { root: r }
      await expect(h.list(r, ''), r).rejects.toThrow(/can't be browsed from the phone/)
      await expect(h.read(r, 'a.txt'), r).rejects.toThrow(/can't be browsed from the phone/)
    }
    // A project inside those is fine (except AppData), and so is one in the home's own folder of another name.
    for (const r of [join(home, 'Documents', 'proj'), join(home, 'OneDrive', 'code', 'proj'), join(home, 'Desktopper')]) {
      mkdirSync(r, { recursive: true })
      open = { root: r }
      await expect(h.list(r, ''), r).resolves.toEqual({ dir: '', entries: [] })
    }
  })

  it('refuses a project that is the home folder through a link', async (ctx) => {
    const link = join(base, 'home-link')
    if (!linkFolder(home, link)) return ctx.skip()
    open = { root: link }
    await expect(h.list(link, '')).rejects.toThrow(/user folder/)
  })

  it('refuses a project that is, or is inside, a sensitive folder of the home (~/.ssh, ~/.aws, ...)', async () => {
    const refused = [
      join(home, '.ssh'),
      join(home, '.SSH.'),
      join(home, '.aws'),
      join(home, '.gnupg', 'private'),
      join(home, '.ssh', 'keys', 'deep'),
      join(home, 'code', '.git'),
      join(home, 'secrets', 'proj'),
      join(home, 'code', 'passwords', 'app')
    ]
    for (const r of refused) {
      mkdirSync(r, { recursive: true })
      open = { root: r }
      await expect(h.list(r, ''), r).rejects.toThrow(/folder that may hold keys or passwords/)
      await expect(h.read(r, 'a.txt'), r).rejects.toThrow(/folder that may hold keys or passwords/)
    }
    // Outside the home the rule is not about the user's own keys: such a folder is a project like any other.
    const elsewhere = join(base, 'work', '.ssh')
    mkdirSync(elsewhere, { recursive: true })
    open = { root: elsewhere }
    await expect(h.list(elsewhere, '')).resolves.toEqual({ dir: '', entries: [] })
  })

  it('refuses long paths and long names before any other work', async () => {
    writeFileSync(join(root, 'a.txt'), 'a')
    await expect(h.read(root, 'a/'.repeat(600))).rejects.toThrow(/too long \(over 1024/)
    await expect(h.list(root, 'x'.repeat(256))).rejects.toThrow(/name in the path is too long/)
    // The trailing-dot trim is linear: a part of dots and spaces is no slower than any other.
    await expect(h.read(root, `a${'. '.repeat(120)}x`)).rejects.toThrow(/doesn't exist/)
    await expect(h.list('x'.repeat(40000), '')).rejects.toThrow(/not valid/)
  })

  it('answers with a plain sentence, never a raw file-system error', async () => {
    const err = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    try {
      const raw = projectFileHandlers({
        session: () => ({ root }),
        openedHere: async () => {
          throw new Error(`EACCES: permission denied, open '${join(root, 'x')}'`)
        },
        home: () => home
      })
      await expect(raw.read(root, 'src/a.txt')).rejects.toThrow(/^Can't open "src\/a.txt"\.$/)
      await expect(raw.list(root, '')).rejects.toThrow(/^Can't open the project folder\.$/)
      expect(err).toHaveBeenCalled()
      // A session lookup that fails in any way says the project is not open.
      const gone = projectFileHandlers({
        session: () => {
          throw new Error(`no session for ${root}`)
        },
        openedHere: async () => true,
        home: () => home
      })
      await expect(gone.list(root, '')).rejects.toThrow(/^That project is not open\.$/)
    } finally {
      err.mockRestore()
    }
  })

  it('refuses to answer when the project was closed or switched during the work', async () => {
    writeFileSync(join(root, 'a.txt'), 'a')
    const other = newRoot()
    let now: string | null = root
    let nextRoot: string | null = other
    const switching = projectFileHandlers({
      session: () => {
        if (!now) throw new Error('That project is not open.')
        return { root: now }
      },
      openedHere: async () => {
        // The switch happens while the handler waits.
        const was = now
        now = nextRoot
        return was !== null
      },
      home: () => home
    })
    await expect(switching.read(root, 'a.txt')).rejects.toThrow(/^That project is not open\.$/)
    now = root
    await expect(switching.list(root, '')).rejects.toThrow(/^That project is not open\.$/)
    now = root
    nextRoot = null
    await expect(switching.read(root, 'a.txt')).rejects.toThrow(/^That project is not open\.$/)
    // The same project still open: answered.
    now = root
    nextRoot = root
    expect((await switching.read(root, 'a.txt')).kind).toBe('text')
  })

  it('reads a project whose own folder name contains "token" or "secret"', async () => {
    const r = newRoot('token-counter')
    const r2 = newRoot('my-secrets-app')
    for (const x of [r, r2]) {
      writeFileSync(join(x, 'index.js'), 'ok')
      open = { root: x }
      expect((await h.list(x, '')).entries).toEqual([{ name: 'index.js', kind: 'file', size: 2 }])
      expect(await h.read(x, 'index.js')).toMatchObject({ kind: 'text', text: 'ok' })
    }
  })

  const BLOCKED_FILES = [
    '.env',
    '.env.local',
    '.ENV.production',
    'server.pem',
    'tls.KEY',
    'cert.pfx',
    'cert.p12',
    'id_rsa',
    'id_ed25519.pub',
    '.npmrc',
    '.netrc',
    'my_secret.txt',
    'Credentials.json',
    'api-token.txt',
    'passwords.csv'
  ]
  const BLOCKED_FOLDERS = ['.ssh', '.aws', '.gnupg', '.git', 'secrets', 'tokens']

  it('blocks every sensitive name, by a direct call too', async () => {
    for (const f of BLOCKED_FILES) writeFileSync(join(root, f), 'shh')
    for (const d of BLOCKED_FOLDERS) {
      mkdirSync(join(root, d))
      writeFileSync(join(root, d, 'plain.txt'), 'shh')
    }
    const l = await h.list(root, '')
    for (const name of [...BLOCKED_FILES, ...BLOCKED_FOLDERS]) {
      expect(l.entries.find((e) => e.name === name)?.blocked, name).toBe(true)
    }
    for (const f of BLOCKED_FILES) expect(await h.read(root, f), f).toEqual({ path: f, size: 0, kind: 'blocked' })
    for (const d of BLOCKED_FOLDERS) {
      await expect(h.list(root, d), d).rejects.toThrow(/keys or passwords/)
      expect((await h.read(root, `${d}/plain.txt`)).kind, d).toBe('blocked')
    }
    // Written differently, the same files: trailing dots and spaces, quotes and spaces resolveInProject strips, "..".
    for (const f of ['.env.', '.env ', ' .env', '".env"', 'src/../.env', './.env', '.GIT/plain.txt']) {
      expect((await h.read(root, f)).kind, f).toBe('blocked')
    }
    await expect(h.list(root, '.git.')).rejects.toThrow(/keys or passwords/)
    // Not too much: ordinary names stay readable.
    for (const name of ['environment.ts', 'keyboard.ts', 'monkey.js', 'README.md', 'identity.ts']) {
      expect(isBlockedName(name), name).toBe(false)
    }
  })

  it('blocks a sensitive name reached through its 8.3 short name', async (ctx) => {
    if (!isWindows) return ctx.skip()
    writeFileSync(join(root, 'credentials-for-prod.json'), 'shh')
    mkdirSync(join(root, 'passwords-folder'))
    writeFileSync(join(root, 'passwords-folder', 'a.txt'), 'shh')
    const listing = execFileSync('cmd.exe', ['/d', '/c', 'dir', '/x', '/a', root], { encoding: 'utf8' })
    const shortOf = (long: string): string | null => {
      const line = listing.split(/\r?\n/).find((l) => l.endsWith(` ${long}`))
      const m = line?.match(/\s(\S+~\d\S*)\s+\S+$/)
      return m ? m[1] : null
    }
    const file = shortOf('credentials-for-prod.json')
    const folder = shortOf('passwords-folder')
    if (!file || !folder) return ctx.skip() // short names are off on this volume
    expect(isBlockedName(file)).toBe(false)
    expect(isBlockedName(folder)).toBe(false)
    expect((await h.read(root, file)).kind).toBe('blocked')
    expect((await h.read(root, `${folder}/a.txt`)).kind).toBe('blocked')
    await expect(h.list(root, folder)).rejects.toThrow(/keys or passwords/)
  })

  it('refuses file streams and device names', async () => {
    writeFileSync(join(root, 'a.txt'), 'a')
    for (const p of ['a.txt:hidden', 'a.txt::$DATA', 'src/x:y/a.txt']) {
      await expect(h.read(root, p), p).rejects.toThrow(/file streams/)
    }
    for (const p of ['con', 'NUL.txt', 'src/aux.js', 'COM1.', 'lpt9.x.y', 'prn ', 'com0', 'conin$']) {
      await expect(h.read(root, p), p).rejects.toThrow(/devices/)
    }
    await expect(h.list(root, 'nul')).rejects.toThrow(/devices/)
  })

  it('reads up to 1 MB, says "too large" above it without reading, and spots binary files', async () => {
    writeFileSync(join(root, 'exact.txt'), Buffer.alloc(MAX_READ_BYTES, 'a'))
    writeFileSync(join(root, 'big.txt'), Buffer.alloc(MAX_READ_BYTES + 1, 'a'))
    const bin = Buffer.alloc(100, 'a')
    bin[50] = 0
    writeFileSync(join(root, 'pic.bin'), bin)
    const exact = await h.read(root, 'exact.txt')
    expect(exact.kind).toBe('text')
    expect(exact.size).toBe(MAX_READ_BYTES)
    expect(await h.read(root, 'big.txt')).toEqual({ path: 'big.txt', size: MAX_READ_BYTES + 1, kind: 'tooLarge' })
    expect(await h.read(root, 'pic.bin')).toEqual({ path: 'pic.bin', size: 100, kind: 'binary' })
  })

  it('refuses to read a folder, the project folder or a missing file', async () => {
    mkdirSync(join(root, 'src'))
    await expect(h.read(root, 'src')).rejects.toThrow(/not a file/)
    await expect(h.read(root, '')).rejects.toThrow(/not the project folder/)
    await expect(h.read(root, 'nope.txt')).rejects.toThrow(/doesn't exist/)
    writeFileSync(join(root, 'f.txt'), 'f')
    await expect(h.list(root, 'f.txt')).rejects.toThrow(/not a folder/)
  })

  it('caps a listing at 2000 entries', async () => {
    const dir = join(root, 'many')
    mkdirSync(dir)
    for (let i = 0; i < MAX_LIST_ENTRIES + 5; i++) writeFileSync(join(dir, `f${String(i).padStart(5, '0')}.txt`), '')
    const l = await h.list(root, 'many')
    expect(l.entries).toHaveLength(MAX_LIST_ENTRIES)
    expect(l.truncated).toBe(true)
    expect(l.entries[0].name).toBe('f00000.txt')
  })

  it('shows skipped folders but never opens them, nor reads inside them', async (ctx) => {
    for (const d of ['node_modules', 'dist', '__pycache__']) {
      mkdirSync(join(root, d, 'pkg'), { recursive: true })
      writeFileSync(join(root, d, 'pkg', 'index.js'), 'x')
    }
    const l = await h.list(root, '')
    expect(l.entries).toContainEqual({ name: 'node_modules', kind: 'folder', skipped: true })
    expect(l.entries).toContainEqual({ name: 'dist', kind: 'folder', skipped: true })
    for (const d of ['node_modules', 'Node_Modules', 'dist/pkg', 'node_modules.']) {
      await expect(h.list(root, d), d).rejects.toThrow(/installed or generated/)
    }
    await expect(h.read(root, 'node_modules/pkg/index.js')).rejects.toThrow(/installed or generated/)
    // Through a link inside the project, too.
    if (!linkFolder(join(root, 'node_modules'), join(root, 'deps'))) return ctx.skip()
    await expect(h.list(root, 'deps')).rejects.toThrow(/installed or generated/)
    await expect(h.read(root, 'deps/pkg/index.js')).rejects.toThrow(/installed or generated/)
  })
})

describe('files:diff from the phone', () => {
  const tasks = [
    {
      id: 't1',
      files: [
        { path: 'src/a.ts', change: 'changed' as const },
        { path: 'gone.txt', change: 'deleted' as const },
        { path: '.env', change: 'created' as const },
        { path: 'config/secrets/db.json', change: 'changed' as const }
      ]
    },
    { id: 't2', files: [] }
  ]

  it('allows only a file the task changed, as recorded (a deleted one too)', async () => {
    const root = newRoot()
    mkdirSync(join(root, 'src'))
    writeFileSync(join(root, 'src', 'a.ts'), 'a')
    writeFileSync(join(root, 'other.ts'), 'o')
    expect(await checkPhoneDiff(root, tasks, 't1', 'src/a.ts')).toBe('src/a.ts')
    expect(await checkPhoneDiff(root, tasks, 't1', 'src\\a.ts')).toBe('src/a.ts')
    expect(await checkPhoneDiff(root, tasks, 't1', 'gone.txt')).toBe('gone.txt')
    await expect(checkPhoneDiff(root, tasks, 't1', 'other.ts')).rejects.toThrow(/isn't one of the files that task changed/)
    // Resolved the way the diff resolves it: the same file written differently is the same file.
    expect(await checkPhoneDiff(root, tasks, 't1', './src/a.ts')).toBe('src/a.ts')
    await expect(checkPhoneDiff(root, tasks, 't1', 'src/../other.ts')).rejects.toThrow(/isn't one of the files/)
    await expect(checkPhoneDiff(root, tasks, 't1', '')).rejects.toThrow(/isn't one of the files/)
    await expect(checkPhoneDiff(root, tasks, 't1', '../x.txt')).rejects.toThrow(/outside the project/)
    await expect(checkPhoneDiff(root, tasks, 't2', 'src/a.ts')).rejects.toThrow(/isn't one of the files/)
    await expect(checkPhoneDiff(root, tasks, 'nope', 'src/a.ts')).rejects.toThrow(/That task isn't in this project's history/)
    await expect(checkPhoneDiff(root, tasks, 't1', 42)).rejects.toThrow(/as text/)
    await expect(checkPhoneDiff(root, tasks, undefined, 'src/a.ts')).rejects.toThrow(/as text/)
    await expect(checkPhoneDiff(root, tasks, 't1', 'a/'.repeat(600))).rejects.toThrow(/too long/)
  })

  it('refuses a sensitive file even when the task changed it', async () => {
    const root = newRoot()
    for (const p of ['.env', 'config/secrets/db.json']) {
      await expect(checkPhoneDiff(root, tasks, 't1', p), p).rejects.toThrow(/may hold keys or passwords/)
    }
  })

  it('checks the path the diff will really read: a recorded " .env" or \'".env"\' is .env', async () => {
    const root = newRoot()
    writeFileSync(join(root, '.env'), 'KEY=1')
    const odd = [{ id: 't', files: [{ path: ' .env' }, { path: '".env"' }, { path: '""x""' }] }]
    for (const p of [' .env', '".env"', '.env', ' .env ']) {
      await expect(checkPhoneDiff(root, odd, 't', p), p).rejects.toThrow(/may hold keys or passwords/)
    }
    // A path that resolves differently the second time (two pairs of quotes) is refused outright.
    await expect(checkPhoneDiff(root, odd, 't', '""x""')).rejects.toThrow(/not valid/)
  })

  const diffOf = (rel: string): FileDiff => ({ path: rel, before: null, after: 'x', binary: false, tooLarge: false })

  it('answers only while the same project is open, and only in plain sentences', async () => {
    const root = newRoot()
    writeFileSync(join(root, 'a.ts'), 'a')
    const t = [{ id: 't', files: [{ path: 'a.ts' }] }]
    let open: DiffSession | null = null
    const session = (): DiffSession => {
      if (!open) throw new Error('That project is not open.')
      return open
    }
    const make = (diff: DiffSession['diff']): DiffSession => ({ root, data: { tasks: t }, diff })
    open = make(async (_id, rel) => diffOf(rel))
    expect(await phoneDiff(session, root, 't', ' a.ts')).toEqual(diffOf('a.ts'))
    // Switched while the diff was read.
    const first = make(async (_id, rel) => {
      open = make(async () => diffOf(rel))
      return diffOf(rel)
    })
    open = first
    await expect(phoneDiff(session, root, 't', 'a.ts')).rejects.toThrow(/^That project is not open\.$/)
    // Closed while the diff was read (the session's own "was closed").
    open = make(async () => {
      open = null
      throw new Error('That project was closed.')
    })
    await expect(phoneDiff(session, root, 't', 'a.ts')).rejects.toThrow(/^That project is not open\.$/)
    open = null
    await expect(phoneDiff(session, root, 't', 'a.ts')).rejects.toThrow(/^That project is not open\.$/)
    // A raw error never reaches the phone.
    const err = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    try {
      open = make(async () => {
        throw new Error(`EBUSY: resource busy, open '${join(root, 'a.ts')}'`)
      })
      await expect(phoneDiff(session, root, 't', 'a.ts')).rejects.toThrow(/^Can't open "a\.ts"\.$/)
      expect(err).toHaveBeenCalled()
    } finally {
      err.mockRestore()
    }
    // Our own sentences do.
    await expect(phoneDiff(session, root, 't', 'b.ts')).rejects.toThrow(/isn't one of the files that task changed/)
  })
})

describe('openedHere in the recent list', () => {
  const dataDir = join(base, 'data')
  const store = new ProjectStore(dataDir)
  const info = (path: string) => ({ path, name: 'p', lastOpened: Date.now() })

  it('is true only when the window opened it, and a later phone open keeps it', async () => {
    const a = newRoot()
    await store.touch(info(a), false)
    expect(await store.openedHere(a)).toBe(false)
    expect((await store.recent()).find((p) => p.path === a)?.openedHere).toBe(false)
    await store.touch(info(a), true)
    expect(await store.openedHere(a)).toBe(true)
    await store.touch(info(a)) // from the phone (default)
    expect(await store.openedHere(a)).toBe(true)
    expect((await store.recent()).find((p) => p.path === a)?.openedHere).toBe(true)
  })

  it('never takes the flag from the object it is given', async () => {
    const a = newRoot()
    await store.touch({ ...info(a), openedHere: true } as ReturnType<typeof info>, false)
    expect(await store.openedHere(a)).toBe(false)
  })

  it('marks a project opened here when the window opens it after the phone did', async () => {
    const a = newRoot()
    await store.touch(info(a), false)
    await store.markOpenedHere(a)
    expect(await store.openedHere(a)).toBe(true)
    // A project not in the list stays out (and counts as not opened here).
    const b = newRoot()
    await store.markOpenedHere(b)
    expect(await store.openedHere(b)).toBe(false)
  })

  it('reads an entry from before the field existed as opened here, and keeps it so', async () => {
    const dir = join(base, 'legacy')
    mkdirSync(dir, { recursive: true })
    const a = newRoot()
    writeFileSync(join(dir, 'recent-projects.json'), JSON.stringify([{ path: a, name: 'old', lastOpened: 1 }]))
    const s = new ProjectStore(dir)
    expect(await s.openedHere(a)).toBe(true)
    await s.touch(info(a), false)
    expect((await s.recent()).find((p) => p.path === a)?.openedHere).toBe(true)
  })

  it('serialises concurrent touches so no flag is lost', async () => {
    const a = newRoot()
    await store.touch(info(a), false)
    await Promise.all([store.markOpenedHere(a), store.touch(info(a), false), store.touch(info(newRoot()), false)])
    expect(await store.openedHere(a)).toBe(true)
  })

  it('a window open writes the flag with the entry itself (no later mark needed)', async () => {
    const a = newRoot()
    // What openProject does when the window asked: one touch with the flag, before the project is announced.
    await store.touch(info(a), true)
    expect(await store.openedHere(a)).toBe(true)
  })

  it('a window re-open of a forgotten entry writes it again, with the flag; a phone re-open does not', async () => {
    const a = newRoot()
    await store.touch(info(a), true)
    await store.forget(a)
    expect(await store.openedHere(a)).toBe(false)
    // markOpenedHere leaves an entry that is not there out, so the window's re-open writes the entry with touch.
    await store.markOpenedHere(a)
    expect(await store.openedHere(a)).toBe(false)
    await store.touch(info(a), true)
    expect(await store.openedHere(a)).toBe(true)
    const b = newRoot()
    await store.touch(info(b), true)
    await store.forget(b)
    await store.touch(info(b)) // the phone
    expect(await store.openedHere(b)).toBe(false)
  })

  it('works with the handlers: a phone-opened project is refused, a window-opened one allowed', async () => {
    const a = newRoot()
    writeFileSync(join(a, 'a.txt'), 'a')
    const h = projectFileHandlers({ session: () => ({ root: a }), openedHere: (r) => store.openedHere(r), home: () => home })
    await expect(h.read(a, 'a.txt')).rejects.toThrow('Open this project once on the computer')
    await store.touch(info(a), false)
    await expect(h.read(a, 'a.txt')).rejects.toThrow('Open this project once on the computer')
    await store.markOpenedHere(a)
    expect((await h.read(a, 'a.txt')).kind).toBe('text')
  })
})
