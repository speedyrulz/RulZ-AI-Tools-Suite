import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import { expandPath, findFiles, formatSize, grepFiles, listDirectory, nameMatcher, readFile, writeFile } from '../src/main/files/fileTools'
import { McpManager } from '../src/main/mcp/manager'
import { runGrepInWorker } from '../src/main/files/grepRunner'

// The real path: CI's temp folder is an 8.3 short name (RUNNER~1), which grep refuses as a link or short name.
const root = realpathSync.native(mkdtempSync(join(tmpdir(), 'rulz-files-')))
mkdirSync(join(root, 'App', 'resources', 'qml'), { recursive: true })
writeFileSync(join(root, 'App', 'Some App.exe'), 'x'.repeat(2048))
writeFileSync(join(root, 'App', 'engine.dll'), 'y')
writeFileSync(join(root, 'App', 'resources', 'qml', 'Main.qml'), 'z')
afterAll(() => rmSync(root, { recursive: true, force: true }))

describe('file tool helpers', () => {
  it('matches wildcards and plain text, ignoring case', () => {
    expect(nameMatcher('*.EXE')('Some App.exe')).toBe(true)
    expect(nameMatcher('*.exe')('engine.dll')).toBe(false)
    expect(nameMatcher('app')('Some App.exe')).toBe(true)
    expect(nameMatcher('m?in.qml')('Main.qml')).toBe(true)
  })
  it('expands variables and insists on absolute paths', () => {
    expect(expandPath('%Base%\\x', { BASE: 'C:\\data' })).toBe('C:\\data\\x')
    expect(() => expandPath('relative\\path', {})).toThrow(/absolute/)
    expect(() => expandPath('', {})).toThrow()
  })
  it('refuses network shares and device paths, including ones a variable expands to', () => {
    for (const p of ['\\\\server\\share\\x', '//server/share', '\\\\?\\UNC\\server\\share', '\\\\.\\pipe\\x', '\\\\?\\C:\\x', '%SHARE%\\x']) {
      expect(() => expandPath(p, { SHARE: '\\\\evil\\s' })).toThrow(/Network and device paths/)
    }
  })
  it('formats sizes', () => {
    expect(formatSize(512)).toBe('512 B')
    expect(formatSize(2048)).toBe('2.0 KB')
  })
})

describe('list_directory', () => {
  it('lists folders first, with sizes', async () => {
    const r = await listDirectory({ path: join(root, 'App') })
    expect(r.isError).toBe(false)
    const lines = r.text.split('\n').slice(1)
    expect(lines[0]).toBe('resources\\')
    expect(lines).toContain('Some App.exe  (2.0 KB)')
  })
  it('goes deeper on request', async () => {
    const r = await listDirectory({ path: join(root, 'App'), depth: 3 })
    expect(r.text).toContain('    Main.qml')
  })
  it('explains missing folders', async () => {
    const r = await listDirectory({ path: join(root, 'nope') })
    expect(r).toEqual({ text: expect.stringMatching(/does not exist/), isError: true })
  })
})

describe('links in the listing tools', () => {
  /** Makes a symbolic link; false where Windows does not allow it. */
  const link = (target: string, path: string, type: 'file' | 'dir'): boolean => {
    try {
      symlinkSync(target, path, type)
      return true
    } catch {
      return false
    }
  }

  it('shows a link as one, without opening what it leads to', async (ctx) => {
    const dir = join(root, 'links')
    mkdirSync(dir)
    if (!link(join(root, 'App', 'Some App.exe'), join(dir, 'to-app.exe'), 'file')) return ctx.skip()
    expect((await listDirectory({ path: dir })).text).toContain('to-app.exe  (link)')
    expect((await findFiles({ root: dir, pattern: '*.exe' })).text).toContain('to-app.exe  (link)')
  })

  it('refuses a folder that a link takes to a network share, before contacting it', async (ctx) => {
    const dir = join(root, 'share-links')
    mkdirSync(dir)
    const share = process.platform === 'win32' ? '\\\\rulz-test.invalid\\share' : '//rulz-test.invalid/share'
    if (!link(share, join(dir, 'share'), 'dir')) return ctx.skip()
    const path = join(dir, 'share', 'sub')
    const refused = { isError: true, text: expect.stringContaining('leads to a network or device path') }
    expect(await listDirectory({ path })).toEqual(refused)
    expect(await findFiles({ root: path, pattern: '*' })).toEqual(refused)
    expect(await grepFiles({ path, pattern: 'x' })).toEqual(refused)
    expect(await readFile({ path: join(path, 'a.txt') }, { writeRoot: dir, target: '' })).toEqual(refused)
  })

  it('still lists through a link to a folder on this computer', async () => {
    symlinkSync(join(root, 'App'), join(root, 'App-link'), 'junction')
    expect((await listDirectory({ path: join(root, 'App-link') })).text).toContain('engine.dll')
  })
})

describe('find_files', () => {
  it('finds files by pattern with paths relative to the root', async () => {
    const r = await findFiles({ root, pattern: '*.exe' })
    expect(r.text).toContain(join('App', 'Some App.exe'))
    expect(r.text).not.toContain('engine.dll')
  })
  it('respects depth and limit', async () => {
    expect((await findFiles({ root, pattern: '*.qml', max_depth: 2 })).text).toMatch(/No names matching/)
    expect((await findFiles({ root, pattern: '*', limit: 2 })).text).toMatch(/limit of 2 results/)
  })
})

describe('grep', () => {
  const g = join(root, 'grep')
  mkdirSync(join(g, 'sub'), { recursive: true })
  mkdirSync(join(g, '.git'), { recursive: true })
  writeFileSync(join(g, 'a.js'), 'one\r\nvar Token = 1\r\nthree\r\nfour\r\nfive\r\nsix token here\r\nseven\r\n')
  writeFileSync(join(g, 'sub', 'b.json'), '{"token": 2}\n')
  writeFileSync(join(g, 'sub', 'c.txt'), 'no hit\n')
  writeFileSync(join(g, '.git', 'config'), 'token in git\n')
  writeFileSync(join(g, 'blob.bin'), Buffer.from([116, 111, 107, 101, 110, 0, 1, 2]))
  writeFileSync(join(g, 'min.js'), 'x'.repeat(5000) + 'NEEDLE' + 'y'.repeat(5000))

  it('finds text with file:line, paths relative to the folder, case-insensitive by default', async () => {
    const r = await grepFiles({ pattern: 'token', path: join(g, 'sub') })
    expect(r.isError).toBe(false)
    expect(r.text).toBe(`Under ${join(g, 'sub')}:\nb.json:1: {"token": 2}`)
    const all = await grepFiles({ pattern: 'TOKEN', path: g, glob: '*.js' })
    expect(all.text).toContain('a.js:2: var Token = 1')
    expect(all.text).toContain('a.js:6: six token here')
    expect(all.text).not.toContain('token in git')
  })
  it('honours case_sensitive', async () => {
    const r = await grepFiles({ pattern: 'Token', path: g, glob: 'a.js', case_sensitive: true })
    expect(r.text).toContain('a.js:2:')
    expect(r.text).not.toContain('a.js:6:')
  })
  it('matches regular expressions and rejects invalid ones', async () => {
    const r = await grepFiles({ pattern: '^(three|four)$', path: g, regex: true, glob: '*.js' })
    expect(r.text).toContain('a.js:3: three')
    expect(r.text).toContain('a.js:4: four')
    expect(r.text).not.toContain('a.js:5:')
    const bad = await grepFiles({ pattern: '(', path: g, regex: true })
    expect(bad.isError).toBe(true)
    expect(bad.text).toMatch(/Invalid regular expression/)
    // Without regex the same characters are plain text.
    expect((await grepFiles({ pattern: '(', path: g })).text).toMatch(/^No matches/)
  })
  it('filters file names with glob', async () => {
    const r = await grepFiles({ pattern: 'token', path: g, glob: '*.json' })
    expect(r.text).toContain(join('sub', 'b.json') + ':1:')
    expect(r.text).not.toContain('a.js')
  })
  it('shows context lines and separates groups with --', async () => {
    const r = await grepFiles({ pattern: 'token', path: join(g, 'a.js'), context: 1 })
    expect(r.text.split('\n').slice(1)).toEqual(['a.js-1- one', 'a.js:2: var Token = 1', 'a.js-3- three', '--', 'a.js-5- five', 'a.js:6: six token here', 'a.js-7- seven'])
    // Touching groups are joined, and with no context there is no separator.
    expect((await grepFiles({ pattern: 'token', path: join(g, 'a.js'), context: 2 })).text).not.toContain('--')
    expect((await grepFiles({ pattern: 'token', path: join(g, 'a.js') })).text).not.toContain('--')
  })
  it('skips binary files and says so', async () => {
    const r = await grepFiles({ pattern: 'token', path: g })
    expect(r.text).not.toContain('blob.bin')
    expect(r.text).toMatch(/1 binary file skipped; use rea__search_strings/)
  })
  it('searches a single file, shown by its name', async () => {
    const r = await grepFiles({ pattern: 'seven', path: join(g, 'a.js') })
    expect(r.text).toBe(`Under ${join(g, 'a.js')}:\na.js:7: seven`)
  })
  it('stops at the limit and says so', async () => {
    const r = await grepFiles({ pattern: 'token', path: g, limit: 1 })
    expect(r.text).toMatch(/Stopped early: reached the limit of 1 matching lines/)
    expect(r.text.split('\n').filter((l) => /:\d+: /.test(l))).toHaveLength(1)
  })
  it('reports no matches', async () => {
    expect((await grepFiles({ pattern: 'zzzz', path: g })).text).toContain(`No matches for "zzzz" under ${g}.`)
  })
  it('shows a long minified line shortened around the match', async () => {
    const r = await grepFiles({ pattern: 'needle', path: g, glob: 'min.js' })
    const line = r.text.split('\n')[1]
    expect(line).toContain('NEEDLE')
    expect(line.startsWith('min.js:1:5001: …')).toBe(true)
    expect(line.endsWith('…')).toBe(true)
    expect(line.length).toBeLessThan(330)
  })
  it('finds a match far into a very long line, in plain text and as a regular expression', async () => {
    writeFileSync(join(g, 'big.js'), 'a'.repeat(150_000) + 'FINDME' + 'b'.repeat(50_000))
    for (const opts of [{}, { regex: true }]) {
      const r = await grepFiles({ pattern: 'findme', path: join(g, 'big.js'), ...opts })
      expect(r.text.split('\n')[1].startsWith('big.js:1:150001: …a')).toBe(true)
      expect(r.text).toContain('FINDME')
    }
    // Each match on a long line is its own hit, with its column.
    writeFileSync(join(g, 'two.js'), 'q'.repeat(1000) + 'HIT' + 'q'.repeat(120_000) + 'hit' + 'q'.repeat(10))
    for (const opts of [{}, { regex: true, pattern: 'h[i]t' }]) {
      const r = await grepFiles({ pattern: 'hit', path: join(g, 'two.js'), ...opts })
      const hits = r.text.split('\n').slice(1).filter((l) => /^two\.js:1:/.test(l))
      expect(hits.map((l) => l.split(': ')[0])).toEqual(['two.js:1:1001', 'two.js:1:121004'])
    }
    expect((await grepFiles({ pattern: 'hit', path: join(g, 'two.js'), limit: 1 })).text).toMatch(/limit of 1 matching lines/)
  })
  it('reports the right column after a character whose lower case is longer', async () => {
    writeFileSync(join(g, 'dotted.js'), 'İ'.repeat(400) + 'Needle')
    const r = await grepFiles({ pattern: 'needle', path: join(g, 'dotted.js') })
    expect(r.text.split('\n')[1].startsWith('dotted.js:1:401: ')).toBe(true)
  })
  it('refuses a path that goes through a link, naming the real path, and skips linked files', async () => {
    const real = join(g, 'sub')
    const link = join(g, 'linked')
    symlinkSync(real, link, 'junction')
    const r = await grepFiles({ pattern: 'token', path: join(link, 'b.json') })
    expect(r.isError).toBe(true)
    expect(r.text).toContain(`Search "${join(real, 'b.json')}" instead.`)
    const folder = await grepFiles({ pattern: 'token', path: link })
    expect(folder.isError).toBe(true)
    expect(folder.text).toContain(`Search "${real}" instead.`)
    expect((await grepFiles({ pattern: 'token', path: join(real, 'b.json') })).text).toContain('b.json:1:')
    // The same folder written in other letter case or with a trailing separator is not a link.
    expect((await grepFiles({ pattern: 'token', path: `${real.toUpperCase()}\\` })).isError).toBe(false)
    // A folder walk does not follow the link, so the file is found once, under its real name.
    const walk = await grepFiles({ pattern: 'token', path: g, glob: '*.json' })
    expect(walk.text.split('\n').filter((l) => l.includes('b.json'))).toHaveLength(1)
    try {
      symlinkSync(join(real, 'b.json'), join(g, 'file-link.json'), 'file')
      expect((await grepFiles({ pattern: 'token', path: g, glob: 'file-link*' })).text).toMatch(/^No matches/)
    } catch {
      // Creating a file link needs a privilege on Windows; the folder link above is the one that matters.
    }
  })
  it('does not loop on a regular expression that matches nothing-length', async () => {
    const r = await grepFiles({ pattern: 'x*', path: join(g, 'two.js'), regex: true, limit: 5 })
    expect(r.text.split('\n').filter((l) => /^two\.js:1:/.test(l))).toHaveLength(5)
  })
  it('reads UTF-16 text files instead of calling them binary', async () => {
    writeFileSync(join(g, 'le.txt'), Buffer.concat([Buffer.from([0xff, 0xfe]), Buffer.from('first\r\nsecret value\r\n', 'utf16le')]))
    const be = Buffer.from('first\nsecret be\n', 'utf16le').swap16()
    writeFileSync(join(g, 'be.txt'), Buffer.concat([Buffer.from([0xfe, 0xff]), be]))
    const r = await grepFiles({ pattern: 'secret', path: g, glob: '*.txt' })
    expect(r.text).toContain('le.txt:2: secret value')
    expect(r.text).toContain('be.txt:2: secret be')
    expect(r.text).not.toMatch(/binary file/)
  })
  it('read_file reads the UTF-16 files that grep finds, and still refuses a binary one', async () => {
    const scope = { writeRoot: g, target: '' }
    const text = 'IDS_HELLO "Hello"\r\nsecond line\r\n'
    writeFileSync(join(g, 'le.rc'), Buffer.concat([Buffer.from([0xff, 0xfe]), Buffer.from(text, 'utf16le')]))
    writeFileSync(join(g, 'be.rc'), Buffer.concat([Buffer.from([0xfe, 0xff]), Buffer.from(text, 'utf16le').swap16()]))
    writeFileSync(join(g, 'utf8.rc'), `\uFEFF${text}`)
    for (const name of ['le.rc', 'be.rc', 'utf8.rc']) {
      const path = join(g, name)
      expect(await readFile({ path }, scope)).toEqual({ text: `${path}\n    1  IDS_HELLO "Hello"\n    2  second line\n    3  `, isError: false })
    }
    writeFileSync(join(g, 'bin.rc'), Buffer.from([0x4d, 0x5a, 0, 0, 1]))
    expect((await readFile({ path: join(g, 'bin.rc') }, scope)).text).toMatch(/is a binary file/)
  })
  it('write_file adds to a file in the encoding it has', async () => {
    const scope = { writeRoot: g, target: '' }
    for (const [name, start] of [
      ['add-le.rc', Buffer.concat([Buffer.from([0xff, 0xfe]), Buffer.from('eins\n', 'utf16le')])],
      ['add-be.rc', Buffer.concat([Buffer.from([0xfe, 0xff]), Buffer.from('eins\n', 'utf16le').swap16()])],
      ['add.txt', Buffer.from('eins\n')]
    ] as const) {
      const path = join(g, name)
      writeFileSync(path, start)
      expect((await writeFile({ path, content: 'zwölf\n', append: true }, scope)).isError).toBe(false)
      expect(readFileSync(path).subarray(0, start.length)).toEqual(start)
      expect((await readFile({ path }, scope)).text).toContain('    1  eins\n    2  zwölf\n')
    }
    // A file that is not there yet is made, as before.
    expect((await writeFile({ path: join(g, 'new.txt'), content: 'a', append: true }, scope)).isError).toBe(false)
    expect(readFileSync(join(g, 'new.txt'), 'utf8')).toBe('a')
  })
  it('says it stopped early when a single-file search is stopped', async () => {
    const stop = new AbortController()
    stop.abort()
    const r = await grepFiles({ pattern: 'seven', path: join(g, 'a.js') }, stop.signal)
    expect(r.text).toMatch(/^No matches/)
    expect(r.text).toMatch(/Stopped early: the call was stopped/)
  })
  it('refuses network paths and relative paths, and needs a pattern', async () => {
    expect(await grepFiles({ pattern: 'x', path: '\\\\server\\share' })).toEqual({ text: expect.stringMatching(/Network and device paths/), isError: true })
    expect((await grepFiles({ pattern: 'x', path: 'rel\\dir' })).isError).toBe(true)
    expect((await grepFiles({ pattern: '', path: g })).isError).toBe(true)
    expect((await grepFiles({ pattern: 'x', path: join(root, 'nope') })).text).toMatch(/does not exist/)
  })
})

describe('grep in a worker thread', () => {
  const dir = mkdtempSync(join(tmpdir(), 'rulz-grepw-'))
  afterAll(() => rmSync(dir, { recursive: true, force: true }))
  const stub = (name: string, body: string): string => {
    const p = join(dir, name)
    writeFileSync(p, `import { parentPort, workerData } from 'node:worker_threads'\n${body}\n`)
    return p
  }
  it('returns what the worker sends', async () => {
    const w = stub('ok.mjs', "parentPort.postMessage({ text: 'found ' + workerData.pattern, isError: false })")
    expect(await runGrepInWorker({ pattern: 'x' }, undefined, { workerPath: w })).toEqual({ text: 'found x', isError: false })
  })
  it('ends a worker stuck in a slow regular expression and says why', async () => {
    const w = stub('hang.mjs', 'for (;;) {}')
    const t = Date.now()
    const r = await runGrepInWorker({ pattern: '(a+)+b' }, undefined, { workerPath: w, timeoutMs: 300 })
    expect(r.isError).toBe(true)
    expect(r.text).toMatch(/grep was stopped after \d+ s; a regular expression may be too slow/)
    expect(Date.now() - t).toBeLessThan(5000)
  })
  it('ends the worker when the call is stopped, and reports a crash', async () => {
    const w = stub('hang2.mjs', 'for (;;) {}')
    const stop = new AbortController()
    setTimeout(() => stop.abort(), 100)
    expect(await runGrepInWorker({}, stop.signal, { workerPath: w, timeoutMs: 20_000 })).toEqual({ text: 'The tool call was stopped.', isError: true })
    const bad = stub('bad.mjs', "throw new Error('boom')")
    expect((await runGrepInWorker({}, undefined, { workerPath: bad })).text).toMatch(/grep failed: boom/)
  })
  it('reports a worker that ends without an answer', async () => {
    const w = stub('empty.mjs', '')
    expect((await runGrepInWorker({}, undefined, { workerPath: w })).text).toMatch(/stopped unexpectedly/)
  })
})

describe('built-in server in the MCP manager', () => {
  it('is always listed and callable', async () => {
    const mgr = new McpManager(join(root, 'mcp.json'), () => undefined)
    await mgr.init()
    expect(mgr.status()[0]).toMatchObject({ name: 'rulz', transport: 'builtin', state: 'connected' })
    expect(mgr.availableTools(new Set()).map((t) => t.qualifiedName)).toEqual(['rulz__list_directory', 'rulz__find_files', 'rulz__grep', 'rulz__write_file', 'rulz__read_file', 'rulz__read_pdf', 'rulz__load_skill', 'rulz__web_search', 'rulz__fetch_url', 'rulz__run_python', 'rulz__rank_functions'])
    const r = await mgr.callTool({ name: 'rulz__find_files', arguments: JSON.stringify({ root, pattern: 'main' }) })
    expect(r.text).toContain('Main.qml')
    expect(mgr.availableTools(new Set(['rulz__find_files'])).map((t) => t.name)).toEqual(['list_directory', 'grep', 'write_file', 'read_file', 'read_pdf', 'load_skill', 'web_search', 'fetch_url', 'run_python', 'rank_functions'])
  })
})
