// The speed audit of 2026-12-28 (phone access, file search, desktop apps, practice runs, PDFs, the quiet moment for
// packing restore points): each change does less work and gives what it gave before.
import { mkdirSync, mkdtempSync, promises as fs, readFileSync, rmSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, dirname, join } from 'node:path'
import { afterAll, afterEach, describe, expect, it, vi } from 'vitest'
import { WebSocket } from 'ws'
import { deletePath, findFiles, searchText } from '../src/main/agent/fileTools'
import { RunStore } from '../src/main/agent/runStore'
import { ProjectSession } from '../src/main/agent/session'
import type { PdfReader } from '../src/main/pdf/reader'
import { PdfTextCache, MAX_KEPT_CHARS } from '../src/main/pdf/textCache'
import { readPdfTool } from '../src/main/pdf/tool'
import { findDesktopApp } from '../src/main/project/desktopApp'
import type { Snapshotter } from '../src/main/project/snapshots'
import { emptyProject } from '../src/main/project/store'
import { REMOTE_PATH, RemoteServer, type RemoteHost } from '../src/main/remote/server'
import { DEFAULT_SETTINGS, REMOTE_PROTOCOL } from '../src/shared/defaults'
import type { EventChannel } from '../src/shared/ipc'
import { buildPdf, InProcessPdfReader } from './helpers/pdfBuilder'

const base = mkdtempSync(join(tmpdir(), 'rulz-optim-'))
afterAll(() => rmSync(base, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }))
afterEach(() => {
  vi.useRealTimers()
  vi.restoreAllMocks()
})
let n = 0
const folder = (files: Record<string, string | Buffer> = {}): string => {
  const root = join(base, `p${++n}`)
  mkdirSync(root)
  for (const [rel, content] of Object.entries(files)) {
    mkdirSync(dirname(join(root, rel)), { recursive: true })
    writeFileSync(join(root, rel), content)
  }
  return root
}

describe('streamed text on its way to the phone', () => {
  type Msg = { t: string; id?: string; channel?: string; value?: unknown; payload?: Record<string, unknown> }
  const P = 'C:\\p'
  const delta = (text: string, itemId = 'a'): unknown => ({ type: 'delta', projectPath: P, itemId, text })
  const thought = (text: string): unknown => ({ type: 'reasoning', projectPath: P, itemId: 'a', text })
  const output = (chunk: string, stepId = 's'): unknown => ({ type: 'output', projectPath: P, stepId, chunk })
  const servers: RemoteServer[] = []
  afterEach(async () => {
    for (const s of servers.splice(0)) await s.close()
  })

  async function start(invoke: RemoteHost['invoke'] = async () => null) {
    let listener: (c: EventChannel, p: unknown) => void = () => undefined
    const server = new RemoteServer({ version: '1', name: 'pc', subscribe: (l) => ((listener = l), () => undefined), invoke }, () => undefined)
    servers.push(server)
    await server.listen(['127.0.0.1'], 0, 'tok')
    const phone = async (): Promise<{ got: Msg[]; ask: (channel: string) => Promise<void>; ws: WebSocket }> => {
      const ws = new WebSocket(`ws://127.0.0.1:${server.port}${REMOTE_PATH}`)
      const got: Msg[] = []
      let heard = (): void => undefined
      ws.on('message', (d) => {
        got.push(JSON.parse(d.toString()) as Msg)
        heard()
      })
      const until = (test: () => boolean): Promise<void> =>
        new Promise((resolve) => {
          heard = () => (test() ? resolve() : undefined)
          heard()
        })
      await new Promise((r, j) => ws.once('open', r).once('error', j))
      ws.send(JSON.stringify({ t: 'hello', token: 'tok', device: 'x', protocol: REMOTE_PROTOCOL }))
      await until(() => got.some((m) => m.t === 'welcome'))
      let asked = 0
      const ask = async (channel: string): Promise<void> => {
        const id = String(++asked)
        ws.send(JSON.stringify({ t: 'invoke', id, channel, args: [] }))
        await until(() => got.some((m) => m.t === 'result' && m.id === id))
      }
      return { got, ask, ws }
    }
    return { server, phone, emit: (p: unknown, channel: EventChannel = 'agent:event') => listener(channel, p) }
  }
  const events = (got: Msg[]): unknown[] => got.filter((m) => m.t === 'event').map((m) => m.payload)

  it('goes out as one message per thing it belongs to, with the same text', async () => {
    const s = await start()
    const p = await s.phone()
    const words = Array.from({ length: 180 }, (_, i) => `word${i} `)
    for (const w of words) {
      s.emit(thought(w))
      s.emit(delta(w.toUpperCase()))
      s.emit(delta(w, 'b'))
      s.emit(output(w))
      s.emit({ type: 'output', projectPath: P, chunk: `${w}!` }, 'run:event')
    }
    await p.ask('projects:recent')
    expect(events(p.got)).toEqual([
      thought(words.join('')),
      delta(words.join('').toUpperCase()),
      delta(words.join(''), 'b'),
      output(words.join('')),
      { type: 'output', projectPath: P, chunk: words.map((w) => `${w}!`).join('') }
    ])
    expect(p.got.filter((m) => m.t === 'event').map((m) => m.channel)).toEqual([...Array<string>(4).fill('agent:event'), 'run:event'])
  })

  it('goes out by itself when nothing else comes, and a lot of it does not wait', async () => {
    const s = await start()
    const p = await s.phone()
    s.emit(delta('last words'))
    await vi.waitFor(() => expect(events(p.got)).toEqual([delta('last words')]), 10_000)
    const big = 'x'.repeat(70_000)
    s.emit(output(big))
    s.emit(output('after'))
    await p.ask('projects:recent')
    expect(events(p.got).slice(1)).toEqual([output(big), output('after')])
  })

  it('always comes before whatever is sent after it, and is not changed for the others that hear it', async () => {
    const s = await start()
    const p = await s.phone()
    const first = delta('one ')
    s.emit(first)
    s.emit(delta('two'))
    const item = { type: 'item', projectPath: P, item: { id: 'a', kind: 'assistant', text: 'one two', taskId: 't' } }
    s.emit(item)
    s.emit(output('running'))
    s.emit({ type: 'task-end', projectPath: P, task: { id: 't' } })
    s.emit(delta('three'))
    s.emit('working', 'model:activity')
    s.emit(delta('four'))
    // Not for the phone, so it does not send what waits either.
    s.emit({}, 'settings:changed')
    s.emit(delta(' five'))
    await p.ask('projects:recent')
    expect(events(p.got)).toEqual([delta('one two'), item, output('running'), { type: 'task-end', projectPath: P, task: { id: 't' } }, delta('three'), 'working', delta('four five')])
    expect(first).toEqual(delta('one '))
  })

  it('is never sent after an answer that already holds it, nor to a phone that came later', async () => {
    const timeline = [{ id: 'a', text: '' }]
    let emit: (p: unknown) => void = () => undefined
    const write = (text: string): void => {
      timeline[0].text += text
      emit(delta(text))
    }
    const s = await start(async () => {
      write('before ')
      await new Promise((r) => setImmediate(r))
      write('during ')
      return { timeline }
    })
    emit = s.emit
    const early = await s.phone()
    write('start ')
    const late = await s.phone()
    await late.ask('projects:current')
    write('end')
    await early.ask('projects:current')
    // What a phone shows: the text of an answer in place of what it had, and the pieces after it added.
    const shown = (got: Msg[]): string =>
      got.reduce((text, m) => {
        if (m.t === 'result') return (m.value as { timeline: { text: string }[] }).timeline[0].text
        return m.t === 'event' ? text + String(m.payload!.text) : text
      }, '')
    expect(shown(early.got)).toBe(timeline[0].text)
    await late.ask('projects:recent')
    expect(shown(late.got)).toBe(timeline[0].text)
    // The late phone never got the text from before it came as an event of its own.
    expect(events(late.got)[0]).toEqual(delta('before during '))
  })
})

describe('the file search', () => {
  const zeros = (size: number, every: number, from = 0): Buffer => {
    const b = Buffer.alloc(size, 0x41)
    for (let i = from; i < size; i += every) b[i] = 0
    return b
  }

  it('knows a big binary file from its start, without reading the rest', async () => {
    const root = folder({ 'a.txt': 'the needle', 'b.png': zeros(400_000, 7), 'small.png': zeros(20_000, 7), 'long.txt': `${'line\n'.repeat(30_000)}needle` })
    const read = vi.spyOn(fs, 'readFile')
    const out = await searchText(root, { query: 'needle' })
    const whole = read.mock.calls.map(([p]) => basename(String(p))).sort()
    expect(whole).toEqual(['a.txt', 'long.txt', 'small.png'])
    expect(out.text).toBe('a.txt:1: the needle\nlong.txt:30001: needle')
    expect((await searchText(root, { query: 'nowhere' })).text).toContain('2 not text')
  })

  it('still finds text in big UTF-16 files, also without a mark and with a start that is not English', async () => {
    const text = `${'Привет, мир. '.repeat(700)}${'plain English text\r\n'.repeat(9000)}the Needle`
    const utf16 = Buffer.from(text, 'utf16le')
    const english = `${'plain English text\r\n'.repeat(3000)}the Needle`
    const root = folder({
      'marked.txt': Buffer.concat([Buffer.from([0xff, 0xfe]), utf16]),
      'marked-be.txt': Buffer.concat([Buffer.from([0xfe, 0xff]), Buffer.from(utf16).swap16()]),
      'le.txt': Buffer.from(english, 'utf16le'),
      'be.txt': Buffer.from(english, 'utf16le').swap16(),
      // 95 % English: UTF-16 by the look of the whole file, though its start has few zeros.
      'mixed.txt': Buffer.from(`${'Привет'.repeat(600)}${'plain English text\r\n'.repeat(8000)}the Needle`, 'utf16le')
    })
    const out = await searchText(root, { query: 'needle' })
    expect(out.text.split('\n').map((l) => l.split(':')[0])).toEqual(['be.txt', 'le.txt', 'marked-be.txt', 'marked.txt', 'mixed.txt'])
  })

  it('does not walk into build folders that restore points leave out, and says so', async () => {
    const root = folder({
      'Cargo.toml': '[package]',
      'src/main.rs': 'needle',
      'target/debug/build.rs': 'needle',
      'app/pom.xml': '<project/>',
      'app/target/gen.java': 'needle',
      '.gradle/cache.txt': 'needle',
      'web/.svelte-kit/out.js': 'needle',
      'web/.angular/out.js': 'needle'
    })
    expect((await searchText(root, { query: 'needle' })).text).toBe('src/main.rs:1: needle')
    expect((await searchText(root, { query: 'needle', path: 'target' })).text).toBe('target/debug/build.rs:1: needle')
    expect((await searchText(root, { query: 'nowhere' })).text).toContain('5 generated folders such as node_modules, .git or target')
    expect((await findFiles(root, { pattern: 'build.rs' })).text).toMatch(/^No files or folders .*\n\(Not searched: 5 generated folders such as node_modules, \.git or target\.\)$/)
    expect((await findFiles(root, { pattern: 'build.rs', path: 'target' })).text).toBe('target/debug/build.rs')
    expect((await findFiles(root, { pattern: 'target' })).text).toBe('target/\napp/target/')
  })

  it("still looks into the project's own folder called target, and into every folder before a delete", async () => {
    const root = folder({ 'package.json': '{}', 'target/aim.js': 'needle' })
    expect((await searchText(root, { query: 'needle' })).text).toBe('target/aim.js:1: needle')
    const rust = folder({ 'lib/Cargo.toml': '', 'lib/target/dep/.git/HEAD': 'ref' })
    const trashed: string[] = []
    const out = await deletePath(rust, { path: 'lib' }, async (p) => void trashed.push(p))
    expect(out.text).toContain('holds a git repository of its own in lib/target/dep/')
    expect(trashed).toEqual([])
  })
})

describe('whether the project is a desktop app that can be tried out', () => {
  const program = process.platform === 'win32' ? 'electron.exe' : process.platform === 'darwin' ? 'Electron.app/Contents/MacOS/Electron' : 'electron'
  const app = (pkg: object, files: Record<string, string> = {}): string =>
    folder({ 'package.json': JSON.stringify(pkg), [`node_modules/electron/dist/${program}`]: 'x', 'src/code.js': 'app.requestSingleInstanceLock()', ...files })
  /** Which source files were opened for the answer. */
  const opened = async (root: string): Promise<{ answer: Awaited<ReturnType<typeof findDesktopApp>>; files: string[] }> => {
    const read = vi.spyOn(fs, 'readFile')
    const answer = await findDesktopApp(root)
    const files = read.mock.calls.map(([p]) => basename(String(p))).filter((f) => f !== 'package.json')
    read.mockRestore()
    return { answer, files }
  }

  it('reads the code only when the answer is yes', async () => {
    const forge = await opened(app({ main: '.vite/build/main.js', devDependencies: { electron: '44', '@electron-forge/cli': '7' } }))
    expect(forge.answer).toMatchObject({ ok: false, why: expect.stringContaining('Electron Forge') })
    expect(forge.files).toEqual([])
    const missing = await opened(app({ main: 'main.js', devDependencies: { electron: '44' } }))
    expect(missing.answer).toMatchObject({ ok: false, why: expect.stringContaining("isn't there") })
    expect(missing.files).toEqual([])
    const ready = await opened(app({ main: 'main.js', devDependencies: { electron: '44' } }, { 'main.js': 'app.setPath("userData", "x")' }))
    expect(ready.answer).toMatchObject({ ok: true, target: { onlyOneCopy: true, movesData: true } })
    expect(ready.files.sort()).toEqual(['code.js', 'main.js'])
  })
})

describe('the saved practice runs', () => {
  interface Run {
    id: string
    createdAt: number
    step: number
  }
  class Runs extends RunStore<Run> {
    protected parse(raw: unknown): Run[] {
      return Array.isArray(raw) ? (raw as Run[]) : []
    }
    protected content(): unknown {
      return this.runs
    }
  }

  it('are written once for changes that come while the disk is busy, and end up complete', async () => {
    const file = join(folder(), 'runs.json')
    const store = new Runs(file, 200)
    await store.load()
    const written = vi.spyOn(fs, 'rename')
    const saves: Promise<void>[] = []
    for (let step = 1; step <= 20; step++) {
      const save = store.put({ id: 'r', createdAt: 1, step })
      // On disk when its promise ends, whichever write did it.
      saves.push(save.then(() => expect((JSON.parse(readFileSync(file, 'utf8')) as Run[])[0].step).toBeGreaterThanOrEqual(step)))
      await Promise.resolve()
      await Promise.resolve()
    }
    await Promise.all(saves)
    await store.flush()
    expect(written.mock.calls.length).toBeLessThan(4)
    const text = readFileSync(file, 'utf8')
    expect(JSON.parse(text)).toEqual([{ id: 'r', createdAt: 1, step: 20 }])
    expect(text).not.toContain('\n')
    // Another app start reads it as before.
    const again = new Runs(file, 200)
    await again.load()
    expect(again.get('r')?.step).toBe(20)
  })

  it('are written again after a write that failed', async () => {
    const file = join(folder(), 'runs.json')
    const store = new Runs(file, 200)
    await store.load()
    vi.spyOn(fs, 'open').mockRejectedValueOnce(new Error('disk full'))
    await expect(store.put({ id: 'r', createdAt: 1, step: 1 })).rejects.toThrow('disk full')
    await store.put({ id: 'r', createdAt: 1, step: 2 })
    expect(JSON.parse(readFileSync(file, 'utf8'))).toEqual([{ id: 'r', createdAt: 1, step: 2 }])
  })
})

describe('looking into the same PDF again', () => {
  const pages = [['Alpha one', 'zebra'], ['Beta two'], ['Gamma zebra three'], ['Delta four']]
  const calls: [string, Record<string, unknown>][] = [
    ['search', { query: 'zebra' }],
    ['another search', { query: 'BETA two' }],
    ['a search in some pages', { query: 'zebra', pages: '2-3' }],
    ['a search without a match', { query: 'nothing' }],
    ['a page', { pages: '3' }],
    ['all pages', {}],
    ['a page that is not there', { pages: '9' }],
    ['no page range', { pages: 'x' }],
    ['a long page from its middle', { pages: '1', offset: 4 }]
  ]

  it('gives the same answers without reading the file again', async () => {
    const path = join(folder({ 'doc.pdf': buildPdf(pages) }), 'doc.pdf')
    const reader = new InProcessPdfReader()
    const texts = new PdfTextCache()
    for (const [what, args] of calls) {
      const fresh = await readPdfTool(path, args, new InProcessPdfReader())
      expect(await readPdfTool(path, args, reader, undefined, texts), what).toEqual(fresh)
    }
    expect(reader.calls).toBe(1)
  })

  it('reads only what it has not read yet, and a changed file anew', async () => {
    const path = join(folder({ 'doc.pdf': buildPdf(pages) }), 'doc.pdf')
    const reader = new InProcessPdfReader()
    const texts = new PdfTextCache()
    const ask = (args: Record<string, unknown>, signal?: AbortSignal) => readPdfTool(path, args, reader, signal, texts)
    await ask({ pages: '1-2' })
    await ask({ pages: '2' })
    expect(reader.calls).toBe(1)
    await ask({ query: 'zebra' })
    expect(reader.calls).toBe(2)
    // The same size, another content and time.
    writeFileSync(path, buildPdf(pages.map((p) => p.map((l) => l.replaceAll('zebra', 'horse')))))
    utimesSync(path, new Date(), new Date(Date.now() + 5000))
    expect((await ask({ query: 'horse' })).text).toContain('2 matches')
    expect((await ask({ query: 'zebra' })).text).toContain('No matches')
    expect(reader.calls).toBe(3)
    texts.clear()
    await ask({ query: 'horse' })
    expect(reader.calls).toBe(4)
    rmSync(path)
    expect(await ask({ query: 'horse' })).toMatchObject({ isError: true, text: expect.stringContaining('does not exist') })
  })

  it('keeps two files at most, and never more text than its limit', async () => {
    const reader = new InProcessPdfReader()
    const texts = new PdfTextCache()
    const root = folder({ 'a.pdf': buildPdf([['a']]), 'b.pdf': buildPdf([['b']]), 'c.pdf': buildPdf([['c']]) })
    const read = (name: string) => readPdfTool(join(root, name), {}, reader, undefined, texts)
    for (const name of ['a.pdf', 'b.pdf', 'a.pdf', 'c.pdf', 'a.pdf']) await read(name)
    expect(reader.calls).toBe(3)
    await read('b.pdf')
    expect(reader.calls).toBe(4)

    const page = 'x'.repeat(MAX_KEPT_CHARS / 2)
    const big = new PdfTextCache()
    big.keep('one', { pageCount: 3, title: '', pages: [{ page: 1, text: page }] })
    expect(big.answer('one', { type: 'pages', pages: '1', maxChars: 1 })?.pages).toHaveLength(1)
    big.keep('two', { pageCount: 3, title: '', pages: [{ page: 1, text: `${page}x` }] })
    expect(big.answer('one', { type: 'pages', pages: '1', maxChars: 1 })).toBeNull()
    big.keep('two', { pageCount: 3, title: '', pages: [{ page: 2, text: page }] })
    expect(big.answer('two', { type: 'pages', pages: '1', maxChars: 1 })).toBeNull()
  })

  it('gets the pages of a search only when they fit, and still answers when they do not', async () => {
    const reader = new InProcessPdfReader()
    const job = (keepChars?: number) => reader.run(buildPdf(pages), { type: 'search', pages: null, query: 'zebra', keepChars })
    expect((await job(1000)).pages?.map((p) => p.page)).toEqual([1, 2, 3, 4])
    for (const r of [await job(20), await job()]) {
      expect(r).not.toHaveProperty('pages')
      expect(r.hits?.map((h) => h.page)).toEqual([1, 3])
    }
  })

  it('is stopped like any other read', async () => {
    const path = join(folder({ 'doc.pdf': buildPdf(pages) }), 'doc.pdf')
    const texts = new PdfTextCache()
    await readPdfTool(path, { query: 'zebra' }, new InProcessPdfReader(), undefined, texts)
    const stopping: PdfReader = { run: () => Promise.reject(new Error('stopped')) }
    expect(await readPdfTool(path, { query: 'zebra' }, stopping, AbortSignal.abort(), texts)).toEqual({ text: 'The tool call was stopped.', isError: true })
  })
})

describe('the quiet moment for packing the restore points', () => {
  const make = (): { session: ProjectSession; did: string[]; snap: Snapshotter } => {
    const did: string[] = []
    const snap = {
      kind: 'git',
      pack: async () => void did.push('pack'),
      stopPacking: async () => void did.push('stop')
    } as unknown as Snapshotter
    const root = folder()
    const session = new ProjectSession(emptyProject(root), {
      settings: () => DEFAULT_SETTINGS,
      store: { save: async () => void did.push('save') },
      emit: () => undefined,
      snapshotter: async () => snap
    } as never)
    return { session, did, snap }
  }

  it('comes a minute after the last task, never during one, and closing the project ends it', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    const { session, did } = make()
    session.packLater()
    await vi.advanceTimersByTimeAsync(50_000)
    // Asked again (another task ended): the wait starts anew.
    session.packLater()
    await vi.advanceTimersByTimeAsync(50_000)
    expect(did).toEqual([])
    await vi.advanceTimersByTimeAsync(10_000)
    expect(did).toEqual(['pack'])

    session.packLater()
    ;(session as unknown as { running: boolean }).running = true
    await vi.advanceTimersByTimeAsync(200_000)
    expect(did).toEqual(['pack'])
    ;(session as unknown as { running: boolean }).running = false

    // During an undo it waits for another minute.
    session.packLater()
    ;(session as unknown as { busy: string | null }).busy = 'the undo'
    await vi.advanceTimersByTimeAsync(60_000)
    expect(did).toEqual(['pack'])
    ;(session as unknown as { busy: string | null }).busy = null
    await vi.advanceTimersByTimeAsync(60_000)
    expect(did).toEqual(['pack', 'pack'])

    session.packLater()
    await session.close()
    session.packLater()
    await vi.advanceTimersByTimeAsync(200_000)
    expect(did).toEqual(['pack', 'pack', 'stop', 'save'])
  })

  it('does not keep the project from being saved when it is closed and the packing does not end', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    const { session, did, snap } = make()
    session.packLater()
    await vi.advanceTimersByTimeAsync(60_000)
    let ended = (): void => undefined
    snap.stopPacking = () => new Promise((resolve) => (ended = resolve))
    const closed = session.close().then(() => did.push('closed'))
    // Quitting waits only a few seconds for all of it.
    await vi.advanceTimersByTimeAsync(0)
    expect(did).toEqual(['pack', 'save'])
    ended()
    await closed
    expect(did).toEqual(['pack', 'save', 'closed'])
  })
})
