// Optimization audit of 2026-12-28, main process and shared code: work that is done once instead of again and again.
import { spawn, type ChildProcess, type SpawnOptions } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { mkdirSync, mkdtempSync, promises as fs, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { PassThrough } from 'node:stream'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { WebSocket } from 'ws'
import { actsCanonHash } from '@shared/guidedPlan'
import { guidedTextHash, sceneFolderPath } from '@shared/guidedScene'
import { findingKey } from '@shared/novelChecks'
import { hashText } from '@shared/novelRun'
import * as novelText from '@shared/novelText'
import { PHONE_PATH, PHONE_PROTOCOL } from '@shared/phone'
import type { Conversation } from '@shared/types'
import { guidedWorkOf } from '../src/main/guided/store'
import { PhoneServer } from '../src/main/phone/server'
import { runPythonTool, SpareSandbox, SPARE_IDLE_MS, type PythonDeps, type PythonSandboxPaths } from '../src/main/python/sandbox'
import type { Embedder } from '../src/main/rag/embedder'
import { RagService } from '../src/main/rag/service'
import { JobEvents, type JobEventRec } from '../src/main/writing/jobEvents'

// No Recycle Bin in tests: the file is deleted instead.
vi.mock('electron', () => ({ shell: { trashItem: async (path: string) => (await import('node:fs')).rmSync(path) } }))
const { ConversationStore } = await import('../src/main/chat/conversations')

const app = join(__dirname, '..')

let root: string
/** The index of the chats is written a second after a save: not here, the folder is gone by then. */
const openChats = () => Object.assign(new ConversationStore(join(root, 'conversations')), { saveIndexSoon: () => undefined }) as InstanceType<typeof ConversationStore>
beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'rulz-optim-'))
})
afterEach(() => {
  vi.useRealTimers()
  vi.restoreAllMocks()
  rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 })
})

describe('run_python keeps the next process ready', () => {
  const paths: PythonSandboxPaths = {
    execPath: process.execPath,
    runner: join(app, 'resources', 'python-sandbox', 'runner.cjs'),
    pyodideDir: join(app, 'node_modules', 'pyodide')
  }

  /**
   * A sandbox process that answers with the code it got; `dead` ones end without a word, as a killed process does. The
   * code 'quit' ends the process after it was taken in, as sys.exit() does.
   */
  class FakeChild extends EventEmitter {
    exitCode: number | null = null
    signalCode: string | null = null
    stdin = new PassThrough()
    stdout = new PassThrough()
    stderr = new PassThrough()
    constructor(public dead = false) {
      super()
      let text = ''
      this.stdin.on('data', (c) => (text += c))
      this.stdin.on('end', () => {
        if (this.exitCode !== null || this.signalCode !== null) return
        if (!this.dead) {
          const { code } = JSON.parse(text) as { code: string }
          this.stdout.write('\n')
          if (code !== 'quit') this.stdout.write(`${JSON.stringify({ ok: true, sandbox: true, stdout: code, stderr: '', result: null })}\n`)
        }
        this.end(0, null)
      })
    }
    end(code: number | null, signal: string | null): void {
      if (this.exitCode !== null || this.signalCode !== null) return
      this.exitCode = code
      this.signalCode = signal
      this.emit('exit', code, signal)
      this.stdout.end()
      this.stderr.end()
      this.stdout.on('end', () => this.emit('close', code, signal))
      this.stdout.resume()
    }
    kill(): boolean {
      this.end(null, 'SIGKILL')
      return true
    }
  }

  const setup = (enabled = { value: true }) => {
    const started: FakeChild[] = []
    let dead = false
    const fake = (): ChildProcess => {
      const c = new FakeChild(dead)
      started.push(c)
      return c as unknown as ChildProcess
    }
    let where = paths
    const spare = new SpareSandbox(fake)
    const deps: PythonDeps = { paths: () => where, settings: () => ({ enabled: enabled.value, timeoutSeconds: 30 }), spawn: fake, spare }
    return {
      started,
      spare,
      call: (code: string, signal?: AbortSignal) => runPythonTool('run_python', { code }, deps, signal)!,
      alive: () => started.filter((c) => c.exitCode === null && c.signalCode === null),
      moveTo: (p: PythonSandboxPaths) => (where = p),
      failFromNowOn: () => (dead = true)
    }
  }

  it('starts nothing before the first call, and gives each later call the process that waits', async () => {
    const s = setup()
    expect(s.started).toHaveLength(0)
    expect(await s.call('one')).toEqual({ text: 'one', isError: false })
    // The call's own process, and the next one.
    expect(s.started).toHaveLength(2)
    const waiting = s.alive()
    expect(waiting).toEqual([s.started[1]])
    const second = s.call('two')
    // No process is started while the model waits.
    expect(s.started).toHaveLength(2)
    expect(await second).toEqual({ text: 'two', isError: false })
    // The waiting process ran the code and is gone; each process runs one piece of code.
    expect(waiting[0]!.exitCode).toBe(0)
    expect(s.started).toHaveLength(3)
    expect(s.alive()).toHaveLength(1)
    s.spare.dispose()
  })

  it('gives two calls at once a process each and keeps one ready, not two', async () => {
    const s = setup()
    await s.call('one')
    expect(await Promise.all([s.call('a'), s.call('b')])).toEqual([{ text: 'a', isError: false }, { text: 'b', isError: false }])
    expect(s.started).toHaveLength(4)
    expect(s.alive()).toHaveLength(1)
    s.spare.dispose()
  })

  it('ends the waiting process after five minutes without a call', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    const s = setup()
    await s.call('one')
    vi.advanceTimersByTime(SPARE_IDLE_MS - 1)
    expect(s.alive()).toHaveLength(1)
    await s.call('two')
    vi.advanceTimersByTime(SPARE_IDLE_MS - 1)
    expect(s.alive()).toHaveLength(1)
    vi.advanceTimersByTime(1)
    expect(s.alive()).toHaveLength(0)
    // The next call starts its own process again.
    expect(await s.call('three')).toEqual({ text: 'three', isError: false })
    s.spare.dispose()
  })

  it('ends it when the tool is switched off and on quit, and starts none after quit', async () => {
    const enabled = { value: true }
    const s = setup(enabled)
    await s.call('one')
    s.spare.stop()
    expect(s.alive()).toHaveLength(0)
    // Switched off while a call runs: no process is prepared after it.
    const last = s.call('two')
    enabled.value = false
    await last
    expect(s.alive()).toHaveLength(0)
    enabled.value = true
    const atQuit = s.call('three')
    s.spare.dispose()
    await atQuit
    expect(s.alive()).toHaveLength(0)
    // The app's own wiring: Settings and quit.
    const index = readFileSync(join(app, 'src/main/index.ts'), 'utf8')
    expect(index).toContain('if (!next.python.enabled) pythonSpare.stop()')
    expect(index.slice(index.lastIndexOf("app.on('before-quit'"))).toContain('pythonSpare.dispose()')
  })

  it('does not use a process that died or belongs to other paths', async () => {
    const s = setup()
    await s.call('one')
    s.alive()[0]!.kill()
    expect(await s.call('two')).toEqual({ text: 'two', isError: false })
    const old = s.alive()[0]!
    s.moveTo({ ...paths, runner: join(app, 'elsewhere', 'runner.cjs') })
    expect(await s.call('three')).toEqual({ text: 'three', isError: false })
    expect(old.signalCode).toBe('SIGKILL')
    // One that ends without an answer: the call runs in a new process.
    const unnoticed = s.alive()[0]!
    unnoticed.dead = true
    expect(await s.call('four')).toEqual({ text: 'four', isError: false })
    expect(s.alive()).toHaveLength(1)
    s.spare.dispose()
  })

  it('does not run code a second time that ends its process itself, and prepares the next one', async () => {
    const s = setup()
    await s.call('one')
    expect((await s.call('quit')).text).toContain('ended without an answer')
    expect(s.started).toHaveLength(3)
    expect(s.alive()).toHaveLength(1)
    s.spare.dispose()
  })

  it('prepares no process when the sandbox does not work here or the call was stopped', async () => {
    const s = setup()
    s.failFromNowOn()
    expect(await s.call('one')).toMatchObject({ isError: true })
    expect(s.started).toHaveLength(1)
    const stopped = setup()
    const abort = new AbortController()
    const running = stopped.call('one', abort.signal)
    abort.abort()
    expect((await running).text).toContain('The run was stopped.')
    expect(stopped.started).toHaveLength(1)
  })

  it('with the real sandbox: the waiting process has loaded Python, is locked down and shares nothing', async () => {
    const real: ChildProcess[] = []
    const counted = (cmd: string, args: string[], opts: SpawnOptions): ChildProcess => {
      const c = spawn(cmd, args, opts)
      real.push(c)
      return c
    }
    const spare = new SpareSandbox(counted)
    const deps: PythonDeps = { paths: () => paths, settings: () => ({ enabled: true, timeoutSeconds: 60 }), spawn: counted, spare }
    const call = (code: string) => runPythonTool('run_python', { code, timeout_seconds: 60 }, deps)!
    try {
      expect(await call('open("/tmp/x.txt", "w").write("hi")\nkept = 1\nopen("/tmp/x.txt").read()')).toEqual({ text: '[last value] hi', isError: false })
      expect(real).toHaveLength(2)
      const second = call('import os\nfrom pyodide.code import run_js\nprint(os.path.exists("/tmp/x.txt"), "kept" in globals(), run_js("typeof require + typeof fetch"))')
      expect(real).toHaveLength(2)
      expect(await second).toEqual({ text: 'False False undefinedundefined', isError: false })
      const escape = await call('from pyodide.code import run_js\nrun_js(\'process.getBuiltinModule("fs")\')')
      expect(escape.isError).toBe(true)
      expect(escape.text).toContain('Not available in the sandbox')
      expect(new Set(real.map((c) => c.pid)).size).toBe(4)
      // Code that ends its process: it ran, so it is not run again, and the next process is prepared.
      expect((await call('from pyodide.code import run_js\nrun_js("process.exit(0)")')).text).toContain('ended without an answer')
      expect(real).toHaveLength(5)
      expect(real.filter((c) => c.exitCode === null && c.signalCode === null)).toHaveLength(1)
    } finally {
      spare.dispose()
    }
    // Every process is gone, the waiting one too.
    await Promise.all(real.map((c) => (c.exitCode !== null || c.signalCode !== null ? undefined : new Promise((r) => c.once('exit', r)))))
  }, 90_000)

  it('the waiting process ends by itself, without a word, when the app is gone', async () => {
    const c = spawn(paths.execPath, ['--permission', `--allow-fs-read=${join(paths.runner, '..')}`, `--allow-fs-read=${paths.pyodideDir}`, paths.runner, paths.pyodideDir], { stdio: ['pipe', 'pipe', 'pipe'] })
    let out = ''
    c.stdout.on('data', (d) => (out += d))
    const code = await new Promise((resolve) => {
      c.on('close', resolve)
      c.stdin.end()
    })
    expect({ code, out }).toEqual({ code: 0, out: '' })
  }, 90_000)
})

describe('the RE sessions of the chats', () => {
  const chat = (id: string, outcome: string | null, over: Partial<Conversation> = {}): Conversation =>
    ({
      id,
      title: `Chat ${id}`,
      folder: null,
      pinned: false,
      createdAt: 1,
      updatedAt: Number(id.slice(1)),
      modelId: 'm',
      messages: [{ id: 'm1', role: 'user', content: 'hello' }],
      ...(outcome ? { re: { target: `C:/${id}.exe`, goal: 'g', collect: true, outcome } } : {}),
      ...over
    }) as unknown as Conversation
  /** The chat files read while `fn` runs. */
  const reads = async <T>(fn: () => Promise<T>): Promise<{ files: string[]; value: T }> => {
    const spy = vi.spyOn(fs, 'readFile')
    try {
      const value = await fn()
      return { files: spy.mock.calls.map((c) => String(c[0])).filter((p) => /c\d+\.json$/.test(p)).map((p) => p.slice(-7, -5)), value }
    } finally {
      spy.mockRestore()
    }
  }
  const asked = async (s: InstanceType<typeof ConversationStore>) => s.reChats((await s.list()).filter((x) => x.reOutcome))

  it('are read from the files once, and again only for a chat that changed', async () => {
    const store = openChats()
    for (const [id, outcome] of [['c1', 'solved'], ['c2', null], ['c3', 'failed'], ['c4', 'solved']] as const) await store.save(chat(id, outcome))
    const first = await reads(() => asked(store))
    expect(first.files.sort()).toEqual(['c1', 'c3', 'c4'])
    // Newest first, as the list is, with what the overview needs of each chat.
    expect(first.value.map((c) => c.id)).toEqual(['c4', 'c3', 'c1'])
    expect(first.value[1]).toEqual({ id: 'c3', title: 'Chat c3', updatedAt: 3, modelId: 'm', re: { target: 'C:/c3.exe', goal: 'g', collect: true, outcome: 'failed' } })
    const again = await reads(() => asked(store))
    expect(again.files).toEqual([])
    expect(again.value).toEqual(first.value)

    // A save by the window or the pool, and a change made outside the store.
    await store.save(chat('c3', 'solved'))
    writeFileSync(join(root, 'conversations', 'c1.json'), JSON.stringify(chat('c1', 'solved', { re: { target: 'elsewhere.exe', goal: 'g', collect: true, outcome: 'solved' } as never })))
    const changed = await reads(() => asked(store))
    expect(changed.files.sort()).toEqual(['c1', 'c3'])
    expect(changed.value.map((c) => [c.id, c.re.outcome, c.re.target])).toEqual([['c4', 'solved', 'C:/c4.exe'], ['c3', 'solved', 'C:/c3.exe'], ['c1', 'solved', 'elsewhere.exe']])
  })

  it('leave out a chat that is deleted, gone or unreadable, and one that is no RE session any more', async () => {
    const store = openChats()
    for (const id of ['c1', 'c2', 'c3', 'c4', 'c5']) await store.save(chat(id, 'solved'))
    const summaries = await store.list()
    expect(await store.reChats(summaries)).toHaveLength(5)
    await store.delete('c1')
    rmSync(join(root, 'conversations', 'c2.json'))
    writeFileSync(join(root, 'conversations', 'c3.json'), '{ damaged')
    await store.save(chat('c4', null))
    vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    expect((await store.reChats(summaries)).map((c) => c.id)).toEqual(['c5'])
  })
})

describe('the text kept by the chat search', () => {
  const chat = (id: string): Conversation => ({ id, title: id, updatedAt: 1, messages: [{ id: 'm1', role: 'user', content: `the lamp of ${id}` }] }) as unknown as Conversation

  it('is let go five minutes after the last search', async () => {
    const store = openChats()
    for (const id of ['c1', 'c2', 'c3']) await store.save(chat(id))
    const spy = vi.spyOn(fs, 'readFile')
    const readBy = async (query: string): Promise<number> => {
      spy.mockClear()
      if (query) expect((await store.search(query))!.results).toHaveLength(3)
      else await store.search(query)
      return spy.mock.calls.filter((c) => /c\d\.json$/.test(String(c[0]))).length
    }
    const minutes = (n: number): void => void vi.advanceTimersByTime(n * 60_000)
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    expect(await readBy('lamp')).toBe(3)
    // Searches while typing use the kept text, and each starts the five minutes again.
    minutes(4)
    expect(await readBy('lamp of')).toBe(0)
    minutes(4)
    expect(await readBy('lamp')).toBe(0)
    minutes(5)
    expect(await readBy('lamp')).toBe(3)
    // An emptied search box is the last search too.
    minutes(4)
    expect(await readBy('')).toBe(0)
    minutes(4)
    expect(await readBy('lamp')).toBe(0)
    minutes(5)
    expect(await readBy('lamp')).toBe(3)
  })
})

describe('a watched document folder that is saved to again and again', () => {
  /** A service with two notes, whose vectors take `writeMs` to write by the (fake) clock; `builds` counts the rewrites. */
  const setup = async (writeMs: number) => {
    const docs = join(root, 'docs')
    mkdirSync(docs)
    for (const n of ['a.md', 'b.md']) writeFileSync(join(docs, n), `notes of ${n}`)
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'], now: 1_800_000_000_000 })
    let builds = 0
    const rename = fs.rename.bind(fs)
    vi.spyOn(fs, 'rename').mockImplementation(async (from, to) => {
      if (String(to).endsWith('vectors.bin')) {
        builds++
        vi.setSystemTime(Date.now() + writeMs)
      }
      return rename(from, to)
    })
    const embedder: Embedder = { name: () => 'm', dispose: () => undefined, embed: async (t) => t.map((x) => Float32Array.from([x.length, 1])) }
    const s = new RagService({ dataDir: join(root, 'data'), embedder, onChange: () => undefined })
    const inner = s as unknown as { watchers: Map<string, { close: () => void }>; runningId: string | null; queue: unknown[]; reindexSoon: (id: string) => void }
    const idle = async (): Promise<void> => {
      while (inner.runningId || inner.queue.length) await new Promise((r) => setImmediate(r))
    }
    const added = await s.add(docs)
    if (!added.ok) throw new Error(added.error)
    await idle()
    const id = added.folder.id
    // Without the real watcher, which reports a change when it likes: the test reports each one itself.
    inner.watchers.set(id, { close: () => undefined })
    let n = 0
    return {
      s,
      id,
      builds: () => builds,
      /** One note is saved, and the watcher reports it. */
      save: () => {
        writeFileSync(join(docs, 'a.md'), `notes of a.md, changed ${'again '.repeat(++n)}`)
        inner.reindexSoon(id)
      },
      seconds: async (sec: number) => {
        await vi.advanceTimersByTimeAsync(sec * 1000)
        await idle()
      }
    }
  }

  it('has its index written once for several saves when a write takes long, with the last text in it', async () => {
    const t = await setup(1000)
    expect(t.builds()).toBe(1)
    await t.seconds(60)
    // After a quiet time the first save is taken in after 5 seconds, as ever.
    t.save()
    await t.seconds(5)
    expect(t.builds()).toBe(2)
    // The next ones, 6 seconds apart, wait for 20 times what the write took: one rewrite instead of three.
    for (let i = 0; i < 3; i++) {
      t.save()
      await t.seconds(6)
    }
    expect(t.builds()).toBe(2)
    await t.seconds(2)
    expect(t.builds()).toBe(3)
    expect((await t.s.search([t.id], 'q', 5)).find((h) => h.file === 'a.md')!.text).toContain('changed again again again again')
    t.s.dispose()
  })

  it('goes on with updates after 5 seconds when a write is quick, and never waits longer than a minute', async () => {
    const quick = await setup(20)
    for (let i = 0; i < 3; i++) {
      quick.save()
      await quick.seconds(6)
    }
    expect(quick.builds()).toBe(4)
    quick.s.dispose()
    vi.useRealTimers()
    vi.restoreAllMocks()
    rmSync(join(root, 'docs'), { recursive: true })
    rmSync(join(root, 'data'), { recursive: true })

    const slow = await setup(30_000)
    slow.save()
    await slow.seconds(59)
    expect(slow.builds()).toBe(1)
    await slow.seconds(1)
    expect(slow.builds()).toBe(2)
    slow.s.dispose()
  })

  it('does not wait for longer once it is searched, nor after Update now', async () => {
    const t = await setup(3000)
    t.save()
    await t.seconds(10)
    expect(t.builds()).toBe(1)
    await t.s.search([t.id], 'q', 5)
    await t.seconds(5)
    expect(t.builds()).toBe(2)
    t.save()
    t.s.reindex(t.id)
    await t.seconds(0)
    expect(t.builds()).toBe(3)
    // That update had the saved note already: nothing waits any more.
    const listed = vi.spyOn(fs, 'readdir')
    await t.seconds(120)
    expect(listed).not.toHaveBeenCalled()
    t.s.dispose()
  })
})

describe('which scenes have guided work', () => {
  const ids = Array.from({ length: 40 }, (_, i) => `sc${String(i).padStart(3, '0')}`)
  const dirOf = (id: string): string => join(root, ...sceneFolderPath(id).split('/'))
  const scene = (id: string, files: Record<string, string>): void => {
    mkdirSync(join(dirOf(id), 'versions'), { recursive: true })
    for (const [name, text] of Object.entries(files)) writeFileSync(join(dirOf(id), ...name.split('/')), text)
  }
  const version = { 'versions/v-aaaaaaaaaa.md': 'A draft.' }

  it('looks only into the folders that are there, and finds the same', async () => {
    scene(ids[30], version)
    // A damaged index counts as started, an empty folder as nothing.
    scene(ids[7], { 'index.json': '{ damaged' })
    scene(ids[9], {})
    scene('not-in-the-outline', version)
    const touched: string[] = []
    const kinds = ['lstat', 'readFile', 'readdir'] as const
    for (const kind of kinds) {
      const real = (fs[kind] as (...a: unknown[]) => Promise<unknown>).bind(fs)
      vi.spyOn(fs, kind).mockImplementation(((...a: unknown[]) => (touched.push(String(a[0])), real(...a))) as never)
    }
    const { started, drafted } = await guidedWorkOf(root, [...ids, '../bad'])
    expect([...started]).toEqual([ids[7], ids[30]])
    expect([...drafted]).toEqual([ids[30]])
    const looked = new Set(touched.map((p) => /[\\/]scenes[\\/]([^\\/]+)/.exec(p)?.[1]).filter(Boolean))
    expect([...looked].sort()).toEqual([ids[7], ids[9], ids[30]])
  })

  it('takes a folder name in other letters for the scene\'s, as Windows does', async () => {
    scene('SC001', version)
    const looked: string[] = []
    const real = fs.readFile.bind(fs) as (...a: unknown[]) => Promise<unknown>
    vi.spyOn(fs, 'readFile').mockImplementation(((...a: unknown[]) => (looked.push(String(a[0])), real(...a))) as never)
    await guidedWorkOf(root, ['sc001', 'sc002'])
    expect(looked).toEqual([join(dirOf('sc001'), 'index.json')])
  })

  it('looks at every scene when the folder cannot be listed for another reason than that it is not there', async () => {
    expect(await guidedWorkOf(root, ids)).toEqual({ started: new Set(), drafted: new Set() })
    scene(ids[3], version)
    const real = fs.readdir.bind(fs) as (...a: unknown[]) => Promise<unknown>
    vi.spyOn(fs, 'readdir').mockImplementation(((...a: unknown[]) =>
      String(a[0]).endsWith('scenes') ? Promise.reject(Object.assign(new Error('EACCES'), { code: 'EACCES' })) : real(...a)) as never)
    expect(await guidedWorkOf(root, ids)).toEqual({ started: new Set([ids[3]]), drafted: new Set([ids[3]]) })
  })

  it('still counts every scene as started when the folder is a link', async () => {
    const elsewhere = join(root, 'elsewhere')
    mkdirSync(elsewhere)
    mkdirSync(join(root, '.rulz', 'guided'), { recursive: true })
    symlinkSync(elsewhere, join(root, '.rulz', 'guided', 'scenes'), 'junction')
    expect(await guidedWorkOf(root, ids.slice(0, 2))).toEqual({ started: new Set(ids.slice(0, 2)), drafted: new Set() })
  })
})

describe('the events of a generation job (Writing, Adventure and Guided)', () => {
  it('sends a status at once and streamed text once per gap, and nothing for a dismissed job', () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'], now: 1_000_000 })
    const rec: JobEventRec & { job: { status: string; text: string } } = { job: { status: 'queued', text: '' }, lastEmit: 0, timer: null }
    const sent: string[] = []
    let kept = true
    const events = new JobEvents<typeof rec>({
      now: () => Date.now(),
      throttleMs: 250,
      has: () => kept,
      // The record is up to date when the listener sees it.
      emit: (r) => void (expect(r).toMatchObject({ timer: null, lastEmit: Date.now() }), sent.push(`${r.job.status} ${r.job.text}`))
    })
    const text = (t: string): void => {
      rec.job.text = t
      events.touch(rec)
    }
    events.send(rec)
    events.setStatus(rec, 'writing', { text: 'a' })
    expect(sent).toEqual(['queued ', 'writing a'])
    text('ab')
    text('abc')
    vi.advanceTimersByTime(249)
    expect(sent).toHaveLength(2)
    vi.advanceTimersByTime(1)
    expect(sent.slice(2)).toEqual(['writing abc'])
    // A status that comes while text waits takes its place.
    text('abcd')
    events.setStatus(rec, 'done')
    vi.advanceTimersByTime(1000)
    expect(sent.slice(3)).toEqual(['done abcd'])
    text('late')
    expect(sent.slice(4)).toEqual(['done late'])
    text('later')
    kept = false
    vi.advanceTimersByTime(1000)
    events.setStatus(rec, 'error')
    expect(sent).toHaveLength(5)
  })
})

describe('the text hashes saved in project files', () => {
  // Written down from version 0.108.0, where the hash was in five files: outline.json, checks.json and the guided files
  // hold such values. guidedPlan.ts still has its own, as it may import only a few files (tests/guided-plan.test.ts).
  const texts = ['', 'a', 'The lamp went out.', 'Élan’s “well-made” plan…\r\n\tnaïve 猫 😀', '\ud83d', 'x'.repeat(100_000)]
  const base36 = ['wvjl67o803', '262p94epp1d', 'mr0mmudias', '9x9rudqejw', '1y5otaac4ba', 'ctkdcsgxd6']

  it('are the values of 0.108.0', () => {
    expect(texts.map(hashText)).toEqual(base36)
    expect(texts.map(guidedTextHash)).toEqual(base36)
    expect([[], ['a,b'], ['a', 'b'], ['q'.repeat(64), '']].map(novelText.sceneHashKey)).toEqual(['', '14d7f2e24ac980', '0184a43c0ff036', '1d00387a115568'])
    expect(findingKey({ type: 'continuity', quote: ' Her  “blue” eyes… ' })).toBe('03dee11a5d8c05')
    expect(findingKey({ type: 'pov', quote: '' })).toBe('10697aa901369b')
    expect(actsCanonHash(null, ['No magic.', 'Ann is 30.'])).toBe('h195ff13cac2d8f')
    expect(actsCanonHash(null, [])).toBeUndefined()
  })

  it('come from one function in the other four files', () => {
    expect(texts.map((t) => novelText.cyrb53(t).toString(36))).toEqual(base36)
    const shared = join(app, 'src', 'shared')
    const copies = ['novelText.ts', 'novelRun.ts', 'novelChecks.ts', 'guidedScene.ts'].filter((f) => readFileSync(join(shared, f), 'utf8').includes('0xdeadbeef'))
    expect(copies).toEqual(['novelText.ts'])
  })
})

describe('text that streams to a phone', () => {
  let server: PhoneServer | null = null
  const sockets: WebSocket[] = []
  afterEach(async () => {
    for (const ws of sockets.splice(0)) ws.terminate()
    await server?.close()
    server = null
  })

  /** Sends a 9,000 character scene as its 100 updates; what came over the network, and the texts that arrived. */
  const stream = async (perMessageDeflate?: object | boolean): Promise<{ wire: number; plain: number; texts: string[]; expected: string[] }> => {
    let emit: (channel: string, payload: unknown) => void = () => undefined
    server = new PhoneServer(
      { version: '1', name: 'pc', invoke: async () => null, subscribe: (l) => ((emit = l), () => undefined) },
      () => undefined
    )
    await server.listen(['127.0.0.1'], 0, 'code')
    const ws = new WebSocket(`ws://127.0.0.1:${server.port}${PHONE_PATH}`, perMessageDeflate === undefined ? {} : { perMessageDeflate })
    sockets.push(ws)
    await new Promise((r, j) => ws.once('open', r).once('error', j))
    // Words that do not repeat in a regular way, so that one message alone does not get much smaller.
    let seed = 7
    const next = (n: number): number => (seed = (seed * 48271) % 2147483647) % n
    let story = ''
    while (story.length < 9000) story += `${Array.from({ length: 2 + next(7) }, () => String.fromCharCode(97 + next(26))).join('')} `
    const expected = Array.from({ length: 100 }, (_, i) => story.slice(0, (i + 1) * 90))
    const texts: string[] = []
    let plain = 0
    const all = new Promise<void>((r) =>
      ws.on('message', (d) => {
        plain += (d as Buffer).length
        const m = JSON.parse(d.toString()) as { t: string; payload: { partial: string } }
        if (m.t === 'welcome') expected.forEach((partial) => emit('writing:job', { id: 'j', status: 'writing', partial }))
        else if (texts.push(m.payload.partial) === expected.length) r()
      })
    )
    ws.send(JSON.stringify({ t: 'hello', token: 'code', device: 'Pixel', protocol: PHONE_PROTOCOL }))
    await all
    return { wire: (ws as unknown as { _socket: { bytesRead: number } })._socket.bytesRead, plain, texts, expected }
  }

  it('costs little more than the text itself, although each update holds all of it', async () => {
    const r = await stream()
    expect(r.texts).toEqual(r.expected)
    expect(r.plain).toBeGreaterThan(450_000)
    expect(r.wire).toBeLessThan(r.plain / 20)
  })

  it('still reaches a phone that wants every message packed by itself, and one that wants none packed', async () => {
    const single = await stream({ serverNoContextTakeover: true, clientNoContextTakeover: true })
    expect(single.texts).toEqual(single.expected)
    expect(single.wire).toBeLessThan(single.plain)
    await server!.close()
    const none = await stream(false)
    expect(none.texts).toEqual(none.expected)
    expect(none.wire).toBeGreaterThan(none.plain)
  })
})
