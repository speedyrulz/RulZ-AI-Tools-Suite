// Speed audit 2026-12: the faster versions give the same answers as before, and the slow cases stay quick.
import { EventEmitter } from 'node:events'
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import ts from 'typescript'
import { afterAll, afterEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/defaults'
import type { AgentEvent, RunEvent, TaskRecord } from '@shared/types'
import { AttachmentStore } from '../src/main/agent/attachments'
import { CodingStore } from '../src/main/agent/codingRuns'
import { editFile, readFile, searchText } from '../src/main/agent/fileTools'
import { classifyCommand } from '../src/main/agent/safety'
import { ProjectSession } from '../src/main/agent/session'
import { projectPythonVersion, projectTypeScriptVersion } from '../src/main/agent/syntaxCheck'
import { leftOutBy, leftOutMatcher, SCAN_TOO_LONG, scanBlob, scanText } from '../src/main/github/secrets'
import { ToolServers } from '../src/main/mcp/toolServers'
import { itemsToText, type TextItemLike } from '../src/main/pdf/text'
import { AppRunner } from '../src/main/project/runApp'
import { emptyProject, ProjectStore, shortStepOutput, trimForSave } from '../src/main/project/store'
import { RulzClient } from '../src/main/rulz/client'

const fakeShell = vi.hoisted(() => ({ make: null as null | (() => unknown) }))
vi.mock('../src/main/agent/commands', async (importOriginal) => {
  const real = await importOriginal<typeof import('../src/main/agent/commands')>()
  return { ...real, startShell: (...args: Parameters<typeof real.startShell>) => (fakeShell.make ? fakeShell.make() : real.startShell(...args)) }
})

const base = mkdtempSync(join(tmpdir(), 'rulz speed '))
afterAll(() => rmSync(base, { recursive: true, force: true }))
let counter = 0
const dirOf = (): string => {
  const d = join(base, `case ${++counter}`)
  mkdirSync(d, { recursive: true })
  return d
}
/** The same random numbers every run. */
const random = (seed: number) => (n: number): number => {
  seed = (Math.imul(seed, 1103515245) + 12345) & 0x7fffffff
  return (seed >>> 8) % n
}
afterEach(() => {
  fakeShell.make = null
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe('PDF text', () => {
  /** itemsToText as it was before (checks over the whole text for every item). */
  const before = (items: TextItemLike[]): string => {
    const clean = (s: string): string => s.replace(/\u0000/g, '').replace(/[\u00a0\u2007\u202f]/g, ' ').replace(/[\u200b\u2060\ufeff\u00ad]/g, '')
    let out = ''
    let prev: { y: number; start: number; end: number; size: number } | null = null
    const endsWithBreak = (): boolean => out === '' || out.endsWith('\n')
    for (const it of items) {
      if (typeof it.str !== 'string') continue
      const str = clean(it.str)
      const t = it.transform
      const x = t && Number.isFinite(t[4]) ? t[4] : null
      const y = t && Number.isFinite(t[5]) ? t[5] : null
      const size = Math.abs(it.height || (t && t[3]) || 0) || 10
      if (str.length && prev && x !== null && y !== null) {
        const dy = Math.abs(y - prev.y)
        if (dy > Math.max(prev.size, size) * 0.5) {
          out = out.replace(/ +$/, '')
          if (!endsWithBreak()) out += dy > Math.max(prev.size, size) * 1.9 ? '\n\n' : '\n'
          else if (dy > Math.max(prev.size, size) * 1.9 && !out.endsWith('\n\n')) out += '\n'
        } else if (!endsWithBreak() && !/\s$/.test(out) && !/^\s/.test(str)) {
          const gap = Math.max(x - prev.end, prev.start - (x + (it.width || 0)))
          if (gap > Math.max(prev.size, size) * 0.15) out += ' '
        }
      }
      out += str
      if (str.length && x !== null && y !== null) prev = { y, start: x, end: x + (it.width || 0), size }
      if (it.hasEOL) {
        out = out.replace(/ +$/, '')
        if (!endsWithBreak()) out += '\n'
      }
    }
    return out.split('\n').map((l) => l.replace(/[ \t]+$/, '')).join('\n').replace(/\n{3,}/g, '\n\n').trim()
  }

  it('is the same as before for any mix of items', () => {
    const r = random(7)
    const strings = ['a', 'word', ' ', '  ', '', '\n', '\n\n', 'x \n', '\u00a0', '\u200b', '\t', 'end  ', ' start']
    for (let n = 0; n < 5000; n++) {
      const items: TextItemLike[] = Array.from({ length: 1 + r(12) }, () => ({
        str: strings[r(strings.length)],
        width: r(30),
        height: r(4) ? 10 : 0,
        hasEOL: r(3) === 0,
        ...(r(8) ? { transform: [10, 0, 0, 10, r(60), r(6) * 8] } : {})
      }))
      expect(itemsToText(items)).toBe(before(items))
    }
  })

  it('reads a very dense page', () => {
    const items: TextItemLike[] = Array.from({ length: 20_000 }, (_, i) => ({ str: `w${i}`, width: 20, height: 10, hasEOL: i % 10 === 9, transform: [10, 0, 0, 10, (i % 10) * 25, -Math.floor(i / 10) * 12] }))
    const lines = itemsToText(items).split('\n')
    expect(lines).toHaveLength(2000)
    expect(lines[1999]).toBe('w19990 w19991 w19992 w19993 w19994 w19995 w19996 w19997 w19998 w19999')
  })
})

describe('command safety', () => {
  it('a long unbroken word does not freeze the app', () => {
    const started = Date.now()
    classifyCommand(`echo ${'a1B2'.repeat(8192)}`, 'C:\\work\\app')
    // Before: about 5 seconds.
    expect(Date.now() - started).toBeLessThan(1500)
  })
  it('a drive or root looked up while the command runs is still found', () => {
    for (const where of ['$pwd.Drive.Root', '${pwd}.Drive.Root', '(Get-Item .).PSDrive.Root', '(Get-PSDrive C).Root', '$pwd.Drive']) {
      expect(classifyCommand(`Remove-Item -Recurse ${where}`, 'C:\\work\\app'), where).not.toMatchObject({ verdict: 'ok' })
      expect(classifyCommand(`Get-ChildItem ${where}`, 'C:\\work\\app'), where).not.toEqual(classifyCommand('Get-ChildItem cache.root', 'C:\\work\\app'))
    }
  })
})

describe('search_text and read_file', () => {
  it('leave out binary files, and still read UTF-16, Windows-1252 and UTF-8', async () => {
    const root = dirOf()
    const noise = Buffer.from(Array.from({ length: 4000 }, (_, i) => (i * 73) & 0xff))
    writeFileSync(join(root, 'binary.bin'), Buffer.concat([noise, Buffer.from('needle'), noise]))
    writeFileSync(join(root, 'bom16.txt'), Buffer.concat([Buffer.from([0xff, 0xfe]), Buffer.from('needle één\r\n', 'utf16le')]))
    writeFileSync(join(root, 'plain16.txt'), Buffer.from('needle in a file without a mark\r\n', 'utf16le'))
    writeFileSync(join(root, 'ansi.txt'), Buffer.from('needle caf\xe9\r\n', 'latin1'))
    writeFileSync(join(root, 'utf8.txt'), 'needle café\n')
    const found = await searchText(root, { query: 'needle' })
    for (const f of ['bom16.txt', 'plain16.txt', 'ansi.txt', 'utf8.txt']) expect(found.text).toContain(`${f}:1: needle`)
    expect(found.text).not.toContain('binary.bin:')
    expect((await searchText(root, { query: 'nowhere to be found' })).text).toMatch(/1 [^\n]*not text/)
    expect((await readFile(root, { path: 'ansi.txt' })).text).toContain('needle café')
    expect(await readFile(root, { path: 'binary.bin' })).toMatchObject({ isError: true, text: expect.stringContaining('not a text file') })
    // An edit still gets the whole file: every other byte stays as it was.
    expect((await editFile(root, { path: 'binary.bin', old_text: 'needle', new_text: 'pin' })).isError).toBeFalsy()
    expect(readFileSync(join(root, 'binary.bin')).equals(Buffer.concat([noise, Buffer.from('pin'), noise]))).toBe(true)
  })
})

describe('Save to GitHub', () => {
  const before = (path: string, leftOut: readonly string[]): string | null => {
    const segments = (p: string): string => p.split('/').map((s) => s.replace(/[. ]+$/, '') || s).filter(Boolean).join('/').toLowerCase()
    const p = segments(path)
    for (const entry of leftOut) {
      const e = segments(entry)
      if (e && (p === e || p.startsWith(`${e}/`))) return entry
    }
    return null
  }
  it('a left-out list read once gives the same answers', () => {
    const r = random(3)
    const parts = ['Drafts', 'drafts', 'drafts2', 'a', 'B', 'x.txt', 'notes']
    const path = (): string => Array.from({ length: 1 + r(4) }, () => parts[r(parts.length)]).join('/')
    for (let n = 0; n < 3000; n++) {
      const list = Array.from({ length: r(5) }, () => (r(6) ? path() : ''))
      const match = leftOutMatcher(list)
      for (let k = 0; k < 4; k++) {
        const p = path()
        expect(match(p)).toBe(before(p, list))
      }
    }
    expect(leftOutBy('drafts/a/x', ['drafts/a', 'drafts'])).toBe('drafts/a')
    expect(leftOutBy('drafts/a/x', ['drafts', 'drafts/a'])).toBe('drafts')
    expect(leftOutBy('drafts2/a', ['drafts'])).toBeNull()
  })
  it('a UTF-8 file is checked once, and nothing the second look found is lost', async () => {
    const r = random(11)
    const key = `ghp_${'aB3dE6gH9jK2mN5pQ8sT1vW4xY7zA0cD3fG6'}`
    const around = ['\u0001', 'é', '🙂', '\u00a0', '\u2028', ' ', '"', '\n', 'token=', 'x']
    for (let n = 0; n < 500; n++) {
      const text = Array.from({ length: 8 }, () => (r(4) ? around[r(around.length)] : key)).join('')
      const runs = text.match(/[\x20-\x7e]{8,}/g) ?? []
      const second = scanText(runs.join('\n'), 'f', { tokensOnly: true })
      const hits = (await scanBlob(Buffer.from(text), 'f')).hits.map((h) => h.masked)
      for (const h of second) expect(hits, JSON.stringify(text)).toContain(h.masked)
    }
  })
  it('still keeps to its time limit in a small file', async () => {
    await expect(scanBlob(Buffer.from('no line end'), 'f', Date.now() - 1)).rejects.toThrow(SCAN_TOO_LONG)
  })
})

describe('attaching a file by its path', () => {
  const setup = (): { dir: string; store: AttachmentStore } => {
    const dir = dirOf()
    return { dir, store: new AttachmentStore(dir, { run: async () => ({ pageCount: 3, title: '', pages: [] }) }) }
  }
  const files = (dir: string): string[] => (readdirSync(dir, { recursive: true }) as string[]).filter((f) => /\.part$|\.pdf$/.test(f))

  it('stores a big file byte for byte', async () => {
    const { dir, store } = setup()
    const data = Buffer.alloc(3 * 524288 + 17, 'abcdefg')
    data.write('%PDF-1.4\n')
    const from = join(dirOf(), 'big.pdf')
    writeFileSync(from, data)
    const item = await store.attachPath('p', from)
    expect(readFileSync((await store.resolve('p', item.id))!.path).equals(data)).toBe(true)
    expect(files(dir)).toHaveLength(1)
  })
  it('leaves nothing behind when the project closes meanwhile', async () => {
    const { dir, store } = setup()
    const from = join(dirOf(), 'big.pdf')
    writeFileSync(from, Buffer.concat([Buffer.from('%PDF-1.4\n'), Buffer.alloc(20 * 1024 * 1024)]))
    const attached = store.attachPath('p', from).then(() => 'stored', (e: Error) => e.message)
    while (!files(dir).length) await new Promise((r) => setTimeout(r, 1))
    await store.dropProject('p')
    expect(await attached).not.toBe('stored')
    expect(files(dir)).toEqual([])
  })
})

describe('Run my app', () => {
  it('keeps the last 100,000 characters of the output, never half a character', async () => {
    const child = Object.assign(new EventEmitter(), { pid: undefined, stdout: new EventEmitter(), stderr: new EventEmitter(), exitCode: null, signalCode: null })
    fakeShell.make = () => child
    const events: RunEvent[] = []
    const runner = new AppRunner(dirOf(), (e) => events.push(e), async () => undefined)
    await runner.start('npm start', true)
    let all = ''
    for (let i = 0; i < 4000; i++) {
      const line = `→ ${i} 🙂🙂🙂🙂🙂🙂🙂🙂🙂🙂🙂🙂🙂🙂🙂🙂🙂🙂🙂🙂\n`
      all += line
      child.stdout.emit('data', Buffer.from(line))
      if (i % 500 === 0) expect(runner.get().output.length).toBeLessThanOrEqual(100_000)
    }
    const { output } = runner.get()
    expect(output.length).toBeGreaterThan(99_990)
    expect(output.length).toBeLessThanOrEqual(100_000)
    expect(all.endsWith(output)).toBe(true)
    expect(output.charCodeAt(0) & 0xfc00).not.toBe(0xdc00)
    child.emit('close', 0)
    const last = events.at(-1)!
    expect(last.type === 'state' && last.state.output === output && !last.state.running).toBe(true)
  })
})

describe('step output of earlier tasks', () => {
  const long = 'x'.repeat(5000) + 'y'.repeat(20_000)
  const taskWith = (output: string): TaskRecord => ({ id: 'old', title: 'Old', startedAt: 1, outcome: 'done', files: [], steps: [{ id: 's', taskId: 'old', title: 'Ran', kind: 'command', status: 'done', output, startedAt: 1 } as unknown as TaskRecord['steps'][number]] })

  it('is cut once, the way the saved file has it', () => {
    const cut = shortStepOutput(long)
    expect(cut).toBe(`…${'y'.repeat(6000)}`)
    expect(shortStepOutput(cut)).toBe(cut)
    const data = { ...emptyProject('p'), tasks: [taskWith(long)] }
    expect(trimForSave(data).tasks[0].steps[0].output).toBe(cut)
    expect(data.tasks[0].steps[0].output).toBe(long)
  })
  it('is cut when the next task starts, not before and not when the start is refused', async () => {
    const dir = dirOf()
    const session = new ProjectSession({ ...emptyProject(dirOf()), tasks: [taskWith(long)] }, {
      client: new RulzClient(() => ({ url: 'http://127.0.0.1:9', apiKey: '' })),
      settings: () => ({ ...DEFAULT_SETTINGS, model: 'm' }),
      store: new ProjectStore(dir),
      emit: (_e: AgentEvent) => undefined,
      activity: () => undefined,
      models: () => [],
      refreshModels: () => undefined,
      snapshotter: async () => {
        throw new Error('no restore points here')
      }
    } as unknown as ConstructorParameters<typeof ProjectSession>[1])
    const output = (): string | undefined => session.state('p', 1).tasks[0].steps[0].output
    session.start('')
    expect(output()).toBe(long)
    session.start('Next')
    expect(output()).toBe(shortStepOutput(long))
    await session.close()
  })
})

describe('tool servers', () => {
  it('starts nothing when the app closes before the library is loaded', async () => {
    const dir = dirOf()
    const mark = join(dir, 'started')
    const config = join(dir, 'mcp.json')
    writeFileSync(config, JSON.stringify({ mcpServers: { a: { command: process.execPath, args: ['-e', `require('fs').writeFileSync(${JSON.stringify(mark)}, '')`] } } }))
    let dispose: Promise<void> | undefined
    // Told as soon as the server counts as starting, before anything of it runs.
    const servers: ToolServers = new ToolServers(config, () => void (dispose ??= servers.dispose()))
    await servers.start()
    await dispose
    await new Promise((r) => setTimeout(r, 300))
    expect(readdirSync(dir)).toEqual(['mcp.json'])
  })
})

describe('the saved coding practice runs', () => {
  it('are read again after a failed read, and a file of another version is left alone', async () => {
    const file = join(dirOf(), 'coding-runs.json')
    mkdirSync(file) // reading a folder fails
    const store = new CodingStore(file)
    await expect(store.load()).rejects.toThrow()
    rmSync(file, { recursive: true })
    await store.load()
    expect(store.foreign).toBe(false)
    writeFileSync(file, '{"v":9}')
    const other = new CodingStore(file)
    await other.load()
    expect(other.notice).toBeTruthy()
    await expect(other.remove('x')).rejects.toThrow()
    expect(readFileSync(file, 'utf8')).toBe('{"v":9}')
  })
})

describe('the version of a project’s tools', () => {
  it('is never looked up outside the project', async () => {
    const outer = dirOf()
    mkdirSync(join(outer, 'node_modules', 'typescript'), { recursive: true })
    writeFileSync(join(outer, 'node_modules', 'typescript', 'package.json'), '{"version":"5.1.0"}')
    mkdirSync(join(outer, '.venv'))
    writeFileSync(join(outer, '.venv', 'pyvenv.cfg'), 'version = 3.12.1\n')
    const root = join(outer, 'app')
    mkdirSync(join(root, 'src'), { recursive: true })
    for (const file of [join(root, 'src', 'a'), join(outer, 'b')]) {
      expect(await projectTypeScriptVersion(root, file)).toBeNull()
      expect(await projectPythonVersion(root, file)).toBeNull()
    }
    expect(await projectTypeScriptVersion(outer, join(root, 'src', 'a'))).toEqual([5, 1])
    expect(await projectPythonVersion(outer, join(root, 'src', 'a'))).toEqual([3, 12])
  })
})

describe('streamed text in the window', () => {
  const PROJECT = 'C:\\p'
  interface Store {
    open: (path: string) => Promise<boolean>
    project: { path: string } | null
    timeline: unknown[]
    tasks: TaskRecord[]
  }
  const open = async (text: string) => {
    vi.resetModules()
    vi.useFakeTimers()
    const listeners = new Map<string, (p: unknown) => void>()
    const state = {
      project: { path: PROJECT, name: 'p', lastOpened: 1 },
      timeline: [{ id: 'a', kind: 'assistant', text, taskId: 't' }],
      tasks: [{ ...taskOf(), steps: [{ id: 's', taskId: 't', title: 'Ran', status: 'running' }] }],
      running: true, prompt: null, notes: [], runCommand: null, memory: '', context: null
    }
    vi.stubGlobal('window', {
      rulz: {
        invoke: async (channel: string) => (channel === 'projects:open' ? state : null),
        on: (channel: string, fn: (p: unknown) => void) => (listeners.set(channel, fn), () => undefined)
      }
    })
    // Through a variable: the renderer's code is typechecked with its own settings, not the tests'.
    const modulePath = '../src/renderer/src/stores/workspace'
    const { useWorkspace } = (await import(modulePath)) as { useWorkspace: { getState: () => Store } }
    await useWorkspace.getState().open(PROJECT)
    expect(useWorkspace.getState().project?.path).toBe(PROJECT)
    const send = (e: Record<string, unknown>): void => listeners.get('agent:event')!({ projectPath: PROJECT, ...e })
    return { send, added: () => (useWorkspace.getState().timeline[0] as { text: string }).text.slice(text.length), output: () => useWorkspace.getState().tasks[0].steps[0].output }
  }
  const taskOf = (): TaskRecord => ({ id: 't', title: 'T', startedAt: 1, outcome: 'running', steps: [], files: [] })

  it('shows a short reply every 80 ms', async () => {
    const w = await open('short')
    w.send({ type: 'delta', itemId: 'a', text: '!' })
    vi.advanceTimersByTime(79)
    expect(w.added()).toBe('')
    vi.advanceTimersByTime(1)
    expect(w.added()).toBe('!')
  })
  it('shows a very long reply in larger pieces, at most 400 ms apart, and in order', async () => {
    const w = await open('x'.repeat(40_000))
    w.send({ type: 'delta', itemId: 'a', text: '1' })
    vi.advanceTimersByTime(399)
    expect(w.added()).toBe('')
    w.send({ type: 'delta', itemId: 'a', text: '2' })
    vi.advanceTimersByTime(1)
    expect(w.added()).toBe('12')
    // Any other event applies the text before it at once.
    w.send({ type: 'delta', itemId: 'a', text: '3' })
    w.send({ type: 'status', status: { phase: 'working', text: '' } })
    expect(w.added()).toBe('123')
  })
  it('does not slow down command output after a long reply', async () => {
    const w = await open('x'.repeat(40_000))
    w.send({ type: 'output', stepId: 's', chunk: 'line' })
    vi.advanceTimersByTime(80)
    expect(w.output()).toBe('line')
  })
})

describe('package.json', () => {
  it('has every package the main process loads in dependencies: only those are packed with the app', () => {
    const root = join(__dirname, '..')
    const pkg = JSON.parse(readFileSync(join(root, 'package.json'), 'utf8')) as { dependencies: Record<string, string>; devDependencies: Record<string, string> }
    // Bundled into the app by the build (pdf.js and TypeScript as chunks), or Electron itself.
    const bundled = new Set(['electron', 'pdfjs-dist', 'typescript'])
    const used = new Set<string>()
    for (const dir of ['main', 'preload', 'shared'])
      for (const f of readdirSync(join(root, 'src', dir), { recursive: true }) as string[]) {
        if (!/\.ts$/.test(f)) continue
        for (const { fileName } of ts.preProcessFile(readFileSync(join(root, 'src', dir, f), 'utf8')).importedFiles) {
          if (/^(\.|node:|@shared\/)/.test(fileName)) continue
          used.add(fileName.split('/').slice(0, fileName.startsWith('@') ? 2 : 1).join('/'))
        }
      }
    expect([...used].filter((p) => !bundled.has(p)).sort()).toEqual(Object.keys(pkg.dependencies).sort())
  })
})
