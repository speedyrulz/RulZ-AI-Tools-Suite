// Regression tests for the project, run and window fixes of the audit of 27 December 2026.
import { EventEmitter } from 'node:events'
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { afterAll, afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { RunEvent } from '../src/shared/types'
import { AppRunner } from '../src/main/project/runApp'
import { projectKey, ProjectStore } from '../src/main/project/store'

const fakeShell = vi.hoisted(() => ({ child: null as unknown }))
vi.mock('../src/main/agent/commands', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../src/main/agent/commands')>()),
  startShell: () => fakeShell.child
}))

const base = mkdtempSync(join(tmpdir(), 'rulz-audit-27-project-'))
afterAll(() => rmSync(base, { recursive: true, force: true }))

// The path is a variable so that the Node type check does not pull in the window's files or React (their types clash with it).
const load = (file: string): Promise<any> => import(/* @vite-ignore */ file)
const html = async (text: string): Promise<string> => {
  const { createElement } = await load('react')
  const { renderToStaticMarkup } = await load('react-dom/server')
  const { Markdown } = await load('../src/renderer/src/components/Markdown.tsx')
  return renderToStaticMarkup(createElement(Markdown, { text, live: true }))
}

describe('crest-1: a reply that loops on dots or dashes', () => {
  it.each([
    ['dots', '.'.repeat(150_000)],
    ['dashes', `a${'-'.repeat(150_000)}`],
    ['letters and dots', 'a.b.'.repeat(50_000)]
  ])('is shown without holding up the window: %s', async (_name, text) => {
    await html('warm **up**')
    const started = Date.now()
    expect(await html(`${text}\n\n| a |\n|---|\n| ~~b~~ |`)).toMatch(/<table>.*<del>b<\/del>/s)
    // Without the fix 9 to 20 s on a slow computer, with it well under 1 s.
    expect(Date.now() - started).toBeLessThan(4000)
  })

  it('still makes links of web and e-mail addresses in normal text, also next to long code', async () => {
    const out = await html(`Mail (me.too@example.com) or see www.example.com.\n\n\`\`\`\n${'M10.5-3.2'.repeat(1000)}\n\`\`\``)
    expect(out).toContain('href="mailto:me.too@example.com"')
    expect(out).toContain('href="http://www.example.com"')
  })
})

describe('crest-2: a project file with a wrong version', () => {
  const memory = 'Keep me'
  const put = (name: string, data: unknown): { store: ProjectStore; file: string } => {
    const dir = join(base, name)
    const file = join(dir, 'projects', `${projectKey('/x')}.json`)
    mkdirSync(dirname(file), { recursive: true })
    writeFileSync(file, JSON.stringify(data))
    return { store: new ProjectStore(dir), file }
  }
  const copies = (file: string): unknown[] =>
    readdirSync(dirname(file))
      .filter((f) => f.includes('.corrupt-'))
      .map((f) => JSON.parse(readFileSync(join(dirname(file), f), 'utf8')))

  it.each([
    ['of a later version', { version: 2, path: '/x', memory }],
    ['that is a list', [{ version: 1, path: '/x', memory }]]
  ])('keeps a copy of one %s before it starts empty', async (name, saved) => {
    const { store, file } = put(name, saved)
    const data = await store.load('/x')
    expect(data).toMatchObject({ version: 1, memory: '', timeline: [] })
    await store.save(data)
    expect(copies(file)).toEqual([saved])
  })

  it('opens one without a version, and keeps a copy', async () => {
    const saved = { path: '/x', memory }
    const { store, file } = put('none', saved)
    const data = await store.load('/x')
    expect(data).toMatchObject({ version: 1, memory, tasks: [] })
    await store.save(data)
    expect(await store.load('/x')).toMatchObject({ memory })
    expect(copies(file)).toEqual([saved])
  })
})

describe('crest-4: the address of the app that runs', () => {
  const running = async (): Promise<{ runner: AppRunner; say: (text: string, from?: 'stdout' | 'stderr') => void; child: any; events: RunEvent[] }> => {
    const child: any = Object.assign(new EventEmitter(), { pid: undefined, stdout: new EventEmitter(), stderr: new EventEmitter(), exitCode: null, signalCode: null })
    fakeShell.child = child
    const events: RunEvent[] = []
    const runner = new AppRunner(base, (e) => events.push(e), async () => undefined)
    await runner.start('npm start', true)
    return { runner, child, events, say: (text, from = 'stdout') => void child[from].emit('data', Buffer.from(text)) }
  }
  beforeEach(() => void vi.useFakeTimers())
  afterEach(() => void vi.useRealTimers())

  it.each([
    ['in the port', ['  Local:   http://localhost:51', '73/\n']],
    ['before the port', ['  Local:   http://localhost:', '5173/\n']],
    ['in the name', ['  Local:   http://loc', 'alhost:5173/', '\n']],
    ['in a colour code', ['http://localhost:\x1b[1', 'm5173\x1b[22m/\n']],
    ['by a line that is written over', ['http://localhost:5173/', '\r', 'ready']]
  ])('is whole when the output is cut %s', async (_name, pieces) => {
    const { runner, say } = await running()
    for (const p of pieces) {
      say(p)
      vi.advanceTimersByTime(200)
    }
    expect(runner.get().url).toBe('http://localhost:5173/')
  })

  it('is not mixed up with what the other stream says', async () => {
    const { runner, say } = await running()
    say('http://localhost:51')
    say('99 warnings\n', 'stderr')
    say('73/\n')
    expect(runner.get().url).toBe('http://localhost:5173/')
  })

  it('is found without a line end too, after a moment or when the output ends', async () => {
    const a = await running()
    a.say('http://localhost:3000')
    vi.advanceTimersByTime(1000)
    expect(a.runner.get().url).toBe('http://localhost:3000')
    expect(a.events.at(-1)).toMatchObject({ type: 'state', state: { url: 'http://localhost:3000' } })
    const b = await running()
    b.say('http://localhost:3000')
    b.child.stdout.emit('end')
    expect(b.runner.get().url).toBe('http://localhost:3000')
  })
})
