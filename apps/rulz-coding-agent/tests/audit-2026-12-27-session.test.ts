// Regression tests for the agent loop and its file search (audit of 27 December 2026).
import { mkdirSync, mkdtempSync, promises as fs, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/defaults'
import { EMPTY_REPLY, forModel } from '@shared/history'

const shell = vi.hoisted(() => ({ onStart: (): void => undefined }))
vi.mock('../src/main/agent/commands', async (original) => ({
  ...(await original<typeof import('../src/main/agent/commands')>()),
  // A command that did its first step and goes on until it is stopped.
  runCommand: (_command: string, o: { signal: AbortSignal; onOutput?: (chunk: string) => void }) =>
    new Promise((resolve) => {
      o.onOutput?.('Migrating step 1 done\n')
      o.signal.addEventListener('abort', () => resolve({ exitCode: null, output: 'Migrating step 1 done\n', timedOut: false, stopped: true }))
      shell.onStart()
    })
}))

import { findFiles } from '../src/main/agent/fileTools'
import { ProjectSession } from '../src/main/agent/session'
import { CopySnapshots } from '../src/main/project/snapshots'
import { emptyProject, ProjectStore } from '../src/main/project/store'
import { RulzClient } from '../src/main/rulz/client'
import { startMockRulz, type MockTurn } from './helpers/mockRulz'

const base = mkdtempSync(join(tmpdir(), 'rulz-agent-audit-1227-'))
afterAll(() => rmSync(base, { recursive: true, force: true }))
const MODEL = 'Qwen3-Coder-30B-A3B-Instruct-Q5_K_M'

async function harness(turns: MockTurn[], deps: Record<string, unknown> = {}) {
  const m = await startMockRulz({ turns })
  const root = mkdtempSync(join(base, 'app-'))
  const store = new ProjectStore(mkdtempSync(join(base, 'data-')))
  const trash = async (p: string): Promise<void> => fs.rm(p, { recursive: true, force: true })
  let ended: () => void = () => undefined
  const s: ProjectSession = new ProjectSession(emptyProject(root), {
    client: new RulzClient(() => ({ url: m.url, apiKey: '' })),
    settings: () => ({ ...DEFAULT_SETTINGS, firstRunDone: true, model: MODEL, approval: 'handsoff' }),
    store,
    emit: (e) => {
      if (e.type === 'prompt' && e.prompt) setTimeout(() => s.stop(), 5)
      if (e.type === 'task-end') ended()
    },
    activity: () => undefined,
    models: () => [{ id: MODEL, loaded: true, loadedContext: 65536 }],
    refreshModels: () => undefined,
    snapshotter: async () => new CopySnapshots(store.backupDir(root), root, trash),
    trash,
    checkSyntax: async () => null,
    ...deps
  })
  return {
    s,
    run: (text: string): Promise<void> =>
      new Promise((r) => {
        ended = r
        s.start(text)
      }),
    sent: () => m.requests.filter((r) => r.body.stream).at(-1)!.body.messages!,
    close: async (): Promise<void> => {
      s.stop()
      await s.close().catch(() => undefined)
      await m.close().catch(() => undefined)
    }
  }
}

describe('cagent-3: what the model hears of a step that Stop ended', () => {
  const results = async (toolCalls: MockTurn['toolCalls'], deps: Record<string, unknown> = {}): Promise<string[]> => {
    const h = await harness([{ content: 'Working on it.', toolCalls }, { content: 'ok' }], deps)
    shell.onStart = () => void setTimeout(() => h.s.stop(), 5)
    try {
      await h.run('migrate')
      await h.run('go on')
      return h.sent().filter((m) => m.role === 'tool').map((m) => m.content)
    } finally {
      await h.close()
    }
  }

  it('a command that ran is told as stopped, with its output; the one after it as not run', async () => {
    const [first, second, ...more] = await results([
      { name: 'run_command', args: { command: 'node migrate.js' } },
      { name: 'run_command', args: { command: 'node second.js' } }
    ])
    expect(first).toMatch(/^The owner stopped this command\./)
    expect(first).toContain('Migrating step 1 done')
    expect(second).toBe('Not run: the owner stopped the task.')
    expect(more).toEqual([])
  }, 30_000)

  it('a page that was being clicked through is told as stopped midway', async () => {
    const checkPage = (_target: unknown, _wait: number, signal: AbortSignal): Promise<unknown> =>
      new Promise((_resolve, reject) => {
        signal.addEventListener('abort', () => reject(new Error('stopped')))
        shell.onStart()
      })
    const [first] = await results([{ name: 'check_page', args: { page: 'http://localhost:5999/', actions: [{ do: 'click', target: 'Delete all' }] } }], { checkPage })
    expect(first).toMatch(/stopped this while it was running/)
  }, 30_000)

  it('a command the owner was still asked about is told as not run', async () => {
    const [first] = await results([{ name: 'run_command', args: { command: 'Remove-Item notes.txt' } }])
    expect(first).toBe('Not run: the owner stopped the task.')
  }, 30_000)
})

describe('cagent-5: a reply without any text', () => {
  it('is not sent back empty after it was cut off while thinking', async () => {
    const h = await harness([{ reasoning: 'thinking a lot', content: '', finish: 'length' }, { content: 'Done now.' }])
    try {
      await h.run('hi')
      const sent = h.sent()
      expect(sent.filter((m) => m.role === 'assistant').map((m) => m.content)).toEqual([EMPTY_REPLY])
      expect(sent.at(-1)!.content).toContain('was cut off')
    } finally {
      await h.close()
    }
  }, 30_000)

  it('stays empty when it holds a tool call', () => {
    const call = { id: 'a', type: 'function' as const, function: { name: 'x', arguments: '{}' } }
    expect(forModel([{ role: 'assistant', content: '', tool_calls: [call] }, { role: 'tool', tool_call_id: 'a', content: 'y' }])[0].content).toBe('')
  })
})

it('cagent-4: find_files takes names in braces, with and without a folder', async () => {
  const root = mkdtempSync(join(base, 'find-'))
  mkdirSync(join(root, 'src'))
  for (const f of ['src/a.ts', 'src/b.tsx', 'c.js', 'src/{x,y}.md']) writeFileSync(join(root, f), '')
  const found = async (pattern: string): Promise<string[]> => (await findFiles(root, { pattern })).text.split('\n').sort()
  for (const p of ['*.{ts,tsx}', 'src/*.{ts,tsx}', '{a,b}.*']) expect(await found(p), p).toEqual(['src/a.ts', 'src/b.tsx'])
  expect(await found('{x,y}.md')).toEqual(['src/{x,y}.md'])
})
