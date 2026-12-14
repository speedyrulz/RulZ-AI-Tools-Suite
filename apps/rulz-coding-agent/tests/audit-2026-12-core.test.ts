// Audit 2026-12, core fixes: B1 (kept corrupt file), B10 (settings not overwritten), B2/B4 (run my app),
// B20 (copy restore order), B21 (undo picks the newest task).
import { EventEmitter } from 'node:events'
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync, existsSync, promises as fsp } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { afterAll, afterEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/defaults'
import type { RunEvent, TaskRecord } from '@shared/types'
import { BatchStore } from '../src/main/agent/batch'
import { ProjectSession } from '../src/main/agent/session'
import { CopySnapshots } from '../src/main/project/snapshots'
import { emptyProject, ProjectStore } from '../src/main/project/store'
import { AppRunner } from '../src/main/project/runApp'
import { RulzClient } from '../src/main/rulz/client'
import { SettingsStore } from '../src/main/settings'
import { JsonReadError, readJson } from '../src/main/util/jsonFile'

const fakeShell = vi.hoisted(() => ({ make: null as null | (() => unknown) }))
vi.mock('../src/main/agent/commands', async (importOriginal) => {
  const real = await importOriginal<typeof import('../src/main/agent/commands')>()
  return { ...real, startShell: (...args: Parameters<typeof real.startShell>) => (fakeShell.make ? fakeShell.make() : real.startShell(...args)) }
})

const base = mkdtempSync(join(tmpdir(), 'rulz audit core '))
afterAll(() => rmSync(base, { recursive: true, force: true }))
let counter = 0
const dirOf = (): string => {
  const d = join(base, `case ${++counter}`)
  mkdirSync(d, { recursive: true })
  return d
}
const sleep = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))

afterEach(() => {
  vi.restoreAllMocks()
  fakeShell.make = null
})

describe('B1: a file that cannot be parsed is never left only to be overwritten', () => {
  it('keeps a copy when the rename fails', async () => {
    const d = dirOf()
    const file = join(d, 'x.json')
    writeFileSync(file, '{"half":')
    vi.spyOn(fsp, 'rename').mockRejectedValueOnce(Object.assign(new Error('locked'), { code: 'EBUSY' }))
    expect(await readJson(file, { ok: true })).toEqual({ ok: true })
    const kept = readdirSync(d).filter((n) => n.startsWith('x.json.corrupt-'))
    expect(kept).toHaveLength(1)
    expect(readFileSync(join(d, kept[0]), 'utf8')).toBe('{"half":')
  })

  it('throws JsonReadError (and keeps the file) when neither rename nor copy works', async () => {
    const d = dirOf()
    const file = join(d, 'x.json')
    writeFileSync(file, '{"half":')
    vi.spyOn(fsp, 'rename').mockRejectedValueOnce(new Error('locked'))
    vi.spyOn(fsp, 'copyFile').mockRejectedValueOnce(new Error('locked too'))
    await expect(readJson(file, {})).rejects.toBeInstanceOf(JsonReadError)
    expect(readFileSync(file, 'utf8')).toBe('{"half":')
  })

  it('BatchStore.load() reads again after a failed read instead of failing until restart', async () => {
    const d = dirOf()
    const file = join(d, 'runs.json')
    writeFileSync(file, '[')
    const rename = vi.spyOn(fsp, 'rename').mockRejectedValueOnce(new Error('locked'))
    vi.spyOn(fsp, 'copyFile').mockRejectedValueOnce(new Error('locked'))
    const store = new BatchStore(file)
    await expect(store.load()).rejects.toBeInstanceOf(JsonReadError)
    rename.mockRestore()
    await expect(store.load()).resolves.toBeUndefined()
    expect(store.list()).toEqual([])
  })
})

describe('B10: settings.json is not overwritten when it cannot be read', () => {
  it('update() throws a plain sentence and leaves the file alone', async () => {
    const d = dirOf()
    const file = join(d, 'settings.json')
    writeFileSync(file, JSON.stringify({ apiKey: 'secret-key', firstRunDone: true }))
    const s = new SettingsStore(d)
    const read = vi.spyOn(fsp, 'readFile').mockRejectedValue(Object.assign(new Error('denied'), { code: 'ENOENT_NOT', errno: 1 }))
    await s.init()
    await expect(s.update({ theme: 'light' })).rejects.toThrow('Your settings file could not be read, so nothing was saved.')
    read.mockRestore()
    expect(JSON.parse(readFileSync(file, 'utf8'))).toEqual({ apiKey: 'secret-key', firstRunDone: true })
    // Once readable again, the next update works and keeps the key.
    const next = await s.update({ theme: 'light' })
    expect(next.apiKey).toBe('secret-key')
    expect(next.theme).toBe('light')
  })
})

describe('B2: Run my app starts once, and Stop cancels a start that is still pending', () => {
  function runner(root: string): { runner: AppRunner; opened: string[]; events: RunEvent[] } {
    const opened: string[] = []
    const events: RunEvent[] = []
    return { runner: new AppRunner(root, (e) => events.push(e), async (abs) => void opened.push(abs)), opened, events }
  }
  /** Holds every read of package.json (what detectRunCommand does first) until `open()`. */
  function holdDetect(): () => void {
    let open!: () => void
    const held = new Promise<void>((r) => (open = r))
    const real = fsp.readFile.bind(fsp)
    vi.spyOn(fsp, 'readFile').mockImplementation(((p: unknown, ...rest: unknown[]) =>
      String(p).endsWith('package.json') ? held.then(() => real(p as string, ...(rest as []))) : real(p as string, ...(rest as []))) as never)
    return open
  }

  it('two starts in the detect window run the app once', async () => {
    const d = dirOf()
    writeFileSync(join(d, 'index.html'), '<html></html>')
    const { runner: r, opened } = runner(d)
    const open = holdDetect()
    const a = r.start(null)
    const b = r.start(null)
    await sleep(20)
    open()
    await Promise.all([a, b])
    expect(opened).toHaveLength(1)
  })

  it('Stop during the detect window means nothing starts afterwards', async () => {
    const d = dirOf()
    writeFileSync(join(d, 'index.html'), '<html></html>')
    const { runner: r, opened } = runner(d)
    const open = holdDetect()
    const a = r.start(null)
    await sleep(20)
    const stopping = r.stop()
    open()
    await stopping
    await a
    expect(opened).toEqual([])
  })

  it('Run, Stop and Run again before the first start gave up still starts the app (review finding)', async () => {
    const d = dirOf()
    writeFileSync(join(d, 'index.html'), '<html></html>')
    const { runner: r, opened } = runner(d)
    const open = holdDetect()
    const a = r.start(null)
    await sleep(20)
    const stopping = r.stop()
    const again = r.start(null)
    open()
    await Promise.all([a, stopping])
    vi.restoreAllMocks()
    await again
    expect(opened).toHaveLength(1)
    expect(r.get().running).toBe(false)
  })
})

describe('B4: each output stream has its own decoder', () => {
  it('a character split in stdout is not broken by stderr text arriving between its bytes', async () => {
    const d = dirOf()
    const child = Object.assign(new EventEmitter(), { pid: undefined, stdout: new EventEmitter(), stderr: new EventEmitter(), exitCode: null, signalCode: null })
    fakeShell.make = () => child
    const r = new AppRunner(d, () => undefined, async () => undefined)
    await r.start('npm start')
    child.stdout.emit('data', Buffer.from([0xc3]))
    child.stderr.emit('data', Buffer.from('x'))
    child.stdout.emit('data', Buffer.from([0xa9]))
    expect(r.get().output).toBe('xé')
  })
})

describe('B20: a copy restore puts back the oldest copy of each path', () => {
  it('a file changed and then its folder deleted comes back as it was', async () => {
    const d = dirOf()
    const root = join(d, 'project')
    mkdirSync(join(root, 'a'), { recursive: true })
    writeFileSync(join(root, 'a', 'b.txt'), 'original')
    const trash = async (abs: string): Promise<void> => {
      mkdirSync(join(d, 'trash'), { recursive: true })
      await fsp.rename(abs, join(d, 'trash', `${Date.now()}-${Math.random()}-${basename(abs)}`))
    }
    const cs = new CopySnapshots(join(d, 'backup'), root, trash)
    const snap = await cs.begin('t1')
    await cs.beforeChange(snap, 'a/b.txt')
    writeFileSync(join(root, 'a', 'b.txt'), 'modified')
    await cs.beforeChange(snap, 'a')
    await fsp.rm(join(root, 'a'), { recursive: true })
    await cs.restore(snap)
    expect(readFileSync(join(root, 'a', 'b.txt'), 'utf8')).toBe('original')
  })

  it('a file created in a folder that is copied later is gone again after the restore', async () => {
    const d = dirOf()
    const root = join(d, 'project')
    mkdirSync(join(root, 'a'), { recursive: true })
    writeFileSync(join(root, 'a', 'keep.txt'), 'keep')
    const trash = async (abs: string): Promise<void> => {
      mkdirSync(join(d, 'trash'), { recursive: true })
      await fsp.rename(abs, join(d, 'trash', `${Date.now()}-${Math.random()}-${basename(abs)}`))
    }
    const cs = new CopySnapshots(join(d, 'backup'), root, trash)
    const snap = await cs.begin('t1')
    await cs.beforeChange(snap, 'a/new.txt')
    writeFileSync(join(root, 'a', 'new.txt'), 'created by the task')
    // The folder is copied now, with the new file in it (as when the task then deletes the folder).
    await cs.beforeChange(snap, 'a')
    await fsp.rm(join(root, 'a'), { recursive: true })
    await cs.restore(snap)
    expect(readFileSync(join(root, 'a', 'keep.txt'), 'utf8')).toBe('keep')
    expect(existsSync(join(root, 'a', 'new.txt'))).toBe(false)
  })
})

function sessionRig(snapshotter?: (kind: 'git' | 'copy' | 'auto', root: string) => Promise<unknown>): { session: ProjectSession; root: string; store: ProjectStore; trash: (abs: string) => Promise<void>; events: unknown[] } {
  const d = dirOf()
  const root = join(d, 'project')
  mkdirSync(root, { recursive: true })
  const store = new ProjectStore(join(d, 'data'))
  const trash = async (abs: string): Promise<void> => {
    mkdirSync(join(d, 'trash'), { recursive: true })
    await fsp.rename(abs, join(d, 'trash', `${Date.now()}-${Math.random()}-${basename(abs)}`))
  }
  const events: unknown[] = []
  const full = { ...DEFAULT_SETTINGS, firstRunDone: true, model: 'Qwen3-Coder-30B-A3B-Instruct-Q5_K_M' }
  const session = new ProjectSession(emptyProject(root), {
    client: new RulzClient(() => ({ url: 'http://127.0.0.1:1', apiKey: '' })),
    settings: () => full,
    store,
    emit: (e) => events.push(e),
    activity: () => undefined,
    models: () => [{ id: full.model, loaded: true, loadedContext: 65536 }],
    refreshModels: () => undefined,
    snapshotter: (snapshotter ?? (async (_k: string, r: string) => new CopySnapshots(store.backupDir(r), r, trash))) as never,
    trash
  })
  return { session, root, store, trash, events }
}

describe('B21: "Undo last task" never skips a newer task without a restore point', () => {
  it('canUndo() is undefined when the newest task has no snapshot, and finds the older one once the newer is undone', async () => {
    const r = sessionRig()
    const cs = new CopySnapshots(r.store.backupDir(r.root), r.root, r.trash)
    const older: TaskRecord = { id: 't1', title: 'older', startedAt: 1, endedAt: 2, outcome: 'done', steps: [], files: [], snapshot: await cs.begin('t1') }
    const newer: TaskRecord = { id: 't2', title: 'newer', startedAt: 3, endedAt: 4, outcome: 'done', steps: [], files: [] }
    r.session.data.tasks.push(older, newer)
    expect(r.session.canUndo()).toBeUndefined()
    newer.undone = true
    expect(r.session.canUndo()?.id).toBe('t1')
    newer.undone = false
    newer.snapshot = await cs.begin('t2')
    expect(r.session.canUndo()?.id).toBe('t2')
  })

  it('undoableTask() in the window store follows the same rule', async () => {
    // The store subscribes to the main process at import; give it a stand-in and keep tsc (node config) out of the renderer.
    vi.stubGlobal('window', { rulz: { on: () => () => undefined, invoke: async () => undefined } })
    const modulePath = '../src/renderer/src/stores/workspace'
    const { undoableTask } = (await import(/* @vite-ignore */ modulePath)) as { undoableTask: (t: TaskRecord[]) => TaskRecord | undefined }
    const snap = { kind: 'copy' as const, dir: 'x' }
    const mk = (id: string, extra: Partial<TaskRecord> = {}): TaskRecord => ({ id, title: id, startedAt: 1, outcome: 'done', steps: [], files: [], ...extra }) as TaskRecord
    expect(undoableTask([mk('a', { snapshot: snap }), mk('b')])).toBeUndefined()
    expect(undoableTask([mk('a', { snapshot: snap }), mk('b', { undone: true })])?.id).toBe('a')
    expect(undoableTask([mk('a', { snapshot: snap }), mk('b', { snapshot: snap, outcome: 'running' })])?.id).toBe('a')
  })
})
