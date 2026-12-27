// Who may call, what a call may contain, the paste question, and one operation at a time.
import * as fs from 'node:fs'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { describe, expect, it, vi } from 'vitest'
import type { OperationProgress, OperationResult, PasteCheck, Result } from '../../src/shared/types'
import type { ClipboardFiles } from '../../src/main/clipboard'
import { createHandlers, registerIpc, type IpcDeps } from '../../src/main/ipc'
import { FolderReader } from '../../src/main/listing'
import { OperationQueue } from '../../src/main/operationQueue'
import { Git } from '../../src/main/git'
import { Searches } from '../../src/main/search'
import { loadSettings } from '../../src/main/settings'
import { Thumbnails } from '../../src/main/thumbnails'
import { isTrustedSender, isTrustedUrl } from '../../src/main/trust'
import { FolderWatchers } from '../../src/main/watch'
import { World } from './helpers'

const none = async (): Promise<Set<string>> => new Set()

function app(w = new World(), change: Partial<IpcDeps> = {}) {
  const clip = { now: null as ClipboardFiles | null, cleared: 0 }
  const sent: [number, OperationProgress | null][] = []
  const opened: string[] = []
  const pins: string[][] = []
  const views: object[] = []
  const drags: string[][] = []
  const queue = new OperationQueue({ send: (id, p) => sent.push([id, p]) })
  const watchers = new FolderWatchers({ watch: () => ({ close: () => undefined, on: () => undefined }), notify: () => undefined })
  const handlers = createHandlers({
    fs: w.real,
    reader: new FolderReader(w.real, none),
    engine: w.engine(),
    queue,
    clipboard: {
      read: async () => clip.now,
      write: async (f) => void (clip.now = f),
      clearIfSame: async () => void clip.cleared++
    },
    watchers,
    searches: new Searches({ fs: w.real, hiddenNames: none }, () => undefined),
    thumbnails: new Thumbnails({ fs: w.real, make: async () => 'data:' }),
    git: new Git({ fs: w.real, run: async () => ({ code: 0, stdout: Buffer.alloc(0), timedOut: false }), env: {}, releaseFolder: () => () => undefined }),
    settings: loadSettings(join(w.root, 'settings.json')),
    settingsChanged: () => undefined,
    pinsChanged: (p) => pins.push([...p]),
    viewsChanged: (v) => views.push(v),
    startDrag: async (_id, paths) => void drags.push(paths),
    problemsLeft: () => undefined,
    places: () => [],
    drives: async () => [],
    startFolder: () => w.c,
    newWindow: (f) => opened.push(`window ${f}`),
    openPath: async (p) => {
      opened.push(p)
      return p.endsWith('.odd') ? 'No application is associated' : ''
    },
    shortcutTarget: (p) => (p.endsWith('folder.lnk') ? w.d : p.endsWith('file.lnk') ? join(w.c, 'a.txt') : null),
    showInExplorer: () => undefined,
    writeText: (t) => opened.push(t),
    openHelp: async () => undefined,
    ...change
  })
  const call = <T>(name: string, ...args: unknown[]): Promise<T> => Promise.resolve(handlers.calls[name](1, ...args)) as Promise<T>
  return { w, clip, sent, pins, views, drags, opened, queue, handlers, call }
}

describe('who may call', () => {
  const index = 'C:\\app\\out\\renderer\\index.html'
  const page = { indexHtml: index }
  const url = pathToFileURL(index).href

  it('only the top frame of the app page', () => {
    const top = { url: `${url}?theme=dark`, parent: null }
    expect(isTrustedSender({ senderFrame: top }, top, page)).toBe(true)
    expect(isTrustedSender({ senderFrame: { ...top } }, top, page)).toBe(false)
    expect(isTrustedSender({ senderFrame: null }, top, page)).toBe(false)
    const child = { url, parent: top }
    expect(isTrustedSender({ senderFrame: child }, child, page)).toBe(false)
    const evil = { url: 'https://evil.example/', parent: null }
    expect(isTrustedSender({ senderFrame: evil }, evil, page)).toBe(false)
    expect(isTrustedUrl(url.replace('index', 'other'), page)).toBe(false)
    expect(isTrustedUrl('http://localhost:5173/x', { ...page, devUrl: 'http://localhost:5173' })).toBe(true)
    expect(isTrustedUrl('http://localhost:5173@evil.example/', { ...page, devUrl: 'http://localhost:5173' })).toBe(false)
  })

  it('every channel checks it', async () => {
    const listeners = new Map<string, (event: unknown, ...args: unknown[]) => unknown>()
    const { handlers } = app()
    registerIpc({ handle: (c, l) => void listeners.set(c, l) }, handlers.calls, (e) => (e === 'mine' ? 1 : null))
    expect(listeners.size).toBe(29)
    for (const listener of listeners.values()) expect(() => listener('other')).toThrow('did not come from the app window')
    expect(listeners.get('files:places')!('mine')).toEqual([])
  })

  it('has a handler for every call in the preload', () => {
    const preload = fs.readFileSync(join(__dirname, '../../src/preload/index.ts'), 'utf8')
    const names = [...preload.matchAll(/call\('(\w+)'\)/g)].map((m) => m[1]).sort()
    expect(names).toEqual(Object.keys(app().handlers.calls).sort())
  })
})

describe('arguments', () => {
  it('a wrong one is a sentence or an error, never an action', async () => {
    const { w, call } = app()
    const a = w.write(join(w.c, 'a.txt'))
    const bad: [string, ...unknown[]][] = [
      ['list', 5],
      ['newFolder', 'relative'],
      ['rename', a, { toString: () => 'b.txt' }],
      ['rename', a, '..\\b.txt'],
      ['recycle', a],
      ['recycle', []],
      ['recycle', [a, 'relative']],
      ['clipboardSet', 'delete', [a]],
      ['open', 'C:'],
      ['pasteCheck', null],
      ['paste', null, 'replace'],
      ['paste', {}, 'overwrite']
    ]
    for (const args of bad) expect(await call(...args), args[0]).toEqual({ ok: false, error: expect.any(String) })
    expect(w.trashed).toEqual([])
    expect(w.names(w.c)).toEqual(['a.txt'])
    await expect((async () => call('showInExplorer', 'x'))()).rejects.toThrow()
    await expect((async () => call('searchStart', 1, w.c, 'x'))()).rejects.toThrow()
  })

  it('opens files with Windows, and folders and shortcuts to folders here', async () => {
    const { w, call, opened } = app()
    const a = w.write(join(w.c, 'a.txt'))
    expect(await call('open', w.d)).toEqual({ ok: true, value: { folder: w.d } })
    expect(await call('open', w.write(join(w.c, 'folder.lnk')))).toEqual({ ok: true, value: { folder: w.d } })
    expect(opened).toEqual([])
    expect(await call('open', a)).toEqual({ ok: true, value: { folder: null } })
    expect(await call('open', w.write(join(w.c, 'file.lnk')))).toEqual({ ok: true, value: { folder: null } })
    expect(opened).toEqual([a, join(w.c, 'file.lnk')])
    expect(await call('open', w.write(join(w.c, 'x.odd')))).toMatchObject({ ok: false, error: expect.stringContaining('no program') })
    expect(await call('open', join(w.c, 'none'))).toMatchObject({ ok: false, error: expect.stringContaining('could not be found') })
  })
})

describe('paste', () => {
  type Check = Result<PasteCheck>
  type Done = Result<OperationResult>

  it('works from what main itself read, not from what the window sends', async () => {
    const { w, clip, call } = app()
    const a = w.write(join(w.c, 'a.txt'), 'new')
    const other = w.write(join(w.c, 'other.txt'))
    w.write(join(w.d, 'a.txt'), 'old')
    clip.now = { mode: 'copy', paths: [a] }
    const check = await call<Check>('pasteCheck', w.d)
    if (!check.ok) throw new Error(check.error)
    expect(check.value).toEqual({ id: expect.any(Number), mode: 'copy', sources: [a], target: w.d, conflicts: [{ name: 'a.txt', isFolder: false }] })

    for (const forged of [
      { ...check.value, mode: 'move' },
      { ...check.value, sources: [other] },
      { ...check.value, target: w.root }
    ]) {
      await call('pasteCheck', w.d)
      expect((await call<Done>('paste', forged, 'replace')).ok).toBe(false)
    }
    expect(w.names(w.c)).toEqual(['a.txt', 'other.txt'])

    // an invented conflict does not count: the file came after the question
    fs.unlinkSync(join(w.d, 'a.txt'))
    const fresh = await call<Check>('pasteCheck', w.d)
    w.write(join(w.d, 'a.txt'), 'someone else')
    if (!fresh.ok) throw new Error(fresh.error)
    const done = await call<Done>('paste', { ...fresh.value, conflicts: check.value.conflicts }, 'replace')
    expect(done).toMatchObject({ ok: true, value: { created: [], problems: [{ path: a }] } })
    expect(w.read(join(w.d, 'a.txt'))).toBe('someone else')
    expect((await call<Done>('paste', fresh.value, 'replace')).ok).toBe(false) // one paste per question
    expect(w.trashed).toEqual([])
  })

  it('empties the clipboard only after a move that was pasted completely', async () => {
    const { w, clip, call } = app()
    const a = w.write(join(w.c, 'a.txt'))
    const run = async (mode: 'copy' | 'move', paths: string[], choice = 'skip'): Promise<number> => {
      clip.now = { mode, paths }
      const check = await call<Check>('pasteCheck', w.d)
      if (check.ok) await call('paste', check.value, choice)
      return clip.cleared
    }
    expect(await run('copy', [a])).toBe(0)
    expect(await run('move', [a])).toBe(0) // skipped, as it is there already
    expect(await run('move', [a, join(w.c, 'none')], 'keep-both')).toBe(0)
    expect(await run('move', [w.write(join(w.c, 'b.txt'))])).toBe(1)
  })

  it('says null when there are no files, and passes on that the clipboard failed', async () => {
    const { w, call } = app()
    expect(await call('pasteCheck', w.d)).toEqual({ ok: true, value: null })
    expect(await call('pasteCheck', join(w.d, 'none'))).toMatchObject({ ok: false })
  })
})

describe('files dropped into the app', () => {
  it('an answer counts only for the names it was asked about, also with another question open', async () => {
    const { w, call } = app()
    const a = w.write(join(w.c, 'a.txt'), 'new')
    const b = w.write(join(w.c, 'b.txt'), 'new')
    const one = await call<Result<PasteCheck>>('dropCheck', [a], w.d)
    w.write(join(w.d, 'a.txt'), 'came later')
    const two = await call<Result<PasteCheck>>('dropCheck', [a], w.d)
    const three = await call<Result<PasteCheck>>('dropCheck', [b], w.d)
    if (!one.ok || !two.ok || !three.ok) throw new Error('no answer')
    expect(await call('paste', one.value, 'replace')).toMatchObject({ ok: true, value: { created: [], problems: [{ path: a }] } })
    expect(w.read(join(w.d, 'a.txt'))).toBe('came later')
    expect(await call('paste', three.value, 'keep-both')).toMatchObject({ ok: true, value: { problems: [] } })
    expect(await call('paste', three.value, 'keep-both')).toMatchObject({ ok: false })
  })

  it('knows the folder they are in by another name too', async () => {
    const { w, call } = app()
    const a = w.write(join(w.c, 'a.txt'))
    fs.symlinkSync(w.c, join(w.d, 'way'), 'junction')
    expect(await call('dropCheck', [join(w.d, 'way', 'a.txt')], w.c)).toMatchObject({ ok: true, value: { sources: [] } })
    expect(await call('dropCheck', [a], join(w.d, 'way'))).toMatchObject({ ok: true, value: { sources: [] } })
  })

  it('are copied, with the question for a name that is taken; what is there already is left out', async () => {
    const { w, clip, call } = app()
    const a = w.write(join(w.c, 'a.txt'), 'new')
    const b = w.write(join(w.d, 'b.txt'))
    w.write(join(w.d, 'a.txt'), 'old')
    clip.now = { mode: 'move', paths: [b] } // what is on the clipboard has no say
    const check = await call<Result<PasteCheck>>('dropCheck', [a, b, w.d], w.d)
    if (!check.ok) throw new Error(check.error)
    expect(check.value).toEqual({ id: expect.any(Number), mode: 'copy', sources: [a], target: w.d, conflicts: [{ name: 'a.txt', isFolder: false }] })
    expect(await call('paste', { ...check.value, mode: 'move' }, 'replace')).toMatchObject({ ok: false })
    const again = await call<Result<PasteCheck>>('dropCheck', [a], w.d)
    if (!again.ok) throw new Error(again.error)
    expect(await call('paste', again.value, 'keep-both')).toMatchObject({ ok: true, value: { problems: [] } })
    expect(w.read(a)).toBe('new')
    expect(w.read(join(w.d, 'a.txt'))).toBe('old')
    expect(w.names(w.d)).toHaveLength(3)
    expect(clip.cleared).toBe(0)
    for (const bad of [[[], w.d], [['a.txt'], w.d], [[a], a], [[a], 'x']]) expect(await call('dropCheck', ...bad)).toMatchObject({ ok: false })
  })
})

describe('one operation at a time', () => {
  it('others wait, and each window sees only its own', async () => {
    const sent: string[] = []
    const queue = new OperationQueue({ send: (id, p) => sent.push(`${id} ${p ? p.kind : null}`), now: () => 0 })
    let finish: () => void = () => undefined
    const ran: string[] = []
    const done: OperationResult = { created: [], problems: [], cancelled: false }
    const one = queue.run(1, 'copy', 'D:\\', async () => {
      ran.push('one')
      await new Promise<void>((r) => (finish = r))
      return done
    })
    const two = queue.run(2, 'recycle', null, async () => (ran.push('two'), done))
    await new Promise((r) => setTimeout(r, 10))
    expect(ran).toEqual(['one'])
    expect(sent).toEqual(['1 copy', '2 recycle'])
    expect(queue.busy).toBe(true)
    finish()
    await Promise.all([one, two])
    await queue.idle()
    expect(ran).toEqual(['one', 'two'])
    expect(sent.slice(-2)).toEqual(['1 null', '2 null'])
    expect(queue.busy).toBe(false)
  })

  it('a waiting one can be cancelled by its own window, and one that throws does not block the next', async () => {
    const ids: string[] = []
    const queue = new OperationQueue({ send: (_id, p) => p && ids.push(p.id) })
    const first = queue.run(1, 'copy', null, async () => Promise.reject(new Error('boom')))
    const work = vi.fn()
    const second = queue.run(2, 'copy', null, work)
    queue.cancel(1, ids[1])
    queue.cancel(2, ids[1])
    await expect(first).rejects.toThrow('boom')
    expect(await second).toEqual({ created: [], problems: [], cancelled: true })
    expect(work).not.toHaveBeenCalled()
    queue.cancelAll()
    await queue.idle()
  })

  it('cancelOperation reaches the running engine', async () => {
    const w = new World()
    Object.assign(w.deps, { largeFile: 1000, pieceSize: 100 })
    const { clip, sent, call } = app(w)
    clip.now = { mode: 'copy', paths: [w.write(join(w.c, 'big'), Buffer.alloc(3_000_000))] }
    const check = await call<Result<PasteCheck>>('pasteCheck', w.d)
    const paste = call<Result<OperationResult>>('paste', check.ok && check.value, 'skip')
    await vi.waitFor(() => expect(sent.length).toBeGreaterThan(1))
    await call('cancelOperation', sent[0][1]!.id)
    expect(await paste).toMatchObject({ ok: true, value: { cancelled: true } })
    expect(w.names(w.d)).toEqual([])
    expect(sent.at(-1)).toEqual([1, null])
  })
})

describe('dragging files to other apps', () => {
  it('hands over full paths, one drag at a time, and no name that Windows would take for another file', async () => {
    let end: () => void = () => undefined
    const { w, call, drags } = app()
    const [a, b] = [join(w.c, 'a.txt'), join(w.c, 'b')]
    expect(await call('dragOut', [a, b])).toEqual({ ok: true, value: null })
    expect(drags).toEqual([[a, b]])
    for (const bad of [[], ['a.txt'], [a, `${b}.`], 'x']) expect(await call('dragOut', bad)).toMatchObject({ ok: false })
    expect(drags).toHaveLength(1)
    const started: string[][] = []
    let wanted: () => boolean = () => false
    const slow = app(new World(), { startDrag: (_id, p, w2) => ((wanted = w2), started.push(p), new Promise<void>((r) => (end = r))) })
    const first = slow.call('dragOut', [a])
    await slow.call('dragOut', [b])
    expect(started).toEqual([[a]])
    expect(wanted()).toBe(true)
    await slow.call('dragCancel')
    expect(wanted()).toBe(false)
    end()
    await first
    void slow.call('dragOut', [b])
    expect(started).toEqual([[a], [b]])
    expect(wanted()).toBe(true)
    end()
  })
})

describe('the view of each folder', () => {
  it('is kept in the file, tells every window, and follows a rename made here', async () => {
    const { w, call, views } = app()
    for (const n of ['a', 'a/in', 'ab']) fs.mkdirSync(join(w.c, n))
    const at = (n: string): string => join(w.c, n).toLowerCase()
    await call('setFolderView', join(w.c, 'a\\in'), 'icons')
    await call('setFolderView', join(w.c, 'ab'), 'icons')
    await call('setFolderView', join(w.c, 'A'), 'icons')
    expect(await call('setFolderView', join(w.c, 'a'), 'details')).toEqual({ ok: true, value: null })
    expect(views.at(-1)).toEqual({ [at('a\\in')]: 'icons', [at('ab')]: 'icons', [at('a')]: 'details' })
    await call('rename', join(w.c, 'a'), 'New')
    const after = { [at('ab')]: 'icons', [at('new\\in')]: 'icons', [at('new')]: 'details' }
    expect(views.at(-1)).toEqual(after)
    expect(loadSettings(join(w.root, 'settings.json')).get().folderViews).toEqual(after)
    expect(await call('setFolderView', w.c, 'x')).toMatchObject({ ok: false })
    expect(await call('setFolderView', 'nowhere', 'icons')).toMatchObject({ ok: false })
  })
})

describe('pinned folders', () => {
  it('are added once, kept in the file, and unpinned even when the folder is gone', async () => {
    const { w, call, pins } = app()
    const a = join(w.c, 'a')
    fs.mkdirSync(a)
    expect(await call('pin', a, true)).toEqual({ ok: true, value: null })
    await call('pin', a.toUpperCase(), true)
    await call('pin', w.d, true)
    expect(pins.at(-1)).toEqual([a, w.d])
    expect(loadSettings(join(w.root, 'settings.json')).get().pinned).toEqual([a, w.d])
    expect(await call('pin', w.write(join(w.c, 'f.txt')), true)).toMatchObject({ ok: false })
    fs.rmdirSync(a)
    await call('pin', a, false)
    expect(pins.at(-1)).toEqual([w.d])
  })

  it('say so when they cannot be saved', async () => {
    const w = new World()
    const { call, pins } = app(w, { settings: loadSettings(join(w.root, 'not there', 'settings.json')) })
    const error = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    expect(await call('pin', w.c, true)).toMatchObject({ ok: false, error: expect.stringMatching(/could not be saved/) })
    expect(pins).toEqual([[w.c]])
    error.mockRestore()
  })

  it('follow a folder that is renamed here, with what is pinned inside it, but not a neighbour', async () => {
    const { w, call, pins } = app()
    for (const n of ['a', 'a/in', 'ab']) fs.mkdirSync(join(w.c, n))
    for (const n of ['a', 'a\\in', 'ab']) await call('pin', join(w.c, n), true)
    await call('rename', join(w.c, 'a'), 'new')
    expect(pins.at(-1)).toEqual(['new', 'new\\in', 'ab'].map((n) => join(w.c, n)))
  })
})
