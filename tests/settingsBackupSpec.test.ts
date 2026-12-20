import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { afterEach, beforeEach, expect, it } from 'vitest'
import { SettingsBackup } from '../src/main/settingsBackup'
import type { RegistryPort, RegistryValue } from '../src/main/settingsStores'
import type { AppSpec, BackupFile, CollectionSpec, FieldKind, StoreSpec } from '../src/shared/settingsBackup'
import { SETTINGS_SPEC } from '../src/shared/settingsSpec'
import type { AppView } from '../src/shared/types'

// The real field table, on two made-up PCs below one temporary folder: PC "b" is saved, and its backup is restored on PC
// "a", where every file also holds things the table does not name. No real settings and no registry are touched.

type Tree = Record<string, unknown>
type Pc = 'a' | 'b'

let dir: string
let regs: Record<Pc, Map<string, Map<string, RegistryValue>>>

beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), 'rulz-spec-'))
  regs = { a: new Map(), b: new Map() }
  for (let n = 0; n < 12; n++) {
    await mkdir(join(dir, 'disk', `folder ${n}`), { recursive: true })
    await writeFile(join(dir, 'disk', `file ${n}.exe`), '')
  }
  await mkdir(join(dir, 'launcher'))
})
afterEach(() => rm(dir, { recursive: true, force: true }))

const base = (pc: Pc, store: StoreSpec, app: string): string => join(dir, pc, store.place!.base, store.place!.base === 'install' ? app : '')
const fileOf = (pc: Pc, store: StoreSpec, app: string): string => join(base(pc, store, app), store.place!.rel)

/** A valid value of the kind; another number gives another value where the kind has more than one. */
function sample(kind: FieldKind, n: number): unknown {
  switch (kind.t) {
    case 'bool':
      return n % 2 === 0
    case 'int':
      return Math.min(kind.max, Math.ceil(kind.min) + n)
    case 'num':
      return n % 2 ? kind.max : kind.min
    case 'enum':
      return kind.values[n % kind.values.length]
    case 'text':
      return (kind.lines ? `Gr\u00fc\u00dfe ${n}\nline two` : `value ${n}`).slice(0, kind.max)
    case 'path':
      return join(dir, 'disk', kind.of === 'folder' ? `folder ${n}` : `file ${n}.exe`)
    case 'wslPath':
      return `/home/someone/place ${n}`
    case 'url':
      return n % 2 ? `http://nas.local:${1000 + n}` : `http://127.0.0.1:${1000 + n}`
    case 'list':
      return [sample(kind.of, n)]
  }
}

function put(tree: Tree, path: readonly string[], value: unknown): void {
  let t = tree
  for (const p of path.slice(0, -1)) t = (t[p] ??= {}) as Tree
  t[path.at(-1)!] = value
}
const get = (tree: unknown, path: readonly string[]): unknown => path.reduce<unknown>((t, p) => (t as Tree | undefined)?.[p], tree)

/** Puts a marker in every place of a secret path: '*' is each entry that is there, or a new one. */
function putSecret(tree: Tree, path: readonly string[], mark: string): void {
  const [first, ...rest] = path
  const keys = first !== '*' ? [first] : Object.keys(tree).filter((k) => typeof tree[k] === 'object' || !rest.length)
  for (const k of keys.length ? keys : ['any']) {
    if (!rest.length) tree[k] = mark
    else {
      if (typeof tree[k] !== 'object' || tree[k] === null) tree[k] = {}
      putSecret(tree[k] as Tree, rest, mark)
    }
  }
}

/** A key the table does not name, in every object. */
function putMarks(v: unknown, mark: () => string): void {
  if (typeof v !== 'object' || v === null) return
  for (const x of Object.values(v)) putMarks(x, mark)
  if (!Array.isArray(v)) (v as Tree)[mark()] = [mark(), { [mark()]: 1.5 }]
}

/** Entries 0 and 1 are on PC a; PC b has entry 1 with other values, and entry 2. */
function entries(coll: CollectionSpec, pc: Pc): unknown {
  const made = (pc === 'a' ? [0, 1] : [1, 2]).map((n) => {
    const entry: Tree = {}
    for (const f of coll.fields) {
      const same = coll.match?.some((m) => m.join() === f.path.join())
      // Folders from 5 on, away from those of the plain fields.
      put(entry, f.path, sample(f.kind, same ? 5 + n : pc === 'a' ? n : n + 1))
    }
    return [`entry ${n}`, entry] as const
  })
  return coll.shape === 'map' ? Object.fromEntries(made) : made.map(([, e]) => e)
}

let marks = 0
/** The live file of a store as text. `marked`: with secrets and unknown things in it. */
function liveText(store: StoreSpec, pc: Pc, marked: boolean): { text: string; tree: Tree } {
  const whole = store.collections?.find((c) => !c.path.length)
  let tree: Tree = whole ? (entries(whole, pc) as Tree) : {}
  const n = pc === 'a' ? 0 : 1
  for (const f of store.fields) put(tree, f.path, sample(f.kind, n))
  for (const c of store.collections ?? []) if (c.path.length) put(tree, c.path, entries(c, pc))
  for (const s of store.secrets) putSecret(tree, s, `SECRET${++marks}-of-${pc}`)
  if (store.format !== 'json') {
    if (marked) tree = { [`CANARY${++marks}x`]: `CANARY${++marks}x`, ...tree, [`CANARY${++marks}x`]: 1 }
    const lines = Object.entries(tree).map(([k, v]) => `${k}=${typeof v === 'boolean' ? (v ? 'True' : 'False') : v}`)
    return { tree, text: `${store.format === 'qtini' ? '[General]\r\n' : ''}${lines.join('\r\n')}${marked ? '\r\n; note' : '\r\n'}` }
  }
  if (marked) putMarks(tree, () => `CANARY${++marks}x`)
  // Spaced as no program would do it.
  return { tree, text: marked ? JSON.stringify(tree, null, 3).replace(/": /g, '" : ') : JSON.stringify(tree) }
}

/** A registry store's values by name ("sub/name"). */
function liveRegistry(store: StoreSpec, pc: Pc): Map<string, RegistryValue> {
  const out = new Map<string, RegistryValue>()
  for (const f of store.fields) {
    const v = sample(f.kind, pc === 'a' ? 0 : 1)
    out.set(f.path.join('/'), typeof v === 'number' && f.kind.t === 'int' ? { type: 'dword', data: v } : { type: 'sz', data: String(v) })
  }
  for (const s of store.secrets) out.set(s.map((p) => (p === '*' ? 'any' : p)).join('/'), { type: 'sz', data: `SECRET${++marks}-of-${pc}` })
  if (pc === 'a') out.set('Geometry', { type: 'other', data: `CANARY${++marks}x` })
  return out
}

function engine(pc: Pc, files: { save?: string; open?: string }): SettingsBackup {
  const registry: RegistryPort = {
    read: async (key) => {
      const values = regs[pc].get(key)
      return values ? new Map(values) : null
    },
    write: async (key, changes) => {
      const values = regs[pc].get(key)!
      for (const [n, v] of changes) {
        const there = [...values.keys()].find((k) => k.toLowerCase() === n.toLowerCase()) ?? n
        if (v) values.set(there, v)
        else values.delete(there)
      }
    }
  }
  return new SettingsBackup({
    spec: SETTINGS_SPEC,
    env: {},
    home: join(dir, pc, 'home'),
    appData: join(dir, pc, 'appData'),
    localAppData: join(dir, pc, 'localAppData'),
    registry,
    userData: join(dir, 'launcher'),
    launcherVersion: '1.45.0',
    now: () => 1_765_800_000_000,
    views: () => SETTINGS_SPEC.map((s) => ({ app: { id: s.appId, name: s.appId }, missing: false, installed: { dir: join(dir, pc, 'install', s.appId), version: 'v1.0.0' } }) as unknown as AppView),
    runsNow: async (ids) => new Map(ids.map((id) => [id, false])),
    anyBusy: () => false,
    setLock: () => undefined,
    holdLaunch: () => undefined,
    saveDialog: async () => files.save ?? null,
    openDialog: async () => files.open ?? null
  })
}

const stores = (SETTINGS_SPEC as readonly AppSpec[]).flatMap((a) => a.stores.map((store) => ({ app: a.appId, store, name: `${a.appId} ${store.id}` })))

/** Everything that is on a PC, as text. */
async function contents(pc: Pc): Promise<Record<string, string>> {
  const out: Record<string, string> = {}
  for (const { app, store, name } of stores) {
    out[name] = store.format === 'registry' ? JSON.stringify([...regs[pc].get(store.key!)!].sort()) : await readFile(fileOf(pc, store, app), 'utf8')
  }
  return out
}

it('every store of the real table: saved, restored with all rows ticked, and undone to the same bytes', async () => {
  const want: Record<string, Tree> = {}
  for (const pc of ['a', 'b'] as const) {
    for (const { app, store, name } of stores) {
      if (store.format === 'registry') {
        regs[pc].set(store.key!, liveRegistry(store, pc))
        continue
      }
      const { text, tree } = liveText(store, pc, pc === 'a')
      if (pc === 'b') want[name] = tree
      await mkdir(dirname(fileOf(pc, store, app)), { recursive: true })
      await writeFile(fileOf(pc, store, app), text)
    }
  }
  const before = await contents('a')

  // Saving: every field of the table goes in, no secret and nothing unknown does (from either PC).
  for (const pc of ['a', 'b'] as const) {
    const file = join(dir, `${pc}.json`)
    const saved = await engine(pc, { save: file }).backup()
    if (!saved.ok) throw new Error(saved.message)
    expect(saved.apps.filter((a) => a.problem)).toEqual([])
    // In a map of entries, the unknown thing on PC a looks like an entry, and is none.
    expect(saved.apps.flatMap((a) => a.leftOut)).toEqual(pc === 'b' ? [] : ['Load settings per model (one entry)', 'Sampling per model (one entry)'])
    const text = await readFile(file, 'utf8')
    expect(text).not.toMatch(/CANARY|SECRET/)
    const backup = JSON.parse(text) as BackupFile
    for (const { app, store, name } of stores) {
      const s = backup.apps.find((a) => a.id === app)!.stores[store.id]
      expect(Object.keys(s.fields), name).toHaveLength(store.fields.length)
      for (const c of store.collections ?? []) expect(s.collections![c.path.join('/')].map((e) => Object.keys(e.fields).length), name).toEqual([c.fields.length, c.fields.length])
    }
  }
  expect(await contents('a')).toEqual(before)

  // Restoring the backup of PC b on PC a.
  const e = engine('a', { open: join(dir, 'b.json') })
  const opened = await e.preview()
  if (!opened.ok) throw new Error(opened.message)
  const { preview } = opened
  expect(preview.apps.map((a) => [a.appId, a.state, a.skipped])).toEqual(SETTINGS_SPEC.map((s) => [s.appId, 'ready', []]))
  const choices = preview.apps.map((a) => ({ appId: a.appId, rows: a.rows.map((r) => r.id), newerOk: false, closedByOwner: false }))
  const done = await e.restore(preview.confirmId, choices)
  expect(done.error).toBeNull()
  expect(done.apps.filter((a) => !a.ok || a.message !== null || a.changed === 0)).toEqual([])

  const after = await contents('a')
  for (const { store, name } of stores) {
    expect(after[name], name).not.toBe(before[name])
    const marksIn = (t: string): string[] => (t.match(/(?:CANARY|SECRET)\d+/g) ?? []).sort()
    expect(marksIn(after[name]), name).toEqual(marksIn(before[name]))
    if (store.format !== 'json') continue
    const now = JSON.parse(after[name]) as unknown
    for (const f of store.fields) expect(get(now, f.path), `${name} ${f.path.join('.')}`).toEqual(get(want[name], f.path))
    for (const c of store.collections ?? []) {
      // Entry 1 was there and has the new values; entry 2 is new; entry 0 is as it was.
      const list = Object.entries(get(now, c.path) as Tree).filter(([k]) => !k.startsWith('CANARY'))
      const b = Object.entries(get(want[name], c.path) as Tree)
      expect(list, name).toHaveLength(3)
      for (const f of c.fields) {
        expect(get(list[1][1], f.path), `${name} ${f.label}`).toEqual(get(b[0][1], f.path))
        expect(get(list[2][1], f.path), `${name} ${f.label}`).toEqual(get(b[1][1], f.path))
      }
    }
  }

  // The same backup again has nothing left to do.
  const again = await e.preview()
  if (!again.ok) throw new Error(again.message)
  expect(again.preview.apps.filter((a) => a.state !== 'same' || a.rows.length)).toEqual([])

  const view = await e.undoView()
  const undone = await e.undo(view!.confirmId, [])
  expect(undone.error).toBeNull()
  expect(undone.apps.filter((a) => !a.ok || a.kept.length || a.message !== null)).toEqual([])
  expect(await contents('a')).toEqual(before)
}, 30_000)

it('every "create" store is made from nothing, and undone to nothing', async () => {
  for (const { app, store } of stores) {
    if (store.format === 'registry') regs.b.set(store.key!, liveRegistry(store, 'b'))
    else {
      await mkdir(dirname(fileOf('b', store, app)), { recursive: true })
      await writeFile(fileOf('b', store, app), liveText(store, 'b', false).text)
    }
    // The apps are installed on PC a, and were never started.
    await mkdir(join(dir, 'a', 'install', app), { recursive: true })
  }
  const file = join(dir, 'b.json')
  expect(await engine('b', { save: file }).backup()).toMatchObject({ ok: true })
  const e = engine('a', { open: file })
  const opened = await e.preview()
  if (!opened.ok) throw new Error(opened.message)
  const { preview } = opened
  await e.restore(preview.confirmId, preview.apps.map((a) => ({ appId: a.appId, rows: a.rows.map((r) => r.id), newerOk: false, closedByOwner: false })))
  const there = async (): Promise<string[]> => {
    const out: string[] = []
    for (const { app, store, name } of stores) {
      if (store.format !== 'registry' && (await readFile(fileOf('a', store, app)).then(() => true, () => false))) out.push(name)
    }
    return out
  }
  expect(await there()).toEqual(stores.filter((s) => s.store.missing === 'create' && s.store.format !== 'registry').map((s) => s.name))
  expect(regs.a.size).toBe(0)
  const view = await e.undoView()
  expect((await e.undo(view!.confirmId, [])).apps.filter((a) => !a.ok || a.kept.length)).toEqual([])
  expect(await there()).toEqual([])
}, 30_000)
