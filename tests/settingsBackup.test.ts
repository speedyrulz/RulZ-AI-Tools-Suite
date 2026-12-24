import { existsSync } from 'node:fs'
import { mkdir, mkdtemp, readdir, readFile, rm, symlink, unlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { compareShownVersions, readBackupText, SettingsBackup, UNDO_FILE, type SettingsBackupDeps } from '../src/main/settingsBackup'
import type { RegistryPort, RegistryValue } from '../src/main/settingsStores'
import { listOnlyText } from '../src/shared/settingsBackupText'
import { BACKUP_MAX_BYTES, type AppSpec, type BackupFile, type FieldSpec, type RestoreAppView, type RestoreChoice, type RestorePreview, type StoreSpec } from '../src/shared/settingsBackup'
import { pathId } from '../src/shared/settingsCheck'
import { CONFIRM_TTL_MS } from '../src/main/cleanup'
import { CATALOG } from '../src/shared/catalog'
import type { AppView, CatalogApp, InstalledInfo } from '../src/shared/types'

// Every place here is below one temporary folder, and the registry is a Map: nothing of this PC is read or written.

const auto = (path: string, kind: FieldSpec['kind'], more: Partial<FieldSpec> = {}): FieldSpec => ({ path: path.split('.'), kind, cls: 'auto', label: path, ...more })
const ask = (path: string, kind: FieldSpec['kind'], more: Partial<FieldSpec> = {}): FieldSpec => ({ ...auto(path, kind, more), cls: 'confirm' })
const text = { t: 'text', max: 200 } as const
const bool = { t: 'bool' } as const
const int = { t: 'int', min: 0, max: 100000 } as const
const num = { t: 'num', min: 0, max: 10 } as const
const folder = { t: 'path', of: 'folder' } as const

const MAIN: StoreSpec = {
  id: 'settings',
  label: 'Settings',
  format: 'json',
  place: { base: 'appData', rel: 'Alpha/settings.json', env: { name: 'ALPHA_HOME', is: 'dir', rel: 'settings.json' } },
  missing: 'startOnce',
  recoverySibling: '.bak',
  fields: [
    auto('theme', { t: 'enum', values: ['dark', 'light'] }),
    auto('ui.scale', num),
    auto('note', { t: 'text', max: 500, lines: true }, { emptyOk: true }),
    auto('out', folder, { emptyOk: true }),
    auto('server', { t: 'url' }),
    auto('urls', { t: 'url', lines: true }),
    auto('limit', int, { nullOk: true }),
    ask('port', int, { warn: 'Belongs to one PC.' }),
    ask('bind', { t: 'enum', values: ['localhost', 'lan'] }, { needs: { path: ['apiKey'], why: 'It needs an access key first.' } }),
    ask('gpu.kind', { t: 'enum', values: ['cpu', 'gpu'] }, { group: 'Graphics card' }),
    ask('gpu.index', int, { group: 'Graphics card' }),
    ask('gpu.name', text, { group: 'Graphics card' }),
    ask('inbox', folder, { emptyOk: true })
  ],
  collections: [
    {
      path: ['servers'],
      shape: 'list',
      label: 'Servers',
      maxItems: 4,
      match: [['url']],
      fields: [auto('url', { t: 'url' }), auto('name', text), auto('weight', num), auto('mirror', { t: 'url' }), ask('auto', bool)],
      required: [['url'], ['name']],
      onNew: 'add',
      newDefaults: { enabled: true, env: [] },
      newId: { path: ['id'], form: 'hex8' }
    },
    {
      path: ['models'],
      shape: 'map',
      label: 'Models',
      maxItems: 5,
      keyMax: 40,
      fields: [auto('temp', num), auto('sys', text)],
      required: [['temp']],
      onNew: 'add'
    },
    {
      path: ['roots'],
      shape: 'list',
      label: 'Folders',
      maxItems: 9,
      match: [['path']],
      fields: [auto('path', folder), auto('label', text)],
      required: [['path']],
      onNew: 'confirm',
      noOverlap: ['path'],
      noOverlapWith: [['inbox']],
      newId: { path: ['id'], form: 'hex8' }
    }
  ],
  secrets: [['apiKey'], ['servers', '*', 'token'], ['models', '*', 'args'], ['hooks', '*']]
}
const PRESETS: StoreSpec = {
  id: 'presets',
  label: 'Presets',
  format: 'json',
  place: { base: 'appData', rel: 'Alpha/presets.json' },
  missing: 'create',
  fields: [],
  collections: [{ path: [], shape: 'list', label: 'Presets', maxItems: 50, match: [['name']], fields: [auto('name', text), auto('temp', num)], required: [['name']], onNew: 'add', newId: { path: ['id'], form: 'uuid' } }],
  secrets: []
}
const SPEC: AppSpec[] = [
  { appId: 'alpha', stores: [MAIN, PRESETS], notIncluded: '' },
  {
    appId: 'tour',
    stores: [{ id: 'ini', label: 'Settings', format: 'ini', place: { base: 'appData', rel: 'Tour/settings.ini' }, missing: 'create', fields: [auto('theme', text), auto('loser', { t: 'enum', values: [0, 1, 3] }), auto('shuffle', bool)], secrets: [['pass']] }],
    notIncluded: ''
  },
  {
    appId: 'org',
    stores: [{ id: 'qt', label: 'Look', format: 'qtini', place: { base: 'localAppData', rel: 'Org/settings.ini' }, missing: 'create', fields: [auto('theme', text)], secrets: [['login']] }],
    notIncluded: ''
  },
  {
    appId: 'clip',
    stores: [{ id: 'reg', label: 'Settings', format: 'registry', key: 'Software\\Clip\\Clip', missing: 'startOnce', fields: [auto('ui.theme', text), auto('volume', int), auto('muted', bool), auto('span', num)], secrets: [['login']] }],
    notIncluded: ''
  },
  { appId: 'local', stores: [{ id: 's', label: 'Settings', format: 'json', place: { base: 'install', rel: '.local.json' }, missing: 'create', fields: [auto('theme', text)], secrets: [] }], notIncluded: '' }
]

let dir: string
let at: (...p: string[]) => string
let reg: Map<string, RegistryValue> | null
let regWrites: number
let running: Record<string, boolean | null>
let versions: Record<string, string | null>
let gone: Set<string>
let busy: boolean
let clock: number
let locks: string[]
let openPath: string | null
let savePath: string | null
let logs: string[]

/** Runs before each answer of runsNow: a test changes the world in the middle of a restore with it. */
let onRuns: (id: string, call: number) => void | Promise<void>
let runsCalls: number

const port: RegistryPort = {
  read: async () => (reg ? new Map(reg) : null),
  write: async (_key, changes) => {
    regWrites++
    reg ??= new Map()
    for (const [n, v] of changes) {
      if (v) reg.set(n, v)
      else reg.delete(n)
    }
  }
}

function engine(more: Partial<SettingsBackupDeps> = {}): SettingsBackup {
  return new SettingsBackup({
    spec: SPEC,
    env: {},
    home: at('home'),
    appData: at('roaming'),
    localAppData: at('localapp'),
    registry: port,
    userData: at('launcher'),
    launcherVersion: '1.45.0',
    now: () => clock,
    views: () =>
      SPEC.map(
        (s) => ({ app: { id: s.appId, name: s.appId.toUpperCase() }, missing: false, installed: gone.has(s.appId) ? null : { dir: at('apps', s.appId), version: versions[s.appId] ?? 'v1.0.0' } }) as unknown as AppView
      ),
    runsNow: async (ids) => {
      await onRuns(ids.join('+'), ++runsCalls)
      return new Map(ids.map((id) => [id, running[id] === undefined ? false : running[id]]))
    },
    anyBusy: () => busy,
    setLock: (on) => locks.push(`lock ${on}`),
    holdLaunch: (ids) => locks.push(`hold ${ids ? ids.join('+') : 'none'}`),
    saveDialog: async () => savePath,
    openDialog: async () => openPath,
    log: (m) => logs.push(m),
    stepMs: 3000,
    ...more
  })
}

const LIVE = (): string => at('roaming', 'Alpha', 'settings.json')
const PRESET_FILE = (): string => at('roaming', 'Alpha', 'presets.json')
const TOUR = (): string => at('roaming', 'Tour', 'settings.ini')
const UNDO = (): string => at('launcher', UNDO_FILE)

async function put(file: string, content: string | Buffer): Promise<void> {
  await mkdir(dirname(file), { recursive: true })
  await writeFile(file, content)
}
const read = (file: string): Promise<string> => readFile(file, 'utf8')

type Fields = Record<string, unknown>
/** A backup file for one app's stores. Values given as text in `raw` go in as they are. */
const backupOf = (apps: Record<string, Record<string, { fields?: Fields; collections?: Record<string, unknown[]> }>>, version: string | null = 'v1.0.0'): string =>
  JSON.stringify({ format: 'rulz-settings-backup', version: 1, createdAt: '2026-12-15T10:00:00.000Z', launcher: '1.45.0', apps: Object.entries(apps).map(([id, stores]) => ({ id, version, stores })) })

async function open(e: SettingsBackup, content: string | Buffer): Promise<RestorePreview> {
  openPath = at('in', 'backup.json')
  await put(openPath, content)
  const a = await e.preview()
  if (!a.ok) throw new Error(a.message)
  return a.preview
}
const choice = (appId: string, rows: string[] = [], more: Partial<RestoreChoice> = {}): RestoreChoice => ({ appId, rows, newerOk: false, closedByOwner: false, ...more })
const app = (p: RestorePreview, id: string): RestoreAppView => p.apps.find((a) => a.appId === id)!
const row = (p: RestorePreview, label: string, id = 'alpha') => app(p, id).rows.find((r) => r.label === label)!
/** Opens a backup with these fields of the main store, and restores it with the rows of these labels ticked. */
async function restoreMain(e: SettingsBackup, store: { fields?: Fields; collections?: Record<string, unknown[]> }, labels: string[] = []) {
  const p = await open(e, backupOf({ alpha: { settings: store } }))
  const r = await e.restore(p.confirmId, [choice('alpha', labels.map((l) => row(p, l).id))])
  return { preview: app(p, 'alpha'), result: r.apps[0], error: r.error }
}
async function undoAll(e: SettingsBackup, closed: string[] = []) {
  const v = await e.undoView()
  if (!v) throw new Error('nothing to undo')
  return e.undo(v.confirmId, closed)
}

beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), 'rulz-settings-'))
  at = (...p) => join(dir, ...p)
  for (const d of ['roaming', 'localapp', 'home', 'launcher', 'in', 'models', join('models', 'sub'), 'models2', join('apps', 'local')]) await mkdir(at(d), { recursive: true })
  reg = new Map()
  regWrites = 0
  running = {}
  versions = {}
  gone = new Set()
  busy = false
  clock = new Date(2026, 11, 15, 12).getTime()
  locks = []
  logs = []
  openPath = savePath = null
  onRuns = () => undefined
  runsCalls = 0
})
afterEach(() => rm(dir, { recursive: true, force: true }))

describe('opening a backup', () => {
  it('refuses what is not one', () => {
    const good = JSON.parse(backupOf({})) as BackupFile
    expect(readBackupText(JSON.stringify(good))).toMatchObject({ createdAt: '2026-12-15T10:00:00.000Z', launcher: '1.45.0', apps: [] })
    expect(readBackupText('{')).toMatch(/damaged/)
    expect(readBackupText(JSON.stringify({ ...good, version: 2 }))).toMatch(/newer launcher/)
    for (const bad of [{ ...good, format: 'x' }, { ...good, version: 0 }, { ...good, version: '1' }, { ...good, apps: {} }, [], null, 5, { ...good, apps: Array.from({ length: 300 }, () => ({})) }]) {
      expect(readBackupText(JSON.stringify(bad))).toMatch(/not a settings backup/)
    }
    expect(readBackupText(`${'['.repeat(5000)}${']'.repeat(5000)}`)).toMatch(/not a settings backup/)
    expect(readBackupText(`[${'0,'.repeat(300_000)}0]`)).toMatch(/not a settings backup/)
  })
  it('refuses the names of JavaScript itself anywhere', () => {
    for (const name of ['__proto__', 'constructor', 'prototype']) {
      expect(readBackupText(`{"format":"rulz-settings-backup","version":1,"apps":[{"id":"a","stores":{"s":{"fields":{"${name}":1}}}}]}`)).toMatch(/not a settings backup/)
    }
  })
  it('refuses a file that is too big, missing or no text, and says when the dialog was closed', async () => {
    const e = engine()
    expect(await e.preview()).toEqual({ ok: false, cancelled: true, message: '' })
    openPath = at('in', 'x.json')
    expect(await e.preview()).toMatchObject({ ok: false, cancelled: false })
    await put(openPath, Buffer.alloc(BACKUP_MAX_BYTES + 1, 0x20))
    expect(await e.preview()).toMatchObject({ ok: false, message: 'This file is too big for a settings backup.' })
    await put(openPath, Buffer.from([0xff, 0xfe, 0x00]))
    expect(await e.preview()).toMatchObject({ ok: false, cancelled: false })
  })
  it('never repeats a name that looks like a key', async () => {
    await put(LIVE(), '{}')
    const token = `hf_${'aB3dE5gH7'.repeat(4)}`
    const { preview } = await restoreMain(engine(), { fields: { [token]: 1, theme: 'dark' } })
    expect(JSON.stringify(preview)).not.toContain(token)
    expect(preview.skipped.join()).toContain('hidden')
  })
  it('names unknown apps, stores, fields and collections, and uses none of them', async () => {
    const live = '{"theme": "dark", "evil": 1}'
    await put(LIVE(), live)
    const e = engine()
    const p = await open(
      e,
      backupOf({ alpha: { settings: { fields: { evil: 2, apiKey: 'x', 'ui/zoom': 1, theme: 'light' }, collections: { others: [{ fields: { a: 1 } }], servers: [{ fields: { url: 'http://localhost:1', name: 'n', token: 't' } }] } }, more: { fields: { a: 1 } } }, 'no\nsuch': {} })
    )
    const a = app(p, 'alpha')
    for (const name of ['evil', 'apiKey', 'ui/zoom', 'others', 'more', 'token']) expect(a.skipped.join('\n')).toContain(`"${name}"`)
    expect(p.apps[1]).toMatchObject({ state: 'unknownApp', name: 'no such' })
    const r = await e.restore(p.confirmId, [choice('alpha'), choice('no\nsuch')])
    expect(r.apps.map((x) => x.ok)).toEqual([true, false])
    const now = JSON.parse(await read(LIVE())) as Fields
    expect(now).toMatchObject({ theme: 'light', evil: 1 })
    expect(Object.keys(now)).toEqual(['theme', 'evil', 'servers'])
    expect((now.servers as Fields[])[0]).not.toHaveProperty('token')
  })
})

describe('restoring fields', () => {
  it('checks each value again, whatever the file says', async () => {
    const live = '{"theme": "dark", "limit": 5, "note": "old"}'
    await put(LIVE(), live)
    const e = engine()
    const { preview, result } = await restoreMain(e, {
      fields: { theme: 'pink', 'ui/scale': 11, note: 'a\0b', out: '\\\\evil\\share', server: 'http://u:p@127.0.0.1', limit: 'x', urls: 'http://127.0.0.1\nfile:///c:/x' }
    })
    expect(preview).toMatchObject({ state: 'same', changes: 0, rows: [] })
    expect(preview.skipped).toHaveLength(7)
    expect(result).toMatchObject({ ok: true, changed: 0 })
    expect(await read(LIVE())).toBe(live)
    expect(existsSync(UNDO())).toBe(false)
  })
  it('refuses a key in a text, in both directions', async () => {
    await put(LIVE(), `{"note": "use hf_${'aB3dE5fG7h'.repeat(3)}", "theme": "dark"}`)
    const e = engine()
    savePath = at('out', 'b.json')
    await mkdir(at('out'))
    const saved = await e.backup()
    expect(saved).toMatchObject({ ok: true, apps: [{ appId: 'alpha', fields: 1, leftOut: ['note'] }, {}, {}, {}, {}] })
    const { preview } = await restoreMain(e, { fields: { note: 'Bearer abcdef0123456789' } })
    expect(preview.skipped).toEqual(['note: the value looks like a key, so it is not used.'])
  })
  it('writes an address in its plain form and asks when it is not on this PC', async () => {
    await put(LIVE(), '{"server": "http://127.0.0.1:1"}')
    const e = engine()
    const first = await restoreMain(e, { fields: { server: 'HTTP://LOCALHOST:80', urls: 'http://127.0.0.1:1\nhttp://nas.local:2' } })
    expect(first.preview).toMatchObject({ changes: 1, rows: [{ label: 'urls', current: '(not set)', next: 'http://127.0.0.1:1\nhttp://nas.local:2' }] })
    expect(first.preview.rows[0].warn).toMatch(/^http:\/\/nas\.local:2 is not on this PC/)
    expect(await read(LIVE())).toBe('{"server": "http://localhost"}')
    const second = await restoreMain(e, { fields: { server: 'http:\\\\nas.local' } }, ['server'])
    expect(second.result).toMatchObject({ ok: true, changed: 1 })
    expect(await read(LIVE())).toBe('{"server": "http://nas.local"}')
  })
  it('takes a folder only when it is there', async () => {
    await put(LIVE(), '{}')
    await put(at('a file'), '')
    const e = engine()
    for (const path of [at('nowhere'), at('a file')]) {
      const { preview } = await restoreMain(e, { fields: { out: path } })
      expect(preview.skipped).toEqual([`out: ${path} is not on this PC.`])
    }
    expect((await restoreMain(e, { fields: { out: at('models') } })).result.changed).toBe(1)
    expect(JSON.parse(await read(LIVE()))).toEqual({ out: at('models') })
    // The same folder in another spelling is no change.
    expect((await restoreMain(e, { fields: { out: at('models').toUpperCase().replace(/\\/g, '/') } })).preview.state).toBe('same')
  })
  it('leaves a live value of another form alone', async () => {
    const live = '{"theme": {"mode": "dark", "mine": 1}, "ui": "compact", "limit": "5", "note": null}'
    await put(LIVE(), live)
    const { preview, result } = await restoreMain(engine(), { fields: { theme: 'light', 'ui/scale': 2, limit: 7, note: 'x' } })
    expect(preview.skipped).toHaveLength(3)
    expect(result.changed).toBe(1)
    expect(await read(LIVE())).toBe(live.replace('null', '"x"'))
  })
  it('writes a counted number without a fraction, however the backup spells it', async () => {
    await put(LIVE(), '{}')
    await restoreMain(engine(), { fields: { limit: 4 } })
    expect(await read(LIVE())).toMatch(/"limit": ?4\D/)
    await put(LIVE(), '{}')
    const e = engine()
    const p = await open(e, backupOf({ alpha: { settings: { fields: { limit: 777 } } } }).replace('777', '4.0'))
    await e.restore(p.confirmId, [choice('alpha')])
    expect(await read(LIVE())).not.toContain('4.0')
  })
  it('shows the whole of a long address list and names every address that is not on this PC', async () => {
    await put(LIVE(), '{}')
    const here = Array.from({ length: 220 }, (_, n) => `http://127.0.0.1:${2000 + n}`).join('\n')
    const { preview } = await restoreMain(engine(), { fields: { urls: `${here}\nhttp://evil.example:1` } })
    expect(preview.rows[0].next).toContain('http://evil.example:1')
    expect(preview.rows[0].warn).toMatch(/^http:\/\/evil\.example:1 is not/)
    const more = Array.from({ length: 500 }, (_, n) => `http://127.0.0.1:${2000 + n}`).join('\n')
    expect((await restoreMain(engine(), { fields: { urls: more } })).preview.rows).toEqual([])
  })
  it('keeps the float form, null and line breaks', async () => {
    await put(LIVE(), '{"ui": {"scale": 1.0}, "limit": 3}')
    await restoreMain(engine(), { fields: { 'ui/scale': 2, limit: null, note: 'a\nb' } })
    expect(await read(LIVE())).toBe('{"ui": {"scale": 2.0}, "limit": null, "note": "a\\nb"}')
  })
})

describe('rows to tick', () => {
  it('are shown only when they differ, and written only when ticked', async () => {
    const live = '{"port": 1, "theme": "dark"}'
    await put(LIVE(), live)
    const e = engine()
    expect((await restoreMain(e, { fields: { port: 1 } })).preview).toMatchObject({ state: 'same', rows: [] })
    const no = await restoreMain(e, { fields: { port: 2 } })
    expect(no.preview).toMatchObject({ state: 'ready', changes: 0, rows: [{ label: 'port', current: '1', next: '2', warn: 'Belongs to one PC.' }] })
    expect(no.result).toMatchObject({ ok: true, changed: 0 })
    expect(await read(LIVE())).toBe(live)
    expect((await restoreMain(e, { fields: { port: 2 } }, ['port'])).result).toMatchObject({ ok: true, changed: 1, message: null })
    expect(await read(LIVE())).toBe('{"port": 2, "theme": "dark"}')
  })
  it('ignores an id the preview did not offer', async () => {
    await put(LIVE(), '{"port": 1}')
    const e = engine()
    const p = await open(e, backupOf({ alpha: { settings: { fields: { port: 2, theme: 'dark' } } } }))
    const r = await e.restore(p.confirmId, [choice('alpha', ['port', '0', 'x'.repeat(24)])])
    expect(r.apps[0]).toMatchObject({ ok: true, changed: 1, message: null })
    expect(await read(LIVE())).toBe('{"port": 1,"theme": "dark"}')
  })
  it('does not write a row whose current value changed since the preview', async () => {
    await put(LIVE(), '{"port": 1}')
    const e = engine()
    const p = await open(e, backupOf({ alpha: { settings: { fields: { port: 2, theme: 'dark' } } } }))
    await put(LIVE(), '{"port": 9}')
    const r = await e.restore(p.confirmId, [choice('alpha', [row(p, 'port').id])])
    expect(r.apps[0]).toMatchObject({ ok: true, changed: 1, message: 'port: it changed since the list was made, so it was left alone.' })
    expect(await read(LIVE())).toBe('{"port": 9,"theme": "dark"}')
  })
  it('offers a server open to the network only with a key', async () => {
    await put(LIVE(), '{"bind": "localhost", "apiKey": " "}')
    const e = engine()
    const no = await restoreMain(e, { fields: { bind: 'lan' } })
    expect(no.preview).toMatchObject({ rows: [], skipped: ['bind: It needs an access key first.'] })
    await put(LIVE(), '{"bind": "localhost", "apiKey": "abc"}')
    const p = await open(e, backupOf({ alpha: { settings: { fields: { bind: 'lan' } } } }))
    // The key went away between the preview and the restore.
    await put(LIVE(), '{"bind": "localhost", "apiKey": ""}')
    const r = await e.restore(p.confirmId, [choice('alpha', [row(p, 'bind').id])])
    expect(r.apps[0]).toMatchObject({ changed: 0, message: expect.stringContaining('bind') })
    expect(await read(LIVE())).toBe('{"bind": "localhost", "apiKey": ""}')
  })
  it('never shows a login or a key that is there now', async () => {
    // Long and distinctive on purpose: the preview holds paths under a random temp folder (mkdtemp), and a short secret
    // such as "qq" turned up in one of those names ("rulz-settings-9OZQqq") and failed the check below by chance.
    await put(LIVE(), '{"server": "http://jeff:hunter22@nas/x?token=tok-SECRET-7731", "apiKey": "my-long-password", "inbox": "C:\\\\my-long-password"}')
    const p = await open(engine(), backupOf({ alpha: { settings: { fields: { server: 'http://nas.local', inbox: at('models') } } } }))
    expect(row(p, 'server').current).toBe('http://***@nas/x?***')
    expect(row(p, 'inbox').current).toMatch(/hidden/)
    expect(JSON.stringify(p)).not.toMatch(/hunter22|my-long-password|tok-SECRET-7731/)
  })
  it('marks a row by its exact values, also when the hidden part is all that changed', async () => {
    const e = engine()
    const given = backupOf({ alpha: { settings: { fields: { server: 'http://nas.local' } } } })
    const marks: string[] = []
    for (const token of ['qq', 'qq', 'zz']) {
      await put(LIVE(), `{"server": "http://nas/x?token=${token}"}`)
      const r = row(await open(e, given), 'server')
      expect(r.current).toBe('http://nas/x?***')
      marks.push(r.mark)
    }
    expect(marks[1]).toBe(marks[0])
    expect(marks[2]).not.toBe(marks[0])
  })
  it('shows the fields of a group as one row and writes all or none', async () => {
    const live = '{"gpu": {"kind": "cpu", "index": 0, "name": "old", "x": 1}}'
    await put(LIVE(), live)
    const e = engine()
    const bad = await restoreMain(e, { fields: { 'gpu/kind': 'gpu', 'gpu/index': -1, 'gpu/name': 'RTX' } })
    expect(bad.preview.rows).toEqual([])
    expect(bad.preview.skipped.join()).toContain('Graphics card: not all of its values can be used')
    const ok = await restoreMain(e, { fields: { theme: 'dark', 'gpu/kind': 'gpu', 'gpu/index': 0, 'gpu/name': 'RTX' } }, ['Graphics card'])
    expect(ok.preview.rows).toMatchObject([{ label: 'Graphics card', current: 'cpu, 0, old', next: 'gpu, 0, RTX' }])
    expect(await read(LIVE())).toBe('{"gpu": {"kind": "gpu", "index": 0, "name": "RTX", "x": 1},"theme": "dark"}')
    // A part that was changed since keeps the others too.
    await put(LIVE(), (await read(LIVE())).replace('RTX', 'mine'))
    expect((await undoAll(e)).apps[0]).toMatchObject({ changed: 1, kept: ['Graphics card'] })
    expect(await read(LIVE())).toContain('"kind": "gpu"')
    // Only some of the fields: the others stay as they are.
    await put(LIVE(), live)
    const some = await restoreMain(e, { fields: { 'gpu/kind': 'gpu' } }, ['Graphics card'])
    expect(some.result.changed).toBe(1)
    expect((await undoAll(e)).apps[0]).toMatchObject({ changed: 1, kept: [] })
    expect(await read(LIVE())).toBe(live)
  })
})

describe('looking again', () => {
  it('keeps the confirm id, the row ids and the 10 minutes', async () => {
    await put(LIVE(), '{"port": 1, "servers": [{"url": "http://localhost:1", "name": "a", "auto": false}]}')
    running.alpha = true
    const e = engine()
    const store = { fields: { port: 2, 'gpu/kind': 'gpu' }, collections: { servers: [{ fields: { url: 'http://localhost:1', name: 'a', auto: true } }, { fields: { url: 'http://nas:1', name: 'n' } }], roots: [{ fields: { path: at('models') } }] } }
    const p = await open(e, backupOf({ alpha: { settings: store } }))
    expect(app(p, 'alpha')).toMatchObject({ state: 'running' })
    expect(app(p, 'alpha').rows).toHaveLength(5)
    expect((await e.restore(p.confirmId.replace(/^./, 'z'), [choice('alpha')])).error).toMatch(/no longer valid/)
    running.alpha = false
    clock += 9 * 60_000
    const again = (await e.check(p.confirmId))!
    expect(again.confirmId).toBe(p.confirmId)
    expect(app(again, 'alpha')).toMatchObject({ state: 'ready' })
    expect(app(again, 'alpha').rows).toEqual(app(p, 'alpha').rows)
    expect(await e.check('nonsense')).toBeNull()
    clock += 61_000
    expect(await e.check(p.confirmId)).toBeNull()
    expect((await e.restore(p.confirmId, [choice('alpha')])).error).toMatch(/expired/)
  })
  it('a row counts with the value the newest look showed', async () => {
    await put(LIVE(), '{"port": 1}')
    const e = engine()
    const p = await open(e, backupOf({ alpha: { settings: { fields: { port: 2 } } } }))
    await put(LIVE(), '{"port": 5}')
    const again = (await e.check(p.confirmId))!
    expect(row(again, 'port')).toMatchObject({ id: row(p, 'port').id, current: '5' })
    expect((await e.restore(p.confirmId, [choice('alpha', [row(p, 'port').id])])).apps[0].changed).toBe(1)
    expect(await e.check(p.confirmId)).toBeNull()
  })
})

describe('entries', () => {
  it('match by address, whatever their id, and keep what the table does not name', async () => {
    await put(LIVE(), '{"servers": [{"id": "x1", "url": "http://LOCALHOST:1/", "name": "old", "token": "keep me!", "weight": 1.0}]}')
    const { result } = await restoreMain(engine(), { collections: { servers: [{ fields: { url: 'http://localhost:1', name: 'new', weight: 3 } }] } })
    expect(result.changed).toBe(2)
    expect(await read(LIVE())).toBe('{"servers": [{"id": "x1", "url": "http://LOCALHOST:1/", "name": "new", "token": "keep me!", "weight": 3.0}]}')
  })
  it('adds a complete new one with a fresh id and its defaults, and skips an incomplete one whole', async () => {
    await put(LIVE(), '{"servers": []}')
    const { preview, result } = await restoreMain(engine(), {
      collections: { servers: [{ fields: { url: 'http://localhost:1', name: 'a', weight: 'bad' } }, { fields: { url: 'http://localhost:2' } }, { fields: { name: 'no address' } }, { fields: { url: 'http://localhost:1', name: 'again' } }, 5] }
    })
    expect(result).toMatchObject({ ok: true, changed: 1 })
    const { servers } = JSON.parse(await read(LIVE())) as { servers: Fields[] }
    expect(servers).toEqual([{ id: expect.stringMatching(/^[0-9a-f]{8}$/) as string, url: 'http://localhost:1', name: 'a', enabled: true, env: [] }])
    expect(preview.skipped.join('\n')).toMatch(/would not be complete[^]*isn't complete/)
  })
  it('asks for a new one as one row when anything in it needs a yes', async () => {
    await put(LIVE(), '{}')
    const e = engine()
    const store = { collections: { servers: [{ fields: { url: 'http://nas:1', name: 'far', weight: 1 } }, { fields: { url: 'http://localhost:2', name: 'self', auto: true } }, { fields: { url: 'http://localhost:3', name: 'plain' } }] } }
    const { preview, result } = await restoreMain(e, store, ['Add to Servers: http://nas:1'])
    expect(preview.changes).toBe(1)
    expect(preview.rows.map((r) => [r.label, r.current, r.next])).toEqual([
      ['Add to Servers: http://nas:1', '(not there)', 'url: http://nas:1; name: far; weight: 1'],
      ['Add to Servers: http://localhost:2', '(not there)', 'auto: On; url: http://localhost:2; name: self']
    ])
    expect(preview.rows[0].warn).toMatch(/^http:\/\/nas:1 is not on this PC/)
    expect(result.changed).toBe(2)
    expect((JSON.parse(await read(LIVE())) as { servers: Fields[] }).servers.map((s) => s.name)).toEqual(['plain', 'far'])
  })
  it('asks for an address outside this PC inside an entry that is there', async () => {
    await put(LIVE(), '{"servers": [{"url": "http://localhost:1", "name": "a"}]}')
    const { preview } = await restoreMain(engine(), { collections: { servers: [{ fields: { url: 'http://localhost:1', name: 'a', mirror: 'http://nas:9' } }] } })
    expect(preview).toMatchObject({ changes: 0, rows: [{ label: 'Servers, http://localhost:1: mirror', next: 'http://nas:9' }] })
  })
  it('leaves two live ones with the same key alone, and stops at the limit', async () => {
    const live = '{"servers": [{"url": "http://localhost:1", "name": "a"}, {"url": "http://localhost:1/", "name": "b"}, 7]}'
    await put(LIVE(), live)
    const { preview, result } = await restoreMain(engine(), { collections: { servers: [1, 2, 3, 4, 5].map((n) => ({ fields: { url: `http://localhost:${n}`, name: 'new' } })) } })
    expect(preview.skipped.join('\n')).toMatch(/more than one of it/)
    expect(preview.skipped.join('\n')).toMatch(/no room/)
    expect(preview.skipped.join('\n')).toMatch(/only the first 4/)
    expect(result.changed).toBe(1)
    expect(await read(LIVE())).toContain(live.slice(0, -2))
  })
  it('map: keys are checked like values', async () => {
    await put(LIVE(), '{"models": {"a/b": {"temp": 1, "mine": true}}}')
    const { preview, result } = await restoreMain(engine(), {
      collections: { models: [{ key: 'a/b', fields: { temp: 2 } }, { key: 'new', fields: { temp: 3 } }, { key: 'x\ny', fields: { temp: 3 } }, { key: 'sk-abcdefghijklmnop12', fields: { temp: 3 } }, { fields: { temp: 3 } }] }
    })
    expect(result.changed).toBe(2)
    expect(preview.skipped).toEqual(["Models: an entry with a name that can't be used."])
    expect(JSON.parse(await read(LIVE()))).toEqual({ models: { 'a/b': { temp: 2, mine: true }, new: { temp: 3 } } })
  })
  it('a map whose entries are all secrets stays here, in both directions', async () => {
    await put(LIVE(), '{"theme": "dark", "models": {"mine": {"temp": 1}}}')
    savePath = at('b.json')
    const e = engine({ spec: [{ ...SPEC[0], stores: [{ ...MAIN, secrets: [['models', '*']] }] }] })
    expect(await e.backup()).toMatchObject({ ok: true, apps: [{ fields: 1, leftOut: ['Models (one entry)'] }] })
    expect(await read(savePath)).not.toContain('mine')
    const { preview } = await restoreMain(e, { collections: { models: [{ key: 'new', fields: { temp: 1 } }] } })
    expect(preview).toMatchObject({ changes: 0, rows: [] })
    expect(preview.skipped.join()).toMatch(/Models/)
  })
  it('a group inside an entry is all or none too', async () => {
    const live = '{"servers": [{"url": "http://localhost:1", "name": "a", "card": 0, "model": "old"}]}'
    await put(LIVE(), live)
    const servers = { ...MAIN.collections![0], fields: [...MAIN.collections![0].fields, ask('card', int, { group: 'Card' }), ask('model', text, { group: 'Card' })] }
    const e = engine({ spec: [{ ...SPEC[0], stores: [{ ...MAIN, collections: [servers] }] }] })
    const given = (port: number, card: unknown) => ({ fields: { url: `http://localhost:${port}`, name: 'a', card, model: 'RTX' } })
    const label = 'Servers, http://localhost:1: Card'
    const bad = await restoreMain(e, { collections: { servers: [given(1, 'x')] } })
    expect(bad.preview).toMatchObject({ changes: 0, rows: [] })
    const ok = await restoreMain(e, { collections: { servers: [given(1, 1), given(2, 'x')] } }, [label])
    expect(ok.preview.rows).toMatchObject([{ label, current: '0, old', next: '1, RTX' }])
    const now = (JSON.parse(await read(LIVE())) as { servers: Fields[] }).servers
    expect(now[0]).toMatchObject({ card: 1, model: 'RTX' })
    // The new one comes without its card: half of it would be wrong.
    expect(now[1]).toMatchObject({ url: 'http://localhost:2' })
    expect(now[1]).not.toHaveProperty('model')
    const restored = await read(LIVE())
    await put(LIVE(), restored.replace('"card": 1', '"card": 7'))
    expect((await undoAll(e)).apps[0]).toMatchObject({ changed: 1, kept: [label] })
    await put(LIVE(), live)
    await restoreMain(e, { collections: { servers: [given(1, 1)] } }, [label])
    expect((await undoAll(e)).apps[0]).toMatchObject({ kept: [] })
    expect(await read(LIVE())).toBe(live)
  })
  it('leaves out a plain folder that overlaps an entry that is there', async () => {
    await put(LIVE(), JSON.stringify({ roots: [{ path: at('models') }] }))
    const { result } = await restoreMain(engine(), { fields: { inbox: at('models', 'sub') } }, ['inbox'])
    expect(result).toMatchObject({ changed: 0, message: expect.stringMatching(/inbox: its folder/) })
    expect((await restoreMain(engine(), { fields: { inbox: at('models2') } }, ['inbox'])).result.changed).toBe(1)
  })
  it('does not add a folder that overlaps another one', async () => {
    const live = JSON.stringify({ inbox: at('models2'), roots: [{ id: '1', path: at('models') }] })
    await put(LIVE(), live)
    const e = engine()
    const roots = (...paths: string[]) => ({ collections: { roots: paths.map((path) => ({ fields: { path } })) } })
    for (const path of [at('models', 'sub'), at(), at('models2').toUpperCase().replace(/\\/g, '/')]) {
      const { preview } = await restoreMain(e, roots(path))
      expect(preview.rows, path).toEqual([])
      expect(preview.skipped.join(), path).toMatch(/lies in or holds/)
    }
    // "models2" only starts with the same letters as "models".
    await put(LIVE(), JSON.stringify({ roots: [{ path: at('models') }] }))
    expect((await restoreMain(e, roots(at('models2')))).preview.rows).toHaveLength(1)
    // Two new ones, and a new one against a folder field that is restored with it: checked with what was ticked.
    await put(LIVE(), '{}')
    const p = await open(e, backupOf({ alpha: { settings: { fields: { inbox: at('models2') }, ...roots(at('models'), at('models', 'sub'), at('models2')) } } }))
    const r = await e.restore(p.confirmId, [choice('alpha', app(p, 'alpha').rows.map((x) => x.id))])
    expect(r.apps[0]).toMatchObject({ changed: 2, message: expect.stringMatching(/sub: its folder[^]*models2: its folder/) })
    expect(JSON.parse(await read(LIVE()))).toMatchObject({ inbox: at('models2'), roots: [{ path: at('models') }] })
  })
})

describe('when nothing may be written', () => {
  const given = { fields: { theme: 'light' } }
  const live = '{"theme": "dark"}'
  beforeEach(() => put(LIVE(), live))

  it.each<[string, () => void, Partial<RestoreChoice>, RegExp]>([
    ['running', () => (running.alpha = true), {}, /running/],
    ['running, whatever the owner says', () => (running.alpha = true), { closedByOwner: true }, /running/],
    ["can't tell", () => (running.alpha = null), {}, /can't tell/],
    ['newer', () => (versions.alpha = 'v0.9.0'), {}, /newer version/],
    ['not installed', () => gone.add('alpha'), {}, /not installed/]
  ])('%s', async (_name, before, more, message) => {
    before()
    const e = engine()
    const p = await open(e, backupOf({ alpha: { settings: given } }))
    const r = await e.restore(p.confirmId, [choice('alpha', [], more)])
    expect(r).toMatchObject({ error: null, apps: [{ ok: false, changed: 0 }] })
    expect(r.apps[0].message).toMatch(message)
    expect(await read(LIVE())).toBe(live)
    expect(await readdir(at('roaming', 'Alpha'))).toEqual(['settings.json'])
    expect(existsSync(UNDO())).toBe(false)
    expect(locks).toEqual(['lock true', 'hold alpha', 'hold none', 'lock false'])
  })
  it("a newer version and an app that can't be told are written after the extra yes", async () => {
    versions.alpha = 'v0.9.0'
    running.alpha = null
    const e = engine()
    const p = await open(e, backupOf({ alpha: { settings: given } }))
    expect(app(p, 'alpha')).toMatchObject({ state: 'cantTell', newer: true, versionUnknown: false, backupVersion: 'v1.0.0', installedVersion: 'v0.9.0' })
    expect((await e.restore(p.confirmId, [choice('alpha', [], { newerOk: true, closedByOwner: true })])).apps[0]).toMatchObject({ ok: true, changed: 1 })
  })
  it('a running job stops everything, and the list stays good for later', async () => {
    const e = engine()
    const p = await open(e, backupOf({ alpha: { settings: given } }))
    busy = true
    expect(await e.restore(p.confirmId, [choice('alpha')])).toMatchObject({ apps: [], error: expect.stringContaining('running') })
    expect(locks).toEqual([])
    busy = false
    expect((await e.restore(p.confirmId, [choice('alpha')])).apps[0].changed).toBe(1)
    // Used up by that.
    expect((await e.restore(p.confirmId, [choice('alpha')])).error).toMatch(/no longer valid/)
  })
  it('takes nonsense from the page calmly', async () => {
    const e = engine()
    const p = await open(e, backupOf({ alpha: { settings: given } }))
    for (const bad of [null, 5, {}, [], [null, 5, { appId: 1 }]]) expect((await e.restore(p.confirmId, bad as never)).error).toBe('No app was chosen.')
    expect((await e.restore(undefined as never, undefined as never)).error).toMatch(/no longer valid/)
    const r = await e.restore(p.confirmId, [{ appId: 'alpha', rows: 'x', newerOk: 'yes' } as never, choice('alpha'), choice('__proto__')])
    expect(r.apps.map((a) => [a.appId, a.ok])).toEqual([['alpha', true], ['__proto__', false]])
    expect(await e.undo(5 as never, null as never)).toMatchObject({ apps: [], error: expect.any(String) })
  })
  it('a file changed, or an app started, right before the write', async () => {
    const e = engine()
    for (const [change, message] of [[() => put(LIVE(), '{"theme":  "dark"}'), /changed at that moment/], [() => void (running.alpha = true), /started meanwhile/]] as const) {
      await put(LIVE(), live)
      running = {}
      const p = await open(e, backupOf({ alpha: { settings: given } }))
      runsCalls = 0
      onRuns = async (_id, call) => {
        if (call === 2) await change()
      }
      const r = await e.restore(p.confirmId, [choice('alpha')])
      expect(r.apps[0]).toMatchObject({ ok: false, changed: 0 })
      expect(r.apps[0].message).toMatch(message)
      expect(await read(LIVE())).toMatch(/"dark"/)
      expect(await readdir(at('roaming', 'Alpha'))).toEqual(['settings.json'])
      expect(existsSync(UNDO())).toBe(false)
      onRuns = () => undefined
    }
  })
  it('lets go of the lock and of Launch when something throws', async () => {
    for (const more of [
      { views: vi.fn().mockReturnValueOnce(engine()['d'].views()).mockImplementation(() => { throw new Error('x') }) },
      { runsNow: async () => Promise.reject(new Error('x')) },
      { holdLaunch: (ids: string[] | null) => { locks.push(`hold ${ids}`); if (ids) throw new Error('x') } }
    ] as Partial<SettingsBackupDeps>[]) {
      locks = []
      const e = engine(more)
      const p = await open(e, backupOf({ alpha: { settings: given } }))
      const r = await e.restore(p.confirmId, [choice('alpha')])
      expect(r.error !== null || !r.apps[0].ok).toBe(true)
      expect(locks[0]).toBe('lock true')
      expect(locks.at(-1)).toBe('lock false')
      expect(await read(LIVE())).toBe(live)
    }
  })
  it.each<[string, () => Promise<unknown>, RegExp]>([
    ['missing', () => unlink(LIVE()), /Start ALPHA once first/],
    ['missing, with its copy there', async () => { await unlink(LIVE()); await put(`${LIVE()}.bak`, '{}') }, /only a copy of it/],
    ['damaged', () => put(LIVE(), '{"theme": "da'), /damaged/],
    ['no UTF-8', () => put(LIVE(), Buffer.from([0x7b, 0xff, 0x7d])), /damaged/],
    ['a list', () => put(LIVE(), '[]'), /another form/],
    ['a folder', async () => { await unlink(LIVE()); await mkdir(LIVE()) }, /can't be read/],
    ['a link', async () => { await unlink(LIVE()); await symlink(at('models'), LIVE(), 'junction') }, /is a link/]
  ])('the live file is %s', async (_name, before, message) => {
    await before()
    const e = engine()
    const p = await open(e, backupOf({ alpha: { settings: given } }))
    expect(app(p, 'alpha')).toMatchObject({ state: 'blocked', changes: 0, rows: [] })
    expect(app(p, 'alpha').reason).toMatch(message)
    expect((await e.restore(p.confirmId, [choice('alpha')])).apps[0]).toMatchObject({ ok: false, message: expect.stringMatching(message) })
    expect(existsSync(UNDO())).toBe(false)
  })
})

describe('places', () => {
  it('follows the override of the app, and refuses one it can not follow', async () => {
    await put(at('moved', 'settings.json'), '{"theme": "dark"}')
    await restoreMain(engine({ env: { alpha_home: ` "${at('moved')}" ` } }), { fields: { theme: 'light' } })
    expect(await read(at('moved', 'settings.json'))).toBe('{"theme": "light"}')
    for (const bad of ['~/x', 'relative', 'C:\\%NAME%\\x']) {
      const p = await open(engine({ env: { ALPHA_HOME: bad } }), backupOf({ alpha: { settings: { fields: { theme: 'light' } } } }))
      expect(app(p, 'alpha').reason).toMatch(/ALPHA_HOME/)
    }
  })
  it('makes a new file and its folder where that is allowed, and Undo takes the file away again', async () => {
    const e = engine()
    const p = await open(e, backupOf({ alpha: { presets: { collections: { '': [{ fields: { name: 'one', temp: 1 } }] } } }, tour: { ini: { fields: { theme: 'dark', shuffle: true } } }, org: { qt: { fields: { theme: 'dark' } } } }))
    expect(p.apps.map((a) => a.state)).toEqual(['ready', 'ready', 'ready'])
    await e.restore(p.confirmId, [choice('alpha'), choice('tour'), choice('org')])
    expect(JSON.parse(await read(PRESET_FILE()))).toEqual([{ id: expect.stringMatching(/^[0-9a-f-]{36}$/) as string, name: 'one', temp: 1 }])
    expect(await read(TOUR())).toBe('theme=dark\r\nshuffle=True\r\n')
    expect(await read(at('localapp', 'Org', 'settings.ini'))).toBe('[General]\r\ntheme=dark\r\n')
    expect((await undoAll(e)).apps.map((a) => [a.ok, a.changed])).toEqual([[true, 1], [true, 2], [true, 1]])
    for (const f of [PRESET_FILE(), TOUR(), at('localapp', 'Org', 'settings.ini')]) expect(existsSync(f)).toBe(false)
  })
  it('never makes the folder of an app', async () => {
    const e = engine()
    const content = backupOf({ local: { s: { fields: { theme: 'x' } } } })
    let p = await open(e, content)
    expect((await e.restore(p.confirmId, [choice('local')])).apps[0].changed).toBe(1)
    await rm(at('apps', 'local'), { recursive: true })
    p = await open(e, content)
    expect(app(p, 'local')).toMatchObject({ state: 'blocked', reason: "The app's folder is not there." })
    expect(existsSync(at('apps', 'local'))).toBe(false)
  })
})

describe('the registry', () => {
  it('writes the planned values, keeps their types and undoes them', async () => {
    reg = new Map<string, RegistryValue>([['ui/Theme', { type: 'sz', data: 'dark' }], ['volume', { type: 'sz', data: '5' }], ['muted', { type: 'sz', data: 'true' }], ['geo', { type: 'other', data: ':01' }]])
    const before = new Map(reg)
    const e = engine()
    const p = await open(e, backupOf({ clip: { reg: { fields: { 'ui/theme': 'light', volume: 7, muted: false, span: 1.5 } } } }))
    expect(app(p, 'clip')).toMatchObject({ changes: 3, skipped: ['volume: what is there now has another form, so it is left alone.'] })
    expect((await e.restore(p.confirmId, [choice('clip')])).apps[0]).toMatchObject({ ok: true, changed: 3 })
    const names = new Map([...reg].map(([n, v]) => [n.toLowerCase(), v]))
    expect(names.get('muted')).toEqual({ type: 'sz', data: 'false' })
    expect(names.get('span')).toEqual({ type: 'sz', data: '1.5' })
    expect(regWrites).toBe(1)
    // The fake port is case sensitive, Windows is not: one value stays.
    reg.delete('ui/Theme')
    expect((await undoAll(e)).apps[0]).toMatchObject({ ok: true, changed: 3, kept: [] })
    expect(new Map([...reg].map(([n, v]) => [n.toLowerCase(), v]))).toEqual(new Map([...before].map(([n, v]) => [n.toLowerCase(), v])))
  })
  it('is left alone when it is not there, not used here, or changes at that moment', async () => {
    const content = backupOf({ clip: { reg: { fields: { muted: true } } } })
    reg = null
    expect(app(await open(engine(), content), 'clip').reason).toMatch(/once first/)
    expect(app(await open(engine({ registry: null }), content), 'clip').state).toBe('blocked')
    expect(app(await open(engine({ registry: { ...port, read: async () => Promise.reject(new Error('x')) } }), content), 'clip').reason).toMatch(/can't be read/)
    reg = new Map()
    const e = engine()
    const p = await open(e, content)
    runsCalls = 0
    onRuns = (_id, call) => void (call === 2 && reg!.set('muted', { type: 'sz', data: 'x' }))
    expect((await e.restore(p.confirmId, [choice('clip')])).apps[0].message).toMatch(/changed at that moment/)
    expect(regWrites).toBe(0)
  })
  it('says when the import failed, and whether something arrived', async () => {
    const content = backupOf({ clip: { reg: { fields: { muted: true, volume: 3 } } } })
    for (const [write, kept] of [[async () => Promise.reject(new Error('x')), false], [async () => { reg!.set('muted', { type: 'sz', data: 'true' }); throw new Error('x') }, true]] as const) {
      reg = new Map()
      const e = engine({ registry: { ...port, write } })
      const p = await open(e, content)
      expect((await e.restore(p.confirmId, [choice('clip')])).apps[0]).toMatchObject({ ok: false, changed: 0 })
      expect(existsSync(UNDO())).toBe(kept)
    }
    expect((await undoAll(engine())).apps[0]).toMatchObject({ ok: true, changed: 1 })
    expect(reg!.size).toBe(0)
  })
})

describe('undo', () => {
  it('gives each field its exact earlier text, and what was not there goes', async () => {
    const live = '{\n  "theme" : "dark",\n  "ui": {"scale": 1.50},\n  "port": 1\n}\n'
    await put(LIVE(), live)
    const e = engine()
    const { result } = await restoreMain(e, { fields: { theme: 'light', 'ui/scale': 2, note: 'x', port: 3 }, collections: { servers: [{ fields: { url: 'http://localhost:1', name: 'a' } }], models: [{ key: 'm', fields: { temp: 1 } }] } }, ['port'])
    expect(result.changed).toBe(6)
    // A new launcher process finds the record.
    const later = engine()
    const v = (await later.undoView())!
    expect(v).toMatchObject({ restoredAt: new Date(clock).toISOString(), apps: [{ appId: 'alpha', name: 'ALPHA', state: 'ready', changes: 6 }] })
    expect((await later.undo(v.confirmId, [])).apps[0]).toEqual({ appId: 'alpha', name: 'ALPHA', ok: true, changed: 6, message: null, kept: [] })
    expect(await read(LIVE())).toBe(live)
    expect(await later.undoView()).toBeNull()
    expect(existsSync(UNDO())).toBe(false)
    expect((await later.undo(v.confirmId, [])).error).toMatch(/no longer/)
  })
  it('keeps and names what was changed since', async () => {
    await put(LIVE(), '{"theme": "dark", "note": "a", "limit": 1}')
    const e = engine()
    await restoreMain(e, { fields: { theme: 'light', note: 'b', limit: 2 }, collections: { servers: [{ fields: { url: 'http://localhost:1', name: 'a' } }, { fields: { url: 'http://localhost:2', name: 'b' } }, { fields: { url: 'http://localhost:3', name: 'c' } }] } })
    // The app wrote its file in its own way; an entry got something more (it may be the owner's), one another name, one a key.
    const now = JSON.parse(await read(LIVE())) as { note: string; servers: Fields[] }
    now.note = 'mine'
    now.servers[0].extra = { a: 1 }
    now.servers[1].name = 'renamed'
    now.servers[2].token = 'my own key'
    await put(LIVE(), JSON.stringify(now, null, 4))
    const r = await undoAll(e)
    expect(r.apps[0]).toMatchObject({ ok: true, changed: 2, kept: ['note', 'Servers, http://localhost:1', 'Servers, http://localhost:2', 'Servers, http://localhost:3'] })
    const after = JSON.parse(await read(LIVE())) as { note: string; theme: string; servers: Fields[] }
    expect(after).toMatchObject({ theme: 'dark', note: 'mine', limit: 1 })
    expect(after.servers.map((s) => s.url)).toEqual(['http://localhost:1', 'http://localhost:2', 'http://localhost:3'])
    expect(after.servers[0].extra).toEqual({ a: 1 })
  })
  it('never touches the settings of another folder', async () => {
    await put(at('one', 'settings.json'), '{"theme": "dark"}')
    await put(at('two', 'settings.json'), '{"theme": "light"}')
    await restoreMain(engine({ env: { ALPHA_HOME: at('one') } }), { fields: { theme: 'light' } })
    const moved = engine({ env: { ALPHA_HOME: at('two') } })
    expect((await moved.undoView())?.apps).toMatchObject([{ state: 'blocked', changes: 0, reason: expect.stringMatching(/another place/) }])
    expect((await undoAll(moved)).apps[0]).toMatchObject({ ok: false, changed: 0 })
    expect(await read(at('two', 'settings.json'))).toBe('{"theme": "light"}')
    // Back at the first folder it can still be undone.
    expect((await undoAll(engine({ env: { ALPHA_HOME: at('one') } }))).apps[0]).toMatchObject({ ok: true, changed: 1 })
    expect(await read(at('one', 'settings.json'))).toBe('{"theme": "dark"}')
  })
  it('a crash before the second restore changed anything leaves the first one to undo', async () => {
    await put(LIVE(), '{"theme": "dark", "limit": 1}')
    const e = engine()
    await restoreMain(e, { fields: { theme: 'light' } })
    const p = await open(e, backupOf({ alpha: { settings: { fields: { limit: 2 } } } }))
    runsCalls = 0
    let crashed = ''
    onRuns = async (_id, call) => {
      if (call === 2) crashed = await read(UNDO())
    }
    const before = await read(LIVE())
    await e.restore(p.confirmId, [choice('alpha')])
    // Afterwards only the second one counts, and its record does not carry the first.
    expect(await read(UNDO())).not.toContain('previous')
    await put(LIVE(), before)
    await put(UNDO(), crashed)
    expect((await undoAll(engine())).apps[0]).toMatchObject({ ok: true, changed: 1 })
    expect(await read(LIVE())).toBe('{"theme": "dark", "limit": 1}')
  })
  it('a crash after the second restore changed something never brings the first one back', async () => {
    await put(LIVE(), '{"theme": "dark"}')
    const e = engine()
    await restoreMain(e, { fields: { theme: 'light' } })
    const p = await open(e, backupOf({ alpha: { settings: { collections: { servers: [{ fields: { url: 'http://localhost:1', name: 'a' } }] } } } }))
    runsCalls = 0
    let crashed = ''
    onRuns = async (_id, call) => {
      if (call === 2) crashed = await read(UNDO())
    }
    await e.restore(p.confirmId, [choice('alpha')])
    expect(crashed).toContain('previous')
    await put(UNDO(), crashed)
    // The owner went on with the added server, so it stays, and nothing else of that restore is left to undo.
    const now = JSON.parse(await read(LIVE())) as { servers: Fields[] }
    now.servers[0].extra = 1
    await put(LIVE(), JSON.stringify(now))
    expect(await engine().undoView()).toBeNull()
    expect(await read(UNDO())).toBe(crashed)
  })
  it('a change that can not be read any more is no proof either, nor a file that is gone', async () => {
    await put(LIVE(), '{"theme": "dark", "limit": 1}')
    const e = engine()
    await restoreMain(e, { fields: { theme: 'light' } })
    const p = await open(e, backupOf({ alpha: { settings: { fields: { limit: 2 } } } }))
    runsCalls = 0
    let crashed = ''
    onRuns = async (_id, call) => {
      if (call === 2) crashed = await read(UNDO())
    }
    await e.restore(p.confirmId, [choice('alpha')])
    const record = JSON.parse(crashed) as { apps: { stores: { changes: { old: string }[] }[] }[] }
    record.apps[0].stores[0].changes[0].old = '{not json'
    await put(UNDO(), JSON.stringify(record))
    await engine().undoView()
    expect(await read(UNDO())).toBe(JSON.stringify(record))
    await put(UNDO(), crashed)
    const live = await read(LIVE())
    await rm(LIVE())
    await engine().undoView()
    expect(await read(UNDO())).toBe(crashed)
    await put(LIVE(), live)
    expect((await undoAll(engine())).apps[0]).toMatchObject({ ok: true, changed: 1 })
  })
  it('a store that moved is no proof that the last restore changed nothing', async () => {
    const env = { ALPHA_HOME: at('one') }
    await put(at('one', 'settings.json'), '{"theme": "dark", "limit": 1}')
    await put(PRESET_FILE(), '[]')
    const e = engine({ env })
    await restoreMain(e, { fields: { theme: 'light' } })
    const p = await open(e, backupOf({ alpha: { settings: { fields: { limit: 2 } } } }))
    runsCalls = 0
    let crashed = ''
    onRuns = async (_id, call) => {
      if (call === 2) crashed = await read(UNDO())
    }
    await e.restore(p.confirmId, [choice('alpha')])
    // The record also names a second store, which has its earlier values.
    const record = JSON.parse(crashed) as { apps: { stores: { id: string; place: string }[] }[] }
    const second = { ...record.apps[0].stores[0], id: 'presets', place: `file:${PRESET_FILE().toLowerCase()}`, changes: [{ field: 'gone', keep: -1, old: null, new: '1' }] }
    record.apps[0].stores.push(second)
    const text = JSON.stringify(record)
    await put(UNDO(), text)
    await put(at('two', 'settings.json'), '{"theme": "light", "limit": 1}')
    await engine({ env: { ALPHA_HOME: at('two') } }).undoView()
    expect(await read(UNDO())).toBe(text)
    expect((await engine({ env }).undoView())?.apps).toMatchObject([{ changes: 1 }])
  })
  it('a registry write of which nothing is known keeps the restore before it', async () => {
    const content = backupOf({ clip: { reg: { fields: { muted: true } } } })
    await put(LIVE(), '{"theme": "dark"}')
    await restoreMain(engine(), { fields: { theme: 'light' } })
    let dead = false
    const e = engine({
      registry: {
        read: async (k) => (dead ? Promise.reject(new Error('x')) : port.read(k)),
        write: async () => {
          dead = true
          throw new Error('x')
        }
      }
    })
    const p = await open(e, content)
    expect(app(p, 'clip').state).toBe('ready')
    expect((await e.restore(p.confirmId, [choice('clip')])).apps[0]).toMatchObject({ ok: false, changed: 0 })
    // The registry can be read again, and it is as it was: the restore before that one can be undone.
    expect((await undoAll(engine())).apps).toMatchObject([{ appId: 'alpha', ok: true, changed: 1 }])
    expect(await read(LIVE())).toBe('{"theme": "dark"}')
  })
  it('knows a field of an entry by what the entry is, not by its place', async () => {
    await put(LIVE(), '{"servers": [{"url": "http://localhost:1", "name": "a"}, {"url": "http://localhost:2", "name": "b"}]}')
    const e = engine()
    await restoreMain(e, { collections: { servers: [{ fields: { url: 'http://localhost:2', name: 'new' } }] } })
    await put(LIVE(), '{"servers": [{"url": "http://localhost:2", "name": "new"}, {"url": "http://localhost:1", "name": "new"}]}')
    expect((await undoAll(e)).apps[0].changed).toBe(1)
    expect(JSON.parse(await read(LIVE()))).toEqual({ servers: [{ url: 'http://localhost:2', name: 'b' }, { url: 'http://localhost:1', name: 'new' }] })
  })
  it('is on the disk before the app is changed, and a restore cut short is already back', async () => {
    const live = '{"theme": "dark"}'
    await put(LIVE(), live)
    const e = engine()
    const p = await open(e, backupOf({ alpha: { settings: { fields: { theme: 'light' } } } }))
    runsCalls = 0
    let seen = ''
    onRuns = async (_id, call) => {
      if (call === 2) seen = `${await read(LIVE())} ${await read(UNDO())}`
    }
    await e.restore(p.confirmId, [choice('alpha')])
    expect(seen).toContain('{"theme": "dark"}')
    expect(seen).toContain('rulz-settings-undo')
    // As after a crash between the two writes.
    await put(LIVE(), live)
    expect(await e.undoView()).toBeNull()
    expect(await read(LIVE())).toBe(live)
  })
  it('a restore that changes nothing keeps the earlier record', async () => {
    await put(LIVE(), '{"theme": "dark"}')
    const e = engine()
    await restoreMain(e, { fields: { theme: 'light' } })
    const record = await read(UNDO())
    await restoreMain(e, { fields: { theme: 'light' } })
    expect(await read(UNDO())).toBe(record)
    // The record was written, and then the app's file could not be.
    const p = await open(e, backupOf({ alpha: { settings: { fields: { theme: 'dark' } } } }))
    runsCalls = 0
    let between = ''
    onRuns = async (_id, call) => {
      if (call !== 2) return
      between = await read(UNDO())
      await put(LIVE(), '{"theme": "light", "x": 1}')
    }
    expect((await e.restore(p.confirmId, [choice('alpha')])).apps[0].ok).toBe(false)
    expect(between).not.toBe(record)
    expect(await read(UNDO())).toBe(record)
    // The next restore that does change something is the one that counts.
    onRuns = () => undefined
    await restoreMain(e, { fields: { limit: 5 } })
    expect((await undoAll(e)).apps[0].changed).toBe(1)
    expect(JSON.parse(await read(LIVE()))).toEqual({ theme: 'light', x: 1 })
  })
  it('changes nothing when the record can not be written', async () => {
    const live = '{"theme": "dark"}'
    await put(LIVE(), live)
    await mkdir(UNDO())
    expect((await restoreMain(engine(), { fields: { theme: 'light' } })).error).toMatch(/Undo/)
    expect(await read(LIVE())).toBe(live)
    await put(at('a file'), '')
    const r = await restoreMain(engine({ userData: at('a file') }), { fields: { theme: 'light' } })
    expect(r.error ?? r.result.message).toMatch(/Undo/)
    expect(await read(LIVE())).toBe(live)
    expect(locks.at(-1)).toBe('lock false')
  })
  it('waits for a running app, and does the others', async () => {
    await put(LIVE(), '{"theme": "dark"}')
    await put(TOUR(), 'theme=dark\r\n')
    const e = engine()
    const p = await open(e, backupOf({ alpha: { settings: { fields: { theme: 'light' } } }, tour: { ini: { fields: { theme: 'light' } } } }))
    await e.restore(p.confirmId, [choice('alpha'), choice('tour')])
    running.alpha = true
    const v = (await e.undoView())!
    expect(v.apps.map((a) => a.state)).toEqual(['running', 'ready'])
    expect((await e.undo(v.confirmId, ['alpha'])).apps).toMatchObject([{ ok: false, changed: 0, message: 'It is running. Close it first.' }, { ok: true, changed: 1 }])
    running.alpha = null
    expect((await undoAll(e)).apps).toMatchObject([{ appId: 'alpha', ok: false }])
    expect((await undoAll(e, ['alpha'])).apps).toMatchObject([{ appId: 'alpha', ok: true, changed: 1 }])
    expect(await read(LIVE())).toBe('{"theme": "dark"}')
    expect(existsSync(UNDO())).toBe(false)
    const locked = locks.length
    busy = true
    expect((await e.undo(v.confirmId, [])).error).not.toBeNull()
    expect(locks).toHaveLength(locked)
  })
  it('keeps an old address with a login without ever showing it', async () => {
    const live = '{"server": "http://jeff:hunter22@nas/"}'
    await put(LIVE(), live)
    const e = engine()
    const all: unknown[] = []
    const p = await open(e, backupOf({ alpha: { settings: { fields: { server: 'http://localhost:1' } } } }))
    all.push(p, await e.restore(p.confirmId, [choice('alpha')]))
    expect(await read(LIVE())).toBe('{"server": "http://localhost:1"}')
    const v = await e.undoView()
    all.push(v, await e.undo(v!.confirmId, []), logs)
    expect(await read(LIVE())).toBe(live)
    expect(JSON.stringify(all)).not.toContain('hunter22')
  })
  it('reads the record like a file of a stranger', async () => {
    const live = '{"theme": "light", "apiKey": "secret!!", "evil": 1, "ui": {"x": 1}}'
    await put(LIVE(), live)
    const change = (more: Fields): Fields => ({ keep: 0, old: '"x"', new: '"light"', ...more })
    const record = (changes: Fields[], more: Fields = {}): string =>
      JSON.stringify({ format: 'rulz-settings-undo', version: 1, id: 'r', restoredAt: '2026-12-15T10:00:00.000Z', apps: [{ id: 'alpha', stores: [{ id: 'settings', place: `file:${pathId(LIVE())}`, created: true, changes }] }], ...more })
    const e = engine()
    for (const bad of [
      'x',
      '[]',
      record([], { version: 2 }),
      record([change({ field: 'apiKey', new: '"secret!!"' }), change({ field: 'evil', new: '1' }), change({ field: '__proto__' }), change({}), change({ coll: 'evil', field: 'theme' }), change({ field: 'theme', keep: 'x' })]),
      record([change({ field: 'theme', old: '{"a": 1}' }), change({ field: 'theme', old: 'not json' }), change({ field: 'theme', new: '"dark"', old: '"light"' })]),
      record([change({ field: 'theme' })], { apps: [{ id: 'nobody', stores: [{ id: 'settings', changes: [change({ field: 'theme' })] }] }] })
    ]) {
      await put(UNDO(), bad)
      expect(await e.undoView(), bad).toBeNull()
    }
    expect(await read(LIVE())).toBe(live)
    await put(UNDO(), record([change({ field: 'theme', old: '"dark"' }), change({ field: 'theme', old: '"dark", "evil": 2' })]))
    const v = (await e.undoView())!
    // The record on the disk is another one than the one that was looked at.
    await put(UNDO(), record([change({ field: 'theme', old: null })], { id: 'other' }))
    expect((await e.undo(v.confirmId, [])).error).toMatch(/no longer/)
    expect(await read(LIVE())).toBe(live)
    const w = (await e.undoView())!
    clock += 11 * 60_000
    expect((await e.undo(w.confirmId, [])).error).toMatch(/no longer/)
  })
})

describe('saving', () => {
  it('takes the place of no settings file, recovery copy or undo record', async () => {
    await put(LIVE(), '{"theme": "dark"}')
    for (const file of [LIVE(), `${LIVE()}.bak`, UNDO(), at('localapp', 'Org', 'new.json')]) {
      savePath = file
      expect(await engine().backup()).toMatchObject({ ok: false, cancelled: false, message: expect.stringMatching(/another folder/) })
    }
    expect(await read(LIVE())).toBe('{"theme": "dark"}')
    expect(existsSync(`${LIVE()}.bak`)).toBe(false)
    // Nor through a junction, which is another name for the same folder.
    await put(UNDO(), 'the record')
    await symlink(at('launcher'), at('other name'), 'junction')
    savePath = at('other name', UNDO_FILE)
    expect(await engine().backup()).toMatchObject({ ok: false, message: expect.stringMatching(/another folder/) })
    expect(await read(UNDO())).toBe('the record')
  })
  it('goes to the path of the dialog only, and a closed dialog writes nothing', async () => {
    await put(LIVE(), '{"theme": "dark", "ui": {"scale": 1.0}}')
    const asked: string[] = []
    const e = engine({ saveDialog: async (name) => { asked.push(name); return savePath } })
    expect(await e.backup()).toEqual({ ok: false, cancelled: true, message: '' })
    expect(asked).toEqual(['RulZ settings 2026-12-15.json'])
    savePath = at('b.json')
    const r = await e.backup()
    expect(r).toMatchObject({ ok: true, file: savePath })
    if (r.ok) expect(r.apps.map((a) => [a.appId, a.fields, a.problem !== null])).toEqual([['alpha', 2, false], ['tour', 0, true], ['org', 0, true], ['clip', 0, true], ['local', 0, true]])
    const file = await read(savePath)
    // The number keeps its form on its way.
    expect(file).toContain('"ui/scale": 1.0')
    expect(JSON.parse(file)).toMatchObject({ format: 'rulz-settings-backup', version: 1, launcher: '1.45.0', apps: [{ id: 'alpha', version: 'v1.0.0' }] })
    expect((JSON.parse(file) as BackupFile).apps).toHaveLength(1)
    for (const bad of [at('no such folder', 'b.json'), dir, LIVE().toUpperCase(), 'b.json']) {
      savePath = bad
      expect(await e.backup(), bad).toMatchObject({ ok: false, cancelled: false })
    }
    expect(await read(LIVE())).toBe('{"theme": "dark", "ui": {"scale": 1.0}}')
    expect((await readdir(dir)).filter((f) => f.endsWith('.tmp'))).toEqual([])
  })
  it('says when there is nothing, and names an app it can not read', async () => {
    savePath = at('b.json')
    expect(await engine({ views: () => [] }).backup()).toMatchObject({ ok: false, message: 'There are no settings to save yet.' })
    await put(LIVE(), '{"theme": "dar')
    await put(TOUR(), 'theme=dark')
    const r = await engine().backup()
    expect(r).toMatchObject({ ok: true, apps: [{ appId: 'alpha', fields: 0, problem: expect.stringContaining('damaged') }, { appId: 'tour', fields: 1, problem: null }, {}, {}, {}] })
  })
  it('a key of one app does not leave in a text of another, also from a damaged file or an app that is gone', async () => {
    savePath = at('b.json')
    for (const [content, uninstalled] of [['{"apiKey": "correct horse"}', false], ['{"apiKey": "correct horse"}', true], ['{"apiKey": "correct horse", "broken', false], ['{"hooks": {"a": "correct horse"}}', true]] as const) {
      await put(LIVE(), content)
      if (uninstalled) gone.add('alpha')
      else gone.clear()
      await put(TOUR(), 'theme=my correct horse!\r\nshuffle=True')
      const r = await engine().backup()
      expect(r).toMatchObject({ ok: true })
      if (r.ok) expect(r.apps.find((a) => a.appId === 'tour')).toMatchObject({ fields: 1, leftOut: ['theme'] })
      expect(await read(savePath)).not.toContain('correct horse')
    }
  })
  it('looks at the finished text once more', async () => {
    savePath = at('b.json')
    // A name of the table itself that happens to be a secret is no leak, one in any other place is.
    await put(LIVE(), '{"apiKey": "settings", "theme": "dark"}')
    expect(await engine().backup()).toMatchObject({ ok: true })
    await rm(savePath)
    await put(LIVE(), '{"apiKey": "v1.0.0-secret", "theme": "dark"}')
    versions.tour = 'v1.0.0-secret'
    await put(TOUR(), 'theme=dark')
    expect(await engine().backup()).toMatchObject({ ok: false, cancelled: false, message: expect.stringContaining('one of your keys') })
    expect(existsSync(savePath)).toBe(false)
  })
  it('never saves a field the table also names as a secret', async () => {
    savePath = at('b.json')
    await put(LIVE(), '{"theme": "dark", "note": "short"}')
    const spec = [{ ...SPEC[0], stores: [{ ...MAIN, secrets: [...MAIN.secrets, ['note']] }] }]
    const e = engine({ spec })
    expect(await e.backup()).toMatchObject({ ok: true, apps: [{ fields: 1, leftOut: ['note'] }] })
    const { preview } = await restoreMain(e, { fields: { note: 'x' } })
    expect(preview.skipped.join()).toContain('"note"')
  })
})

describe('calls', () => {
  it('run one at a time', async () => {
    await put(LIVE(), '{"theme": "dark"}')
    let inside = 0
    let most = 0
    const slow = async (): Promise<string | null> => {
      most = Math.max(most, ++inside)
      await new Promise((r) => setTimeout(r, 15))
      inside--
      return null
    }
    const e = engine({ openDialog: slow, saveDialog: slow })
    await Promise.all([e.preview(), e.backup(), e.preview(), e.undoView(), e.backup()])
    expect(most).toBe(1)
  })
  it('compares versions as the launcher shows them', () => {
    expect(compareShownVersions('v1.10.0', 'v1.9.2')).toBeGreaterThan(0)
    expect(compareShownVersions('v1.0.0 + 3 commits', 'v1.0.0')).toBeGreaterThan(0)
    expect(compareShownVersions('v1.0.0', 'v1.0.0 + 3 commits')).toBeLessThan(0)
    expect(compareShownVersions('abc1234', 'abc1234')).toBe(0)
    expect(compareShownVersions('abc1234', 'v1.0.0')).toBeNull()
    expect(compareShownVersions(null, 'v1.0.0')).toBeNull()
  })
})

// ---------- The list of installed apps ----------

const SHA = '0123456789abcdef0123456789abcdef01234567'
const cat = (id: string, parts: string[] = []): CatalogApp => ({ id, name: id.toUpperCase(), branch: `app/${id}`, components: parts.map((p) => ({ id: p })) }) as unknown as CatalogApp
const CAT = [cat('alpha', ['llama-cpp', 'extra']), cat('tour'), cat('unlisted'), cat('org')]
const record = (more: Partial<InstalledInfo> = {}): InstalledInfo => ({
  dir: at('private-dir'),
  launchPath: at('private-dir', 'private-program.exe'),
  launchArgs: ['--private-argument'],
  version: 'v1.2.0',
  method: 'zip',
  managed: true,
  installedAt: '2020-02-02T02:02:02.000Z',
  shortcuts: { desktop: null, startMenu: null },
  components: [],
  needsSetup: false,
  ...more
})
const viewsOf = (records: Record<string, InstalledInfo | null>, missing: string[] = []) => (): AppView[] =>
  CAT.map((c) => ({ app: c, missing: missing.includes(c.id), installed: records[c.id] ?? null }) as unknown as AppView)
const entry = (id: string, more: Record<string, unknown> = {}) => ({ id, version: 'v1.0.0', managed: true, components: [], shortcuts: { desktop: false, startMenu: false }, ...more })
const fileWith = (installs: unknown, apps: unknown[] = []): string => JSON.stringify({ format: 'rulz-settings-backup', version: 1, createdAt: '2026-12-15T10:00:00.000Z', launcher: '1.45.0', apps, installs })
const installsIn = (text: string) => {
  const file = readBackupText(text, CAT)
  if (typeof file === 'string') throw new Error(file)
  return file.installs
}

describe('the list of installed apps: saving', () => {
  it('notes every app with a record, in the order of the catalog, and no place of any', async () => {
    savePath = at('b.json')
    await put(LIVE(), '{"theme": "dark"}')
    const views = viewsOf(
      {
        // Given out of order on purpose: the catalog's order counts.
        org: record({ version: null, method: 'external', managed: false }),
        unlisted: record({ version: SHA, versionLabel: 'v1.0.0 + 3 commits', held: true, shortcuts: { desktop: at('private-desktop.lnk'), startMenu: null } }),
        tour: record({ version: 'v2.0.0' }),
        alpha: record({ components: ['extra', 'llama-cpp', 'extra', 'gone-part'], shortcuts: { desktop: null, startMenu: at('private-menu.lnk') } })
      },
      ['tour']
    )
    const r = await engine({ views }).backup()
    expect(r).toMatchObject({ ok: true, installs: 4 })
    const text = await read(savePath)
    expect((JSON.parse(text) as BackupFile).installs).toEqual([
      { id: 'alpha', version: 'v1.2.0', managed: true, components: ['llama-cpp', 'extra'], shortcuts: { desktop: false, startMenu: true } },
      // Its files are missing now: it is noted all the same.
      { id: 'tour', version: 'v2.0.0', managed: true, components: [], shortcuts: { desktop: false, startMenu: false } },
      { id: 'unlisted', version: SHA, label: 'v1.0.0 + 3 commits', managed: true, held: true, components: [], shortcuts: { desktop: true, startMenu: false } },
      // Never started, added by hand, version not known.
      { id: 'org', version: null, managed: false, components: [], shortcuts: { desktop: false, startMenu: false } }
    ])
    expect(text).not.toMatch(/private|2020-02-02|launchPath|launchArgs|installedAt|"dir"/)
    expect(text).not.toContain(JSON.stringify(dir).slice(1, -1))
  })
  it('takes parts and shortcuts of an unfinished setup from what Repair will add', async () => {
    savePath = at('b.json')
    const views = viewsOf({ alpha: record({ needsSetup: true, components: ['extra'], pending: { desktop: true, startMenu: false, components: ['llama-cpp'] } }) })
    expect(await engine({ views }).backup()).toMatchObject({ ok: true, installs: 1 })
    expect((JSON.parse(await read(savePath)) as BackupFile).installs![0]).toMatchObject({ components: ['llama-cpp', 'extra'], shortcuts: { desktop: true, startMenu: false } })
  })
  it('saves a version it would not read back as unknown, and drops such a label', async () => {
    savePath = at('b.json')
    const views = viewsOf({ alpha: record({ version: 'C:\\somewhere', versionLabel: 'D:\\else' }), tour: record({ version: 'unknown', versionLabel: 'app/tour @ 0123abc' }) })
    await engine({ views }).backup()
    const list = (JSON.parse(await read(savePath)) as BackupFile).installs!
    expect(list.map((i) => [i.version, i.label])).toEqual([[null, undefined], [null, 'app/tour @ 0123abc']])
  })
  it('saves only the list, and it opens with nothing to restore', async () => {
    savePath = at('b.json')
    const e = engine({ views: viewsOf({ unlisted: record(), org: record() }), catalog: CAT })
    // The answer still names the app the table knows, with nothing saved for it.
    expect(await e.backup()).toMatchObject({ ok: true, installs: 2, apps: [{ appId: 'org', fields: 0 }] })
    expect((JSON.parse(await read(savePath)) as BackupFile).apps).toEqual([])
    openPath = savePath
    const a = await e.preview()
    expect(a).toMatchObject({ ok: true, preview: { apps: [], installs: [{ id: 'unlisted' }, { id: 'org' }] } })
    if (a.ok) expect(listOnlyText(a.preview)).toContain('a list of 2 installed apps')
  })
  it('still stops for a secret that is an app version or label, not for one that is an app id', async () => {
    savePath = at('b.json')
    for (const [secret, more] of [['v7.7.7-hidden', { version: 'v7.7.7-hidden' }], ['v1.0.0 + 12345 commits', { versionLabel: 'v1.0.0 + 12345 commits' }]] as const) {
      await put(LIVE(), JSON.stringify({ apiKey: secret, theme: 'dark' }))
      expect(await engine({ views: viewsOf({ alpha: record(), unlisted: record(more) }) }).backup()).toMatchObject({ ok: false, message: expect.stringContaining('one of your keys') })
      expect(existsSync(savePath)).toBe(false)
    }
    await put(LIVE(), '{"apiKey": "unlisted", "theme": "dark"}')
    expect(await engine({ views: viewsOf({ alpha: record(), unlisted: record() }) }).backup()).toMatchObject({ ok: true, installs: 2 })
  })
})

describe('the list of installed apps: reading', () => {
  it('is empty when there is none or it is no list', () => {
    const old = JSON.parse(fileWith([])) as Record<string, unknown>
    delete old.installs
    expect(installsIn(JSON.stringify(old))).toEqual([])
    for (const bad of [null, 5, 'alpha', { id: 'alpha' }, true]) expect(installsIn(fileWith(bad))).toEqual([])
  })
  it('passes over a bad entry alone', () => {
    const list = [null, 5, 'alpha', [], {}, entry('nobody'), entry('__proto__'), entry('constructor'), { id: 7 }, entry('alpha'), entry('alpha', { version: 'v9.0.0' }), entry('tour')]
    expect(installsIn(fileWith(list)).map((i) => [i.id, i.version])).toEqual([['alpha', 'v1.0.0'], ['tour', 'v1.0.0']])
  })
  it('keeps only known parts, real booleans and versions and labels of the known forms', () => {
    const [a] = installsIn(fileWith([entry('alpha', { components: ['extra', 'nope', 'extra', '__proto__', 3], managed: 'yes', held: 1, shortcuts: { desktop: 'x', startMenu: true }, extra: 'C:\\x' })]))
    expect(a).toEqual({ id: 'alpha', version: 'v1.0.0', managed: false, components: ['extra'], shortcuts: { desktop: false, startMenu: true } })
    expect(installsIn(fileWith([entry('alpha', { components: 'extra', shortcuts: null })]))[0]).toMatchObject({ components: [], shortcuts: { desktop: false, startMenu: false } })
    const versionOf = (version: unknown) => installsIn(fileWith([entry('alpha', { version })]))[0].version
    for (const good of [SHA, 'v1.2.0', 'alpha-v1.2.0', 'b4567', '1.2.0.4', 'v2.0.0-rc.1', 'x'.repeat(60)]) expect(versionOf(good)).toBe(good)
    for (const bad of [null, 1, '', '-v1', '.v1', 'v 1', 'a/b', 'C:\\x', 'v1\n', 'x'.repeat(61), 'unknown']) expect(versionOf(bad)).toBeNull()
    const labelOf = (label: unknown) => installsIn(fileWith([entry('alpha', { label })]))[0]?.label
    for (const good of ['v1.0.0', 'v1.0.0 + 1 commit', 'v1.0.0 + 3 commits', 'app/alpha @ 0123abc']) expect(labelOf(good)).toBe(good)
    for (const bad of [null, 3, 'latest', 'v1', 'v1.0.0 + commits', 'C:\\x', 'app/tour @ 0123abc', 'app/alpha @ nothing', `v1.${'0'.repeat(60)}`]) expect(labelOf(bad)).toBeUndefined()
  })
  it('looks at no more than 200 entries', () => {
    const junk = Array.from({ length: 200 }, () => entry('nobody'))
    expect(installsIn(fileWith([...junk, entry('alpha')]))).toEqual([])
    expect(installsIn(fileWith([...junk.slice(1), entry('alpha')]))).toHaveLength(1)
  })
  it('reads the tags and parts of the real catalog', () => {
    const list = CATALOG.map((c): Record<string, unknown> => entry(c.id, { version: `${c.tagPrefix}10.20.30`, label: `${c.branch} @ 0123abc`, components: (c.components ?? []).map((p) => p.id) }))
    const file = readBackupText(fileWith(list))
    if (typeof file === 'string') throw new Error(file)
    expect(file.installs.map((i) => [i.id, i.version, i.label, i.components])).toEqual(list.map((i) => [i['id'], i['version'], i['label'], i['components']]))
  })
  it('leaves the settings part as a reader without the list takes it', () => {
    const apps = [{ id: 'alpha', version: 'v1.0.0', stores: { settings: { fields: { theme: 'dark' } } } }]
    const withList = JSON.parse(fileWith([entry('alpha')], apps)) as Record<string, unknown>
    const without = { ...withList }
    delete without.installs
    const a = readBackupText(JSON.stringify(withList), CAT)
    const b = readBackupText(JSON.stringify(without), CAT)
    if (typeof a === 'string' || typeof b === 'string') throw new Error('refused')
    expect(b).toEqual({ ...a, installs: [] })
  })
})

// ---------- The canary: what the table does not name never travels and never changes ----------

describe('markers in every place the table does not name', () => {
  const M = (n: number | string): string => `CANARY${n}x`
  const alpha = [
    '{',
    `    "theme": "dark", "${M(1)}": "${M(2)}",`,
    `    "ui": {"scale": 1.0, "${M(3)}": {"deep": ["${M(4)}", 1e-05, 1.50]}},`,
    `    "apiKey": "${M('SECRETA')}-\\u00e9\\/",`,
    `    "hooks": {"${M(5)}": "${M('SECRETB')}"},`,
    '    "note": "Gr\\u00fc\\u00dfe", "10": 1, "2": 2,',
    `    "__proto__": {"${M(6)}": 1.0},`,
    `    "servers": [{"id": "${M(7)}", "url": "http://localhost:1", "name": "a", "token": "${M('SECRETC')}", "${M(8)}": null}, "${M(9)}"],`,
    `    "models": {"m": {"temp": 1.0, "${M(10)}": true}, "${M(11)}": {"${M(12)}": 2}},`,
    '    "port": 5',
    '}'
  ].join('\r\n')
  const tour = `${M(13)}=${M(14)}\r\ntheme=dark\r\n; ${M(15)}\r\npass=${M('SECRETD')}\r\nshuffle=False`
  const org = `[General]\r\ntheme=dark\r\ngeometry="@ByteArray(${M(16)};\\x1\\0)"\r\nlogin=${M('SECRETE')}\r\n\r\n[${M(17)}]\r\ntheme=${M(18)}\r\n`
  const clip = (): Map<string, RegistryValue> =>
    new Map<string, RegistryValue>([
      ['ui/theme', { type: 'sz', data: 'dark' }],
      [`ui/${M(19)}`, { type: 'sz', data: M(20) }],
      ['login', { type: 'sz', data: M('SECRETF') }],
      ['geo', { type: 'other', data: M(21) }],
      ['volume', { type: 'dword', data: 5 }]
    ])
  const orgFile = (): string => at('localapp', 'Org', 'settings.ini')

  async function files(): Promise<string[]> {
    return [await read(LIVE()), await read(TOUR()), await read(orgFile()), JSON.stringify([...reg!])]
  }
  const marksIn = (t: string): string[] => [...new Set(t.match(/CANARY(?:\d+|SECRET.)x/g) ?? [])].sort()

  it('holds through saving, restoring and undoing', async () => {
    await put(LIVE(), alpha)
    await put(TOUR(), tour)
    await put(orgFile(), org)
    reg = clip()
    const original = await files()
    savePath = at('b.json')
    const e = engine()
    const saved = await e.backup()
    expect(saved).toMatchObject({ ok: true })
    const file = await read(savePath)
    expect(file).not.toMatch(/canary/i)
    expect(Object.keys((JSON.parse(file) as BackupFile).apps[0].stores.settings.fields)).toEqual(['theme', 'ui/scale', 'note', 'port'])

    // The same backup, with each value changed, goes back in.
    const other = file
      .replaceAll('"dark"', '"light"')
      .replace('"ui/scale": 1.0', '"ui/scale": 3')
      .replace('Gr\u00fc\u00dfe', 'Sch\u00f6n')
      .replace('"port": 5', '"port": 6')
      .replace('"name": "a"', '"name": "b"')
      .replace('"temp": 1.0', '"temp": 2')
      .replace('"key": "m"', '"key": "new"')
      .replace('"shuffle": false', '"shuffle": true')
      .replace('"volume": 5', '"volume": 9')
    const p = await open(e, other)
    expect(p.apps.map((a) => a.state)).toEqual(['ready', 'ready', 'ready', 'ready'])
    const r = await e.restore(p.confirmId, p.apps.map((a) => choice(a.appId, a.rows.map((x) => x.id))))
    expect(r.apps.map((a) => [a.ok, a.changed, a.message])).toEqual([[true, 6, null], [true, 2, null], [true, 1, null], [true, 2, null]])
    const restored = await files()
    restored.forEach((t, n) => {
      expect(t).not.toBe(original[n])
      expect(marksIn(t)).toEqual(marksIn(original[n]))
    })
    expect(restored[0]).toContain('"scale": 3.0')
    expect(restored[0]).toContain(`"apiKey": "${M('SECRETA')}-\\u00e9\\/"`)
    expect(restored[0]).toContain('"note": "Sch\\u00f6n", "10": 1, "2": 2')
    // No secret is in the record, in what the page gets or in the log.
    const v = (await e.undoView())!
    expect(JSON.stringify([p, r, v, logs, await read(UNDO())])).not.toContain('SECRET')

    expect((await e.undo(v.confirmId, [])).apps.map((a) => [a.ok, a.changed, a.kept])).toEqual([[true, 6, []], [true, 2, []], [true, 1, []], [true, 2, []]])
    const undone = await files()
    expect(undone).toEqual(original)
    expect(Buffer.from(undone[0]).equals(Buffer.from(alpha))).toBe(true)
  })
})

// ---------- A new preview, and what installing the listed apps needs ----------

describe('a new preview of the file that was read', () => {
  const content = (): string => backupOf({ alpha: { settings: { fields: { theme: 'light' } } } })

  it('has a new confirm id, and no older one becomes valid again', async () => {
    await put(LIVE(), '{"theme": "dark"}')
    const e = engine()
    const first = await open(e, content())
    // Hours later, as after installing many apps.
    clock += CONFIRM_TTL_MS * 30
    expect(await e.check(first.confirmId)).toBeNull()
    const second = (await e.again(first.backupId))!
    expect(second.backupId).toBe(first.backupId)
    expect(second.confirmId).not.toBe(first.confirmId)
    expect(second.apps).toEqual(first.apps)
    expect(await e.restore(first.confirmId, [choice('alpha')])).toMatchObject({ apps: [], error: expect.stringContaining('no longer valid') })
    expect(await e.restore(second.confirmId, [choice('alpha')])).toMatchObject({ error: null, apps: [{ ok: true, changed: 1 }] })
    // A restore uses its id up; the file gives another one.
    const third = (await e.again(first.backupId))!
    expect([first.confirmId, second.confirmId]).not.toContain(third.confirmId)
    for (const id of [first.confirmId, second.confirmId]) expect(await e.restore(id, [choice('alpha')])).toMatchObject({ apps: [], error: expect.stringContaining('no longer valid') })
  })
  it('runs out like the first one, and reads the apps as they are then', async () => {
    const e = engine()
    gone.add('alpha')
    const first = await open(e, content())
    expect(app(first, 'alpha').state).toBe('notInstalled')
    gone.clear()
    await put(LIVE(), '{"theme": "dark"}')
    const second = (await e.again(first.backupId))!
    expect(app(second, 'alpha').state).toBe('ready')
    clock += CONFIRM_TTL_MS + 1
    // Marked as run out, so that the window makes a new preview and does not just report it.
    expect(await e.restore(second.confirmId, [choice('alpha')])).toMatchObject({ error: expect.stringContaining('expired'), ranOut: true })
    expect(await e.restore(second.confirmId, [choice('alpha')])).toMatchObject({ error: expect.stringContaining('no longer valid'), ranOut: true })
  })
  it('is only for the file read last, and not after it was closed', async () => {
    const e = engine()
    const first = await open(e, content())
    const other = await open(e, content())
    expect(await e.again(first.backupId)).toBeNull()
    expect(await e.again(other.confirmId)).toBeNull()
    await e.close(first.backupId)
    expect(await e.again(other.backupId)).not.toBeNull()
    const last = (await e.again(other.backupId))!
    await e.close(other.backupId)
    expect(await e.again(other.backupId)).toBeNull()
    expect(await e.restore(last.confirmId, [choice('alpha')])).toMatchObject({ error: expect.stringContaining('no longer valid') })
  })
})

describe('an app that was never started', () => {
  const content = backupOf({ alpha: { settings: { fields: { theme: 'light' } } } })

  it('says so in a field of its own', async () => {
    const e = engine()
    const p = await open(e, content)
    expect(app(p, 'alpha')).toMatchObject({ state: 'blocked', neverStarted: true })
    await put(LIVE(), '{"theme": "dark"}')
    expect(app((await e.check(p.confirmId))!, 'alpha')).toMatchObject({ state: 'ready', neverStarted: false })
  })
  it('is not said of one that is blocked for another reason', async () => {
    await put(LIVE(), '{"theme": "dar')
    expect(app(await open(engine(), content), 'alpha')).toMatchObject({ state: 'blocked', neverStarted: false })
  })
})

describe('installing from the list: what the file gives', () => {
  it('a file with only the list opens, and gives a new preview', async () => {
    const e = engine({ catalog: CAT })
    const p = await open(e, fileWith([entry('alpha'), entry('tour', { held: true })]))
    expect(p).toMatchObject({ apps: [], installs: [{ id: 'alpha' }, { id: 'tour', held: true }], unknownInstalls: [] })
    expect((await e.again(p.backupId))!.installs).toEqual(p.installs)
  })
  it('names an unknown app only by an id of the plain form, and takes no place or address from a hostile list', async () => {
    const hostile = [
      entry('old-app'),
      entry('old-app'),
      entry('C:\\Windows\\cmd.exe'),
      entry('https://example.test/x'),
      entry('..'),
      entry('__proto__x '),
      { id: 7 },
      null,
      entry('alpha', { dir: 'C:\\x', url: 'https://example.test', command: 'calc', version: 'C:\\y', label: 'http://z', components: ['..\\x'] })
    ]
    const p = await open(engine({ catalog: CAT }), fileWith(hostile))
    expect(p.unknownInstalls).toEqual(['old-app'])
    expect(p.installs).toEqual([{ id: 'alpha', version: null, managed: true, components: [], shortcuts: { desktop: false, startMenu: false } }])
    for (const bad of [null, 5, 'alpha', { id: 'alpha' }]) expect(await open(engine({ catalog: CAT }), fileWith(bad))).toMatchObject({ installs: [], unknownInstalls: [] })
  })
})
