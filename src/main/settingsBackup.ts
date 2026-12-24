import { createHash, randomBytes, randomUUID } from 'node:crypto'
import { realpath, rm, stat } from 'node:fs/promises'
import { basename, dirname, isAbsolute, join } from 'node:path'
import { CATALOG } from '@shared/catalog'
import { JOBS_RUNNING } from '@shared/maintenance'
import {
  BACKUP_FORMAT,
  BACKUP_MAX_BYTES,
  BACKUP_VERSION,
  type AppSpec,
  type BackupAnswer,
  type BackupApp,
  type BackupFile,
  type BackupInstall,
  type BackupStore,
  type CollectionSpec,
  type ConfirmRow,
  type FieldKind,
  type FieldSpec,
  type PreviewAnswer,
  type RestoreAppView,
  type RestoreChoice,
  type RestoredApp,
  type RestorePreview,
  type RestoreResult,
  type RestoreState,
  type SavedApp,
  type StoreSpec,
  type UndoResult,
  type UndoView
} from '@shared/settingsBackup'
import {
  checkField,
  checkKey,
  checkUrl,
  isSecretPath,
  isUnsafeName,
  joinPath,
  matchPart,
  pathId,
  samePath,
  sameValue,
  shownName,
  shownValue,
  textsIn,
  type Plain,
  type Refusal
} from '@shared/settingsCheck'
import type { AppView, CatalogApp, InstalledInfo } from '@shared/types'
import { CONFIRM_TTL_MS, STEP_MS, StepTimeout, within } from './cleanup'
import { compareVersions } from './github'
import {
  ABSENT,
  decodeText,
  decodeValue,
  emptyText,
  encodeValue,
  fitsField,
  isRawNumber,
  isTreeObject,
  makeFolderOf,
  member,
  openRegistry,
  openText,
  parseExact,
  plainOf,
  readLive,
  replaceFile,
  sameRegistryValue,
  secretsAt,
  secretsInDamaged,
  setMember,
  StoreError,
  treeEqual,
  type Edit,
  type RegistryPort,
  type RegistryValue,
  type StoreDoc
} from './settingsStores'

// Back up and restore settings: the engine behind the Maintenance page's "Settings backup". The rules are in
// docs/settings-backup.md, the shapes in shared/settingsBackup.ts, the checks of a value in shared/settingsCheck.ts, the file
// formats in settingsStores.ts.
//
// What holds everywhere here: only places and fields of the table are read for a backup or written by a restore; what comes
// from a backup file, the page or the undo record is checked like a stranger's; a restore is worked out from the app's file
// as it is at that moment, and the old values are on the disk before the app's file changes.

export interface SettingsBackupDeps {
  spec: readonly AppSpec[]
  env: Readonly<Record<string, string | undefined>>
  home: string
  appData: string
  localAppData: string
  /** null: no registry here (a preview or test run of the launcher). */
  registry: RegistryPort | null
  /** The launcher's own data folder: the undo record is kept there. */
  userData: string
  launcherVersion: string
  now: () => number
  views: () => AppView[]
  /** The apps a backup's list of installed apps may name; unset is the launcher's catalog (tests make up their own). */
  catalog?: readonly CatalogApp[]
  /** Whether each of these apps runs now; null when that can't be told. One call is one look at the PC's programs. */
  runsNow: (appIds: string[]) => Promise<ReadonlyMap<string, boolean | null>>
  /** An install, update, repair or removal runs. */
  anyBusy: () => boolean
  /** Refuses installs, updates and removals meanwhile. */
  setLock: (on: boolean) => void
  /** Refuses to start these apps meanwhile; null ends that. */
  holdLaunch: (appIds: string[] | null) => void
  /** Why a running workflow keeps this app as it is (flow.ts `blocks`), or null. Its settings are then left alone. */
  workflowBlocks?: (appId: string) => Promise<string | null>
  saveDialog: (defaultName: string) => Promise<string | null>
  openDialog: () => Promise<string | null>
  /** Never gets a value, a key or a path of the owner's. */
  log?: (message: string) => void
  /** The limit of one look at the disk (tests make it short). */
  stepMs?: number
}

export const UNDO_FILE = 'settings-undo.json'

// ---------- Texts ----------

const T = {
  busy: `${JOBS_RUNNING}.`,
  oldList: 'This list is no longer valid. Open the backup again.',
  expiredList: 'This list has expired after 10 minutes. Open the backup again.',
  oldUndo: 'This can no longer be undone from here. Look at the page again.',
  failed: 'Something went wrong in the launcher, so it stopped.',
  running: 'It is running. Close it first.',
  startedMeanwhile: 'It was started meanwhile, so it was left alone.',
  cantTell: "The launcher can't tell whether it is running. Close it and confirm that.",
  notInstalled: 'It is not installed.',
  newer: 'The backup comes from a newer version of it, and that was not confirmed.',
  changedMeanwhile: 'Its settings changed at that moment, so they were left alone. Try again.',
  noUndo: "The launcher couldn't save what it needs for Undo, so nothing was changed.",
  writeFailed: "Its settings file couldn't be written, so it is as it was.",
  registryFailed: "Its settings in the Windows registry couldn't be written completely. Undo puts the earlier ones back.",
  moved: 'Its settings are in another place now than when they were restored, so they were left alone.',
  proof: "The launcher couldn't change only these settings in its file, so it was left alone."
} as const

const plural = (n: number, one: string, many = `${one}s`): string => `${n} ${n === 1 ? one : many}`

function refusalText(label: string, why: Refusal): string {
  if (why === 'key') return `${label}: the value looks like a key, so it is not used.`
  if (why === 'address') return `${label}: the address is not a plain http address.`
  if (why === 'path') return `${label}: the folder or file is not on a drive of this PC.`
  return `${label}: the value in the backup can't be used.`
}

// ---------- Small helpers ----------

const codeOf = (e: unknown): string => (e instanceof StoreError ? e.fault : ((e as NodeJS.ErrnoException | null)?.code ?? (e as Error | null)?.name ?? 'error'))

const asObject = (v: unknown): Record<string, unknown> => (isTreeObject(v) ? v : {})

/** The own members of an object from outside, as pairs. */
const pairs = (v: unknown): [string, unknown][] => (isTreeObject(v) ? Object.keys(v).map((k) => [k, v[k]]) : [])

function setDeep(o: Record<string, unknown>, path: readonly string[], value: unknown): void {
  let at = o
  for (const key of path.slice(0, -1)) {
    const next = member(at, key)
    if (isTreeObject(next)) at = next
    else {
      const made: Record<string, unknown> = {}
      setMember(at, key, made)
      at = made
    }
  }
  setMember(at, path[path.length - 1], value)
}

function readDeep(v: unknown, path: readonly string[]): unknown {
  let at = v
  for (const key of path) {
    at = member(at, key)
    if (at === ABSENT) return ABSENT
  }
  return at
}

/** What is at a place; undefined when a value that is no object lies above it, or the format can't have such a place. */
function reach(doc: StoreDoc, path: readonly string[]): unknown {
  try {
    return doc.holds(path) ? doc.read(path) : undefined
  } catch {
    return undefined
  }
}

/** The same, for a place that is only read: what can't be there is absent. */
function readAt(doc: StoreDoc, path: readonly string[]): unknown {
  const v = reach(doc, path)
  return v === undefined ? ABSENT : v
}

/** Fills in what `o` lacks; what it has stays. */
function fillIn(o: Record<string, unknown>, extra: Record<string, unknown>): void {
  for (const [key, value] of pairs(extra)) {
    const here = member(o, key)
    if (here === ABSENT) setMember(o, key, value)
    else if (isTreeObject(here) && isTreeObject(value)) fillIn(here, value)
  }
}

/** Everything in `part` is in `whole` with the same value; `whole` may have more. */
function holdsAll(whole: unknown, part: unknown): boolean {
  if (isTreeObject(part)) return isTreeObject(whole) && Object.keys(part).every((k) => holdsAll(member(whole, k), part[k]))
  if (Array.isArray(part)) return Array.isArray(whole) && whole.length === part.length && part.every((v, n) => holdsAll(whole[n], v))
  if (isRawNumber(part)) return isRawNumber(whole) && Number(whole.rawJSON) === Number(part.rawJSON)
  return whole === part
}

/** The version as the launcher shows it. */
function versionOf(info: InstalledInfo): string | null {
  const v = info.versionLabel?.trim() || info.version?.trim() || ''
  return v ? (/^[0-9a-f]{40}$/i.test(v) ? v.slice(0, 7) : shownName(v)) : null
}

/** Positive when `a` is newer, null when the two can't be compared. "v1.2.0 + 3 commits" is newer than "v1.2.0". */
export function compareShownVersions(a: string | null, b: string | null): number | null {
  if (a === null || b === null) return null
  if (a === b) return 0
  const read = (v: string): { base: string; extra: number } | null => {
    const m = /^v?(\d+(?:\.\d+)+)(?:\s*\+\s*(\d+) commits?)?(?![\w.])/i.exec(v)
    return m ? { base: m[1], extra: Number(m[2] ?? 0) } : null
  }
  const x = read(a)
  const y = read(b)
  return x && y ? compareVersions(x.base, y.base) || x.extra - y.extra : null
}

// ---------- Opening a backup file ----------

const MAX_FILE_DEPTH = 16
const MAX_FILE_VALUES = 200_000

/** Looks at the brackets and commas only, before anything parses the text: deep or huge nesting is refused early. */
function withinLimits(text: string): boolean {
  let depth = 0
  let values = 0
  for (let at = 0; at < text.length; at++) {
    const c = text[at]
    if (c === '"') {
      for (at++; at < text.length && text[at] !== '"'; at++) if (text[at] === '\\') at++
    } else if (c === '{' || c === '[') {
      values++
      if (++depth > MAX_FILE_DEPTH) return false
    } else if (c === '}' || c === ']') depth--
    else if (c === ',') values++
    if (values > MAX_FILE_VALUES) return false
  }
  return true
}

function hasUnsafeName(v: unknown): boolean {
  if (Array.isArray(v)) return v.some(hasUnsafeName)
  return isTreeObject(v) && Object.keys(v).some((k) => isUnsafeName(k) || hasUnsafeName(v[k]))
}

interface OpenedApp {
  id: string
  version: string | null
  stores: Record<string, unknown>
}

interface OpenedFile {
  createdAt: string | null
  launcher: string | null
  apps: OpenedApp[]
  installs: BackupInstall[]
  unknownInstalls: string[]
}

// ---------- The list of installed apps ----------

const MAX_INSTALLS = 200
/** The form of an app's id. What has another one is not even named. */
const APP_ID = /^[a-z0-9][a-z0-9-]{0,59}$/i
/** A release tag or a commit. Neither a folder nor a web address can be spelled with these characters. */
const INSTALL_VERSION = /^[A-Za-z0-9][A-Za-z0-9._-]{0,59}$/
/** A release as the launcher labels it: "v1.0.0", "v1.0.0 + 3 commits". */
const RELEASE_LABEL = /^v\d+(\.\d+)+(-[0-9A-Za-z.]+)?( \+ \d+ commits?)?$/

/** A source install without a release is labelled with its app's own branch: "app/x @ abc1234". */
function isLabel(label: string, app: CatalogApp): boolean {
  if (label.length > 60) return false
  const branch = `${app.branch} @ `
  return RELEASE_LABEL.test(label) || (label.startsWith(branch) && /^[0-9a-f]{7}$/.test(label.slice(branch.length)))
}

/**
 * One entry of the list, rebuilt from what passes; null when its app is not in the catalog. The same for what is saved and
 * what is read, so a file never holds what would not be taken from it.
 */
function cleanInstall(entry: unknown, catalog: readonly CatalogApp[]): BackupInstall | null {
  const id = member(entry, 'id')
  const app = catalog.find((a) => a.id === id)
  if (!app) return null
  const version = member(entry, 'version')
  const label = member(entry, 'label')
  const components = member(entry, 'components')
  const shortcuts = member(entry, 'shortcuts')
  const listed: readonly unknown[] = Array.isArray(components) ? components : []
  return {
    id: app.id,
    // "unknown" is what a git install records when it can't read its commit.
    version: typeof version === 'string' && version !== 'unknown' && INSTALL_VERSION.test(version) ? version : null,
    ...(typeof label === 'string' && isLabel(label, app) ? { label } : {}),
    managed: member(entry, 'managed') === true,
    ...(member(entry, 'held') === true ? { held: true as const } : {}),
    components: (app.components ?? []).map((c) => c.id).filter((c) => listed.includes(c)),
    shortcuts: { desktop: member(shortcuts, 'desktop') === true, startMenu: member(shortcuts, 'startMenu') === true }
  }
}

/** A list from a file: what is no list is an empty one, and a bad entry is passed over alone. */
function readInstalls(list: unknown, catalog: readonly CatalogApp[]): BackupInstall[] {
  const out: BackupInstall[] = []
  for (const entry of Array.isArray(list) ? list.slice(0, MAX_INSTALLS) : []) {
    const one = cleanInstall(entry, catalog)
    if (one && !out.some((x) => x.id === one.id)) out.push(one)
  }
  return out
}

/** The ids of the list that are no app of this launcher, to be named. */
function unknownInstalls(list: unknown, catalog: readonly CatalogApp[]): string[] {
  const out = new Set<string>()
  for (const entry of Array.isArray(list) ? list.slice(0, MAX_INSTALLS) : []) {
    const id = member(entry, 'id')
    if (typeof id === 'string' && APP_ID.test(id) && !catalog.some((a) => a.id === id)) out.add(shownName(id))
  }
  return [...out]
}

/** What an install record says about an app that may travel: never a folder, program, argument, date or shortcut file. */
function noteInstall(app: CatalogApp, info: InstalledInfo): BackupInstall | null {
  // A setup that did not finish has not added its shortcuts and parts yet: what Repair will add is what was asked for.
  const pending = info.needsSetup ? info.pending : undefined
  const entry = {
    id: app.id,
    version: info.version,
    label: info.versionLabel,
    managed: info.managed,
    held: info.held,
    // Parts of an earlier install stay when Repair finishes, so they are part of it too.
    components: [...(info.components ?? []), ...(pending?.components ?? [])],
    shortcuts: pending ? { desktop: pending.desktop, startMenu: pending.startMenu } : { desktop: !!info.shortcuts?.desktop, startMenu: !!info.shortcuts?.startMenu }
  }
  return cleanInstall(entry, [app])
}

/** Reads a backup's text. Nothing in it is trusted yet: each value is checked when it is planned. A string says why it is refused. */
export function readBackupText(text: string, catalog: readonly CatalogApp[] = CATALOG): OpenedFile | string {
  const notOurs = 'This is not a settings backup of the launcher.'
  const body = text.replace(/^\ufeff/, '')
  if (!withinLimits(body)) return notOurs
  let data: unknown
  try {
    data = parseExact(body)
  } catch {
    return 'This file is damaged or is not a settings backup.'
  }
  if (member(data, 'format') !== BACKUP_FORMAT) return notOurs
  const version = plainOf(member(data, 'version'))
  if (typeof version !== 'number' || !Number.isInteger(version) || version < 1) return notOurs
  if (version > BACKUP_VERSION) return 'This backup was made by a newer launcher. Update the launcher first.'
  const list = member(data, 'apps')
  if (!Array.isArray(list) || list.length > 200 || hasUnsafeName(data)) return notOurs
  const text_ = (v: unknown, max: number): string | null => (typeof v === 'string' && v.trim() ? shownName(v, max) || null : null)
  const apps: OpenedApp[] = []
  for (const a of list) {
    const id = member(a, 'id')
    if (typeof id !== 'string' || !id || apps.some((x) => x.id === id)) continue
    apps.push({ id, version: text_(member(a, 'version'), 60), stores: asObject(member(a, 'stores')) })
  }
  const created = member(data, 'createdAt')
  const time = typeof created === 'string' && created.length <= 40 ? Date.parse(created) : NaN
  return { createdAt: Number.isNaN(time) ? null : new Date(time).toISOString(), launcher: text_(member(data, 'launcher'), 40), apps, installs: readInstalls(member(data, 'installs'), catalog), unknownInstalls: unknownInstalls(member(data, 'installs'), catalog) }
}

// ---------- The undo record ----------

const UNDO_FORMAT = 'rulz-settings-undo'

/** One restored field, or one entry the restore added (then `field` is absent). */
interface UndoChange {
  /** The collection it is in (joinPath), absent for a field of the store itself. */
  coll?: string
  /** The entry: a map's key, or a list's natural key. */
  key?: string
  match?: string
  field?: string
  /** How many parts of the place were there before (see Edit). */
  keep: number
  /** The exact earlier text; null when there was nothing. It may be a value the checks would refuse, and is never shown. */
  old: string | null
  /** What the restore wrote. */
  new: string
}

interface UndoStore {
  id: string
  /** The file or registry key it was: an app whose folder was moved since has other settings under the same name. */
  place: string
  /** The restore made the file. */
  created: boolean
  changes: UndoChange[]
}

interface UndoRecord {
  /** The record of the restore before, as text, until this one is known to have changed something. */
  previous?: string
  id: string
  restoredAt: string
  apps: { id: string; stores: UndoStore[] }[]
}

/** The record is read like any file from outside: what doesn't fit its shape is dropped. The table is checked when it is used. */
function readUndoText(text: string): UndoRecord | null {
  let data: unknown
  try {
    data = JSON.parse(text)
  } catch {
    return null
  }
  const id = member(data, 'id')
  const restoredAt = member(data, 'restoredAt')
  if (member(data, 'format') !== UNDO_FORMAT || member(data, 'version') !== 1 || typeof id !== 'string' || typeof restoredAt !== 'string') return null
  if (Number.isNaN(Date.parse(restoredAt))) return null
  const list = (v: unknown): unknown[] => (Array.isArray(v) ? v : [])
  const apps: UndoRecord['apps'] = []
  for (const a of list(member(data, 'apps'))) {
    const appId = member(a, 'id')
    if (typeof appId !== 'string' || apps.some((x) => x.id === appId)) continue
    const stores: UndoStore[] = []
    for (const s of list(member(a, 'stores'))) {
      const storeId = member(s, 'id')
      const place = member(s, 'place')
      if (typeof storeId !== 'string' || typeof place !== 'string' || stores.some((x) => x.id === storeId)) continue
      const changes: UndoChange[] = []
      for (const c of list(member(s, 'changes'))) {
        const part = (name: string): string | undefined => {
          const v = member(c, name)
          return typeof v === 'string' ? v : undefined
        }
        const old = member(c, 'old')
        const keep = member(c, 'keep')
        const next = part('new')
        if ((old !== null && typeof old !== 'string') || next === undefined || !Number.isInteger(keep) || (keep as number) < -1) continue
        changes.push({ coll: part('coll'), key: part('key'), match: part('match'), field: part('field'), keep: keep as number, old, new: next })
      }
      if (changes.length) stores.push({ id: storeId, place, created: member(s, 'created') === true, changes })
    }
    if (stores.length) apps.push({ id: appId, stores })
  }
  const previous = member(data, 'previous')
  return apps.length ? { id, restoredAt, apps, ...(typeof previous === 'string' ? { previous } : {}) } : null
}

// ---------- Plans ----------

type Where = { file: string } | { key: string }

const placeId = (where: Where): string => ('file' in where ? `file:${pathId(where.file)}` : `key:${where.key.toLowerCase()}`)

interface OpenStore {
  store: StoreSpec
  where: Where
  doc: StoreDoc
  /** The file's bytes as read; null for a file that is not there yet and for the registry. */
  bytes: Buffer | null
  /** The registry values as read (null: no such key). */
  values: Map<string, RegistryValue> | null
  /** There is nothing there yet. */
  fresh: boolean
  /** Current values of the store's secret fields: only used so that none is shown. */
  secrets: string[]
}

type StoreLook = { ok: true; open: OpenStore } | { ok: false; reason: string; missing: boolean; damaged?: string }

interface Change {
  label: string
  edit: Edit
  undo: UndoChange
}

interface Row extends Omit<ConfirmRow, 'mark'> {
  /** The exact text that is there now: a ticked row is only written while this is still so. */
  now: string | null
  /** One, or those of a group: all of them are written or none. */
  changes: Change[]
}

/** A field of the backup and the place it goes to. */
interface Wanted {
  field: FieldSpec
  path: readonly string[]
  saved: unknown
  label: string
  at: Pick<UndoChange, 'coll' | 'key' | 'match'>
}

/** How one field was planned: null when it is not used (the reason is in the skipped list). */
type Planned = { id: string; current: string; next: string; now: string | null } | null

interface StorePlan {
  open: OpenStore
  autos: Change[]
  rows: Row[]
}

interface AppPlan {
  stores: StorePlan[]
  skipped: string[]
  /** Rows whose value is there already. */
  same: Set<string>
  /** Stores that can't be restored now, and why. */
  closed: string[]
  /** Why nothing of the app can be restored. */
  blocked: string | null
  /** ...and starting it once would help: a store it has not made yet. */
  neverStarted: boolean
}

type RunState = 'stopped' | 'running' | 'cantTell'

/** An app of a list whose state is "does it run". */
interface RunAsk {
  view: AppView
  row: { state: RestoreState; reason: string | null }
}

/** A file that was read, kept so that a new preview of it can be made. */
interface Kept {
  backupId: string
  fileName: string
  file: OpenedFile
}

interface Opened extends Kept {
  confirmId: string
  expires: number
  /** The rows of the last preview: id -> what was there, the label and the app. */
  offered: Map<string, { now: string | null; label: string; appId: string }>
}

/** Looks at the folders and files named in a backup, each once, and stops asking a drive that does not answer. */
class Disk {
  private readonly seen = new Map<string, boolean>()
  private readonly slow = new Set<string>()

  constructor(private readonly ms: number) {}

  async has(path: string, of: 'folder' | 'file'): Promise<boolean> {
    const drive = path.slice(0, 1).toLowerCase()
    if (this.slow.has(drive)) return false
    const id = `${of}|${pathId(path)}`
    let there = this.seen.get(id)
    if (there === undefined) {
      there = await within(stat(path), this.ms).then(
        (st) => (of === 'folder' ? st.isDirectory() : st.isFile()),
        (e) => {
          if (e instanceof StepTimeout) this.slow.add(drive)
          return false
        }
      )
      this.seen.set(id, there)
    }
    return there
  }

  /** The first path of a value that is not there; null when all are. */
  async missing(kind: FieldKind, value: Plain): Promise<string | null> {
    if (kind.t === 'list' && Array.isArray(value)) {
      for (const v of value) {
        const m = await this.missing(kind.of, v)
        if (m !== null) return m
      }
      return null
    }
    return kind.t === 'path' && typeof value === 'string' && value !== '' && !(await this.has(value, kind.of)) ? value : null
  }
}

const MAX_SKIPPED = 60

class Skipped {
  private readonly lines = new Set<string>()
  add(line: string): void {
    this.lines.add(line)
  }
  list(): string[] {
    const all = [...this.lines]
    return all.length > MAX_SKIPPED ? [...all.slice(0, MAX_SKIPPED), `And ${all.length - MAX_SKIPPED} more.`] : all
  }
}

/** The address comes first, so that it is seen also where a long text is cut. */
const outsideWarn = (value: Plain): string => {
  const out = textsIn(value).flatMap((t) => t.split('\n')).filter((line) => !checkUrl(line)?.loopback).map((line) => shownValue(line))
  return `${out.join(', ')} ${out.length === 1 ? 'is' : 'are'} not on this PC: what the app sends there leaves the PC.`
}

const fieldOf = (fields: readonly FieldSpec[], path: readonly string[]): FieldSpec | undefined => fields.find((f) => samePath(f.path, path))
const collectionsOf = (store: StoreSpec): readonly CollectionSpec[] => (store.format === 'json' ? (store.collections ?? []) : [])
const rootOf = (store: StoreSpec): 'object' | 'array' => (collectionsOf(store).some((c) => c.path.length === 0 && c.shape === 'list') ? 'array' : 'object')

/**
 * The natural key of a list's entry; null when it has none (no match field has a value, or one of them has a value that could
 * never be in a backup).
 */
function entryKey(coll: CollectionSpec, entry: (path: readonly string[]) => unknown): string | null {
  const parts: string[] = []
  for (const path of coll.match ?? []) {
    const field = fieldOf(coll.fields, path)
    if (!field) return null
    const v = entry(path)
    const c = checkField({ ...field, emptyOk: false, nullOk: false }, v === ABSENT ? null : plainOf(v))
    if (!c.ok && c.why !== 'empty') return null
    parts.push(c.ok ? matchPart(field.kind, c.value) : '')
  }
  return parts.some((p) => p) ? JSON.stringify(parts) : null
}

/** Whether a map's entry is a secret as a whole. A secret field inside it is no reason to refuse the rest of the entry. */
function isSecretEntry(store: StoreSpec, coll: CollectionSpec, key: string): boolean {
  const path = [...coll.path, key]
  return isSecretPath({ secrets: store.secrets.filter((x) => x.length <= path.length) }, path)
}

/** A value of the backup for checkField: null is a value of its own, an object is none a field can have. */
function savedValue(v: unknown): unknown {
  const plain = plainOf(v)
  return plain === undefined ? {} : plain
}

/** What an entry of a list is called in a message: the values that tell it apart. */
function entryName(coll: CollectionSpec, entry: unknown, secrets: OpenStore['secrets']): string {
  const parts = (coll.match ?? []).map((p) => plainOf(readDeep(entry, p))).filter((v) => v !== undefined && v !== null && v !== '')
  return shownName(parts.map((v) => shownValue(v, secrets)).join(', '), 120)
}

// ---------- The engine ----------

export class SettingsBackup {
  private readonly salt = randomUUID()
  private opened: Opened | null = null
  private kept: Kept | null = null
  private readonly undoIds = new Map<string, { expires: number; record: string }>()
  private chain: Promise<unknown> = Promise.resolve()

  constructor(private readonly d: SettingsBackupDeps) {}

  /** One call at a time: a restore must not meet another one's half-way state. */
  private queue<T>(work: () => Promise<T>, failed: () => T): Promise<T> {
    const next = this.chain.then(work).catch((e) => {
      this.log(`Settings backup: stopped (${codeOf(e)})`)
      return failed()
    })
    this.chain = next
    return next
  }

  private log(message: string): void {
    try {
      this.d.log?.(message)
    } catch {
      // The log must never stop a restore.
    }
  }

  private ms(): number {
    return this.d.stepMs ?? STEP_MS
  }

  // ---------- Stores ----------

  private envValue(name: string): string {
    const key = Object.keys(this.d.env).find((k) => k.toLowerCase() === name.toLowerCase())
    return (key === undefined ? '' : (this.d.env[key] ?? '')).trim().replace(/^"(.*)"$/, '$1').trim()
  }

  /** Where the store is, from the table alone. A string says why that can't be told. */
  private place(store: StoreSpec, dir: string | null): Where | string {
    if (store.format === 'registry') return store.key ? { key: store.key } : 'The table names no place for it.'
    const p = store.place
    if (!p) return 'The table names no place for it.'
    const moved = p.env ? this.envValue(p.env.name) : ''
    if (p.env && moved) {
      // Each app reads "~" or "%NAME%" in its own way: guessing could write to a place the app never looks at.
      if (!isAbsolute(moved) || /%[^%]+%/.test(moved)) return `Its folder is set by ${p.env.name} in a way the launcher can't follow.`
      return { file: p.env.is === 'file' ? join(moved) : join(moved, p.env.rel ?? p.rel) }
    }
    const base = { appData: this.d.appData, localAppData: this.d.localAppData, home: this.d.home, install: dir ?? '' }[p.base]
    return base && isAbsolute(base) ? { file: join(base, p.rel) } : "The launcher can't tell where its settings are."
  }

  private samePlace(store: StoreSpec, dir: string | null, place: string): boolean {
    const where = this.place(store, dir)
    return typeof where === 'object' && placeId(where) === place
  }

  /** Reads a store as it is now. Never throws. */
  private async look(store: StoreSpec, name: string, dir: string | null): Promise<StoreLook> {
    const no = (reason: string, missing = false, damaged?: string): StoreLook => ({ ok: false, reason, missing, damaged })
    const startOnce = `Start ${name} once first, so that it makes its settings.`
    const where = this.place(store, dir)
    if (typeof where === 'string') return no(where)

    if ('key' in where) {
      if (!this.d.registry) return no("Its settings are in the Windows registry, which isn't used here.")
      let values: Map<string, RegistryValue> | null
      try {
        values = await within(this.d.registry.read(where.key), this.ms())
      } catch (e) {
        this.log(`Settings backup: the registry key of a store could not be read (${codeOf(e)})`)
        return no("Its settings in the Windows registry can't be read now.")
      }
      if (!values && store.missing === 'startOnce') return no(startOnce, true)
      return { ok: true, open: this.withSecrets({ store, where, doc: openRegistry(values ?? new Map()), bytes: null, values, fresh: !values, secrets: [] }) }
    }

    const format = store.format as 'json' | 'ini' | 'qtini'
    const live = await readLive(where.file, this.ms())
    if (live.state === 'missing') {
      // The app's own folder is never made here: without it there is no app to have settings.
      if (store.place?.base === 'install' && !(await new Disk(this.ms()).has(dirname(where.file), 'folder'))) return no("The app's folder is not there.")
      if (store.recoverySibling) {
        const sibling = await readLive(this.siblingOf(where.file, store.recoverySibling), this.ms())
        if (sibling.state !== 'missing') return no('Its settings file is gone and only a copy of it is there. Start the app first, so that it can put it back.')
      }
      if (store.missing === 'startOnce') return no(startOnce, true)
      return { ok: true, open: { store, where, doc: openText(format, emptyText(format, rootOf(store)), rootOf(store)), bytes: null, values: null, fresh: true, secrets: [] } }
    }
    if (live.state === 'link') return no('Its settings file is a link, which the launcher leaves alone.')
    if (live.state !== 'ok') return no("Its settings file can't be read now.")
    const text = decodeText(live.bytes)
    if (text === null) return no('Its settings file is damaged, so it is left alone.', false, live.bytes.toString('latin1'))
    try {
      return { ok: true, open: this.withSecrets({ store, where, doc: openText(format, text, rootOf(store)), bytes: live.bytes, values: null, fresh: false, secrets: [] }) }
    } catch {
      return no('Its settings file is damaged or has another form, so it is left alone.', false, text)
    }
  }

  private siblingOf(file: string, sibling: string): string {
    return sibling.startsWith('.') ? file + sibling : join(file, '..', sibling)
  }

  /** Collects the secrets that are in the store now (8 characters or more; a shorter one would be found in every text). */
  private withSecrets(open: OpenStore): OpenStore {
    const found: string[] = []
    for (const path of open.store.secrets) {
      try {
        if (open.store.format === 'json') found.push(...secretsAt(open.doc.read([]), path))
        else {
          const v = path.includes('*') ? ABSENT : open.doc.read(path)
          if (v !== ABSENT) found.push(open.store.format === 'registry' ? String((v as RegistryValue).data) : String(v))
          // '*' in the registry: every value below that subkey.
          else if (open.values) for (const [n, x] of open.values) if (isSecretPath({ secrets: [path] }, n.split('/'))) found.push(String(x.data))
        }
      } catch {
        // A place this format can't have: there is no secret there.
      }
    }
    open.secrets = secretTexts(found)
    return open
  }

  // ---------- Saving ----------

  backup(): Promise<BackupAnswer> {
    const no = (message: string, cancelled = false): BackupAnswer => ({ ok: false, cancelled, message })
    return this.queue(
      async () => {
        const views = this.d.views()
        const looks = new Map<StoreSpec, StoreLook>()
        const secrets = new Set<string>()
        // All stores of the table are read first, those of apps that are not installed any more too: a key of one app must not
        // leave in the text of another.
        for (const app of this.d.spec) {
          const view = views.find((v) => v.app.id === app.appId)
          for (const store of app.stores) {
            const look = await this.look(store, view?.app.name ?? app.appId, view?.installed?.dir ?? null)
            looks.set(store, look)
            for (const s of look.ok ? look.open.secrets : secretTexts(secretsInDamaged(look.damaged ?? '', store.secrets))) secrets.add(s)
          }
        }
        const saved: SavedApp[] = []
        const apps: BackupApp[] = []
        for (const app of this.d.spec) {
          const view = views.find((v) => v.app.id === app.appId)
          if (!view?.installed || view.missing) continue
          const one = this.saveApp(app, view, looks, [...secrets])
          saved.push(one.saved)
          if (one.saved.fields) apps.push(one.app)
        }
        // Every app with an install record, also one without settings here or whose files can't be reached now.
        const installs = views.flatMap((v) => (v.installed ? (noteInstall(v.app, v.installed) ?? []) : []))
        if (!apps.length && !installs.length) return no('There are no settings to save yet.')

        const file: BackupFile = {
          format: BACKUP_FORMAT,
          version: BACKUP_VERSION,
          createdAt: new Date(this.d.now()).toISOString(),
          launcher: this.d.launcherVersion,
          apps,
          ...(installs.length ? { installs } : {})
        }
        const text = `${JSON.stringify(file, null, 2)}\n`
        if (leaks(text, skeleton(file), [...secrets])) {
          this.log('Settings backup: a key was found in the finished file, nothing was saved')
          return no('The file would have held one of your keys, so it was not saved.')
        }
        const bytes = Buffer.from(text, 'utf8')
        // What is saved must open again: the same limits and the same reader.
        if (bytes.length > BACKUP_MAX_BYTES || typeof readBackupText(text) === 'string') return no('Your settings are too big for one backup file.')

        const target = await this.d.saveDialog(`RulZ settings ${localDate(this.d.now())}.json`)
        if (!target) return no('', true)
        if (!isAbsolute(target)) return no('Choose a full file path.')
        // The folders of the apps' settings (with their recovery copies) and the launcher's own (with the undo record) are no
        // place for it: it could take the place of one of those files.
        const folders = [this.d.userData]
        for (const app of this.d.spec) {
          for (const store of app.stores) {
            const p = this.place(store, views.find((v) => v.app.id === app.appId)?.installed?.dir ?? null)
            if (typeof p === 'object' && 'file' in p) folders.push(dirname(p.file))
          }
        }
        // Compared as spelled and as they really are: a junction is another name for the same folder.
        const real = (f: string): Promise<string | null> => within(realpath(f), this.ms()).catch(() => null)
        const taken = new Set((await Promise.all(folders.map(async (f) => [pathId(f), pathId((await real(f)) ?? f)]))).flat())
        const to = await real(dirname(target))
        if (taken.has(pathId(dirname(target))) || (to !== null && taken.has(pathId(to)))) return no('That folder holds the settings of an app. Choose another folder.')
        if (to === null) return no("The file couldn't be written there. Choose another folder.")
        try {
          await replaceFile(target, bytes)
        } catch (e) {
          this.log(`Settings backup: the file could not be written (${codeOf(e)})`)
          return no("The file couldn't be written there. Choose another folder.")
        }
        this.log(`Settings backup: saved ${plural(apps.length, 'app')}`)
        return { ok: true, file: target, apps: saved, installs: installs.length }
      },
      () => no(T.failed)
    )
  }

  private saveApp(app: AppSpec, view: AppView, looks: ReadonlyMap<StoreSpec, StoreLook>, secrets: readonly string[]): { saved: SavedApp; app: BackupApp } {
    const leftOut = new Set<string>()
    const problems: string[] = []
    const stores: Record<string, BackupStore> = {}
    let count = 0
    for (const store of app.stores) {
      const look = looks.get(store)!
      if (!look.ok) {
        problems.push(look.missing ? 'It was never started, so it has no settings yet.' : look.reason)
        if (!look.missing) leftOut.add(`${store.label} (can't be read)`)
        continue
      }
      const { doc } = look.open
      /** The field's value for the file; undefined when there is none or it must stay here. */
      const take = (field: FieldSpec, path: readonly string[], label: string): unknown => {
        const live = readAt(doc, path)
        if (live === ABSENT) return undefined
        const c = isSecretPath(store, path) ? ({ ok: false, why: 'key' } as const) : checkField(field, live === null ? null : decodeValue(store.format, field.kind, live) ?? {})
        if (!c.ok) {
          if (c.why !== 'empty') leftOut.add(label)
          return undefined
        }
        if (holdsSecret(c.value, secrets)) {
          leftOut.add(label)
          return undefined
        }
        return encodeValue('json', field.kind, c.value, store.format === 'json' ? live : ABSENT, ABSENT)
      }
      const fields: Record<string, unknown> = {}
      for (const field of store.fields) {
        const v = take(field, field.path, field.label)
        if (v === undefined) continue
        setMember(fields, joinPath(field.path), v)
        count++
      }
      const collections: NonNullable<BackupStore['collections']> = {}
      for (const coll of collectionsOf(store)) {
        const live = readAt(doc, coll.path)
        const names = coll.shape === 'map' ? (isTreeObject(live) ? Object.keys(live) : []) : Array.isArray(live) ? live.map((_, n) => String(n)) : []
        const entries: { key?: string; fields: Record<string, unknown> }[] = []
        for (const name of names) {
          const label = `${coll.label} (one entry)`
          if (coll.shape === 'map' && (!checkKey(coll, name) || isSecretEntry(store, coll, name) || holdsSecret(name, secrets))) {
            leftOut.add(label)
            continue
          }
          const path = [...coll.path, name]
          if (!isTreeObject(doc.read(path)) || entries.length >= coll.maxItems) {
            leftOut.add(label)
            continue
          }
          const own: Record<string, unknown> = {}
          for (const field of coll.fields) {
            const v = take(field, [...path, ...field.path], `${coll.label}: ${field.label}`)
            if (v !== undefined) setMember(own, joinPath(field.path), v)
          }
          if (coll.required.some((r) => !Object.hasOwn(own, joinPath(r)))) {
            leftOut.add(label)
            continue
          }
          if (!Object.keys(own).length) continue
          entries.push(coll.shape === 'map' ? { key: name, fields: own } : { fields: own })
          count += Object.keys(own).length
        }
        if (entries.length) setMember(collections, joinPath(coll.path), entries)
      }
      if (Object.keys(fields).length || Object.keys(collections).length) {
        setMember(stores, store.id, Object.keys(collections).length ? { fields, collections } : { fields })
      }
    }
    return {
      saved: {
        appId: app.appId,
        name: view.app.name,
        fields: count,
        leftOut: [...leftOut],
        problem: count ? null : (problems[0] ?? 'It has no settings to save yet.')
      },
      app: { id: app.appId, version: versionOf(view.installed!), stores }
    }
  }

  // ---------- Opening a backup ----------

  preview(): Promise<PreviewAnswer> {
    const no = (message: string, cancelled = false): PreviewAnswer => ({ ok: false, cancelled, message })
    return this.queue(
      async () => {
        const path = await this.d.openDialog()
        if (!path) return no('', true)
        const live = await readLive(path, this.ms(), BACKUP_MAX_BYTES)
        if (live.state === 'tooBig') return no('This file is too big for a settings backup.')
        if (live.state !== 'ok' || live.bytes.length > BACKUP_MAX_BYTES) return no("This file can't be read.")
        const text = decodeText(live.bytes)
        const file = text === null ? 'This file is damaged or is not a settings backup.' : readBackupText(text, this.d.catalog)
        if (typeof file === 'string') return no(file)
        const kept: Kept = { backupId: randomUUID(), fileName: shownName(basename(path), 120), file }
        const preview = await this.confirmable(kept)
        this.kept = kept
        return { ok: true, preview }
      },
      () => no(T.failed)
    )
  }

  /** A preview with a confirm id of its own, which takes the place of the one before. */
  private async confirmable(kept: Kept): Promise<RestorePreview> {
    const opened: Opened = { ...kept, confirmId: randomUUID(), expires: this.d.now() + CONFIRM_TTL_MS, offered: new Map() }
    const preview = await this.makePreview(opened)
    this.opened = opened
    return preview
  }

  /**
   * Installing a backup's apps can take hours, far longer than a confirm id lives. The file that was read gives a new
   * preview with a new id: the old one stays invalid, and a restore is still of a preview the owner has just been shown.
   * Null when `backupId` is not the file read last.
   */
  again(backupId: string): Promise<RestorePreview | null> {
    return this.queue(
      async () => (this.kept && this.kept.backupId === backupId ? this.confirmable(this.kept) : null),
      () => null
    )
  }

  /** The preview was closed: the file that was read is forgotten, and its confirm id with it. */
  close(backupId: string): Promise<void> {
    return this.queue(
      async () => {
        if (this.kept?.backupId !== backupId) return
        this.kept = null
        this.opened = null
      },
      () => undefined
    )
  }

  /** The same open backup looked at again: same confirm id, same row ids, and the 10 minutes go on. Null when the id is old. */
  check(confirmId: string): Promise<RestorePreview | null> {
    return this.queue(
      async () => {
        const opened = this.opened
        return opened && opened.confirmId === confirmId && this.d.now() <= opened.expires ? this.makePreview(opened) : null
      },
      () => null
    )
  }

  private async makePreview(opened: Opened): Promise<RestorePreview> {
    const views = this.d.views()
    const disk = new Disk(this.ms())
    const offered: Opened['offered'] = new Map()
    const apps: RestoreAppView[] = []
    const ask: RunAsk[] = []
    for (const a of opened.file.apps) {
      const spec = this.d.spec.find((s) => s.appId === a.id)
      const view = views.find((v) => v.app.id === a.id)
      const out: RestoreAppView = {
        appId: a.id,
        name: view?.app.name ?? shownName(a.id),
        state: 'ready',
        reason: null,
        neverStarted: false,
        backupVersion: a.version,
        installedVersion: null,
        newer: false,
        versionUnknown: false,
        changes: 0,
        rows: [],
        skipped: []
      }
      apps.push(out)
      if (!spec || !view) {
        out.state = 'unknownApp'
        out.reason = 'This launcher has no settings to restore for it.'
        continue
      }
      if (!view.installed || view.missing) {
        out.state = 'notInstalled'
        out.reason = T.notInstalled
        continue
      }
      out.installedVersion = versionOf(view.installed)
      const order = compareShownVersions(a.version, out.installedVersion)
      out.newer = order !== null && order > 0
      out.versionUnknown = order === null
      const plan = await this.plan(spec, view, a, disk)
      out.skipped = plan.skipped
      if (plan.blocked !== null) {
        out.state = 'blocked'
        out.reason = plan.blocked
        out.neverStarted = plan.neverStarted
        continue
      }
      for (const s of plan.stores) {
        out.changes += s.autos.length
        for (const { id, label, current, next, warn, now } of s.rows) {
          out.rows.push({ id, label, current, next, mark: this.markOf(now), ...(warn === undefined ? {} : { warn }) })
          offered.set(id, { now, label, appId: a.id })
        }
      }
      if (!out.changes && !out.rows.length) {
        out.state = 'same'
        continue
      }
      ask.push({ view, row: out })
    }
    await this.setRunStates(ask)
    opened.offered = offered
    const { confirmId, backupId, fileName, file } = opened
    return { confirmId, backupId, fileName, createdAt: file.createdAt, launcher: file.launcher, apps, installs: file.installs, unknownInstalls: file.unknownInstalls }
  }

  /**
   * Stands for the exact value that is there now. The shown one can be masked or cut, so two different values may look the
   * same. (The value from the backup can't change between two looks.) Salted: the window can't work a hidden part out from it.
   */
  private markOf(now: string | null): string {
    return createHash('sha256').update(JSON.stringify([this.salt, now])).digest('hex').slice(0, 32)
  }

  /** Fills in which of these apps run. */
  private async setRunStates(ask: readonly RunAsk[]): Promise<void> {
    const runs = await this.runStates(ask.map((a) => a.view.app.id))
    for (const { view, row } of ask) {
      const run = runs.get(view.app.id)!
      row.state = run === 'stopped' ? 'ready' : run
      row.reason = run === 'running' ? T.running : run === 'cantTell' ? T.cantTell : null
    }
  }

  private async runStates(appIds: string[]): Promise<Map<string, RunState>> {
    let runs: ReadonlyMap<string, boolean | null> = new Map()
    try {
      if (appIds.length) runs = await within(this.d.runsNow(appIds), this.ms() * 3)
    } catch {
      // Not known for any of them.
    }
    return new Map(appIds.map((id) => [id, runs.get(id) === false ? 'stopped' : runs.get(id) === true ? 'running' : 'cantTell']))
  }

  // ---------- Working out what a restore changes ----------

  private async plan(spec: AppSpec, view: AppView, backup: OpenedApp, disk: Disk): Promise<AppPlan> {
    const skipped = new Skipped()
    const plan: AppPlan = { stores: [], skipped: [], same: new Set(), closed: [], blocked: null, neverStarted: false }
    const blocked = plan.closed
    let neverStarted = false
    const several = spec.stores.length > 1
    for (const id of Object.keys(backup.stores)) if (!spec.stores.some((s) => s.id === id)) skipped.add(`"${shownName(id)}": this launcher doesn't know these settings.`)
    for (const store of spec.stores) {
      const from = member(backup.stores, store.id)
      if (from === ABSENT) continue
      const look = await this.look(store, view.app.name, view.installed!.dir)
      if (!look.ok) {
        blocked.push(several ? `${store.label}: ${look.reason}` : look.reason)
        neverStarted ||= look.missing
        continue
      }
      plan.stores.push(await this.planStore(spec.appId, look.open, from, disk, skipped, plan.same))
    }
    if (!plan.stores.length) plan.blocked = blocked[0] ?? 'The backup has no settings for it that this launcher knows.'
    else for (const b of blocked) skipped.add(b)
    plan.neverStarted = !plan.stores.length && neverStarted
    plan.skipped = skipped.list()
    return plan
  }

  private async planStore(appId: string, open: OpenStore, from: unknown, disk: Disk, skipped: Skipped, same: Set<string>): Promise<StorePlan> {
    const { store, doc } = open
    const plan: StorePlan = { open, autos: [], rows: [] }
    const rowId = (...parts: (string | null)[]): string => createHash('sha256').update(JSON.stringify([appId, store.id, ...parts])).digest('hex').slice(0, 24)
    const needs = (field: FieldSpec): string | null => {
      if (!field.needs) return null
      const v = readAt(doc, field.needs.path)
      const text = v === ABSENT ? '' : decodeValue(store.format, { t: 'text', max: 0 }, v)
      return typeof text === 'string' && text.trim() ? null : field.needs.why
    }

    /** One field whose place is there or can be made: no change, an automatic change, or a row to tick. */
    const planField = async ({ field, path, saved, label, at }: Wanted, into: Pick<StorePlan, 'autos' | 'rows'>): Promise<Planned> => {
      const no = (line: string): null => {
        skipped.add(line)
        return null
      }
      const c = checkField(field, savedValue(saved))
      if (!c.ok) return no(refusalText(label, c.why))
      const live = reach(doc, path)
      if (live === undefined || !fitsField(store.format, field.kind, live)) return no(`${label}: what is there now has another form, so it is left alone.`)
      const id = rowId(at.coll ?? null, at.key ?? at.match ?? null, joinPath(field.path))
      const now = live === ABSENT ? undefined : live === null ? null : decodeValue(store.format, field.kind, live)
      const old = doc.source(path)
      const planned = { id, current: shownValue(now, open.secrets), next: shownValue(c.value), now: old }
      if (now !== undefined && sameValue(field.kind, now, c.value)) {
        same.add(id)
        return planned
      }
      const why = needs(field)
      if (why !== null) return no(`${label}: ${why}`)
      const gone = await disk.missing(field.kind, c.value)
      if (gone !== null) return no(`${label}: ${shownName(gone, 200)} is not on this PC.`)
      const value = encodeValue(store.format, field.kind, c.value, live, saved)
      if (value === undefined) return no(`${label}: its settings can't hold this value.`)
      const change: Change = {
        label,
        edit: { op: 'set', path, value },
        undo: { ...at, field: joinPath(field.path), keep: doc.depth(path), old, new: typeof value === 'string' && store.format !== 'json' ? value : storedText(store, value) }
      }
      if (field.cls !== 'confirm' && !c.outside) into.autos.push(change)
      else {
        const warn = [c.outside ? outsideWarn(c.value) : '', field.warn ?? ''].filter(Boolean).join(' ')
        into.rows.push({ ...planned, label, ...(warn ? { warn } : {}), changes: [change] })
      }
      return planned
    }

    /** Fields that only make sense together (FieldSpec.group): one row for all that the backup has, or nothing at all. */
    const planGroup = async (group: string, label: string, members: readonly Wanted[]): Promise<void> => {
      const own: Pick<StorePlan, 'autos' | 'rows'> = { autos: [], rows: [] }
      const all: Planned[] = []
      for (const m of members) all.push(await planField(m, own))
      const used = all.filter((p) => p !== null)
      if (used.length < all.length) return skipped.add(`${label}: not all of its values can be used, so it is left as it is.`)
      const { at } = members[0]
      const id = rowId(at.coll ?? null, at.key ?? at.match ?? null, 'group', group)
      const changes = [...own.autos, ...own.rows.flatMap((r) => r.changes)]
      if (!changes.length) return void same.add(id)
      const warn = [...new Set(own.rows.map((r) => r.warn).filter(Boolean))].join(' ')
      const list = (which: 'current' | 'next'): string => used.map((p) => p[which]).join(', ')
      plan.rows.push({ id, label, current: list('current'), next: list('next'), ...(warn ? { warn } : {}), now: JSON.stringify(used.map((p) => p.now)), changes })
    }

    const planFields = async (wanted: readonly Wanted[], prefix = ''): Promise<void> => {
      const done = new Set<string>()
      for (const w of wanted) {
        const { group } = w.field
        if (group === undefined) await planField(w, plan)
        else if (!done.has(group)) {
          done.add(group)
          await planGroup(group, prefix + group, wanted.filter((x) => x.field.group === group))
        }
      }
    }

    const wanted: Wanted[] = []
    for (const [name, saved] of pairs(member(from, 'fields'))) {
      const field = store.fields.find((f) => joinPath(f.path) === name)
      if (!field || isSecretPath(store, field.path)) skipped.add(`"${shownName(name)}": this launcher doesn't know this setting.`)
      else wanted.push({ field, path: field.path, saved, label: field.label, at: {} })
    }
    await planFields(wanted)
    const collections = member(from, 'collections')
    for (const [name, saved] of pairs(collections === ABSENT ? {} : collections)) {
      const coll = collectionsOf(store).find((c) => joinPath(c.path) === name)
      if (!coll || !Array.isArray(saved)) skipped.add(`"${shownName(name)}": this launcher doesn't know these entries.`)
      else await this.planCollection(open, coll, saved, plan, { disk, skipped, rowId, needs, planFields })
    }
    return plan
  }

  private async planCollection(
    open: OpenStore,
    coll: CollectionSpec,
    saved: readonly unknown[],
    plan: StorePlan,
    o: {
      disk: Disk
      skipped: Skipped
      rowId: (...parts: (string | null)[]) => string
      needs: (field: FieldSpec) => string | null
      planFields: (wanted: readonly Wanted[], prefix?: string) => Promise<void>
    }
  ): Promise<void> {
    const { store, doc } = open
    const { skipped } = o
    const live = reach(doc, coll.path)
    if (live !== ABSENT && !(coll.shape === 'map' ? isTreeObject(live) : Array.isArray(live))) {
      skipped.add(`${coll.label}: what is there now has another form, so it is left alone.`)
      return
    }
    const there = live === ABSENT ? [] : coll.shape === 'map' ? Object.keys(live as object) : (live as unknown[]).map((_, n) => String(n))
    let total = there.length
    const collPath = joinPath(coll.path)
    const seen = new Set<string>()
    if (saved.length > coll.maxItems) skipped.add(`${coll.label}: only the first ${coll.maxItems} entries are used.`)

    for (const one of saved.slice(0, coll.maxItems)) {
      const given = new Map<FieldSpec, unknown>()
      for (const [name, v] of pairs(member(one, 'fields'))) {
        const field = coll.fields.find((f) => joinPath(f.path) === name)
        if (field && !isSecretPath(store, [...coll.path, '*', ...field.path])) given.set(field, v)
        else skipped.add(`${coll.label}, "${shownName(name)}": this launcher doesn't know this setting.`)
      }
      // Which entry it is.
      let at: Pick<UndoChange, 'coll' | 'key' | 'match'>
      let name: string
      let found: string[]
      if (coll.shape === 'map') {
        const key = member(one, 'key')
        if (!checkKey(coll, key) || isSecretEntry(store, coll, key)) {
          skipped.add(`${coll.label}: an entry with a name that can't be used.`)
          continue
        }
        at = { coll: collPath, key }
        name = shownName(key)
        found = there.filter((k) => k === key)
      } else {
        const match = entryKey(coll, (path) => {
          const field = fieldOf(coll.fields, path)
          return field && given.has(field) ? given.get(field) : ABSENT
        })
        if (match === null) {
          skipped.add(`${coll.label}: an entry that isn't complete.`)
          continue
        }
        at = { coll: collPath, match }
        name = shownName(
          (coll.match ?? [])
            .map((p) => given.get(fieldOf(coll.fields, p)!))
            .filter((v) => v !== undefined && v !== '')
            .map((v) => shownValue(plainOf(v)))
            .join(', '),
          120
        )
        found = there.filter((n) => entryKey(coll, (path) => doc.read([...coll.path, n, ...path])) === match)
      }
      const label = `${coll.label}, ${name}`
      const entryId = at.key ?? at.match!
      if (seen.has(entryId)) {
        skipped.add(`${label}: it is in the backup twice, so only the first is used.`)
        continue
      }
      seen.add(entryId)
      if (found.length > 1) {
        skipped.add(`${label}: this PC has more than one of it, so they are left alone.`)
        continue
      }
      if (found.length === 1) {
        const path = [...coll.path, found[0]]
        if (!isTreeObject(doc.read(path))) {
          skipped.add(`${label}: what is there now has another form, so it is left alone.`)
          continue
        }
        // The fields that say which entry it is are the same already.
        const fields = coll.fields.filter((f) => given.has(f) && !(coll.match ?? []).some((m) => samePath(m, f.path)))
        await o.planFields(
          fields.map((field) => ({ field, path: [...path, ...field.path], saved: given.get(field), label: `${label}: ${field.label}`, at })),
          `${label}: `
        )
        continue
      }

      // An entry this PC does not have.
      if (coll.onNew === 'skip') {
        skipped.add(`${label}: this PC doesn't have it, so it is not added.`)
        continue
      }
      if (total >= coll.maxItems) {
        skipped.add(`${label}: there is no room for more entries.`)
        continue
      }
      const entry: Record<string, unknown> = {}
      if (coll.newId) setDeep(entry, coll.newId.path, newId(coll, coll.shape === 'list' && live !== ABSENT ? (live as unknown[]) : []))
      const shown: { text: string; first: boolean }[] = []
      const warns = new Set<string>()
      let ask = coll.onNew === 'confirm'
      const badGroups = new Set<string>()
      const usable: { field: FieldSpec; value: unknown; plain: Plain; outside: boolean }[] = []
      for (const field of coll.fields) {
        if (!given.has(field)) continue
        const raw = given.get(field)
        const c = checkField(field, savedValue(raw))
        const why = c.ok ? o.needs(field) : null
        const gone = c.ok ? await o.disk.missing(field.kind, c.value) : null
        const value = c.ok && why === null && gone === null ? encodeValue(store.format, field.kind, c.value, ABSENT, raw) : undefined
        if (!c.ok || value === undefined) {
          const line = !c.ok ? refusalText(`${label}: ${field.label}`, c.why) : why !== null ? `${label}: ${field.label}: ${why}` : gone !== null ? `${label}: ${field.label}: ${shownName(gone, 200)} is not on this PC.` : `${label}: ${field.label}: its settings can't hold this value.`
          skipped.add(line)
          if (field.group !== undefined) badGroups.add(field.group)
          continue
        }
        usable.push({ field, value, plain: c.value, outside: c.outside })
      }
      for (const { field, value, plain, outside } of usable) {
        if (field.group !== undefined && badGroups.has(field.group)) continue
        setDeep(entry, field.path, value)
        const first = field.cls === 'confirm' || outside
        ask ||= first
        if (outside) warns.add(outsideWarn(plain))
        if (first && field.warn) warns.add(field.warn)
        shown.push({ text: `${field.label}: ${shownValue(plain)}`, first })
      }
      if (coll.required.some((r) => readDeep(entry, r) === ABSENT)) {
        skipped.add(`${label}: it would not be complete, so it is not added.`)
        continue
      }
      const folder = coll.noOverlap ? readDeep(entry, coll.noOverlap) : ABSENT
      if (typeof folder === 'string' && takenFolders(open, coll).some((t) => overlaps(t, folder))) {
        skipped.add(`${label}: ${OVERLAP}`)
        continue
      }
      if (coll.newDefaults) fillIn(entry, parseExact(JSON.stringify(coll.newDefaults)) as Record<string, unknown>)
      const path = coll.shape === 'map' ? [...coll.path, at.key!] : [...coll.path]
      const change: Change = {
        label,
        edit: coll.shape === 'map' ? { op: 'set', path, value: entry } : { op: 'push', path, value: entry },
        undo: { ...at, keep: doc.depth(path), old: null, new: JSON.stringify(entry) }
      }
      total++
      if (!ask) {
        plan.autos.push(change)
        continue
      }
      // What needs the owner's yes comes first, so that a long harmless text can't push it out of sight.
      const next = [...shown.filter((s) => s.first), ...shown.filter((s) => !s.first)].map((s) => s.text).join('; ')
      const warn = [...warns].join(' ')
      plan.rows.push({ id: o.rowId(collPath, entryId, '+'), label: `Add to ${coll.label}: ${name}`, current: '(not there)', next, ...(warn ? { warn } : {}), now: null, changes: [change] })
    }
  }

  // ---------- Restoring ----------

  restore(confirmId: string, choices: RestoreChoice[]): Promise<RestoreResult> {
    const no = (error: string): RestoreResult => ({ apps: [], error })
    return this.queue(
      async () => {
        const opened = this.opened
        if (!opened || typeof confirmId !== 'string' || opened.confirmId !== confirmId) return { ...no(T.oldList), ranOut: true as const }
        if (this.d.now() > opened.expires) {
          this.opened = null
          return { ...no(T.expiredList), ranOut: true as const }
        }
        const wanted = cleanChoices(choices)
        if (!wanted.length) return no('No app was chosen.')
        // Nothing has been done yet, so the list stays valid for when the job is over.
        if (this.d.anyBusy()) return no(T.busy)
        this.opened = null
        return this.locked(
          wanted.map((c) => c.appId),
          async () => {
            const record = new RecordWriter(join(this.d.userData, UNDO_FILE), new Date(this.d.now()).toISOString(), this.ms())
            if (!(await record.begin())) return no(T.noUndo)
            const apps: RestoredApp[] = []
            try {
              const runs = await this.runStates(wanted.map((c) => c.appId))
              for (const choice of wanted) apps.push(await this.restoreApp(opened, choice, record, runs.get(choice.appId)))
            } finally {
              if (!(await record.finish())) this.log('Settings backup: the undo record could not be tidied up')
            }
            this.log(`Settings backup: restored ${plural(apps.filter((a) => a.changed > 0).length, 'app')}`)
            return { apps, error: null }
          }
        )
      },
      () => no(T.failed)
    )
  }

  /** Why a running workflow keeps the app as it is; a look that does not answer in time counts as one that does. */
  private async workflowBlocks(appId: string): Promise<string | null> {
    if (!this.d.workflowBlocks) return null
    try {
      return await within(this.d.workflowBlocks(appId), this.ms() * 3)
    } catch {
      return 'The launcher cannot tell whether a workflow uses it. Try again in a moment.'
    }
  }

  /** Holds the launcher-wide lock and the apps' Launch for the work; both are let go whatever happens. */
  private async locked<T>(appIds: string[], work: () => Promise<T>): Promise<T> {
    try {
      this.d.setLock(true)
      this.d.holdLaunch(appIds)
      return await work()
    } finally {
      try {
        this.d.holdLaunch(null)
      } finally {
        this.d.setLock(false)
      }
    }
  }

  private async restoreApp(opened: Opened, choice: RestoreChoice, record: RecordWriter, seen?: RunState): Promise<RestoredApp> {
    const result: RestoredApp = { appId: choice.appId, name: shownName(choice.appId), ok: false, changed: 0, message: null }
    const no = (message: string): RestoredApp => ({ ...result, message })
    try {
      const backup = opened.file.apps.find((a) => a.id === choice.appId)
      const spec = this.d.spec.find((s) => s.appId === choice.appId)
      const view = this.d.views().find((v) => v.app.id === choice.appId)
      if (!backup || !spec || !view) return no('It is not in this backup.')
      result.name = view.app.name
      if (!view.installed || view.missing) return no(T.notInstalled)
      const order = compareShownVersions(backup.version, versionOf(view.installed))
      if (order !== null && order > 0 && !choice.newerOk) return no(T.newer)
      // (asked while the apps are held: a workflow that starts after this sees the hold, flow.ts isHeld)
      const blocked = await this.workflowBlocks(choice.appId)
      if (blocked) return no(blocked)
      const run = await this.mayWrite(view, choice.closedByOwner, seen)
      if (run !== null) return no(run === T.startedMeanwhile ? T.running : run)

      const plan = await this.plan(spec, view, backup, new Disk(this.ms()))
      if (plan.blocked !== null) return no(plan.blocked)
      const notes = [...plan.closed]
      let failed = false
      const ticked = new Set(choice.rows.filter((id) => opened.offered.get(id)?.appId === choice.appId))
      const known = new Set(plan.stores.flatMap((s) => s.rows.map((r) => r.id)))
      for (const id of ticked) if (!known.has(id) && !plan.same.has(id)) notes.push(`${opened.offered.get(id)!.label}: it changed since the list was made, so it was left alone.`)
      for (const { open, autos, rows } of plan.stores) {
        const planned = [...autos]
        for (const row of rows) {
          if (!ticked.has(row.id)) continue
          // The owner said yes to replacing the value that was shown, not another one.
          if (opened.offered.get(row.id)!.now === row.now) planned.push(...row.changes)
          else notes.push(`${row.label}: it changed since the list was made, so it was left alone.`)
        }
        const changes = withoutOverlap(open, planned, (label) => notes.push(`${label}: ${OVERLAP}`))
        if (!changes.length) continue
        const problem = await this.writeStore(open, changes.map((c) => c.edit), view, choice.closedByOwner, {
          before: () => record.add(choice.appId, { id: open.store.id, place: placeId(open.where), created: open.fresh, changes: changes.map((c) => c.undo) }),
          undone: () => record.drop(choice.appId, open.store.id)
        })
        if (problem === null) {
          result.changed += changes.length
          record.landed()
        } else {
          failed = true
          // Perhaps changed, perhaps not: the record of the restore before stays inside this one.
          if (problem === T.registryFailed) record.landed(false)
          notes.push(spec.stores.length > 1 ? `${open.store.label}: ${problem}` : problem)
        }
      }
      result.ok = result.changed > 0 || !failed
      result.message = notes.length ? [...new Set(notes)].join(' ') : result.changed ? null : 'Everything was already set like that.'
      return result
    } catch (e) {
      this.log(`Settings backup: restoring an app stopped (${codeOf(e)})`)
      return { ...result, message: T.failed }
    }
  }

  /** null when the app may be written to now, else why not. `seen`: a look made a moment ago for all apps together. */
  private async mayWrite(view: AppView, closedByOwner: boolean, seen?: RunState): Promise<string | null> {
    const run = seen ?? (await this.runStates([view.app.id])).get(view.app.id)!
    return run === 'running' ? T.startedMeanwhile : run === 'cantTell' && !closedByOwner ? T.cantTell : null
  }

  /**
   * Writes one store: the new text is made and proven, the undo record is saved, and right before the file is replaced the app
   * must still be closed and the file still be the one that was read. Gives null, or why the store is as it was.
   */
  private async writeStore(
    open: OpenStore,
    edits: readonly Edit[],
    view: AppView,
    closedByOwner: boolean,
    record: { before: () => Promise<boolean>; undone: () => void },
    /** Undo: a file the restore had made is taken away again when nothing is left in it. */
    removeEmpty = false
  ): Promise<string | null> {
    let changed
    try {
      changed = open.doc.change(edits)
    } catch (e) {
      this.log(`Settings backup: a store was left alone (${codeOf(e)})`)
      return T.proof
    }
    const ready = async (): Promise<string | null> => (await this.mayWrite(view, closedByOwner)) ?? ((await this.unchanged(open)) ? null : T.changedMeanwhile)
    if (!(await this.unchanged(open))) return T.changedMeanwhile
    if (!(await record.before())) return T.noUndo
    try {
      let problem: string | null
      if ('registry' in changed) problem = await this.writeRegistry(open, changed.registry, ready)
      else {
        const { file } = open.where as { file: string }
        if (removeEmpty && open.doc.isEmpty(changed.text)) {
          problem = await ready()
          if (problem === null) await rm(file)
        } else {
          if (open.fresh && open.store.place?.base !== 'install') await makeFolderOf(file)
          problem = await replaceFile(file, Buffer.from(changed.text, 'utf8'), ready)
        }
      }
      if (problem !== null && problem !== T.registryFailed) record.undone()
      return problem
    } catch (e) {
      this.log(`Settings backup: a store could not be written (${codeOf(e)})`)
      record.undone()
      return T.writeFailed
    }
  }

  /** The store still is as it was read: the same bytes, no link, or still not there. */
  private async unchanged(open: OpenStore): Promise<boolean> {
    if ('key' in open.where) {
      const now = await within(this.d.registry!.read(open.where.key), this.ms()).catch(() => undefined)
      return now !== undefined && sameValues(now, open.values)
    }
    const live = await readLive(open.where.file, this.ms())
    return open.bytes === null ? live.state === 'missing' : live.state === 'ok' && live.bytes.equals(open.bytes)
  }

  /** The registry has no rename: the values are written by one import and then read back. */
  private async writeRegistry(open: OpenStore, changes: ReadonlyMap<string, RegistryValue | null>, ready: () => Promise<string | null>): Promise<string | null> {
    const { key } = open.where as { key: string }
    const problem = await ready()
    if (problem !== null) return problem
    const want = new Map([...(open.values ?? [])].map(([n, v]) => [n.toLowerCase(), v]))
    for (const [name, v] of changes) {
      if (v === null) want.delete(name.toLowerCase())
      else want.set(name.toLowerCase(), v)
    }
    let failed = false
    try {
      await this.d.registry!.write(key, changes)
    } catch (e) {
      this.log(`Settings backup: the registry import failed (${codeOf(e)})`)
      failed = true
    }
    const now = await this.d.registry!.read(key).catch(() => undefined)
    if (now !== undefined && sameValues(now, want)) return null
    // Nothing arrived at all: as good as not tried.
    if (failed && now !== undefined && sameValues(now, open.values)) return T.writeFailed
    return T.registryFailed
  }

  // ---------- Undo ----------

  private undoFile(): string {
    return join(this.d.userData, UNDO_FILE)
  }

  private async readRecord(): Promise<UndoRecord | null> {
    const live = await readLive(this.undoFile(), this.ms())
    const text = live.state === 'ok' ? decodeText(live.bytes) : null
    return text === null ? null : readUndoText(text)
  }

  undoView(): Promise<UndoView | null> {
    return this.queue(
      () => this.makeUndoView(),
      () => null
    )
  }

  private async makeUndoView(): Promise<UndoView | null> {
    const record = await this.readRecord()
    if (!record) return null
    const views = this.d.views()
    const apps: UndoView['apps'] = []
    const ask: RunAsk[] = []
    /** Every store of the record was read at its place and still has its earlier values: that restore never changed anything. */
    let untouched = true
    for (const a of record.apps) {
      const spec = this.d.spec.find((s) => s.appId === a.id)
      const view = views.find((v) => v.app.id === a.id)
      if (!spec || !view) {
        untouched = false
        continue
      }
      const row = { appId: a.id, name: view.app.name, state: 'ready' as RestoreState, reason: null as string | null, changes: 0 }
      apps.push(row)
      if (!view.installed || view.missing) {
        Object.assign(row, { state: 'notInstalled', reason: T.notInstalled })
        untouched = false
        continue
      }
      let usable = false
      for (const s of a.stores) {
        const store = spec.stores.find((x) => x.id === s.id)
        if (!store) {
          untouched = false
          continue
        }
        const look = await this.look({ ...store, missing: 'startOnce', recoverySibling: store.recoverySibling }, view.app.name, view.installed.dir)
        // A file that is gone has nothing to take back.
        if (!this.samePlace(store, view.installed.dir, s.place)) row.reason ??= T.moved
        else if (!look.ok && look.missing) {
          usable = true
          // Not there though the restore didn't make it: gone since, or it can't be reached now.
          if (!s.created) untouched = false
        }
        else if (!look.ok) row.reason ??= look.reason
        else {
          usable = true
          const plan = this.planUndo(look.open, s.changes)
          row.changes += plan.edits.length
          if (plan.edits.length || plan.kept.length || plan.unclear) untouched = false
        }
        if (row.reason) untouched = false
      }
      if (!row.changes) row.state = usable || !row.reason ? 'same' : 'blocked'
      else ask.push({ view, row })
    }
    await this.setRunStates(ask)
    // Everything is back already (or its app is gone): there is nothing to offer.
    if (!apps.some((a) => a.state !== 'same' && a.state !== 'notInstalled')) {
      // The launcher stopped before that restore changed anything: the one before it can still be undone. A value that was
      // changed since, or a store that can't be read now, is no proof of that.
      const before = untouched && record.previous !== undefined ? readUndoText(record.previous) : null
      if (!before) return null
      delete before.previous
      await replaceFile(this.undoFile(), recordBytes(before))
      return this.makeUndoView()
    }
    const confirmId = randomUUID()
    for (const [id, u] of this.undoIds) if (this.d.now() > u.expires || this.undoIds.size > 20) this.undoIds.delete(id)
    this.undoIds.set(confirmId, { expires: this.d.now() + CONFIRM_TTL_MS, record: record.id })
    return { confirmId, restoredAt: new Date(record.restoredAt).toISOString(), apps }
  }

  undo(confirmId: string, closedByOwner: string[]): Promise<UndoResult> {
    const no = (error: string): UndoResult => ({ apps: [], error })
    return this.queue(
      async () => {
        const confirm = typeof confirmId === 'string' ? this.undoIds.get(confirmId) : undefined
        if (!confirm || this.d.now() > confirm.expires) return no(T.oldUndo)
        if (this.d.anyBusy()) return no(T.busy)
        this.undoIds.delete(confirmId)
        const record = await this.readRecord()
        if (!record || record.id !== confirm.record) return no(T.oldUndo)
        const closed = Array.isArray(closedByOwner) ? closedByOwner.filter((x) => typeof x === 'string') : []
        // Looked at again: reading the record took a moment.
        if (this.d.anyBusy()) return no(T.busy)
        return this.locked(
          record.apps.map((a) => a.id),
          async () => {
            const apps: UndoResult['apps'] = []
            const runs = await this.runStates(record.apps.map((a) => a.id))
            for (const a of record.apps) apps.push(await this.undoApp(a, closed.includes(a.id), runs.get(a.id)))
            // What is done is done; an app that was running or could not be read can be undone later.
            record.apps = record.apps.filter((a) => a.stores.length)
            try {
              if (record.apps.length) await replaceFile(this.undoFile(), recordBytes(record))
              else await rm(this.undoFile(), { force: true })
            } catch (e) {
              // Harmless: undoing it again finds the old values there already.
              this.log(`Settings backup: the undo record could not be updated (${codeOf(e)})`)
            }
            return { apps, error: null }
          }
        )
      },
      () => no(T.failed)
    )
  }

  /** Undoes one app's stores and takes the ones that are settled out of `a`. */
  private async undoApp(a: UndoRecord['apps'][number], closedByOwner: boolean, seen?: RunState): Promise<UndoResult['apps'][number]> {
    const result: UndoResult['apps'][number] = { appId: a.id, name: shownName(a.id), ok: false, changed: 0, message: null, kept: [] }
    try {
      const spec = this.d.spec.find((s) => s.appId === a.id)
      const view = this.d.views().find((v) => v.app.id === a.id)
      if (!spec || !view) {
        a.stores = []
        return { ...result, message: 'This launcher has no settings to restore for it.' }
      }
      result.name = view.app.name
      if (!view.installed || view.missing) return { ...result, message: T.notInstalled }
      // (whatever the owner said about closing the app: a workflow's step uses it)
      const blocked = await this.workflowBlocks(a.id)
      if (blocked) return { ...result, message: blocked }
      const run = await this.mayWrite(view, closedByOwner, seen)
      if (run !== null) return { ...result, message: run === T.startedMeanwhile ? T.running : run }
      const notes: string[] = []
      const left: UndoStore[] = []
      const kept = new Set<string>()
      for (const s of a.stores) {
        const store = spec.stores.find((x) => x.id === s.id)
        if (!store) continue
        const look = await this.look({ ...store, missing: 'startOnce' }, view.app.name, view.installed.dir)
        const here = this.samePlace(store, view.installed.dir, s.place)
        if (here && !look.ok && look.missing) continue
        let problem: string | null = null
        if (!here) problem = T.moved
        else if (!look.ok) problem = look.reason
        else {
          const plan = this.planUndo(look.open, s.changes)
          if (plan.edits.length) {
            problem = await this.writeStore(look.open, plan.edits, view, closedByOwner, { before: async () => true, undone: () => undefined }, s.created)
          }
          if (problem === null) {
            result.changed += plan.edits.length
            for (const k of plan.kept) kept.add(k)
          }
        }
        if (problem === null) continue
        left.push(s)
        notes.push(spec.stores.length > 1 ? `${store.label}: ${problem}` : problem)
      }
      a.stores = left
      result.kept = [...kept]
      result.ok = !notes.length || result.changed > 0
      result.message = notes.length ? notes.join(' ') : null
      return result
    } catch (e) {
      this.log(`Settings backup: undoing an app stopped (${codeOf(e)})`)
      return { ...result, message: T.failed }
    }
  }

  /**
   * What Undo changes in a store as it is now. A field that still has the restored value gets its earlier text back; one that
   * has the earlier value already needs nothing (a restore that was cut short); any other was changed since and is kept.
   */
  private planUndo(open: OpenStore, changes: readonly UndoChange[]): { edits: Edit[]; kept: string[]; unclear: boolean } {
    const { store, doc } = open
    const sets: (Edit & { group?: string })[] = []
    const removals: { path: string[]; keep: number; group?: string }[] = []
    const kept: string[] = []
    /** Groups with a field that was changed since: their other fields stay too, or the parts would not fit together. */
    const keptGroups = new Map<string, string>()
    /** Every change starts as unclear and is settled only where its value was compared. */
    let settled = 0
    for (const c of changes) {
      // Only places of the table: the record is a file like any other.
      const coll = c.coll === undefined ? null : collectionsOf(store).find((x) => joinPath(x.path) === c.coll)
      if (coll === undefined) continue
      const field = c.field === undefined ? null : (coll ?? store).fields.find((f) => joinPath(f.path) === c.field)
      if (field === undefined || (!coll && !field)) continue
      let base: string[] = []
      let name = ''
      if (coll) {
        let found: string[]
        if (coll.shape === 'map') {
          if (c.key === undefined || isUnsafeName(c.key)) continue
          found = [c.key]
          name = shownValue(c.key, open.secrets)
        } else {
          if (c.match === undefined) continue
          const live = readAt(doc, coll.path)
          found = Array.isArray(live) ? live.map((_, n) => String(n)).filter((n) => entryKey(coll, (p) => doc.read([...coll.path, n, ...p])) === c.match) : []
        }
        base = [...coll.path, found[0] ?? '']
        const entry = found.length ? readAt(doc, base) : ABSENT
        if (coll.shape === 'list' && entry !== ABSENT) name = entryName(coll, entry, open.secrets)
        const label = name ? `${coll.label}, ${shownName(name, 120)}` : coll.label
        // Deleted since: the owner's own change, and nothing of it is left to undo.
        if (entry === ABSENT) {
          settled++
          if (field) kept.push(`${label}: ${field.label}`)
          continue
        }
        if (found.length > 1 || !isTreeObject(entry)) {
          kept.push(label)
          continue
        }
        if (!field) {
          let added: unknown
          try {
            added = parseExact(c.new)
          } catch {
            continue
          }
          // Anything more in the entry since may be the owner's own (a prompt, a key), so only an untouched one goes.
          if (isTreeObject(added) && holdsAll(entry, added) && holdsAll(added, entry)) removals.push({ path: base, keep: c.keep })
          else kept.push(label)
          continue
        }
      }
      const path = [...base, ...field!.path]
      const prefix = coll ? `${name ? `${coll.label}, ${shownName(name, 120)}` : coll.label}: ` : ''
      const label = prefix + field!.label
      const group = field!.group === undefined ? undefined : joinPath([...base, field!.group])
      if (isSecretPath(store, path)) continue
      const live = reach(doc, path)
      let next: unknown
      let old: unknown
      try {
        next = doc.fromSource(c.new)
        old = c.old === null ? ABSENT : doc.fromSource(c.old)
        // The restore never replaces an object, so none can be an earlier value.
        if (old !== ABSENT && old !== null && store.format === 'json' && plainOf(old) === undefined) continue
      } catch {
        continue
      }
      const same = (a: unknown, b: unknown): boolean => {
        if (a === ABSENT || b === ABSENT || a === undefined) return a === b
        if (store.format === 'registry') return sameRegistryValue(a as RegistryValue, b as RegistryValue)
        if (treeEqual(a, b)) return true
        const x = a === null ? null : decodeValue(store.format, field!.kind, a)
        const y = b === null ? null : decodeValue(store.format, field!.kind, b)
        return x !== undefined && y !== undefined && sameValue(field!.kind, x, y)
      }
      settled++
      if (live !== undefined && live !== ABSENT && same(live, next)) {
        if (c.old === null) removals.push({ path, keep: c.keep, group })
        else sets.push({ op: 'set', path, value: old, source: c.old, group })
      } else if (!same(live, old)) {
        if (group === undefined) kept.push(label)
        else keptGroups.set(group, prefix + field!.group)
      }
    }
    kept.push(...keptGroups.values())
    const stays = (e: { group?: string }): boolean => e.group !== undefined && keptGroups.has(e.group)
    // From the end of a list to its start, so that no removal moves an entry that is still to go.
    const index = (r: { path: string[] }): number => r.path.reduce((n, p) => (/^\d+$/.test(p) ? Number(p) : n), -1)
    removals.sort((a, b) => index(b) - index(a))
    return { edits: [...sets.filter((e) => !stays(e)), ...removals.filter((e) => !stays(e)).map((r): Edit => ({ op: 'remove', path: r.path, keep: r.keep }))], kept, unclear: settled < changes.length }
  }
}

// ---------- Parts of the engine without state ----------

const OVERLAP = 'its folder is, lies in or holds a folder that is already used, so it is left out.'

/** One folder is the other, lies in it or holds it: whole folder names, so "D:\\models2" is not in "D:\\models". */
function overlaps(a: string, b: string): boolean {
  const whole = (p: string): string => `${pathId(p).replace(/\\$/, '')}\\`
  const x = whole(a)
  const y = whole(b)
  return x.startsWith(y) || y.startsWith(x)
}

/** The folders a new entry of the collection must stay clear of. `changes`: what else is about to be written. */
function takenFolders(open: OpenStore, coll: CollectionSpec, changes: readonly Change[] = []): string[] {
  const live = readAt(open.doc, coll.path)
  const out: unknown[] = Array.isArray(live) ? live.map((e) => readDeep(e, coll.noOverlap!)) : isTreeObject(live) ? Object.keys(live).map((k) => readDeep(live[k], coll.noOverlap!)) : []
  for (const path of coll.noOverlapWith ?? []) {
    const change = changes.find((c) => c.edit.op === 'set' && samePath(c.edit.path, path))
    out.push(change?.edit.op === 'set' ? change.edit.value : readAt(open.doc, path))
  }
  return out.filter((v): v is string => typeof v === 'string' && v.trim() !== '')
}

/** Takes out the new entries whose folder overlaps another one once everything that was chosen is in the file. */
function withoutOverlap(open: OpenStore, changes: readonly Change[], dropped: (label: string) => void): Change[] {
  let out = [...changes]
  for (const coll of collectionsOf(open.store)) {
    if (!coll.noOverlap) continue
    // First the plain fields against the entries that are there, then the new entries against both.
    const there = takenFolders(open, { ...coll, noOverlapWith: [] })
    out = out.filter((c) => {
      if (c.edit.op !== 'set' || !(coll.noOverlapWith ?? []).some((p) => samePath(p, c.edit.path))) return true
      const folder = c.edit.value
      if (typeof folder !== 'string' || !folder.trim() || !there.some((t) => overlaps(t, folder))) return true
      dropped(c.label)
      return false
    })
    const taken = takenFolders(open, coll, out)
    out = out.filter((c) => {
      if (c.undo.coll !== joinPath(coll.path) || c.undo.field !== undefined || c.edit.op === 'remove') return true
      const folder = readDeep(c.edit.value, coll.noOverlap!)
      if (typeof folder !== 'string') return true
      if (taken.some((t) => overlaps(t, folder))) {
        dropped(c.label)
        return false
      }
      taken.push(folder)
      return true
    })
  }
  return out
}

/** The secrets worth looking for: whole, per line, and the long words in them ("Bearer abc..."). */
function secretTexts(found: readonly string[]): string[] {
  const out = new Set<string>()
  for (const s of found) {
    for (const part of [s, ...s.split(/\r\n|\r|\n/)]) if (part.trim().length >= 8) out.add(part.trim())
    for (const word of s.split(/\s+/)) if (word.length >= 12) out.add(word)
  }
  return [...out]
}

function holdsSecret(value: unknown, secrets: readonly string[]): boolean {
  return textsIn(value).some((t) => secrets.some((s) => t.includes(s)))
}

/** The backup with everything taken out that came from an app: what is left are names of the table and of the catalog. */
function skeleton(file: BackupFile): string {
  const blank = (fields: Record<string, unknown>): unknown => Object.fromEntries(Object.keys(fields).map((k) => [k, null]))
  const store = (s: BackupStore): unknown => ({
    fields: blank(s.fields),
    collections: pairs(s.collections).map(([path, entries]) => ({ [path]: (entries as { fields: Record<string, unknown> }[]).map((e) => ({ key: null, fields: blank(e.fields) })) }))
  })
  return JSON.stringify({
    ...file,
    createdAt: null,
    launcher: null,
    apps: file.apps.map((a) => ({ id: a.id, version: null, stores: pairs(a.stores).map(([id, s]) => ({ [id]: store(s as BackupStore) })) })),
    installs: file.installs?.map((i) => ({ ...i, version: null, ...(i.label === undefined ? {} : { label: null }) }))
  })
}

/** The last look at the finished text: a secret in it that is not just a word of the table's own names. */
function leaks(text: string, names: string, secrets: readonly string[]): boolean {
  const count = (t: string, s: string): number => t.split(s).length - 1
  return secrets.some((s) => [s, JSON.stringify(s).slice(1, -1)].some((form) => count(text, form) > count(names, form)))
}

function localDate(ms: number): string {
  const d = new Date(ms)
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`
}

/** What the page sent, with everything of another form taken out; an app named twice counts once. */
function cleanChoices(choices: unknown): RestoreChoice[] {
  const out: RestoreChoice[] = []
  for (const c of Array.isArray(choices) ? choices.slice(0, 200) : []) {
    if (!c || typeof c !== 'object') continue
    const { appId, rows, newerOk, closedByOwner } = c as Record<string, unknown>
    if (typeof appId !== 'string' || out.some((x) => x.appId === appId)) continue
    out.push({ appId, rows: Array.isArray(rows) ? rows.filter((r): r is string => typeof r === 'string') : [], newerOk: newerOk === true, closedByOwner: closedByOwner === true })
  }
  return out
}

/** A fresh id that no entry of the list has. */
function newId(coll: CollectionSpec, entries: readonly unknown[]): string {
  const { path, form } = coll.newId!
  for (;;) {
    const id = form === 'uuid' ? randomUUID() : randomBytes(form === 'hex32' ? 16 : 4).toString('hex')
    if (!entries.some((e) => readDeep(e, path) === id)) return id
  }
}

/** What was written, as the undo record keeps it: text that the store's fromSource reads. */
function storedText(store: StoreSpec, value: unknown): string {
  if (store.format !== 'registry') return JSON.stringify(value)
  const v = value as RegistryValue
  return JSON.stringify([v.type, v.data])
}

function sameValues(a: ReadonlyMap<string, RegistryValue> | null, b: ReadonlyMap<string, RegistryValue> | null): boolean {
  const low = (m: ReadonlyMap<string, RegistryValue> | null): Map<string, RegistryValue> => new Map([...(m ?? [])].map(([n, v]) => [n.toLowerCase(), v]))
  const x = low(a)
  const y = low(b)
  return x.size === y.size && [...x].every(([n, v]) => sameRegistryValue(v, y.get(n)))
}

const recordBytes = (record: UndoRecord): Buffer => Buffer.from(`${JSON.stringify({ format: UNDO_FORMAT, version: 1, ...record }, null, 2)}\n`, 'utf8')

/**
 * The undo record of one restore. It is on the disk before each app's file changes, so it may name changes that never came;
 * Undo finds the old values there then. The record of the restore before is put back when this one changed nothing.
 */
class RecordWriter {
  private readonly record: UndoRecord
  private before: Buffer | null = null
  private written = false
  private changed = false
  /** The file on the disk names a store that was not written after all, or still holds the record before. */
  private stale = false

  constructor(
    private readonly file: string,
    restoredAt: string,
    private readonly ms: number
  ) {
    this.record = { id: randomUUID(), restoredAt, apps: [] }
  }

  /** False when the old record can't be read: it could not be put back then. */
  async begin(): Promise<boolean> {
    const live = await readLive(this.file, this.ms)
    if (live.state === 'ok') {
      this.before = live.bytes
      const old = readUndoText(decodeText(live.bytes) ?? '')
      if (old) {
        delete old.previous
        this.record.previous = recordBytes(old).toString('utf8')
      }
    }
    return live.state === 'ok' || live.state === 'missing'
  }

  async add(appId: string, store: UndoStore): Promise<boolean> {
    const app = this.record.apps.find((a) => a.id === appId)
    if (app) app.stores.push(store)
    else this.record.apps.push({ id: appId, stores: [store] })
    try {
      await makeFolderOf(this.file)
      await replaceFile(this.file, recordBytes(this.record))
      this.written = true
      this.stale = false
      return true
    } catch {
      this.drop(appId, store.id)
      return false
    }
  }

  /** The store was not written after all. */
  drop(appId: string, storeId: string): void {
    for (const a of this.record.apps) if (a.id === appId) a.stores = a.stores.filter((s) => s.id !== storeId)
    this.record.apps = this.record.apps.filter((a) => a.stores.length)
    this.stale = true
  }

  /** A store was changed: from now on this is the record that counts. `sure` false: it can't be told whether it was. */
  landed(sure = true): void {
    this.changed = true
    if (!sure || this.record.previous === undefined) return
    delete this.record.previous
    this.stale = true
  }

  async finish(): Promise<boolean> {
    if (!this.written) return true
    try {
      if (this.changed) {
        if (this.stale) await replaceFile(this.file, recordBytes(this.record))
      } else if (this.before) await replaceFile(this.file, this.before)
      else await rm(this.file, { force: true })
      return true
    } catch {
      return false
    }
  }
}
