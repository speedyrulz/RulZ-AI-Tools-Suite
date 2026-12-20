// The lists of ignored and favorite vast.ai machines, shared by every RulZ app that uses vast.ai. This module follows
// docs/vast-ignore-contract.md exactly. The launcher reads the lists (to mark rentals) and can ignore or un-ignore one
// machine from the Rentals page; it never edits favorites except to take a machine off them when it is ignored.
//
// Nothing here knows a real location: the file path is always an argument, and `machineListPath` gets the environment
// and the application-data folder from its caller. Only src/main/index.ts passes the real ones.
import { promises as fs } from 'node:fs'
import { basename, dirname, join } from 'node:path'
import { randomBytes } from 'node:crypto'

/** The catalog id this app writes into an entry's `app` field. */
export const MACHINE_APP_ID = 'launcher'
const FILE_NAME = 'vast-machines.json'
const MAX_GPU = 80
const SUPPORTED_VERSION = 1

/**
 * The only error this module throws on purpose. Its text is a fixed sentence for the window: never the text of a file
 * error, which quotes the path.
 */
export class MachineListError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'MachineListError'
  }
}

export interface MachineListTimings {
  /** How long to wait for another program's lock. */
  lockWaitMs: number
  lockRetryMs: number
  /** A lock file older than this is left over from a crash. */
  staleMs: number
  renameTries: number
  renameRetryMs: number
  /** Test hook: runs right after the lock file is created and may throw (a failed token write). */
  afterLockCreate?: () => Promise<void>
}
const DEFAULT_TIMINGS: MachineListTimings = { lockWaitMs: 3000, lockRetryMs: 100, staleMs: 30_000, renameTries: 5, renameRetryMs: 100 }

export interface MachineListRead {
  /** Sorted, without doubles. A machine that is on both lists is only here. */
  ignored: number[]
  favorites: number[]
  /** Why the file could not be read ("The vast.ai machine list could not be read: ..."); null = fine or missing. */
  error: string | null
}

export interface SetIgnoredRequest {
  machineId: number
  /** E.g. "2x RTX 4090"; kept on a new entry only. */
  gpu: string
  /** true = add to the ignored list (and take it off the favorites); false = take it off the ignored list. */
  ignored: boolean
}

/** The shared list's file: the override variable when set and not empty, else the Windows path under `appData`. */
export function machineListPath(env: Readonly<Record<string, string | undefined>>, appData: string): string {
  const own = env.RULZ_VAST_MACHINES_FILE
  if (own && own.trim()) return own
  return join(appData, 'RulZ AI Tools Suite', FILE_NAME)
}

/** A machine id the list can hold: a positive integer, also from the string key of a JSON object (ASCII digits only). */
export function machineKey(v: unknown): number | null {
  if (typeof v === 'string') {
    if (!/^[0-9]+$/.test(v)) return null
    v = Number(v)
  }
  return typeof v === 'number' && Number.isSafeInteger(v) && v > 0 ? v : null
}

const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v)

type Parsed = { ok: true; doc: Record<string, unknown> } | { ok: false; reason: string }

function parseFile(text: string): Parsed {
  let json: unknown
  try {
    json = JSON.parse(text.charCodeAt(0) === 0xfeff ? text.slice(1) : text)
  } catch {
    return { ok: false, reason: 'the file is not valid JSON' }
  }
  if (!isObject(json)) return { ok: false, reason: 'the file is not a JSON object' }
  const v = json.version
  // A file without one is read as version 1, as the Python apps do.
  if (v !== undefined && !Number.isInteger(v)) return { ok: false, reason: 'its version is not a number' }
  if (typeof v === 'number' && v > SUPPORTED_VERSION) return { ok: false, reason: `the file is version ${v}, newer than this app understands (${SUPPORTED_VERSION})` }
  for (const k of ['ignored', 'favorites']) if (k in json && !isObject(json[k])) return { ok: false, reason: `the ${k} entry is not an object` }
  return { ok: true, doc: json }
}

/** The machine ids of a map: keys that mean a machine and whose value is an object. */
function idsOf(map: unknown): Set<number> {
  const out = new Set<number>()
  for (const [k, raw] of Object.entries(isObject(map) ? map : {})) {
    const id = machineKey(k)
    if (id !== null && isObject(raw)) out.add(id)
  }
  return out
}

function listsOf(doc: Record<string, unknown>): MachineListRead {
  const ignored = idsOf(doc.ignored)
  const favorites = [...idsOf(doc.favorites)].filter((id) => !ignored.has(id))
  return { ignored: [...ignored].sort((a, b) => a - b), favorites: favorites.sort((a, b) => a - b), error: null }
}

async function readText(path: string): Promise<{ text: string | null; error: string | null }> {
  try {
    const bytes = await fs.readFile(path)
    try {
      // Strict: an invalid byte makes the file damaged, never silently replaced by U+FFFD.
      return { text: new TextDecoder('utf-8', { fatal: true }).decode(bytes), error: null }
    } catch {
      return { text: null, error: 'the file is not valid UTF-8' }
    }
  } catch (e) {
    if ((e as NodeJS.ErrnoException).code === 'ENOENT') return { text: null, error: null }
    return { text: null, error: 'the file could not be opened' }
  }
}

/** Read fresh every time; never throws. A damaged, unreadable or newer file reads as empty lists, with the reason in `error`. */
export async function readMachines(path: string): Promise<MachineListRead> {
  const empty: MachineListRead = { ignored: [], favorites: [], error: null }
  try {
    const r = await readText(path)
    if (r.error) return { ...empty, error: `The vast.ai machine list could not be read: ${r.error}` }
    if (r.text === null) return empty
    const p = parseFile(r.text)
    if (!p.ok) return { ...empty, error: `The vast.ai machine list could not be read: ${p.reason}` }
    return listsOf(p.doc)
  } catch {
    return { ...empty, error: 'The vast.ai machine list could not be read: the file could not be opened' }
  }
}

const NOT_LOCKED = 'The vast.ai machine list could not be locked. Nothing was changed.'

/** Windows answers these for a lock that is being deleted at that moment (its name stays until the last handle closes). */
const PASSING = new Set(['EPERM', 'EACCES', 'EBUSY'])
/** So often in a row they are waited out; after that the folder really cannot be written. */
const PASSING_TRIES = 10

const sleep = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))

/**
 * After a stale takeover rename: checks the renamed file. Still stale: it is deleted. Fresh: another program replaced
 * the stale lock just before our rename and we moved its live lock, so it is put back with an exclusive hard link
 * (which fails if a new lock exists already) and the renamed name is removed. Without a stat or hard links, the
 * renamed file is deleted as before. The caller waits and tries the create again in every case.
 */
async function putBackLiveLock(lock: string, aside: string, staleMs: number): Promise<void> {
  let live = false
  try {
    live = Date.now() - (await fs.stat(aside)).mtimeMs <= staleMs
  } catch {
    // Cannot tell: treat it as the stale lock.
  }
  if (live) {
    // (it fails when a new lock is there already, or without hard links: then the renamed one is only deleted)
    await fs.link(aside, lock).catch(() => undefined)
  }
  await fs.rm(aside, { force: true }).catch(() => undefined)
}

/** Creates the lock with a random token in it and returns the token. */
async function takeLock(lock: string, t: MachineListTimings): Promise<string> {
  try {
    await fs.mkdir(dirname(lock), { recursive: true })
  } catch {
    throw new MachineListError(NOT_LOCKED)
  }
  const deadline = Date.now() + t.lockWaitMs
  const token = `${process.pid}-${randomBytes(8).toString('hex')}`
  let refused = 0
  for (let attempt = 1; ; attempt++) {
    if (attempt > 1) {
      // Every retry comes by here, the one after a stale takeover included: it waits, and gives up once the time is over.
      await sleep(t.lockRetryMs)
      if (Date.now() >= deadline && refused) throw new MachineListError(NOT_LOCKED)
      if (Date.now() >= deadline) throw new MachineListError('The vast.ai machine list is in use by another program. Nothing was changed. Try again in a moment.')
    }
    let created = false
    try {
      const h = await fs.open(lock, 'wx')
      created = true
      try {
        await t.afterLockCreate?.()
        await h.writeFile(token, 'utf8')
      } finally {
        await h.close()
      }
      return token
    } catch (e) {
      if (created) {
        // The lock exists but holds no token of ours: remove it now rather than leave it until it goes stale.
        await fs.rm(lock, { force: true }).catch(() => undefined)
        throw new MachineListError(NOT_LOCKED)
      }
      const code = (e as NodeJS.ErrnoException).code ?? ''
      if (PASSING.has(code) && ++refused < PASSING_TRIES) continue
      if (code !== 'EEXIST') throw new MachineListError(NOT_LOCKED)
      refused = 0
    }
    try {
      const st = await fs.stat(lock)
      if (Date.now() - st.mtimeMs > t.staleMs) {
        // Take a stale lock over by renaming it: only one program's rename can succeed, and a live lock created
        // meanwhile under the same name is never deleted by its own name.
        const aside = `${lock}.stale-${process.pid}-${randomBytes(4).toString('hex')}`
        await fs.rename(lock, aside)
        await putBackLiveLock(lock, aside, t.staleMs)
      }
    } catch {
      // Gone in the meantime, taken over by someone else first, or it cannot be renamed.
    }
  }
}

async function writeAtomic(path: string, text: string, t: MachineListTimings): Promise<void> {
  const tmp = join(dirname(path), `${basename(path)}.tmp-${process.pid}-${randomBytes(4).toString('hex')}`)
  try {
    const h = await fs.open(tmp, 'w')
    try {
      await h.writeFile(text, 'utf8')
      await h.sync()
    } finally {
      await h.close()
    }
    for (let i = 1; ; i++) {
      try {
        await fs.rename(tmp, path)
        return
      } catch (e) {
        if (i >= t.renameTries) throw e
        await sleep(t.renameRetryMs)
      }
    }
  } catch {
    await fs.rm(tmp, { force: true }).catch(() => undefined)
    throw new MachineListError('The vast.ai machine list could not be saved. Nothing was changed.')
  }
}

/** Every key of the map that means this machine id ("12", "012"). */
const keysOf = (map: Record<string, unknown>, id: number): string[] => Object.keys(map).filter((k) => machineKey(k) === id)
const dropId = (map: Record<string, unknown>, id: number): boolean => {
  const keys = keysOf(map, id)
  for (const k of keys) delete map[k]
  return keys.length > 0
}

/**
 * Takes the lock, re-reads the file (refusing a damaged or newer one), lets `change` edit the two maps and say whether
 * it changed anything, and writes the file back only then, keeping every entry, field and top-level key it did not touch.
 */
async function update(path: string, t: MachineListTimings, change: (ignored: Record<string, unknown>, favorites: Record<string, unknown>) => boolean): Promise<void> {
  const lock = `${path}.lock`
  const token = await takeLock(lock, t)
  try {
    const r = await readText(path)
    if (r.error) throw new MachineListError(`The vast.ai machine list could not be read, so it was left as it is: ${r.error}`)
    let doc: Record<string, unknown> = { version: SUPPORTED_VERSION, ignored: {}, favorites: {} }
    if (r.text !== null) {
      const p = parseFile(r.text)
      if (!p.ok) throw new MachineListError(`The vast.ai machine list could not be read, so it was left as it is: ${p.reason}`)
      doc = p.doc
    }
    const ignored = isObject(doc.ignored) ? { ...doc.ignored } : {}
    const favorites = isObject(doc.favorites) ? { ...doc.favorites } : {}
    if (!change(ignored, favorites)) return
    doc = { ...doc, version: typeof doc.version === 'number' ? doc.version : SUPPORTED_VERSION, ignored, favorites }
    await writeAtomic(path, `${JSON.stringify(doc, null, 2)}\n`, t)
  } finally {
    // Only our own lock: after a very slow write another program may have taken a stale one over.
    try {
      if ((await fs.readFile(lock, 'utf8')) === token) await fs.rm(lock, { force: true })
    } catch {
      // Already gone.
    }
  }
}

/**
 * Ignores a machine (taking it off the favorites in the same write) or un-ignores it. An entry that is already ignored
 * is left as it is. Throws a MachineListError with a text for the user, and changes nothing, when the id is not a
 * machine id, the file is damaged or newer, or another program holds the lock for too long.
 */
export async function setIgnored(path: string, req: SetIgnoredRequest, timings: Partial<MachineListTimings> = {}): Promise<void> {
  const id = machineKey(req.machineId)
  if (id === null) throw new MachineListError('That machine id is not valid, so it cannot be marked.')
  const t = { ...DEFAULT_TIMINGS, ...timings }
  await update(path, t, (ignored, favorites) => {
    if (!req.ignored) return dropId(ignored, id)
    let changed = dropId(favorites, id)
    // An entry that is an object stays exactly as it is, whatever its key looks like.
    if (keysOf(ignored, id).some((k) => isObject(ignored[k]))) return changed
    // Marking replaces every key that means this machine, a damaged entry for it included.
    dropId(ignored, id)
    const entry: Record<string, unknown> = { added: new Date().toISOString().replace(/\.\d{3}Z$/, 'Z'), note: '', app: MACHINE_APP_ID }
    const gpu = typeof req.gpu === 'string' ? req.gpu.trim().slice(0, MAX_GPU) : ''
    if (gpu) entry.gpu = gpu
    ignored[String(id)] = entry
    changed = true
    return changed
  })
}
