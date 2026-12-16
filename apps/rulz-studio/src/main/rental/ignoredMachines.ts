// The lists of ignored and favorite vast.ai machines. One file shared by every RulZ app that searches vast.ai
// (docs/vast-ignore-contract.md in the suite repository): this module follows that contract exactly.
// Ported from apps/rulz-llm-suite/src/main/remote/ignoredMachines.ts (last changed in f74a3056). Different from the
// source: every retry for the lock waits, and marking a machine folds all keys that mean it into one, as the contract says.
// A machine is vast.ai's machine_id; offer ids change on every listing, the machine id does not.
import { promises as fs } from 'node:fs'
import { homedir } from 'node:os'
import { basename, dirname, join } from 'node:path'
import { randomBytes } from 'node:crypto'
import type { FavoriteMachine, IgnoredMachine, MachineLists, RentalOffer } from '@shared/rental'

export const IGNORE_APP_ID = 'rulz-studio'
const FILE_NAME = 'vast-machines.json'
/** An automatic pick prefers the cheapest favorite whose price is at most the normal pick's price times (1 + this). */
export const FAVORITE_PRICE_MARGIN = 0.15
const MAX_NOTE = 200
const SUPPORTED_VERSION = 1

export interface IgnoreTimings {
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
const DEFAULT_TIMINGS: IgnoreTimings = { lockWaitMs: 3000, lockRetryMs: 100, staleMs: 30_000, renameTries: 5, renameRetryMs: 100 }

export function ignoreFilePath(env: NodeJS.ProcessEnv = process.env, platform: string = process.platform): string {
  const own = env.RULZ_VAST_MACHINES_FILE
  if (own && own.trim()) return own
  if (platform === 'win32') return join(env.APPDATA || join(homedir(), 'AppData', 'Roaming'), 'RulZ AI Tools Suite', FILE_NAME)
  return join(env.XDG_CONFIG_HOME || join(homedir(), '.config'), 'rulz-ai-tools-suite', FILE_NAME)
}

/** A machine id the list can hold: a positive integer (also from the string key of a JSON object). */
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
  if (typeof v !== 'number' || !Number.isFinite(v)) return { ok: false, reason: 'the file has no version number' }
  if (v > SUPPORTED_VERSION) return { ok: false, reason: `the file is version ${v}, newer than this app understands (${SUPPORTED_VERSION})` }
  for (const k of ['ignored', 'favorites']) if (k in json && !isObject(json[k])) return { ok: false, reason: `the ${k} entry is not an object` }
  return { ok: true, doc: json }
}

function entriesOf(map: unknown): FavoriteMachine[] {
  const out: FavoriteMachine[] = []
  for (const [k, raw] of Object.entries(isObject(map) ? map : {})) {
    const machineId = machineKey(k)
    if (machineId === null || !isObject(raw)) continue
    const host = typeof raw.host_id === 'number' && Number.isSafeInteger(raw.host_id) ? raw.host_id : null
    out.push({
      machineId,
      added: typeof raw.added === 'string' ? raw.added : '',
      note: typeof raw.note === 'string' ? raw.note.slice(0, MAX_NOTE) : '',
      app: typeof raw.app === 'string' ? raw.app : '',
      gpu: typeof raw.gpu === 'string' ? raw.gpu : '',
      hostId: host,
      dph: typeof raw.dph === 'number' && Number.isFinite(raw.dph) && raw.dph >= 0 ? raw.dph : null
    })
  }
  return out.sort((a, b) => a.machineId - b.machineId)
}

/** Both lists of a parsed file; a machine in both counts as ignored only. */
function listsOf(doc: Record<string, unknown>): MachineLists {
  const ignored: IgnoredMachine[] = entriesOf(doc.ignored).map(({ dph: _d, ...m }) => m)
  const ids = new Set(ignored.map((m) => m.machineId))
  return { ignored, favorites: entriesOf(doc.favorites).filter((m) => !ids.has(m.machineId)), error: null }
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
    return { text: null, error: `the file could not be opened (${(e as Error).message})` }
  }
}

const EMPTY: MachineLists = { ignored: [], favorites: [], error: null }

/** Read fresh at every search; never throws. A damaged or newer file reads as empty lists, with the reason in `error`. */
export async function readMachines(path: string = ignoreFilePath()): Promise<MachineLists> {
  const r = await readText(path)
  if (r.error) return { ...EMPTY, error: `The vast.ai machine list could not be read: ${r.error}` }
  if (r.text === null) return EMPTY
  const p = parseFile(r.text)
  if (!p.ok) return { ...EMPTY, error: `The vast.ai machine list could not be read: ${p.reason}` }
  return listsOf(p.doc)
}

const sleep = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))

/**
 * After a stale takeover rename: checks the renamed file. Still stale: it is deleted. Fresh: another program replaced
 * the stale lock just before our rename and we moved its live lock, so it is put back with an exclusive hard link
 * (which fails if a new lock exists already) and the renamed name is removed. Without a stat or hard links, the renamed
 * file is deleted too. The caller waits and retries in every case; it never writes on this path.
 */
async function putBackLiveLock(lock: string, aside: string, staleMs: number): Promise<void> {
  let live = false
  try {
    live = Date.now() - (await fs.stat(aside)).mtimeMs <= staleMs
  } catch {
    // Cannot tell: treat it as the stale lock.
  }
  if (live) {
    try {
      await fs.link(aside, lock)
    } catch {
      // A new lock exists already, or there are no hard links here.
    }
  }
  await fs.rm(aside, { force: true }).catch(() => undefined)
}

/** Creates the lock with a random token in it and returns the token. */
async function takeLock(lock: string, t: IgnoreTimings): Promise<string> {
  await fs.mkdir(dirname(lock), { recursive: true })
  const deadline = Date.now() + t.lockWaitMs
  const token = `${process.pid}-${randomBytes(8).toString('hex')}`
  for (;;) {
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
        throw new Error(`The vast.ai machine list could not be locked: ${(e as Error).message}`)
      }
      if ((e as NodeJS.ErrnoException).code !== 'EEXIST') throw new Error(`The vast.ai machine list could not be locked: ${(e as Error).message}`)
    }
    // Every retry path, the stale takeover included, gives up here once the wait is over.
    if (Date.now() >= deadline) throw new Error('The ignored-machines list is in use by another program. Nothing was changed. Try again in a moment.')
    try {
      const st = await fs.stat(lock)
      if (Date.now() - st.mtimeMs > t.staleMs) {
        // Take a stale lock over by renaming it: only one program's rename can succeed, and a live lock created
        // meanwhile under the same name is never deleted by its own name.
        const aside = `${lock}.stale-${process.pid}-${randomBytes(4).toString('hex')}`
        let renamed = false
        try {
          await fs.rename(lock, aside)
          renamed = true
        } catch {
          // Someone else took it over first, or it cannot be renamed: wait, then try the create again.
        }
        if (renamed) await putBackLiveLock(lock, aside, t.staleMs)
      }
    } catch {
      // Gone in the meantime, or it cannot be looked at: wait, then try the create again.
    }
    await sleep(t.lockRetryMs)
  }
}

async function writeAtomic(path: string, text: string, t: IgnoreTimings): Promise<void> {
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
  } catch (e) {
    await fs.rm(tmp, { force: true }).catch(() => undefined)
    throw new Error(`The ignored-machines list could not be saved: ${(e as Error).message}`)
  }
}

/** Takes the lock, re-reads the file (refusing a damaged or newer one), lets `change` edit one entry, writes it back. */
async function update(path: string, t: IgnoreTimings, change: (ignored: Record<string, unknown>, favorites: Record<string, unknown>) => void): Promise<MachineLists> {
  const lock = `${path}.lock`
  const token = await takeLock(lock, t)
  try {
    const r = await readText(path)
    if (r.error) throw new Error(`The vast.ai machine list could not be read, so it was left as it is: ${r.error}`)
    let doc: Record<string, unknown> = { version: SUPPORTED_VERSION, ignored: {}, favorites: {} }
    if (r.text !== null) {
      const p = parseFile(r.text)
      if (!p.ok) throw new Error(`The vast.ai machine list could not be read, so it was left as it is: ${p.reason}`)
      doc = p.doc
    }
    const ignored = isObject(doc.ignored) ? { ...doc.ignored } : {}
    const favorites = isObject(doc.favorites) ? { ...doc.favorites } : {}
    change(ignored, favorites)
    doc = { ...doc, version: typeof doc.version === 'number' ? doc.version : SUPPORTED_VERSION, ignored, favorites }
    await writeAtomic(path, `${JSON.stringify(doc, null, 2)}\n`, t)
    return listsOf(doc)
  } finally {
    // Only our own lock: after a very slow write another program may have taken a stale one over.
    try {
      if ((await fs.readFile(lock, 'utf8')) === token) await fs.rm(lock, { force: true })
    } catch {
      // Already gone.
    }
  }
}

export interface IgnoreRequest {
  machineId: number
  note?: string
  gpu?: string
  hostId?: number | null
  /** Favorites only: the total $/hour seen when it was starred. */
  dph?: number | null
}

const dropId = (map: Record<string, unknown>, id: number): void => {
  for (const k of Object.keys(map)) if (machineKey(k) === id) delete map[k]
}

/** Adds to one list and takes the machine off the other, in the one write. */
function mark(target: Record<string, unknown>, other: Record<string, unknown>, req: IgnoreRequest, id: number, note: string, favorite: boolean): void {
  dropId(other, id)
  // "12" and "012" are the same machine: the first usable entry stays, under the plain number.
  const old = Object.keys(target)
    .filter((k) => machineKey(k) === id)
    .map((k) => target[k])
    .find(isObject)
  dropId(target, id)
  if (old) {
    target[String(id)] = note ? { ...old, note } : old
    return
  }
  const e: Record<string, unknown> = { added: new Date().toISOString().replace(/\.\d{3}Z$/, 'Z'), note, app: IGNORE_APP_ID }
  if (req.gpu && req.gpu.trim()) e.gpu = req.gpu.trim().slice(0, 80)
  const host = machineKey(req.hostId)
  if (host !== null) e.host_id = host
  if (favorite && typeof req.dph === 'number' && Number.isFinite(req.dph) && req.dph >= 0) e.dph = req.dph
  target[String(id)] = e
}

function checked(req: IgnoreRequest): { id: number; note: string } {
  const id = machineKey(req.machineId)
  if (id === null) throw new Error('That machine id is not valid, so it cannot be marked.')
  const note = (req.note ?? '').trim()
  if (note.length > MAX_NOTE) throw new Error(`The note is too long (at most ${MAX_NOTE} characters).`)
  return { id, note }
}

/** Ignores a machine (and takes it off the favorites). One already listed keeps its date; a new non-empty note replaces the note. */
export async function addIgnored(req: IgnoreRequest, path: string = ignoreFilePath(), timings: Partial<IgnoreTimings> = {}): Promise<MachineLists> {
  const { id, note } = checked(req)
  return update(path, { ...DEFAULT_TIMINGS, ...timings }, (ignored, favorites) => mark(ignored, favorites, req, id, note, false))
}

export async function addFavorite(req: IgnoreRequest, path: string = ignoreFilePath(), timings: Partial<IgnoreTimings> = {}): Promise<MachineLists> {
  const { id, note } = checked(req)
  return update(path, { ...DEFAULT_TIMINGS, ...timings }, (ignored, favorites) => mark(favorites, ignored, req, id, note, true))
}

export async function removeIgnored(machineId: number, path: string = ignoreFilePath(), timings: Partial<IgnoreTimings> = {}): Promise<MachineLists> {
  const id = machineKey(machineId)
  if (id === null) throw new Error('That machine id is not valid.')
  return update(path, { ...DEFAULT_TIMINGS, ...timings }, (ignored) => dropId(ignored, id))
}

export async function removeFavorite(machineId: number, path: string = ignoreFilePath(), timings: Partial<IgnoreTimings> = {}): Promise<MachineLists> {
  const id = machineKey(machineId)
  if (id === null) throw new Error('That machine id is not valid.')
  return update(path, { ...DEFAULT_TIMINGS, ...timings }, (_i, favorites) => dropId(favorites, id))
}

/** Favorites first, each group in its given order. Marks the `favorite` flag. */
export function pinFavorites(offers: RentalOffer[], favorites: ReadonlySet<number>): RentalOffer[] {
  const flagged = offers.map((o) => (o.machineId > 0 && favorites.has(o.machineId) ? { ...o, favorite: true } : o))
  return [...flagged.filter((o) => o.favorite), ...flagged.filter((o) => !o.favorite)]
}

/**
 * The automatic pick: `base` is the offer the caller would pick today (normally the cheapest). The cheapest favorite
 * within FAVORITE_PRICE_MARGIN of its price wins; otherwise `base`. With a base price of 0 a favorite must not cost more.
 */
export function pickWithFavorites(candidates: RentalOffer[], base: RentalOffer | null, favorites: ReadonlySet<number>): RentalOffer | null {
  if (!base) return null
  const limit = base.dollarsPerHour > 0 ? base.dollarsPerHour * (1 + FAVORITE_PRICE_MARGIN) : base.dollarsPerHour
  let best: RentalOffer | null = null
  for (const o of candidates) {
    if (o.machineId <= 0 || !favorites.has(o.machineId) || o.dollarsPerHour > limit + 1e-9) continue
    if (!best || o.dollarsPerHour < best.dollarsPerHour) best = o
  }
  return best ?? base
}
