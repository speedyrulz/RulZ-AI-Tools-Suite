// The lists of ignored and favorite vast.ai machines, shared by every RulZ app that rents on vast.ai.
// The format, the lock and the write rules are in docs/vast-ignore-contract.md at the suite root; this module follows
// that file exactly. The Windows side reads the lists and puts the ids into job.json ("ignore_machines",
// "favorite_machines"); the engine in WSL never reads the file.
import { randomBytes } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { link, mkdir, open, readFile, rename, stat, unlink, writeFile } from 'node:fs/promises'
import { homedir } from 'node:os'
import { dirname, join } from 'node:path'
import type { VastMachine, VastMachinesList } from '@shared/quant'

export const IGNORE_APP_ID = 'model-merger'
export const NOTE_MAX = 200
const FILE_NAME = 'vast-machines.json'
const READ_ERR = 'The vast.ai machine list could not be read'
/** Automatic picks take the cheapest favorite at most this much above the pick they would make otherwise. */
export const FAVORITE_PRICE_MARGIN = 0.15
const VERSION = 1

export interface IgnoreOptions {
  /** Test hook: the file to use (default: RULZ_VAST_MACHINES_FILE, then the platform path). */
  file?: string
  /** Lock wait in ms (default 3000). */
  lockWaitMs?: number
  /** Pause between lock and rename retries in ms (default 100). */
  retryMs?: number
  /** A lock file older than this is stale (default 30000). */
  staleMs?: number
}

/** Where the list lives: RULZ_VAST_MACHINES_FILE, else %APPDATA% on Windows, else $XDG_CONFIG_HOME (default ~/.config). */
export function ignoredFilePath(): string {
  const override = process.env.RULZ_VAST_MACHINES_FILE
  if (override && override.trim() !== '') return override
  if (process.platform === 'win32') {
    const base = process.env.APPDATA && process.env.APPDATA !== '' ? process.env.APPDATA : join(homedir(), 'AppData', 'Roaming')
    return join(base, 'RulZ AI Tools Suite', FILE_NAME)
  }
  const xdg = process.env.XDG_CONFIG_HOME && process.env.XDG_CONFIG_HOME !== '' ? process.env.XDG_CONFIG_HOME : join(homedir(), '.config')
  return join(xdg, 'rulz-ai-tools-suite', FILE_NAME)
}

/** A machine id from a JSON key or a number: a positive safe integer, else null. A key of only ASCII digits counts ("012" is 12). */
export function machineIdOf(v: unknown): number | null {
  if (typeof v === 'number') return Number.isSafeInteger(v) && v > 0 ? v : null
  if (typeof v === 'string' && /^[0-9]{1,40}$/.test(v)) {
    const n = Number(v)
    return Number.isSafeInteger(n) && n > 0 ? n : null
  }
  return null
}

/** Every key of a map that means this machine id. */
function keysFor(m: Record<string, unknown>, id: number): string[] {
  return Object.keys(m).filter((k) => machineIdOf(k) === id)
}

const STRICT = new TextDecoder('utf-8', { fatal: true })

/** Decodes the file bytes strictly: invalid UTF-8 makes the file damaged. */
function decode(bytes: Buffer): string {
  try {
    return STRICT.decode(bytes)
  } catch {
    throw new Error('the file is not valid UTF-8')
  }
}

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)

interface Parsed {
  raw: Record<string, unknown>
  ignored: Record<string, unknown>
  favorites: Record<string, unknown>
}

/** Parses the file text. Throws an Error with a plain reason when it is not a usable list. */
function parseText(text: string): Parsed {
  let json: unknown
  try {
    json = JSON.parse(text.charCodeAt(0) === 0xfeff ? text.slice(1) : text)
  } catch {
    throw new Error('the file is not valid JSON')
  }
  if (!isObject(json)) throw new Error('the file is not a JSON object')
  const version = json.version
  if (version !== undefined && (typeof version !== 'number' || !Number.isFinite(version))) throw new Error('the version is not a number')
  if (typeof version === 'number' && version > VERSION) throw new Error(`the file is version ${version}, newer than this app understands (${VERSION})`)
  for (const k of ['ignored', 'favorites']) {
    if (json[k] !== undefined && !isObject(json[k])) throw new Error(`"${k}" is not an object`)
  }
  return { raw: json, ignored: (json.ignored as Record<string, unknown> | undefined) ?? {}, favorites: (json.favorites as Record<string, unknown> | undefined) ?? {} }
}

function entryOf(id: number, v: unknown): VastMachine | null {
  if (!isObject(v)) return null
  const added = typeof v.added === 'string' ? v.added : ''
  const host = machineIdOf(v.host_id)
  return {
    machineId: id,
    added,
    note: typeof v.note === 'string' ? v.note : '',
    app: typeof v.app === 'string' && v.app !== '' ? v.app : null,
    gpu: typeof v.gpu === 'string' && v.gpu !== '' ? v.gpu : null,
    hostId: host,
    dph: typeof v.dph === 'number' && Number.isFinite(v.dph) && v.dph > 0 ? v.dph : null
  }
}

function mapList(m: Record<string, unknown>, skip?: Set<number>): VastMachine[] {
  const out: VastMachine[] = []
  const seen = new Set<number>()
  for (const [key, v] of Object.entries(m)) {
    const id = machineIdOf(key)
    if (id === null || skip?.has(id) || seen.has(id)) continue
    const e = entryOf(id, v) // an entry whose value is not an object is skipped
    if (e) {
      seen.add(id)
      out.push(e)
    }
  }
  return out.sort((a, b) => (a.added < b.added ? 1 : a.added > b.added ? -1 : a.machineId - b.machineId))
}

function toLists(p: Parsed): { ignored: VastMachine[]; favorites: VastMachine[] } {
  const ignored = mapList(p.ignored)
  // A machine in both lists counts as ignored.
  return { ignored, favorites: mapList(p.favorites, new Set(ignored.map((m) => m.machineId))) }
}

/**
 * Reads the lists fresh (never cached). A missing file gives empty lists. A file that cannot be read gives empty lists
 * (for filtering and sorting) plus an error text the app shows once; a search is never stopped by it.
 */
export function readMachines(opts: IgnoreOptions = {}): VastMachinesList {
  const file = opts.file ?? ignoredFilePath()
  let bytes: Buffer
  try {
    bytes = readFileSync(file)
  } catch (e) {
    if ((e as NodeJS.ErrnoException).code === 'ENOENT') return { ignored: [], favorites: [], error: null, file }
    return { ignored: [], favorites: [], error: `${READ_ERR}: ${(e as Error).message}`, file }
  }
  try {
    return { ...toLists(parseText(decode(bytes))), error: null, file }
  } catch (e) {
    return { ignored: [], favorites: [], error: `${READ_ERR}: ${(e as Error).message}`, file }
  }
}

/** The ids for job.json "ignore_machines". */
export function ignoredIds(opts: IgnoreOptions = {}): number[] {
  return readMachines(opts).ignored.map((m) => m.machineId).sort((a, b) => a - b)
}

/** The ids for job.json "favorite_machines" (a machine that is also ignored is not a favorite). */
export function favoriteIds(opts: IgnoreOptions = {}): number[] {
  return readMachines(opts).favorites.map((m) => m.machineId).sort((a, b) => a - b)
}

const sleep = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))

/**
 * After a stale takeover rename: checks the renamed file. Still stale: it is deleted and false comes back (retry the
 * create at once). Fresh: another program replaced the stale lock just before our rename and we moved its live lock,
 * so it is put back with an exclusive hard link (which fails if a new lock exists already), the renamed name is
 * removed and true comes back (wait, then retry). Without a stat or hard links, the renamed file is deleted as before.
 */
async function putBackLiveLock(lock: string, renamed: string, staleMs: number): Promise<boolean> {
  let live = false
  try {
    live = Date.now() - (await stat(renamed)).mtimeMs <= staleMs
  } catch {
    // cannot tell: treat it as the stale lock
  }
  if (live) {
    try {
      await link(renamed, lock)
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code !== 'EEXIST') live = false // no hard links here: delete it as before
    }
  }
  await unlink(renamed).catch(() => undefined)
  return live
}

/** What Windows answers for a file that another program is deleting at this moment. */
const DELETING: ReadonlySet<string> = new Set(['EPERM', 'EACCES', 'EBUSY'])

/** Takes the lock and returns this process's token. A stale lock is taken over by renaming it, never by deleting its own name. */
async function takeLock(lock: string, o: Required<Omit<IgnoreOptions, 'file'>>): Promise<string> {
  const deadline = Date.now() + o.lockWaitMs
  const token = `${process.pid}-${randomBytes(8).toString('hex')}`
  for (;;) {
    let h
    try {
      h = await open(lock, 'wx')
    } catch (e) {
      const code = (e as NodeJS.ErrnoException).code ?? ''
      if (code !== 'EEXIST') {
        // Windows says "no permission" for a lock file that is just being deleted: wait like for a held one. A folder that
        // really cannot be written gives the same answer until the wait is over, and then its own message.
        if (!DELETING.has(code) || Date.now() >= deadline) throw new Error(`The vast.ai machine list could not be locked: ${(e as Error).message}`)
        await sleep(o.retryMs)
        continue
      }
    }
    if (h) {
      try {
        await h.writeFile(token)
      } catch (e) {
        await h.close().catch(() => undefined)
        await unlink(lock).catch(() => undefined)
        throw new Error(`The vast.ai machine list could not be locked: ${(e as Error).message}`)
      }
      await h.close()
      return token
    }
    // Every retry path, the stale takeover included, gives up here once the wait is over.
    if (Date.now() >= deadline) throw new Error('The vast.ai machine list is in use by another program. Nothing was changed; try again in a moment.')
    try {
      const st = await stat(lock)
      if (Date.now() - st.mtimeMs > o.staleMs) {
        const stale = `${lock}.stale-${process.pid}-${randomBytes(4).toString('hex')}`
        let renamed = false
        try {
          await rename(lock, stale) // only one program's rename can succeed
          renamed = true
        } catch {
          // someone else took it over, or it cannot be renamed: wait, then retry the create
        }
        if (!renamed || (await putBackLiveLock(lock, stale, o.staleMs))) await sleep(o.retryMs)
        continue
      }
    } catch {
      continue // the lock went away between the open and the stat
    }
    await sleep(o.retryMs)
  }
}

/** Deletes the lock only when it still holds our token (another program may have taken it over as stale). */
async function releaseLock(lock: string, token: string): Promise<void> {
  try {
    if ((await readFile(lock, 'utf8')) === token) await unlink(lock)
  } catch {
    // already gone
  }
}

async function renameRetry(from: string, to: string, o: Required<Omit<IgnoreOptions, 'file'>>): Promise<void> {
  for (let i = 0; ; i++) {
    try {
      await rename(from, to)
      return
    } catch (e) {
      if (i >= 4) throw e
      await sleep(o.retryMs)
    }
  }
}

/** Takes the lock, re-reads, applies `change` to the machines object, writes temp + rename, releases the lock. */
async function writeLocked(opts: IgnoreOptions, change: (ignored: Record<string, unknown>, favorites: Record<string, unknown>) => void): Promise<VastMachinesList> {
  const file = opts.file ?? ignoredFilePath()
  const o = { lockWaitMs: opts.lockWaitMs ?? 3000, retryMs: opts.retryMs ?? 100, staleMs: opts.staleMs ?? 30000 }
  const dir = dirname(file)
  await mkdir(dir, { recursive: true })
  const lock = `${file}.lock`
  const token = await takeLock(lock, o)
  try {
    let raw: Record<string, unknown> = {}
    let ignored: Record<string, unknown> = {}
    let favorites: Record<string, unknown> = {}
    let text: string | null = null
    try {
      text = decode(readFileSync(file))
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code !== 'ENOENT') throw new Error(`The vast.ai machine list could not be read, so nothing was changed: ${(e as Error).message}`)
    }
    if (text !== null) {
      try {
        const p = parseText(text)
        raw = p.raw
        ignored = p.ignored
        favorites = p.favorites
      } catch (e) {
        throw new Error(`The vast.ai machine list could not be read, so nothing was changed: ${(e as Error).message}`)
      }
    }
    const nextIgnored: Record<string, unknown> = { ...ignored }
    const nextFavorites: Record<string, unknown> = { ...favorites }
    change(nextIgnored, nextFavorites)
    const out: Record<string, unknown> = { version: VERSION }
    for (const [k, v] of Object.entries(raw)) if (k !== 'version' && k !== 'ignored' && k !== 'favorites') out[k] = v
    out.ignored = nextIgnored
    out.favorites = nextFavorites
    const tmp = `${file}.tmp-${process.pid}-${randomBytes(4).toString('hex')}`
    try {
      await writeFile(tmp, `${JSON.stringify(out, null, 2)}\n`, { encoding: 'utf8', flush: true })
      await renameRetry(tmp, file, o)
    } catch (e) {
      await unlink(tmp).catch(() => undefined)
      throw new Error(`The vast.ai machine list could not be saved: ${(e as Error).message}`)
    }
  } finally {
    await releaseLock(lock, token)
  }
  return readMachines({ file })
}

export interface AddMachineInput {
  machineId: number
  note?: string
  gpu?: string | null
  hostId?: number | null
  /** Favorites only: the total $/hour seen when it was starred. */
  dph?: number | null
}

function put(target: Record<string, unknown>, other: Record<string, unknown>, input: AddMachineInput, favorite: boolean): void {
  const id = machineIdOf(input?.machineId) as number
  const note = typeof input.note === 'string' ? input.note.trim().slice(0, NOTE_MAX) : ''
  const key = String(id)
  for (const k of keysFor(other, id)) delete other[k] // a machine is on one list only
  const spellings = keysFor(target, id)
  const objectKeys = spellings.filter((k) => isObject(target[k]))
  if (objectKeys.length > 0) {
    if (note !== '') for (const k of objectKeys) target[k] = { ...(target[k] as Record<string, unknown>), note }
    return
  }
  for (const k of spellings) delete target[k] // non-object values of this machine are replaced
  const entry: Record<string, unknown> = { added: new Date().toISOString().replace(/\.\d{3}Z$/, 'Z'), note, app: IGNORE_APP_ID }
  if (typeof input.gpu === 'string' && input.gpu.trim() !== '') entry.gpu = input.gpu.trim().slice(0, 100)
  const host = machineIdOf(input.hostId)
  if (host !== null) entry.host_id = host
  if (favorite && typeof input.dph === 'number' && Number.isFinite(input.dph) && input.dph > 0) entry.dph = Math.round(input.dph * 10000) / 10000
  target[key] = entry
}

const BAD_ID = 'That machine id is not valid (it must be a positive whole number).'

/**
 * Ignores a machine (and takes it off the favorites). A machine already ignored keeps its `added` and other fields; its
 * note changes only when a new non-empty note is given. Refuses (changes nothing) when the file is damaged or newer.
 */
export async function addIgnored(input: AddMachineInput, opts: IgnoreOptions = {}): Promise<VastMachinesList> {
  if (machineIdOf(input?.machineId) === null) throw new Error(BAD_ID)
  return writeLocked(opts, (ignored, favorites) => put(ignored, favorites, input, false))
}

/** Stars a machine (and takes it off the ignored list). Same rules as addIgnored; keeps `added` and `dph` when listed. */
export async function addFavorite(input: AddMachineInput, opts: IgnoreOptions = {}): Promise<VastMachinesList> {
  if (machineIdOf(input?.machineId) === null) throw new Error(BAD_ID)
  return writeLocked(opts, (ignored, favorites) => put(favorites, ignored, input, true))
}

/** Removes a machine from the ignored list. */
export async function removeIgnored(machineId: number, opts: IgnoreOptions = {}): Promise<VastMachinesList> {
  const id = machineIdOf(machineId)
  if (id === null) throw new Error(BAD_ID)
  return writeLocked(opts, (ignored) => {
    for (const k of keysFor(ignored, id)) delete ignored[k]
  })
}

/** Removes a machine from the favorites. */
export async function removeFavorite(machineId: number, opts: IgnoreOptions = {}): Promise<VastMachinesList> {
  const id = machineIdOf(machineId)
  if (id === null) throw new Error(BAD_ID)
  return writeLocked(opts, (_ignored, favorites) => {
    for (const k of keysFor(favorites, id)) delete favorites[k]
  })
}
