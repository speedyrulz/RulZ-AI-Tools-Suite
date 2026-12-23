import type { NovelProjectState, NovelProjectSummary, NovelTextFile } from '@shared/novel'

// The phone's copy of what the computer held: the list of projects, each project's state and its files. Losing it costs
// nothing (the computer has it all), so every failure here means "no copy" and is never shown. The owner's own unsent
// text is not here: it lives in the drafts (stores/editor.ts).
//
// IndexedDB, one record per file, so a change writes one file and not a whole book.

export interface OfflineDb {
  /** Null when there is none (or it can't be read). */
  get<T>(key: string): Promise<T | null>
  /** False when it was not kept. */
  put(key: string, value: unknown): Promise<boolean>
  delete(key: string): Promise<void>
  /**
   * What `fn` makes of each record whose key starts with `prefix`, in the order of the keys; nothing when they can't all
   * be read. One record is in memory at a time: together they can be a whole book. Rejects with what `fn` throws.
   */
  map<T, R>(prefix: string, fn: (key: string, value: T) => R): Promise<R[]>
  keys(prefix: string): Promise<string[]>
  /** Deletes the records whose key starts with `prefix` ('' for all). False when they were not deleted. */
  clear(prefix: string): Promise<boolean>
  /** About how many bytes all records take. */
  size(): Promise<number>
}

/** A file as the computer held it. Its text and hash always come from one answer of the computer. */
export interface FileCopy {
  path: string
  text: string
  hash: string
  readOnly: boolean
  /**
   * What the project's state said about the file when it was read (see stateMark in stores/offline.ts): another value
   * there now means the file has changed. Missing for a text kept from the editor.
   */
  mark?: string
}
export interface ProjectCopy {
  state: NovelProjectState
}
export interface ListCopy {
  projects: NovelProjectSummary[]
}

// Keys: the kind, the computer, the project's folder and the path, so two computers never share a record.
export const listKey = (computerId: string): string => `list\n${computerId}`
export const projectsPrefix = (computerId: string): string => `project\n${computerId}\n`
export const projectKey = (computerId: string, folder: string): string => `${projectsPrefix(computerId)}${folder}`
/** When all files of a project were last read. */
export const passKey = (computerId: string, folder: string): string => `pass\n${computerId}\n${folder}`
export const filesPrefix = (computerId: string, folder: string): string => `file\n${computerId}\n${folder}\n`
export const fileKey = (computerId: string, folder: string, path: string): string => `${filesPrefix(computerId, folder)}${path}`

/** The copy of a file, as a read of it would give it. */
export function copyAsFile(c: FileCopy): NovelTextFile {
  return { path: c.path, text: c.text, hash: c.hash, meta: { bom: false, eol: 'lf' }, readOnly: c.readOnly, journal: null }
}

/** About how many bytes a record takes. (Turning every text of every book into JSON only for its length takes long.) */
function sizeOf(key: string, value: unknown): number {
  const text = (value as Partial<FileCopy> | null)?.text
  return key.length + (typeof text === 'string' ? text.length + 100 : (JSON.stringify(value) ?? '').length)
}

/** In memory: for tests, and for what it is worth where there is no IndexedDB. */
export function memoryDb(): OfflineDb {
  const all = new Map<string, unknown>()
  const under = (prefix: string): string[] => [...all.keys()].filter((k) => k.startsWith(prefix)).sort()
  return {
    get: async <T>(key: string) => (all.has(key) ? (structuredClone(all.get(key)) as T) : null),
    put: async (key, value) => {
      all.set(key, structuredClone(value))
      return true
    },
    delete: async (key) => void all.delete(key),
    map: async <T, R>(prefix: string, fn: (key: string, value: T) => R) => under(prefix).map((key) => fn(key, structuredClone(all.get(key)) as T)),
    keys: async (prefix) => under(prefix),
    clear: async (prefix) => {
      for (const key of under(prefix)) all.delete(key)
      return true
    },
    size: async () => [...all].reduce((n, [key, value]) => n + sizeOf(key, value), 0)
  }
}

const STORE = 'copies'
/**
 * An open that has not answered by then counts as "no IndexedDB" (until it does answer), so opening a project never
 * hangs on it.
 */
const OPEN_MS = 5000

/** IndexedDB. Where it is missing, refused or full, every read gives nothing and every write is not kept. */
export function indexedDb(name = 'rulz-writer-copies'): OfflineDb {
  let opening: Promise<IDBDatabase | null> | null = null
  const open = (): Promise<IDBDatabase | null> => {
    let late = false
    opening ??= new Promise<IDBDatabase | null>((resolve) => {
      const request = indexedDB.open(name, 1)
      setTimeout(() => {
        late = true
        resolve(null)
      }, OPEN_MS)
      request.onupgradeneeded = () => void request.result.createObjectStore(STORE)
      request.onsuccess = () => {
        const db = request.result
        // Closed by the phone (storage cleared, a newer version): the next use opens it again.
        db.onclose = () => (opening = null)
        db.onversionchange = () => {
          db.close()
          opening = null
        }
        resolve(db)
        if (late) opening = Promise.resolve(db)
      }
      request.onerror = () => resolve(null)
      request.onblocked = () => resolve(null)
    })
      .catch(() => null)
      .then((db) => {
        // (Not after a late one: every use would wait for it again. It is taken once it answers.)
        if (!db && !late) opening = null
        return db
      })
    return opening
  }
  /** Runs one transaction; `fallback` on any failure. A write counts once its transaction is complete. */
  const run = async <T>(mode: IDBTransactionMode, fallback: T, fn: (store: IDBObjectStore, done: (value: T) => void) => void): Promise<T> => {
    const db = await open()
    if (!db) return fallback
    return new Promise<T>((resolve) => {
      let value = fallback
      try {
        const tx = db.transaction(STORE, mode)
        tx.oncomplete = () => resolve(value)
        tx.onabort = () => resolve(fallback)
        tx.onerror = () => resolve(fallback)
        fn(tx.objectStore(STORE), (v) => (value = v))
      } catch {
        resolve(fallback)
      }
    })
  }
  const range = (prefix: string): IDBKeyRange | undefined => (prefix ? IDBKeyRange.bound(prefix, `${prefix}\uffff`) : undefined)
  return {
    get: <T>(key: string) =>
      run<T | null>('readonly', null, (store, done) => {
        const r = store.get(key)
        r.onsuccess = () => done((r.result as T | undefined) ?? null)
      }),
    put: (key, value) =>
      run<boolean>('readwrite', false, (store, done) => {
        store.put(value, key)
        done(true)
      }),
    delete: (key) => run<void>('readwrite', undefined, (store) => void store.delete(key)),
    map: async <T, R>(prefix: string, fn: (key: string, value: T) => R) => {
      const thrown: unknown[] = []
      const all = await run<R[]>('readonly', [], (store, done) => {
        const found: R[] = []
        const r = store.openCursor(range(prefix))
        r.onsuccess = () => {
          const at = r.result
          if (!at) return done(found)
          try {
            found.push(fn(String(at.key), at.value as T))
          } catch (e) {
            // (Thrown from here, it would only end the transaction, and read as "no records".)
            thrown.push(e)
            return
          }
          at.continue()
        }
      })
      if (thrown.length) throw thrown[0]
      return all
    },
    keys: (prefix) =>
      run<string[]>('readonly', [], (store, done) => {
        const r = store.getAllKeys(range(prefix))
        r.onsuccess = () => done(r.result.map(String))
      }),
    clear: (prefix) =>
      run<boolean>('readwrite', false, (store, done) => {
        const r = range(prefix)
        if (r) store.delete(r)
        else store.clear()
        done(true)
      }),
    size: () =>
      run<number>('readonly', 0, (store, done) => {
        let n = 0
        const r = store.openCursor()
        r.onsuccess = () => {
          const at = r.result
          if (!at) return done(n)
          n += sizeOf(String(at.key), at.value)
          at.continue()
        }
      })
  }
}

let current: OfflineDb = indexedDb()

export function offlineDb(): OfflineDb {
  return current
}

/** For tests: another database (an in-memory one). */
export function setOfflineDb(db: OfflineDb): void {
  current = db
}

/**
 * A missing file reads as empty text with an empty hash, and that is no copy of anything, except for a scene: one that
 * was planned but never written has no file yet, and can be written without the computer (its text is then sent on the
 * empty hash, which the computer takes only while the scene is in the outline and still has no file).
 */
export function isCopy(c: { path: string; text: string; hash: string }): boolean {
  return c.hash !== '' || (c.text === '' && c.path.startsWith('manuscript/'))
}

/** The computer's copy of a file, or null. */
export async function readFileCopy(computerId: string, folder: string, path: string): Promise<NovelTextFile | null> {
  const c = await current.get<FileCopy>(fileKey(computerId, folder, path)).catch(() => null)
  return c && typeof c.text === 'string' && typeof c.hash === 'string' && isCopy(c) ? copyAsFile(c) : null
}
