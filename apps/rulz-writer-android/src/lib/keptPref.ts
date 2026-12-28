import { loadPref, savePref, type PrefCheck, type PrefTrouble } from './native'

// A store's value kept on the phone: read once, noted in memory at once, written after a moment and when the app goes to
// the background. While the stored value can't be read nothing is written: that would replace what was never seen.

const RETRY_MS = 5000

export interface KeptPrefOptions<T> {
  key: string
  /** How long after a change it is written. (Every write rewrites all of the phone's stored values, unsent text included.) */
  pauseMs: number
  check: PrefCheck<T>
  /** What an earlier version stored under another key, asked for when there is nothing under this one. */
  older?: (onTrouble: (why: PrefTrouble) => void) => Promise<T | null>
  /** The stored value was read (null: there is none): the store joins it with what was done before that. Called once. */
  join: (stored: T | null) => void
  /** What is to be written: the store as it is now. */
  value: () => T
  /** Something in the stored value is damaged; it was put aside. */
  onDamaged?: () => void
  /** The phone did not give the stored value. */
  onUnread?: () => void
  /**
   * It could not be read or written while there is something to write. Tells the owner; false when there is nothing worth
   * telling yet. Only a store that has this tries again by itself, the others do with the next change or flush.
   */
  onStuck?: () => boolean
  /** A write has worked. */
  onWritten?: () => Promise<void> | void
}

export interface KeptPref {
  /** The stored value was read. */
  readonly known: boolean
  /** Something is to be written. (Not any more while its write is under way.) */
  readonly changed: boolean
  /** Resolves once the stored value has been read, or could not be (it is tried again at the next write). */
  ready: () => Promise<void>
  /** Something is to be written. */
  note: (pause?: number) => void
  /** Writes now what is not written yet. */
  flush: () => Promise<void>
}

export function keptPref<T>(o: KeptPrefOptions<T>): KeptPref {
  let known = false
  let reading: Promise<void> | null = null
  let timer: ReturnType<typeof setTimeout> | null = null
  let changed = false
  let told = false
  let writing: Promise<void> = Promise.resolve()

  const flushAfter = (pause: number): void => {
    timer ??= setTimeout(() => void flush(), pause)
  }

  const read = async (): Promise<void> => {
    let failed = false
    const onTrouble = (why: PrefTrouble): void => {
      if (why === 'failed') failed = true
      else o.onDamaged?.()
    }
    let stored = await loadPref<T | null>(o.key, null, onTrouble, o.check)
    if (!stored && !failed && o.older) stored = await o.older(onTrouble)
    if (failed) {
      o.onUnread?.()
      if (o.onStuck) flushAfter(RETRY_MS)
      return
    }
    known = true
    o.join(stored)
  }

  const ready = async (): Promise<void> => {
    if (!known) await (reading ??= read().finally(() => (reading = null)))
  }

  const note = (pause = o.pauseMs): void => {
    changed = true
    flushAfter(pause)
  }

  const stuck = (): void => {
    changed = true
    if (!o.onStuck) return
    told ||= o.onStuck()
    flushAfter(RETRY_MS)
  }

  const flush = async (): Promise<void> => {
    if (timer) clearTimeout(timer)
    timer = null
    await ready()
    if (!known && changed) stuck()
    if (!known || !changed) return writing
    changed = false
    // One write at a time, so an older one never lands after a newer one.
    writing = writing.then(async () => {
      if ((await savePref(o.key, o.value())) === false) return stuck()
      told = false
      await o.onWritten?.()
    })
    return writing
  }

  return {
    get known() {
      return known
    },
    get changed() {
      return changed
    },
    ready,
    note,
    flush
  }
}
