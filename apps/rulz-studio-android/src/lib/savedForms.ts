// The last Create and Video forms and the seen-batches mark are kept per computer: a start-frame reference, a picture
// id or a card choice from one computer means nothing on another. Kept free of the phone's plugins (the storage is passed
// in) so it can be tested.

export interface PrefStore {
  get(key: string): Promise<unknown>
  set(key: string, value: unknown): Promise<unknown>
  remove(key: string): Promise<unknown>
}

export type FormKey = 'lastCreate' | 'lastVideo'

export const formKey = (base: FormKey, computerId: string): string => `${base}.${computerId}`
export const seenKey = (computerId: string): string => `batchSeen.${computerId}`

/**
 * The saved form of a computer. Before forms were kept per computer there was one for all: the first computer that
 * asks takes it over (it is the one that was current), and the old key is removed so no other computer gets it.
 */
export async function loadForm(store: PrefStore, base: FormKey, computerId: string | undefined): Promise<unknown> {
  if (!computerId) return null
  const own = await store.get(formKey(base, computerId))
  if (own !== null && own !== undefined) return own
  const old = await store.get(base)
  if (old === null || old === undefined) return null
  // The old key goes only once the copy is safely saved (a save that fails resolves false or throws): until then the
  // next start can still find it.
  let saved = false
  try {
    saved = (await store.set(formKey(base, computerId), old)) !== false
  } catch {
    saved = false
  }
  if (saved) await store.remove(base)
  return old
}

export interface FormSaver<T> {
  /** Saves `form` for the computer after a short moment (a newer call replaces it). */
  schedule(computerId: string, form: T): void
  /** Saves what is waiting right now. */
  flush(): void
  /** The computer was forgotten: what waits for it is dropped, and nothing more is saved for it. */
  forget(computerId: string): void
}

/** Keeps the last form per computer, saving a moment after the last change. */
export function createFormSaver<T>(store: PrefStore, base: FormKey, delayMs = 800): FormSaver<T> {
  let timer: ReturnType<typeof setTimeout> | undefined
  let pending: { id: string; form: T } | null = null
  const forgotten = new Set<string>()
  const flush = (): void => {
    clearTimeout(timer)
    const p = pending
    pending = null
    if (p && !forgotten.has(p.id)) void Promise.resolve(store.set(formKey(base, p.id), p.form)).catch(() => undefined)
  }
  return {
    schedule: (id, form) => {
      if (forgotten.has(id)) return
      pending = { id, form }
      clearTimeout(timer)
      timer = setTimeout(flush, delayMs)
    },
    flush,
    forget: (id) => {
      forgotten.add(id)
      if (pending?.id === id) {
        pending = null
        clearTimeout(timer)
      }
    }
  }
}

/** Everything the phone keeps for a computer besides the entry in the list of computers. */
export function computerKeys(computerId: string): string[] {
  return [formKey('lastCreate', computerId), formKey('lastVideo', computerId), seenKey(computerId)]
}

export async function forgetComputerData(store: PrefStore, computerId: string): Promise<void> {
  for (const key of computerKeys(computerId)) await store.remove(key).catch(() => undefined)
}
