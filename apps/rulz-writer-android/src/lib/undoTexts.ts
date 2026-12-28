import { Capacitor, registerPlugin } from '@capacitor/core'
import { loadPref, removePref, savePref, type PrefTrouble } from './native'

// The texts Undo of a "Replace all" puts back: two for every scene it changed, so a whole book twice. On the phone each is
// a file of its own (UndoTextsPlugin.java). In the settings (Preferences), where they were before, they were written
// again with every draft: Android writes that file whole on every change.
//
// They are the only way back to the owner's words, so:
// - A text is kept when it is on the storage and was read back. When the files can't be used, for whatever reason, it goes
//   into the settings as before; only when that fails too is it not kept (and then nothing is replaced).
// - One that is in the settings is found there, wherever it comes from. It is moved at a start (tidyUndoTexts): the one in
//   the settings goes only after the file was asked for its text and gave the same.
// - A file is only removed at a start, by the record that is on the storage then: Android keeps the settings a moment after
//   it says so, and an app closed in between still has the old record.
// In a browser everything is in the settings (localStorage).

interface UndoTextsPlugin {
  put(o: { name: string; text: string }): Promise<unknown>
  get(o: { name: string }): Promise<{ text?: string }>
  names(): Promise<{ names: string[] }>
  remove(o: { name: string }): Promise<unknown>
}

const files = registerPlugin<UndoTextsPlugin>('UndoTexts')
const hasFiles = (): boolean => Capacitor.isNativePlatform()

/** A call of the phone that is never answered must not hold up the replace, or an undo from the settings. */
const ANSWER_MS = 10_000
/** Such a call was made: texts go into the settings until the next start, rather than wait for each. */
let silent = false

function answered<T>(call: Promise<T>): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => {
      silent = true
      reject(new Error('The phone did not answer.'))
    }, ANSWER_MS)
    call.then(resolve, reject).finally(() => clearTimeout(timer))
  })
}

async function putFile(name: string, text: string): Promise<boolean> {
  try {
    await answered(files.put({ name, text }))
    return true
  } catch {
    return false
  }
}

/** Keeps a text. Resolves false when it could not be kept. */
export async function saveUndoTexts(key: string, value: unknown): Promise<boolean> {
  if (hasFiles() && !silent && (await putFile(key, JSON.stringify(value)))) return true
  return savePref(key, value)
}

/** Reads a text; the fallback when there is none. `onTrouble` as in loadPref: 'failed' when it may still be there. */
export async function loadUndoTexts<T>(key: string, fallback: T, onTrouble?: (why: PrefTrouble) => void): Promise<T> {
  let trouble: PrefTrouble | null = null
  // The settings first: one that was moved out of them just now is in its file already.
  const value = await loadPref<T | null>(key, null, (why) => (trouble = why))
  if (value !== null) return value
  if (hasFiles()) {
    try {
      const { text } = await answered(files.get({ name: key }))
      if (typeof text === 'string') return JSON.parse(text) as T
    } catch {
      trouble = 'failed'
    }
  }
  if (trouble) onTrouble?.(trouble)
  return fallback
}

/** Forgets a text. A file waits for the next start (see tidyUndoTexts). */
export const removeUndoTexts = (key: string): Promise<boolean> => removePref(key)

/**
 * At a start, with the keys of the texts the record names as it was just read from the storage, and before any new text is
 * kept: removes the files it does not name, and moves the texts that are still in the settings into files. Broken off
 * (the app is closed), it goes on at the next start; until then every text is found where it is.
 */
export async function tidyUndoTexts(named: string[]): Promise<void> {
  if (!hasFiles()) return
  try {
    const keep = new Set(named)
    for (const name of (await answered(files.names())).names) if (!keep.has(name)) await answered(files.remove({ name }))
    for (const key of keep) {
      const value = await loadPref<unknown>(key, null)
      if (value === null) continue
      const text = JSON.stringify(value)
      if (!(await putFile(key, text)) || (await answered(files.get({ name: key }))).text !== text) return
      await removePref(key)
    }
  } catch {
    // The files can't be used now: everything stays where it is.
  }
}
