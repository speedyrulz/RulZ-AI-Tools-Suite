import { App } from '@capacitor/app'
import { Capacitor, registerPlugin } from '@capacitor/core'
import { Preferences } from '@capacitor/preferences'

// Phone features, with plain-browser fallbacks so the app also runs in a desktop browser while developing.

export const isNative = Capacitor.isNativePlatform()

const readRaw = async (key: string): Promise<string | null> => (isNative ? (await Preferences.get({ key })).value : localStorage.getItem(key))
/** SafePrefsPlugin.java: writes where Preferences reads, and rejects when the phone could not write it. */
const SafePrefs = registerPlugin<{ set: (options: { key: string; value: string }) => Promise<void> }>('SafePrefs')
const writeRaw = async (key: string, raw: string): Promise<void> => {
  // (Preferences.set answers before the file is written, and never says that a full phone did not write it.)
  if (isNative) await SafePrefs.set({ key, value: raw })
  else localStorage.setItem(key, raw)
}

/**
 * Why a read gave the fallback although there may be something stored. `unreadable`: the value is damaged, and was put
 * aside under a key of its own, so the key may be written again. `failed`: the phone did not give the value (or the
 * damaged one could not be put aside): writing the key now would replace something that was never seen.
 */
export type PrefTrouble = 'unreadable' | 'failed'

/** What can be used of a stored value. Not `sound`: something in it is not what it should be. */
export type PrefCheck<T> = (value: unknown) => { value: T; sound: boolean }

/**
 * Reads a value; the fallback when there is none. `onTrouble` is told when the fallback does not mean "nothing
 * stored": whoever keeps the only copy of something under the key has to know. A value that is not sound by `check` is
 * put aside like one that can't be read at all, and what can be used of it is given.
 */
export async function loadPref<T>(key: string, fallback: T, onTrouble?: (why: PrefTrouble) => void, check?: PrefCheck<T>): Promise<T> {
  let raw: string | null | undefined
  try {
    raw = await readRaw(key)
  } catch {
    onTrouble?.('failed')
    return fallback
  }
  if (!raw) return fallback
  let value = fallback
  try {
    const parsed: unknown = JSON.parse(raw)
    const found = check ? check(parsed) : { value: parsed as T, sound: true }
    if (found.sound) return found.value
    value = found.value
  } catch {
    // Not even JSON: the fallback.
  }
  // Keep what was there: the next save would overwrite it, and it may still be worth repairing by hand.
  const kept = await putAside(key, raw)
  onTrouble?.(kept ? 'unreadable' : 'failed')
  return kept ? value : fallback
}

/** Keeps a damaged value under a key of its own, never over an earlier one. False when it could not be kept. */
async function putAside(key: string, raw: string): Promise<boolean> {
  try {
    for (let n = 1; n <= 50; n++) {
      const aside = n === 1 ? `${key}.corrupt` : `${key}.corrupt-${n}`
      const there = await readRaw(aside)
      // The same damage was put aside before (the app was closed before the key was written again).
      if (there === raw) return true
      if (there) continue
      await writeRaw(aside, raw)
      return true
    }
  } catch {
    // Told below.
  }
  return false
}

/** Saves a value. Resolves false when it could not be kept (the value then lasts only until the app closes). */
export async function savePref(key: string, value: unknown): Promise<boolean> {
  try {
    await writeRaw(key, JSON.stringify(value))
    return true
  } catch {
    return false
  }
}

/** Forgets a value. Resolves false when the phone did not do it. */
export async function removePref(key: string): Promise<boolean> {
  try {
    if (isNative) await Preferences.remove({ key })
    else localStorage.removeItem(key)
    return true
  } catch {
    return false
  }
}

// Lasts for one start of the app: a reload of the page keeps it, a new start of the app does not.
const LAUNCH_URL_HANDLED = 'launchUrlHandled'
const launchUrlHandled = (): boolean => {
  try {
    return sessionStorage.getItem(LAUNCH_URL_HANDLED) !== null
  } catch {
    return false
  }
}
const setLaunchUrlHandled = (): void => {
  try {
    sessionStorage.setItem(LAUNCH_URL_HANDLED, '1')
  } catch {
    // Then a reload opens the link again.
  }
}

/** Calls `fn` with each link the phone opens the app with: pairing links (QR code) and tapped notifications. */
export function onPairingLink(fn: (url: string) => void): void {
  if (!isNative) {
    const q = new URLSearchParams(location.search).get('pair')
    if (q) fn(q)
    return
  }
  // The phone gives the same launch link for as long as the app runs, so after a reload it was handled already.
  if (!launchUrlHandled()) {
    void App.getLaunchUrl().then((r) => {
      if (!r?.url) return
      setLaunchUrlHandled()
      fn(r.url)
    })
  }
  void App.addListener('appUrlOpen', (e) => fn(e.url))
}

/** Calls `fn` when the app comes back to the front. */
export function onResume(fn: () => void): void {
  if (isNative) void App.addListener('resume', fn)
  else document.addEventListener('visibilitychange', () => document.visibilityState === 'visible' && fn())
}

/** The Android back button. Return true when handled; otherwise the app goes to the background. */
export function onBackButton(fn: () => boolean): void {
  if (!isNative) return
  void App.addListener('backButton', () => {
    if (!fn()) void App.minimizeApp()
  })
}

/** What the phone calls itself, shown on the computer ("Pixel 9 connected"). */
export async function deviceName(): Promise<string> {
  try {
    const uaData = (navigator as Navigator & { userAgentData?: { getHighEntropyValues(h: string[]): Promise<{ model?: string }> } }).userAgentData
    const model = (await uaData?.getHighEntropyValues(['model']))?.model
    if (model) return model
  } catch {
    // fall through
  }
  const m = /Android [\d.]+; ([^;)]+?)(?: Build\/[^;)]*)?[;)]/.exec(navigator.userAgent)
  if (m && m[1] !== 'K' && m[1] !== 'wv') return m[1].trim()
  return isNative ? 'Android phone' : 'Web browser'
}
