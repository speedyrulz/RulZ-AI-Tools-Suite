import { App } from '@capacitor/app'
import { Browser } from '@capacitor/browser'
import { Capacitor, SystemBars, SystemBarsStyle } from '@capacitor/core'
import { Preferences } from '@capacitor/preferences'

// Phone features, with plain-browser fallbacks so the app also runs in a desktop browser while developing.

export const isNative = Capacitor.isNativePlatform()

export async function loadPref<T>(key: string, fallback: T): Promise<T> {
  try {
    const raw = isNative ? (await Preferences.get({ key })).value : localStorage.getItem(key)
    return raw ? (JSON.parse(raw) as T) : fallback
  } catch {
    return fallback
  }
}

export async function savePref(key: string, value: unknown): Promise<void> {
  const raw = JSON.stringify(value)
  try {
    if (isNative) await Preferences.set({ key, value: raw })
    else localStorage.setItem(key, raw)
  } catch {
    // Nothing else to try; the value lasts until the app closes.
  }
}

/** As loadPref, but a value that can't be read or parsed throws instead of giving the fallback. */
export async function loadPrefStrict<T>(key: string, fallback: T): Promise<T> {
  const raw = isNative ? (await Preferences.get({ key })).value : localStorage.getItem(key)
  return raw ? (JSON.parse(raw) as T) : fallback
}

/**
 * As loadPref, but storage that can't be read throws: what is stored may be fine, so it must not be written over.
 * A value that is there but damaged gives the fallback.
 */
export async function loadPrefKept<T>(key: string, fallback: T): Promise<T> {
  try {
    return await loadPrefStrict(key, fallback)
  } catch (e) {
    if (e instanceof SyntaxError) return fallback
    throw e
  }
}

/** As savePref, but a failed save throws: for callers that may act only once the value is kept. */
export async function savePrefStrict(key: string, value: unknown): Promise<void> {
  const raw = JSON.stringify(value)
  if (isNative) await Preferences.set({ key, value: raw })
  else localStorage.setItem(key, raw)
}

export async function openInBrowser(url: string): Promise<void> {
  if (isNative) await Browser.open({ url })
  else window.open(url, '_blank', 'noopener')
}

/** Calls `fn` with each link the phone opens the app with: pairing links (QR code) and tapped notifications. */
export function onPairingLink(fn: (url: string) => void): void {
  if (!isNative) {
    const q = new URLSearchParams(location.search).get('pair')
    if (q) fn(q)
    return
  }
  void App.getLaunchUrl().then((r) => r?.url && fn(r.url))
  void App.addListener('appUrlOpen', (e) => fn(e.url))
}

/** Calls `fn` when the app comes back to the front. */
export function onResume(fn: () => void): void {
  if (isNative) void App.addListener('resume', fn)
  else document.addEventListener('visibilitychange', () => document.visibilityState === 'visible' && fn())
}

/**
 * Calls `fn` each time the app comes to the front or goes to the background. The app counts as open until then, so
 * when it was left before anyone listened (right after starting: Android doesn't repeat that), `fn(false)` is called too.
 */
export function onActiveChange(fn: (isActive: boolean) => void): void {
  if (!isNative) {
    document.addEventListener('visibilitychange', () => fn(document.visibilityState === 'visible'))
    return
  }
  let told = false
  const listening = App.addListener('appStateChange', ({ isActive }) => {
    told = true
    fn(isActive)
  })
  void listening
    .then(() => App.getState())
    .then(
      // Anything told meanwhile is newer than this answer.
      (s) => { if (!told && !s.isActive) fn(false) },
      () => undefined
    )
}

/** From this version of Android's WebView the page reaches behind the status and gesture bars (as Capacitor's SystemBars decides it). */
const WEBVIEW_BEHIND_BARS = 140

/**
 * The colour of the status bar's icons: to match the app's look where the page is behind them. An older WebView
 * leaves a strip there in the phone's own colour, so there they follow the phone.
 */
export function systemBarsStyle(dark: boolean, userAgent: string): SystemBarsStyle {
  const version = Number(/\bChrome\/(\d+)/.exec(userAgent)?.[1] ?? 0)
  if (version < WEBVIEW_BEHIND_BARS) return SystemBarsStyle.Default
  return dark ? SystemBarsStyle.Dark : SystemBarsStyle.Light
}

/** Colours the icons of the status and gesture bars for the app's look. */
export function setSystemBars(dark: boolean): void {
  if (!isNative) return
  const style = systemBarsStyle(dark, navigator.userAgent)
  void SystemBars.setStyle({ style }).catch(() => undefined)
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
