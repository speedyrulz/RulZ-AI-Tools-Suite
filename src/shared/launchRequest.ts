import { findApp } from './catalog'

// The command behind each entry of the taskbar jump list: `--rulz-launch=<app id>` starts that app without the
// launcher's window (see main/launchRequests.ts). Pure, for tests.

export const LAUNCH_FLAG = '--rulz-launch='

const APP_ID = /^[a-z0-9][a-z0-9-]{0,63}$/

/** `value` when it is the id of an app in the catalog, else null. */
export function cleanAppId(value: unknown): string | null {
  if (typeof value !== 'string' || !APP_ID.test(value)) return null
  return findApp(value) ? value : null
}

/**
 * The app a command line asks to start: the last `--rulz-launch=` element (a dev run has `electron.exe . --rulz-launch=x`,
 * so every element is looked at). Null when there is none, or the last one is not a catalog app's id: a plain open.
 */
export function parseLaunchArg(argv: readonly string[]): string | null {
  let value: string | undefined
  for (const arg of argv) {
    if (typeof arg === 'string' && arg.startsWith(LAUNCH_FLAG)) value = arg.slice(LAUNCH_FLAG.length)
  }
  return value === undefined ? null : cleanAppId(value)
}

/** The login item's switch: start in the tray without a window (only while the tray is on, see trayStart). */
export const TRAY_FLAG = '--rulz-tray'

/** True when a command line has `--rulz-tray` anywhere (a dev run has `electron.exe . --rulz-tray`; others may follow). */
export function parseTrayArg(argv: readonly string[]): boolean {
  return argv.some((a) => typeof a === 'string' && a.toLowerCase() === TRAY_FLAG)
}

/**
 * Whether this start stays in the tray without a window: `--rulz-tray` was given, the tray setting is on and the
 * tray icon was made. Otherwise it is a normal start with a window: never a windowless launcher without a tray icon.
 */
export function trayStart(o: { trayArg: boolean; trayMode: boolean | undefined; trayOk: boolean }): boolean {
  return o.trayArg && o.trayMode === true && o.trayOk
}

/** The switch of the shared folder's launcher.lnk: look at what the apps want to send (docs/send-to-contract.md). */
export const SEND_FLAG = '--rulz-send'

/** True when a command line has `--rulz-send` anywhere. */
export function parseSendArg(argv: readonly string[]): boolean {
  return argv.some((a) => typeof a === 'string' && a.toLowerCase() === SEND_FLAG)
}

/** "Look at the waiting Send to requests": what a second copy started with `--rulz-send` hands over. */
export interface SendData {
  send: true
  rulzBackground?: boolean
}

/** A start asked for from outside the window: an app's id, null for a plain open, or a look at the Send to requests. */
export type OutsideRequest = string | null | SendData

/** True for the data of a second copy started with `--rulz-send`. */
export function isSendData(data: unknown): data is SendData {
  if (!data || typeof data !== 'object' || Array.isArray(data)) return false
  return Object.prototype.hasOwnProperty.call(data, 'send') && (data as Record<string, unknown>).send === true
}

/** What a second copy hands to the first through the single-instance lock. */
export interface LaunchData {
  launch: string
  /** The sender was started with RULZ_BACKGROUND (see main/backgroundMode.ts). */
  rulzBackground?: boolean
}

/** What a second copy started with `--rulz-tray` hands over: nothing to do (the launcher is running already). */
export interface TrayData {
  tray: true
  rulzBackground?: boolean
}

/** True for the data of a second copy started with `--rulz-tray` (and no app to start). */
export function isTrayData(data: unknown): boolean {
  return !!data && typeof data === 'object' && !Array.isArray(data) && (data as Record<string, unknown>).tray === true
}

/** The app id in the data a second copy sent (`{ launch: id }`), or null for a plain open or anything else. */
export function cleanLaunchData(data: unknown): string | null {
  if (!data || typeof data !== 'object' || Array.isArray(data)) return null
  if (!Object.prototype.hasOwnProperty.call(data, 'launch')) return null
  return cleanAppId((data as Record<string, unknown>).launch)
}

/**
 * The app id in a jump list item's arguments (what Windows reports for an item the user removed from the list).
 * The arguments are one string, possibly with the app path or other switches in front.
 */
export function launchIdInArgs(args: unknown): string | null {
  if (typeof args !== 'string') return null
  return parseLaunchArg(args.split(/\s+/).map((a) => a.replace(/^"+|"+$/g, '')))
}

/**
 * A start the launcher refused, shown on that app's page with the refusal. An empty message only opens the page (the
 * quick-launch box opens an app that needs its page, not a refusal).
 */
export interface OpenAppRequest {
  appId: string
  message: string
}
