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

/** What a second copy hands to the first through the single-instance lock. */
export interface LaunchData {
  launch: string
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

/** A start the launcher refused, shown on that app's page with the refusal. */
export interface OpenAppRequest {
  appId: string
  message: string
}
