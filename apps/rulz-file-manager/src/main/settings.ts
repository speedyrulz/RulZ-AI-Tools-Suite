// settings.json in the app's data folder. A damaged file or value falls back to the default, one by one.
import { fullPath, isAtOrInside, sameText } from './paths'
import { readFileSync, renameSync, unlinkSync, writeFileSync } from 'node:fs'
import { DEFAULT_SETTINGS, ICON_SIZES, PIN_LIMIT, type Settings } from '@shared/types'

const ALLOWED: { [K in Exclude<keyof Settings, 'pinned'>]: readonly Settings[K][] } = {
  theme: ['dark', 'light'],
  view: ['details', 'icons'],
  iconSize: ICON_SIZES,
  sortKey: ['name', 'modified', 'type', 'size'],
  sortDescending: [true, false],
  showHidden: [true, false],
  showExtensions: [true, false],
  zoom: [80, 90, 100, 110, 125]
}

/** Full paths only, each once. */
function tidyPins(given: readonly unknown[]): string[] {
  const out: string[] = []
  for (const g of given) {
    const path = typeof g === 'string' ? fullPath(g) : null
    if (path && out.length < PIN_LIMIT && !out.some((p) => sameText(p, path))) out.push(path)
  }
  return out
}

/** The pins after a folder got another path: it and what is pinned inside it. */
export function movePins(pinned: readonly string[], from: string, to: string): readonly string[] {
  return pinned.some((p) => isAtOrInside(p, from)) ? pinned.map((p) => (isAtOrInside(p, from) ? to + p.slice(from.length) : p)) : pinned
}

/** `change` over `base`: only known settings with an allowed value are taken. */
export function mergeSettings(base: Settings, change: unknown): Settings {
  const out: Record<string, unknown> = { ...base }
  if (change && typeof change === 'object') {
    for (const [key, allowed] of Object.entries(ALLOWED)) {
      const value = Object.hasOwn(change, key) ? (change as Record<string, unknown>)[key] : undefined
      if ((allowed as readonly unknown[]).includes(value)) out[key] = value
    }
    const pinned = Object.hasOwn(change, 'pinned') ? (change as Record<string, unknown>).pinned : undefined
    if (Array.isArray(pinned)) out.pinned = tidyPins(pinned)
  }
  return out as unknown as Settings
}

/** Whole or not at all: written beside the file first. */
export function writeAtomic(file: string, text: string): void {
  const temp = `${file}.${process.pid}.new`
  try {
    writeFileSync(temp, text, 'utf8')
    renameSync(temp, file)
  } catch (e) {
    try {
      unlinkSync(temp)
    } catch {
      /* it was not made */
    }
    throw e
  }
}

export interface SettingsStore {
  get(): Settings
  set(change: unknown): Settings
  /** False when the last change could not be written to the file. */
  saved(): boolean
}

export function loadSettings(file: string): SettingsStore {
  let now = DEFAULT_SETTINGS
  let saved = true
  try {
    now = mergeSettings(DEFAULT_SETTINGS, JSON.parse(readFileSync(file, 'utf8')))
  } catch {
    /* the first start, or a damaged file */
  }
  return {
    get: () => ({ ...now }),
    saved: () => saved,
    set(change) {
      now = mergeSettings(now, change)
      try {
        writeAtomic(file, JSON.stringify(now, null, 2))
        saved = true
      } catch (e) {
        saved = false
        console.error('RulZ File Manager: the settings could not be saved:', e)
      }
      return { ...now }
    }
  }
}
