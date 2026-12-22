// settings.json in the app's data folder. A damaged file or value falls back to the default, one by one.
import { readFileSync, renameSync, unlinkSync, writeFileSync } from 'node:fs'
import { DEFAULT_SETTINGS, type Settings } from '@shared/types'

const ALLOWED: { [K in keyof Settings]: readonly Settings[K][] } = {
  theme: ['dark', 'light'],
  view: ['details', 'icons'],
  iconSize: [96, 144, 208],
  sortKey: ['name', 'modified', 'type', 'size'],
  sortDescending: [true, false],
  showHidden: [true, false],
  showExtensions: [true, false],
  zoom: [80, 90, 100, 110, 125]
}

/** `change` over `base`: only known settings with an allowed value are taken. */
export function mergeSettings(base: Settings, change: unknown): Settings {
  const out: Record<string, unknown> = { ...base }
  if (change && typeof change === 'object') {
    for (const [key, allowed] of Object.entries(ALLOWED)) {
      const value = Object.hasOwn(change, key) ? (change as Record<string, unknown>)[key] : undefined
      if ((allowed as readonly unknown[]).includes(value)) out[key] = value
    }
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
}

export function loadSettings(file: string): SettingsStore {
  let now = DEFAULT_SETTINGS
  try {
    now = mergeSettings(DEFAULT_SETTINGS, JSON.parse(readFileSync(file, 'utf8')))
  } catch {
    /* the first start, or a damaged file */
  }
  return {
    get: () => ({ ...now }),
    set(change) {
      now = mergeSettings(now, change)
      try {
        writeAtomic(file, JSON.stringify(now, null, 2))
      } catch (e) {
        console.error('RulZ File Manager: the settings could not be saved:', e)
      }
      return { ...now }
    }
  }
}
