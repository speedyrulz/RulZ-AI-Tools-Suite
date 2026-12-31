// settings.json in the app's data folder. Every field is checked, and a wrong one falls back to its default by itself.
import { H3_BASES, type Settings } from '@shared/types'
import { isFullPath, isRecord, JsonFile } from './files'

const THEMES = ['dark', 'light', 'system'] as const
const KEEP_LOADED = [0, 5, 15, 60] as const
const SOURCES = ['app', 'own'] as const

export type FolderDefaults = Pick<Settings, 'outputDir' | 'engineDir'>

export const defaultSettings = (folders: FolderDefaults): Settings => ({
  theme: 'dark',
  ...folders,
  engineSource: 'app',
  ownWangp: null,
  extraModels: null,
  gpu: null,
  keepLoaded: 15,
  licences: { ltx: null, wangp: null },
  h3Licence: null
})

const oneOf = <T>(allowed: readonly T[], value: unknown, otherwise: T): T => (allowed.includes(value as T) ? (value as T) : otherwise)
const isUuid = (v: unknown): v is string => typeof v === 'string' && /^GPU-[0-9A-Za-z-]{1,80}$/.test(v)
const version = (v: unknown): string | null => (typeof v === 'string' && v.length > 0 && v.length <= 40 ? v : null)

function h3Licence(v: unknown): Settings['h3Licence'] {
  if (!isRecord(v)) return null
  const agreed = version(v.version)
  const basis = H3_BASES.find((b) => b === v.basis)
  return agreed && basis ? { version: agreed, basis } : null
}

/** `change` over `base`: a value that is not allowed leaves the one in `base`. */
export function mergeSettings(base: Settings, change: unknown): Settings {
  if (!isRecord(change)) return base
  const path = (key: 'outputDir' | 'engineDir'): string => (isFullPath(change[key]) ? change[key] : base[key])
  const pathOrNull = (key: 'ownWangp' | 'extraModels'): string | null => (change[key] === null || isFullPath(change[key]) ? change[key] : base[key])
  const licences = isRecord(change.licences) ? change.licences : null
  const next: Settings = {
    theme: oneOf(THEMES, change.theme, base.theme),
    outputDir: path('outputDir'),
    engineDir: path('engineDir'),
    engineSource: oneOf(SOURCES, change.engineSource, base.engineSource),
    ownWangp: pathOrNull('ownWangp'),
    extraModels: pathOrNull('extraModels'),
    gpu: change.gpu === null || isUuid(change.gpu) ? change.gpu : base.gpu,
    keepLoaded: oneOf(KEEP_LOADED, change.keepLoaded, base.keepLoaded),
    licences: licences ? { ltx: version(licences.ltx), wangp: version(licences.wangp) } : base.licences,
    h3Licence: change.h3Licence === undefined ? base.h3Licence : h3Licence(change.h3Licence)
  }
  if (next.engineSource === 'own' && !next.ownWangp) next.engineSource = 'app'
  return next
}

/** What the window may change by itself, checked. null when something in it is not allowed. */
export function checkPatch(patch: unknown): Partial<Pick<Settings, 'theme' | 'gpu' | 'keepLoaded'>> | null {
  if (!isRecord(patch)) return null
  const fine: Record<string, (v: unknown) => boolean> = {
    theme: (v) => THEMES.includes(v as never),
    gpu: (v) => v === null || isUuid(v),
    keepLoaded: (v) => KEEP_LOADED.includes(v as never)
  }
  return Object.entries(patch).every(([key, value]) => Object.hasOwn(fine, key) && fine[key](value)) ? patch : null
}

export class SettingsStore {
  private now: Settings
  private readonly file: JsonFile

  constructor(path: string, defaults: FolderDefaults) {
    this.file = new JsonFile(path)
    const saved = this.file.read()
    this.now = mergeSettings(defaultSettings(defaults), saved)
    // A file with something wrong in it is kept, so that what the person set up is not lost without a trace.
    if (isRecord(saved) && Object.keys(saved).some((k) => Object.hasOwn(this.now, k) && JSON.stringify(saved[k]) !== JSON.stringify(this.now[k as keyof Settings]))) this.file.keepDamaged()
  }

  get(): Settings {
    return this.now
  }

  /** Rejects when it could not be written; the change counts until the app is closed. */
  set(change: Partial<Settings>): Promise<void> {
    this.now = mergeSettings(this.now, change)
    return this.file.write(this.now)
  }

  idle(): Promise<void> {
    return this.file.idle()
  }
}
