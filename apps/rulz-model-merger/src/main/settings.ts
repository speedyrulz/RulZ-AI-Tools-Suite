import { constants as fsConstants, promises as fs } from 'node:fs'
import { dirname, win32 } from 'node:path'
import { DEFAULT_SETTINGS, SETTINGS_VERSION } from '../shared/types'
import type { AppSettings, Connection, OwnServerSettings, ServerDevice, Theme } from '../shared/types'
import { expandHome } from './win/paths'
import { renameWithRetry } from './win/retry'

/** Where a settings file from the WSL days is copied before it is first replaced (an existing copy is kept). */
export const LEGACY_BACKUP_SUFFIX = '.wsl.bak'

/** Said (and logged) when settings.json was saved by a newer version of the app. */
export const NEWER_SETTINGS_TEXT =
  'The settings file was saved by a newer version of the app, so it is not changed. Its settings that this version understands are used for this session only; changes made now are not saved. Update the app to keep changes.'

const PATH_FIELDS = ['comfyDir', 'python', 'baseDir', 'modelsDir'] as const

/** A path that only makes sense inside WSL: `~...`, `/...`, or with a `/bin/` part (venv/bin/python). */
function isLinuxPath(v: unknown): boolean {
  return typeof v === 'string' && (v.startsWith('~') || v.startsWith('/') || v.includes('/bin/'))
}

/**
 * True for a settings file from the WSL days: no `settingsVersion: 2`, a `distro`, or a ComfyUI, Python, base or models
 * path that is a Linux path. Such a file is migrated (see migrateLegacySettings).
 */
export function isLegacySettings(raw: unknown): boolean {
  if (!isRecord(raw)) return false
  // A file of a newer app version is not from the WSL days: it must never be migrated (and so overwritten).
  if (isNewerSettings(raw)) return false
  if (raw.settingsVersion !== SETTINGS_VERSION) return true
  const o = isRecord(raw.ownServer) ? raw.ownServer : {}
  if (Object.prototype.hasOwnProperty.call(o, 'distro')) return true
  return PATH_FIELDS.some((k) => isLinuxPath(o[k]))
}

/** The file was saved by a newer version of the app (a `settingsVersion` above this one's). */
export function isNewerSettings(raw: unknown): boolean {
  return isRecord(raw) && typeof raw.settingsVersion === 'number' && Number.isFinite(raw.settingsVersion) && raw.settingsVersion > SETTINGS_VERSION
}

/** A path setting as stored: `~` expanded to the home folder and `/` turned into `\`, so it never reads as a Linux path. */
export function windowsPathSetting(v: string): string {
  if (!v) return v
  return expandHome(v.replace(/\//g, '\\'))
}

/**
 * The settings of a WSL-era file on Windows: theme, connection, first port, custom nodes, extra options, stop wait,
 * device and minimum free memory are kept; the ComfyUI folder, Python, base folder and models folder go back to the
 * defaults (C:\ai\ComfyUI, its venv, <userData>\comfy and the ComfyUI folder's models).
 */
export function migrateLegacySettings(raw: unknown, defaults: AppSettings = DEFAULT_SETTINGS): AppSettings {
  const r = isRecord(raw) ? raw : {}
  const o = isRecord(r.ownServer) ? r.ownServer : {}
  const kept = normalizeSettings(
    {
      ...r,
      settingsVersion: SETTINGS_VERSION,
      ownServer: {
        ...o,
        comfyDir: defaults.ownServer.comfyDir,
        python: defaults.ownServer.python,
        baseDir: defaults.ownServer.baseDir,
        modelsDir: ''
      }
    },
    defaults
  )
  return kept
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v)
}

function clampInt(v: unknown, min: number, max: number, fallback: number): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) return fallback
  return Math.min(max, Math.max(min, Math.round(v)))
}

function clampNum(v: unknown, min: number, max: number, fallback: number): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) return fallback
  return Math.min(max, Math.max(min, v))
}

function str(v: unknown, fallback: string): string {
  return typeof v === 'string' ? v : fallback
}

function validateDevice(v: unknown): ServerDevice {
  if (isRecord(v) && v.kind === 'gpu') {
    const idx = v.index
    if (typeof idx === 'number' && Number.isInteger(idx) && idx >= 0 && typeof v.name === 'string') {
      return { kind: 'gpu', index: idx, name: v.name }
    }
  }
  return { kind: 'cpu' }
}

function validateConnection(v: unknown): Connection {
  if (!isRecord(v)) return { mode: 'own', url: '' }
  return { mode: v.mode === 'url' ? 'url' : 'own', url: str(v.url, '') }
}

/**
 * Fills in defaults and clamps every field of an untrusted settings object. Path settings are stored the Windows way
 * (windowsPathSetting); an empty base folder becomes the default one. `distro` (WSL) is always ''.
 */
export function normalizeSettings(raw: unknown, defaults: AppSettings = DEFAULT_SETTINGS): AppSettings {
  const d = defaults
  const r = isRecord(raw) ? raw : {}
  const o = isRecord(r.ownServer) ? r.ownServer : {}
  const theme: Theme = r.theme === 'light' ? 'light' : 'dark'
  const path = (v: unknown, fallback: string): string => windowsPathSetting(str(v, fallback))
  const ownServer: OwnServerSettings = {
    distro: '',
    comfyDir: path(o.comfyDir, d.ownServer.comfyDir),
    python: path(o.python, d.ownServer.python),
    baseDir: path(o.baseDir, d.ownServer.baseDir).trim() || d.ownServer.baseDir,
    modelsDir: path(o.modelsDir, d.ownServer.modelsDir),
    portStart: clampInt(o.portStart, 1024, 65535, d.ownServer.portStart),
    device: validateDevice(o.device),
    loadCustomNodes: typeof o.loadCustomNodes === 'boolean' ? o.loadCustomNodes : d.ownServer.loadCustomNodes,
    extraArgs: str(o.extraArgs, d.ownServer.extraArgs),
    minFreeRamGiB: clampNum(o.minFreeRamGiB, 0, 1024, d.ownServer.minFreeRamGiB),
    stopTimeoutSec: clampInt(o.stopTimeoutSec, 1, 600, d.ownServer.stopTimeoutSec)
  }
  return { settingsVersion: SETTINGS_VERSION, theme, connection: validateConnection(r.connection), ownServer }
}

/** The defaults for an app whose data folder is `userData`: the base folder is `<userData>\comfy`. */
export function defaultSettingsFor(userData: string): AppSettings {
  const d = structuredClone(DEFAULT_SETTINGS)
  d.ownServer.baseDir = win32.join(userData, 'comfy')
  return d
}

/** What settings.json holds: everything but the WSL-only `distro`. */
function fileForm(s: AppSettings): unknown {
  const { distro: _distro, ...ownServer } = s.ownServer
  return { ...s, ownServer }
}

/** JSON settings file with validation, atomic writes, serialised updates and the migration of WSL-era files. */
export class SettingsStore {
  private readonly defaults: AppSettings
  private current: AppSettings
  private queue: Promise<unknown> = Promise.resolve()
  /** The file could not be read (not just missing): defaults are in memory only and the file is never overwritten. */
  private readFailed = false
  /** Set when the loaded file was from the WSL days (and was migrated). */
  private migratedFrom: string | null = null
  /** Set when the loaded file was saved by a newer app version: it is used in memory only and never written. */
  private newerNotice: string | null = null

  /** `userData`: the app's data folder (default: the settings file's folder); the default base folder is in it. */
  constructor(
    private readonly file: string,
    opts: { userData?: string } = {}
  ) {
    this.defaults = defaultSettingsFor(opts.userData ?? dirname(file))
    this.current = this.cloneDefaults()
  }

  private cloneDefaults(): AppSettings {
    return structuredClone(this.defaults)
  }

  /** The backup of a migrated WSL-era settings file, or null when the loaded file needed no migration. */
  migratedBackup(): string | null {
    return this.migratedFrom
  }

  /** Why settings.json is not written (it was saved by a newer version of the app), or null. */
  newerVersionNotice(): string | null {
    return this.newerNotice
  }

  /** Runs a job after every earlier job has finished, whether or not they failed. */
  private enqueue<T>(job: () => Promise<T>): Promise<T> {
    const result = this.queue.then(job, job)
    this.queue = result.catch(() => undefined)
    return result
  }

  load(): Promise<AppSettings> {
    return this.enqueue(() => this.loadNow())
  }

  private async loadNow(): Promise<AppSettings> {
    let text: string | null = null
    // readFailed stays set for the rest of the session once a read failed, even if a later load finds no file.
    try {
      text = await fs.readFile(this.file, 'utf8')
    } catch (e) {
      text = null
      // Only a missing file means "no settings yet". Any other error (locked, no access) keeps the file untouched.
      if ((e as NodeJS.ErrnoException).code !== 'ENOENT') this.readFailed = true
    }
    if (text === null) {
      this.current = this.cloneDefaults()
      return this.get()
    }
    let raw: unknown
    try {
      raw = JSON.parse(text.replace(/^﻿/, ''))
    } catch {
      try {
        await fs.copyFile(this.file, this.file + '.bak')
      } catch {
        // keep going with defaults
      }
      this.current = this.cloneDefaults()
      return this.get()
    }
    if (isNewerSettings(raw)) {
      // Like the queue file of a newer version: left exactly as it is. What this version understands is read (so the
      // app still works with the user's folders); changes last for this session only, as after an unreadable file.
      this.current = normalizeSettings(raw, this.defaults)
      this.readFailed = true
      this.newerNotice = NEWER_SETTINGS_TEXT
      return this.get()
    }
    if (!isLegacySettings(raw)) {
      this.current = normalizeSettings(raw, this.defaults)
      return this.get()
    }
    // A file from the WSL days: kept as settings.json.wsl.bak (an earlier copy is never replaced), then replaced by the
    // migrated settings. When no copy can be made, the file is not replaced either (the migration lasts this session).
    this.current = migrateLegacySettings(raw, this.defaults)
    const backup = this.file + LEGACY_BACKUP_SUFFIX
    try {
      await fs.copyFile(this.file, backup, fsConstants.COPYFILE_EXCL)
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code !== 'EEXIST') {
        this.readFailed = true
        return this.get()
      }
    }
    this.migratedFrom = backup
    if (!this.readFailed) await this.write(this.current).catch(() => undefined)
    return this.get()
  }

  get(): AppSettings {
    return structuredClone(this.current)
  }

  set(patch: Partial<AppSettings>): Promise<AppSettings> {
    return this.enqueue(async () => {
      const prev = this.current
      const merged: Record<string, unknown> = { ...prev, ...patch }
      if (patch.ownServer !== undefined) merged.ownServer = { ...prev.ownServer, ...patch.ownServer }
      // Readers see the new settings at once; a failed write puts the old ones back.
      this.current = normalizeSettings(merged, this.defaults)
      // The app stays usable; changes last for this session only, so a real settings file is not replaced by defaults.
      if (this.readFailed) return this.get()
      try {
        await this.write(this.current)
      } catch (e) {
        this.current = prev
        throw e
      }
      return this.get()
    })
  }

  private async write(s: AppSettings): Promise<void> {
    await fs.mkdir(dirname(this.file), { recursive: true })
    const tmp = `${this.file}.${process.pid}.tmp`
    try {
      await fs.writeFile(tmp, JSON.stringify(fileForm(s), null, 2) + '\n', 'utf8')
      // A reader (a virus scanner, the launcher) holding settings.json for a moment must not make the write fail.
      await renameWithRetry(tmp, this.file)
    } catch (e) {
      await fs.rm(tmp, { force: true }).catch(() => undefined)
      throw e
    }
  }
}
