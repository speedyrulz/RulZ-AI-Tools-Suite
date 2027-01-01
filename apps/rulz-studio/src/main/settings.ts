// Studio's settings file: <userData>/settings.json. Read once at start, written atomically at every change.
import { randomUUID } from 'node:crypto'
import { existsSync, readFileSync, renameSync } from 'node:fs'
import { DEFAULT_HOW, type ClipUpscaleSettings } from '@shared/clipUpscale'
import type { NotificationSettings } from '@shared/notifications'
import { PHONE_DEFAULT_PORT } from '@shared/phone'
import { DEFAULT_PROMPT_HELPER_URL, type StudioSettings } from '@shared/types'
import { writeAtomicSync } from './atomicFile'
import { isRecord, normalizeHelperUrl, parseGpu, parseJobSettings } from './validate'

export const DEFAULT_RAM_MARGIN_GIB = 12

export interface SettingsDeps {
  /** <Pictures>\RulZ Studio */
  defaultLibraryDir: string
  newClientId?: () => string
  now?: () => number
}

function clamp(v: unknown, min: number, max: number, fallback: number): number {
  return typeof v === 'number' && Number.isFinite(v) ? Math.min(max, Math.max(min, v)) : fallback
}

function manualList(v: unknown): StudioSettings['manualServers'] {
  if (!Array.isArray(v)) return []
  const out: StudioSettings['manualServers'] = []
  for (const raw of v) {
    if (!isRecord(raw) || typeof raw.url !== 'string' || !raw.url) continue
    const s: StudioSettings['manualServers'][number] = {
      name: typeof raw.name === 'string' && raw.name.trim() ? raw.name.trim().slice(0, 80) : raw.url,
      url: raw.url
    }
    if (typeof raw.wslComfyRoot === 'string' && raw.wslComfyRoot) s.wslComfyRoot = raw.wslComfyRoot
    if (typeof raw.wslDistro === 'string' && raw.wslDistro) s.wslDistro = raw.wslDistro
    if (!out.some((o) => o.url === s.url)) out.push(s)
  }
  return out
}

/** The ComfyUI folders by server id: text to text, nothing else (the folder itself is checked when it is set). */
function comfyFoldersOf(v: unknown): Record<string, string> {
  const out: Record<string, string> = {}
  if (!isRecord(v)) return out
  for (const [id, folder] of Object.entries(v).slice(0, 200)) {
    if (id && id.length <= 400 && typeof folder === 'string' && folder.trim() && folder.length <= 1000) out[id] = folder
  }
  return out
}

function lastOf(v: unknown): StudioSettings['last'] {
  if (!isRecord(v)) return undefined
  try {
    const seedMode = v.seedMode
    if (seedMode !== 'random' && seedMode !== 'fixed' && seedMode !== 'increment') return undefined
    const count = typeof v.count === 'number' && Number.isInteger(v.count) && v.count >= 1 && v.count <= 64 ? v.count : 1
    return {
      recipeId: String(v.recipeId),
      settings: parseJobSettings(v.settings),
      count,
      seedMode,
      gpu: parseGpu(v.gpu)
    }
  } catch {
    return undefined // a damaged "last used" is simply forgotten
  }
}

/** The prompt helper's address and model; an address that is not a plain http(s) one goes back to the default. */
function helperOf(v: unknown): StudioSettings['promptHelper'] {
  const r = isRecord(v) ? v : {}
  return {
    url: normalizeHelperUrl(r.url) ?? DEFAULT_PROMPT_HELPER_URL,
    model: typeof r.model === 'string' ? r.model.trim().slice(0, 300) : ''
  }
}

/** Fills defaults and clamps every field of an untrusted settings object. */
export function normalizeSettings(raw: unknown, deps: SettingsDeps): StudioSettings {
  const r = isRecord(raw) ? raw : {}
  const out: StudioSettings = {
    theme: r.theme === 'light' ? 'light' : 'dark',
    libraryDir: typeof r.libraryDir === 'string' && r.libraryDir.trim() ? r.libraryDir : deps.defaultLibraryDir,
    clientId: typeof r.clientId === 'string' && r.clientId.length >= 8 ? r.clientId : (deps.newClientId ?? randomUUID)(),
    manualServers: manualList(r.manualServers),
    disabledServerIds: Array.isArray(r.disabledServerIds)
      ? r.disabledServerIds.filter((x): x is string => typeof x === 'string').slice(0, 200)
      : [],
    ramMarginGiB: clamp(r.ramMarginGiB, 0, 512, DEFAULT_RAM_MARGIN_GIB),
    defaultGpu: 'both',
    promptHelper: helperOf(r.promptHelper)
  }
  const folders = comfyFoldersOf(r.comfyFolders)
  if (Object.keys(folders).length > 0) out.comfyFolders = folders
  try {
    out.defaultGpu = parseGpu(r.defaultGpu ?? 'both')
  } catch {
    /* keep 'both' */
  }
  const last = lastOf(r.last)
  if (last) out.last = last
  return out
}

export interface SettingsStore {
  /** True when no settings file existed at load (the first start). */
  readonly firstStart: boolean
  get(): StudioSettings
  set(patch: Partial<StudioSettings>): StudioSettings
}

/** Phone access (see src/main/phone): kept in the same file, but never part of StudioSettings, so settings.get (and
 *  every other answer that carries the settings) can never hand the pairing code to the window. */
export interface PhoneAccessSettings {
  phoneEnabled: boolean
  /** 1024..65535, default PHONE_DEFAULT_PORT. */
  phonePort: number
  /** 32 random bytes, base64url; '' until phone access is first turned on. */
  phoneToken: string
  /** The one-time "keeps running in the tray" note was shown. */
  trayNoteShown: boolean
}

export function normalizePhoneSettings(raw: unknown): PhoneAccessSettings {
  const r = isRecord(raw) ? raw : {}
  const port = r.phonePort
  return {
    phoneEnabled: r.phoneEnabled === true,
    phonePort: typeof port === 'number' && Number.isInteger(port) && port >= 1024 && port <= 65535 ? port : PHONE_DEFAULT_PORT,
    phoneToken: typeof r.phoneToken === 'string' && /^[A-Za-z0-9_-]{16,200}$/.test(r.phoneToken) ? r.phoneToken : '',
    trayNoteShown: r.trayNoteShown === true
  }
}

export interface PhoneAccessSettingsStore {
  phone(): PhoneAccessSettings
  setPhone(patch: Partial<PhoneAccessSettings>): PhoneAccessSettings
}

/** Windows notifications (see src/main/rental/notify): in the same file and, like phone access, not part of StudioSettings.
 *  In the file it is `rentalNotifications`; on unless it was switched off. */
export function normalizeNotificationSettings(raw: unknown): NotificationSettings {
  return { rental: !isRecord(raw) || raw.rentalNotifications !== false }
}

export interface NotificationSettingsStore {
  notifications(): NotificationSettings
  setNotifications(settings: NotificationSettings): NotificationSettings
}

/** How finished clips are upscaled (src/main/clipUpscale): in the same file and not part of StudioSettings either. */
export function normalizeClipUpscaleSettings(raw: unknown): ClipUpscaleSettings {
  const c = isRecord(raw) && isRecord(raw.clipUpscale) ? raw.clipUpscale : {}
  return {
    size: c.size === 'fullhd' || c.size === '2k' ? c.size : DEFAULT_HOW.size,
    speed: c.speed === 'fast' || c.speed === 'full' ? c.speed : DEFAULT_HOW.speed,
    auto: c.auto === true
  }
}

export interface ClipUpscaleSettingsStore {
  clipUpscale(): ClipUpscaleSettings
  setClipUpscale(settings: ClipUpscaleSettings): ClipUpscaleSettings
}

export function loadSettings(file: string, deps: SettingsDeps): SettingsStore & PhoneAccessSettingsStore & NotificationSettingsStore & ClipUpscaleSettingsStore {
  const now = deps.now ?? Date.now
  let raw: unknown
  let firstStart = false
  if (!existsSync(file)) firstStart = true
  else {
    try {
      raw = JSON.parse(readFileSync(file, 'utf8'))
    } catch {
      // Keep the unreadable file for the user, then start with defaults.
      try {
        renameSync(file, `${file}.bad-${now()}`)
      } catch {
        /* nothing more to do */
      }
    }
  }
  let current = normalizeSettings(raw, deps)
  let phone = normalizePhoneSettings(raw)
  let notes = normalizeNotificationSettings(raw)
  let clips = normalizeClipUpscaleSettings(raw)
  const write = (s: StudioSettings, p: PhoneAccessSettings = phone, n: NotificationSettings = notes, c: ClipUpscaleSettings = clips): void =>
    writeAtomicSync(file, `${JSON.stringify({ ...s, ...p, rentalNotifications: n.rental, clipUpscale: c }, null, 2)}\n`)
  // The client id is made once and kept: write it (and everything else) right away.
  if (firstStart || !isRecord(raw) || raw.clientId !== current.clientId) {
    try {
      write(current)
    } catch {
      /* read-only profile: carry on in memory */
    }
  }
  return {
    firstStart,
    get: () => structuredClone(current),
    set(patch) {
      const next = normalizeSettings({ ...current, ...patch, clientId: current.clientId }, deps)
      write(next) // memory changes only after the file is safely in place
      current = next
      return structuredClone(current)
    },
    phone: () => ({ ...phone }),
    setPhone(patch) {
      const next = normalizePhoneSettings({ ...phone, ...patch })
      write(current, next)
      phone = next
      return { ...phone }
    },
    notifications: () => ({ ...notes }),
    setNotifications(settings) {
      const next = { rental: settings.rental === true }
      write(current, phone, next)
      notes = next
      return { ...notes }
    },
    clipUpscale: () => ({ ...clips }),
    setClipUpscale(settings) {
      const next = normalizeClipUpscaleSettings({ clipUpscale: settings })
      write(current, phone, notes, next)
      clips = next
      return { ...clips }
    }
  }
}
