// Back up and restore settings: the pure checks. What a value must look like before it may travel, what looks like a key,
// how an address and a folder are read, how two values are compared and how a value is shown. Nothing here touches the
// disk, and nothing here is for one direction only: saving and restoring use the same functions.
import type { CollectionSpec, FieldKind, FieldSpec, StoreSpec } from './settingsBackup'

/** A value that can be in a backup. */
export type Plain = string | number | boolean | null | Plain[]

// ---------- Field paths as text ----------

/** ['a/b', 'c'] -> "a~1b/c" (each part escaped as in JSON Pointer, no leading slash); [] -> "". */
export function joinPath(parts: readonly string[]): string {
  return parts.map((p) => p.replace(/~/g, '~0').replace(/\//g, '~1')).join('/')
}

/** The inverse of joinPath; null for a text that joinPath never makes. */
export function splitPath(text: string): string[] | null {
  if (text === '') return []
  const parts = text.split('/')
  if (parts.some((p) => p === '' || /~(?![01])/.test(p))) return null
  return parts.map((p) => p.replace(/~1/g, '/').replace(/~0/g, '~'))
}

export function samePath(a: readonly string[], b: readonly string[]): boolean {
  return a.length === b.length && a.every((p, n) => p === b[n])
}

/** Names that reach into JavaScript's own objects. They are never a setting. */
export function isUnsafeName(name: string): boolean {
  return name === '__proto__' || name === 'constructor' || name === 'prototype'
}

// ---------- Text ----------

// Control characters of both ranges, the two Unicode line separators (some programs end a line there) and half surrogates
// (they can't be written as UTF-8 without becoming another character).
const CONTROL = /[\u0000-\u001f\u007f-\u009f\u2028\u2029]|\p{Surrogate}/u
const CONTROL_BUT_LINES = /[\u0000-\u0009\u000b\u000c\u000e-\u001f\u007f-\u009f\u2028\u2029]|\p{Surrogate}/u

export function hasControl(text: string, lines = false): boolean {
  return (lines ? CONTROL_BUT_LINES : CONTROL).test(text)
}

// ---------- What looks like a key ----------

/** The keys that are known by how they begin: the form says where one is, so a report can hide just that word. */
export const TOKEN_FORMS: readonly RegExp[] = [
  // Hugging Face: short bodies only with a digit or a capital in them, so that "hf_transformers" stays a name.
  /(?<![A-Za-z0-9])hf_(?:[A-Za-z0-9]{20,}|(?=[A-Za-z0-9]*[A-Z0-9])[A-Za-z0-9]{10,})/,
  /(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{16,}/,
  /(?<![A-Za-z0-9])(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{10,}/,
  /(?<![A-Za-z0-9])github_pat_[A-Za-z0-9_]{10,}/,
  /(?<![A-Za-z0-9])AIza[A-Za-z0-9_-]{16,}/,
  /(?<![A-Za-z0-9])(?:AKIA|ASIA)[A-Z0-9]{12,}/,
  /(?<![A-Za-z0-9])xox[a-z]-[A-Za-z0-9-]{8,}/,
  /(?<![A-Za-z0-9])glpat-[A-Za-z0-9_-]{10,}/,
  /(?<![A-Za-z0-9])r8_[A-Za-z0-9]{16,}/,
  /(?<![A-Za-z0-9])(?:npm_|gsk_|pypi-)[A-Za-z0-9_-]{20,}/,
  /(?<![A-Za-z0-9])eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{4,}/
]

const KEY_FORMS: readonly RegExp[] = [
  ...TOKEN_FORMS,
  /PRIVATE KEY/,
  /AGE-SECRET-KEY-/,
  // "Bearer" is also a word in a prompt, so what follows must look made up.
  /\bbearer\s+(?:[A-Za-z0-9._~+/=-]{16,}|(?=[A-Za-z0-9._~+/=-]*\d)[A-Za-z0-9._~+/=-]{8,})/i,
  // Addresses that are a login by themselves.
  /hooks\.slack\.com\/|discord(?:app)?\.com\/api\/webhooks\/|api\.telegram\.org\/bot/i,
  // "api_key=abc123xyz"
  /(?:api[_-]?key|access[_-]?key|token|secret|password|passwd)["']?\s*[=:]\s*["']?(?=\S*\d)\S{8,}/i,
  // user:pass@host, with or without http:// before it
  /:\/\/[^\s/?#@]+@/,
  /(?:^|\s)[^\s:@/\\]+:[^\s@/\\]+@[A-Za-z0-9[]/
]

const B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'

/** The plain text inside a base64 word; null when it is not one. (No Buffer or atob: this file is also for the window.) */
function fromBase64(word: string): string | null {
  const body = word.replace(/=+$/, '')
  let bits = 0
  let held = 0
  let out = ''
  for (const c of body) {
    const v = B64.indexOf(c)
    if (v < 0) return null
    bits = ((bits << 6) | v) & 0xffff
    held += 6
    if (held >= 8) {
      held -= 8
      out += String.fromCharCode((bits >> held) & 0xff)
    }
  }
  return out
}

/** "Basic dXNlcjpwYXNz": a login. "Basic lighting" is not, so the word is opened and must hold a "user:password". */
function hasBasicLogin(text: string): boolean {
  for (const m of text.matchAll(/\bbasic\s+([A-Za-z0-9+/]{6,}={0,2})/gi)) {
    const inner = fromBase64(m[1])
    if (inner && /^[\x20-\x7e]+$/.test(inner) && inner.includes(':')) return true
    if (m[1].length >= 16 && /\d/.test(m[1])) return true
  }
  return false
}

/** How many pieces a word falls into: "RealisticVision60" is Realistic|Vision|60, a random one changes every second letter. */
function pieces(word: string): number {
  return word.match(/[A-Z]?[a-z]+|[A-Z]+|[0-9]+/g)?.length ?? 1
}

/**
 * 32 or more characters without any sense in them. Model ids and file names are long too, but made of words: their pieces
 * are long, and "-" or "_" comes every few letters.
 */
function looksRandom(given: string): boolean {
  const word = given.replace(/=+$/, '')
  const bare = word.replace(/[^A-Za-z0-9]/g, '')
  if (word.length < 32 || bare.length < 26 || !/[A-Za-z]/.test(bare)) return false
  if (word.length - bare.length > word.length / 8) return false
  const digits = bare.replace(/\D/g, '').length
  // Nothing but hex digits: no word has that form at this length.
  if (digits && /^[0-9a-f]+$/i.test(bare)) return true
  const length = bare.length / pieces(bare)
  // All capitals (or all small letters) and digits: the pieces are longer by nature, so a few digits decide.
  if (digits >= 2 && !(/[a-z]/.test(bare) && /[A-Z]/.test(bare)) && length < 6) return true
  return length < (digits ? 3.05 : 2.6)
}

/** A text (or a name) that looks like a key, a login or a webhook. Such a value never travels, in either direction. */
export function looksLikeKey(text: string): boolean {
  if (KEY_FORMS.some((f) => f.test(text)) || hasBasicLogin(text)) return true
  // The Hugging Face cache names its folders by commit: that is a file's place, not a key.
  const rest = text.replace(/(snapshots|blobs)[\\/][0-9a-f]{40,64}(?![0-9a-z])/gi, '$1')
  return (rest.match(/[A-Za-z0-9]{32,}/g) ?? []).some(looksRandom) || (rest.match(/[A-Za-z0-9_+/=-]{32,}/g) ?? []).some(looksRandom)
}

// ---------- Addresses ----------

export interface CheckedUrl {
  /** As the launcher reads it: this is what is written, not how the backup spelled it. */
  text: string
  /** It is an address of this PC. */
  loopback: boolean
}

/** An http(s) address without a login, a query or a fragment; null for anything else. */
export function checkUrl(raw: string): CheckedUrl | null {
  // Looked at before parsing: the parser silently drops tabs and line breaks.
  if (hasControl(raw) || raw.length > 2000) return null
  const input = raw.trim()
  let url: URL
  try {
    url = new URL(input)
  } catch {
    return null
  }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') return null
  if (url.username || url.password || url.search || url.hash || !url.hostname) return null
  // "http://x/?" and "http://@x" parse to nothing in those parts, but they are not plain addresses.
  if (/[?#@]/.test(input)) return null
  const bare = url.pathname === '/' && !/[\\/]$/.test(input)
  return {
    // Some apps compare addresses as text, so no slash is added where there was none.
    text: bare ? url.href.replace(/\/$/, '') : url.href,
    loopback: url.hostname === '127.0.0.1' || url.hostname === 'localhost' || url.hostname === '[::1]'
  }
}

// ---------- Folders and files ----------

const RESERVED = /^(con|prn|aux|nul|conin\$|conout\$|com[0-9\u00b9\u00b2\u00b3]|lpt[0-9\u00b9\u00b2\u00b3])$/i

/** A full path on a drive letter that Windows reads as it is written. No network, device or stream paths, no "..". */
export function isDrivePath(text: string): boolean {
  if (text.length > 1000 || hasControl(text) || !/^[A-Za-z]:[\\/]/.test(text)) return false
  const rest = text.slice(3)
  if (/[<>:"|?*]/.test(rest) || /^[\\/]/.test(rest)) return false
  return rest.split(/[\\/]+/).every((part, n, all) => {
    // A slash at the end.
    if (part === '') return n === all.length - 1
    // Windows drops dots and spaces at the end of a name: "NUL " is NUL, and ".. " is "..".
    if (/[. ]$/.test(part)) return false
    return !RESERVED.test(part.split('.')[0].trimEnd())
  })
}

/** "/home/..." inside WSL. Characters with a meaning to a shell are refused: such a path ends up in a command line. */
export function isWslPath(text: string): boolean {
  if (text.length > 1000 || hasControl(text) || !text.startsWith('/') || text.startsWith('//')) return false
  if (/[\\`$"';&|<>*?!]/.test(text)) return false
  return !text.split('/').some((part) => part === '..' || part === '.')
}

/** One text for every spelling of the same Windows path. */
export function pathId(text: string): string {
  const t = text.replace(/[\\/]+/g, '\\').toLowerCase()
  return t.length > 3 ? t.replace(/\\$/, '') : t
}

// ---------- A value ----------

export type Refusal =
  /** Not set: nothing to carry, nothing to report. */
  | 'empty'
  /** Another kind of value, or out of its range. */
  | 'form'
  | 'control'
  | 'key'
  | 'address'
  | 'path'

export type Checked = { ok: true; value: Plain; /** An address that is not this PC is in it. */ outside: boolean } | { ok: false; why: Refusal }

const no = (why: Refusal): Checked => ({ ok: false, why })
const yes = (value: Plain, outside = false): Checked => ({ ok: true, value, outside })

function checkKind(kind: FieldKind, value: unknown): Checked {
  switch (kind.t) {
    case 'bool':
      return typeof value === 'boolean' ? yes(value) : no('form')
    case 'int':
    case 'num': {
      if (typeof value !== 'number' || !Number.isFinite(value) || value < kind.min || value > kind.max) return no('form')
      if (kind.t === 'int' && !Number.isSafeInteger(value)) return no('form')
      // -0 is written "0".
      return yes(value === 0 ? 0 : value)
    }
    case 'enum':
      return (typeof value === 'string' || typeof value === 'number') && kind.values.includes(value) ? yes(value) : no('form')
    case 'list': {
      if (!Array.isArray(value) || value.length > kind.max) return no('form')
      const out: Plain[] = []
      let outside = false
      for (const v of value) {
        const c = checkKind(kind.of, v)
        // One bad entry leaves the whole list out: a list without it would mean something else.
        if (!c.ok) return c.why === 'empty' ? no('form') : c
        out.push(c.value)
        outside ||= c.outside
      }
      return yes(out, outside)
    }
  }
  if (typeof value !== 'string') return no('form')
  if (value === '') return no('empty')
  const lines = (kind.t === 'text' || kind.t === 'url') && kind.lines === true
  // A longer text (a prompt) may hold tabs; an address may not, since reading one drops them.
  if (hasControl(kind.t === 'text' && lines ? value.replaceAll('\t', ' ') : value, lines)) return no('control')
  switch (kind.t) {
    case 'text':
      if (value.length > kind.max) return no('form')
      if (kind.notLinux && (/^[~/]/.test(value) || value.includes('/bin/'))) return no('path')
      return looksLikeKey(value) ? no('key') : yes(value)
    case 'path':
      if (!isDrivePath(value)) return no('path')
      return looksLikeKey(value) ? no('key') : yes(value)
    case 'wslPath':
      if (!isWslPath(value)) return no('path')
      return looksLikeKey(value) ? no('key') : yes(value)
    case 'url': {
      const out: string[] = []
      let outside = false
      for (const line of kind.lines ? value.split(/\r\n|\r|\n/) : [value]) {
        if (kind.lines && !line.trim()) continue
        const url = checkUrl(line)
        if (!url) return no('address')
        out.push(url.text)
        outside ||= !url.loopback
      }
      const text = out.join('\n')
      if (!out.length || text.length > (kind.max ?? URL_LIST_MAX)) return no('address')
      return looksLikeKey(text) ? no('key') : yes(text, outside)
    }
  }
}

/** The one check of a field's value, for saving and for restoring. */
export function checkField(field: Pick<FieldSpec, 'kind' | 'emptyOk' | 'nullOk'>, value: unknown): Checked {
  if (value === null || value === undefined) return field.nullOk && value === null ? yes(null) : no('empty')
  if (value === '' && field.emptyOk) return yes('')
  return checkKind(field.kind, value)
}

/** A map's key: checked like any text. */
export function checkKey(coll: Pick<CollectionSpec, 'keyMax'>, key: unknown): key is string {
  return typeof key === 'string' && key !== '' && key.length <= (coll.keyMax ?? 200) && !isUnsafeName(key) && !hasControl(key) && !looksLikeKey(key)
}

// ---------- Comparing ----------

/** Whether two values mean the same to the app: "D:/A" and "d:\a" are one folder, "http://x" and "http://x/" one address. */
export function sameValue(kind: FieldKind, a: Plain, b: Plain): boolean {
  if (Array.isArray(a) || Array.isArray(b)) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false
    const of = kind.t === 'list' ? kind.of : kind
    return a.every((v, n) => sameValue(of, v, b[n]))
  }
  if (a === b) return true
  if (typeof a !== 'string' || typeof b !== 'string' || a === '' || b === '') return false
  return (kind.t === 'path' || kind.t === 'url') && matchPart(kind, a) === matchPart(kind, b)
}

/** The text that says which entry this is: two entries with the same one are the same entry. */
export function matchPart(kind: FieldKind, value: Plain): string {
  if (typeof value !== 'string') return JSON.stringify(value)
  if (kind.t === 'path') return `"${pathId(value)}`
  // The address was parsed, so its host is in small letters already.
  if (kind.t === 'url') return `"${value.replace(/\/$/, '')}`
  return `"${value}`
}

/** Every text inside a value. */
export function textsIn(value: unknown): string[] {
  if (typeof value === 'string') return [value]
  return Array.isArray(value) ? value.flatMap(textsIn) : []
}

// ---------- Secret fields ----------

function covers(secret: readonly string[], path: readonly string[]): boolean {
  // Either may be the longer one: a secret inside the field, or the field inside a secret.
  const n = Math.min(secret.length, path.length)
  for (let i = 0; i < n; i++) if (secret[i] !== '*' && path[i] !== '*' && secret[i] !== path[i]) return false
  return n > 0
}

/** A field the table names as a secret never travels, also when it is in the list of fields by mistake. */
export function isSecretPath(store: Pick<StoreSpec, 'secrets'>, path: readonly string[]): boolean {
  return store.secrets.some((s) => covers(s, path))
}

// ---------- Showing ----------

// More than any text or address list of the table: what the owner ticks is never shown in part.
const SHOWN_MAX = 25_000
/** All lines of an address list together. */
const URL_LIST_MAX = 8000

/** A name from a file, for one line of text: no line breaks, nothing that turns the writing direction, cut when long. */
export function shownName(text: string, max = 60): string {
  // The key check's time grows with the square of the length, and the text comes from a file: only a beginning is read,
  // far longer than what is shown.
  const head = text.slice(0, Math.max(2000, max * 4))
  const t = head
    .replace(/[\u0000-\u001f\u007f-\u009f\u200b-\u200f\u2028-\u202e\u2060-\u2069\ufeff]|\p{Surrogate}/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim()
  // The whole text too: "Bearer ..." is only a key with its first word.
  if (looksLikeKey(t) || t.split(' ').some((word) => looksLikeKey(word))) return '(hidden: it looks like a key)'
  return t.length > max || head.length < text.length ? `${t.slice(0, max - 3)}...` : t
}

/** Hides a login, a query and a fragment of an address inside a text. */
export function maskLogin(text: string): string {
  return text.replace(/(\b[a-z][a-z0-9+.-]*:[\\/]{2})[^\s\\/?#]*@/gi, '$1***@').replace(/(\bhttps?:[\\/]{2}[^\s?#]*)[?#]\S*/gi, '$1?***')
}

/**
 * A value as the restore page shows it. A value that could be a key is never shown, also when it is the live one
 * (`secrets`: the current values of the app's secret fields).
 */
export function shownValue(value: unknown, secrets: readonly string[] = []): string {
  if (value === undefined) return '(not set)'
  if (value === null) return '(none)'
  if (typeof value === 'boolean') return value ? 'On' : 'Off'
  if (typeof value === 'number') return String(value)
  if (Array.isArray(value)) return value.length ? value.map((v) => shownValue(v, secrets)).join(', ') : '(empty)'
  if (typeof value !== 'string') return '(another kind of value)'
  if (value.trim() === '') return '(empty)'
  const masked = maskLogin(value)
  if (looksLikeKey(masked.replaceAll('***@', '')) || secrets.some((s) => masked.includes(s))) return '(hidden: it looks like a key)'
  // Characters that turn the writing direction could make an address read as another one.
  const clean = masked.replace(/[\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff]/g, '')
  return clean.length > SHOWN_MAX ? `${clean.slice(0, SHOWN_MAX)}... (${clean.length - SHOWN_MAX} more characters)` : clean
}
