// What "Save to GitHub" never sends: the fixed list of files left out, and the check for secrets in what would be sent.
// Pure functions, no files or processes.
import { StringDecoder } from 'node:string_decoder'

/**
 * Always left out (written to the app's own git dir's info/exclude), and checked again after staging: a project's
 * .gitignore with `!.env` outranks info/exclude, and the model can write .gitignore.
 * `.github/workflows/` is left out because workflows would run on GitHub on push, on the owner's Actions minutes.
 * Databases (`*.db`, `*.sqlite`) are never saved: they often hold users' data and sign-ins.
 */
export const FIXED_EXCLUDES = [
  'node_modules/',
  '.env',
  '.env.*',
  '*.env',
  '.envrc',
  '.dev.vars',
  '*.pem',
  '*.key',
  '*.p12',
  '*.pfx',
  '*.jks',
  '*.keystore',
  '*.ppk',
  '*.p8',
  '*.kdbx',
  'id_rsa*',
  'id_ed25519*',
  'id_ecdsa*',
  '.npmrc',
  '.netrc',
  '.pypirc',
  '.yarnrc.yml',
  '.git-credentials',
  'credentials',
  'credentials.*',
  'service-account*.json',
  '.aws/',
  '.ssh/',
  '.gnupg/',
  '*.tfvars',
  '*.tfstate',
  '*.tfstate.*',
  '*.sqlite',
  '*.sqlite3',
  '*.db',
  '.venv/',
  'venv/',
  '__pycache__/',
  '.DS_Store',
  'Thumbs.db',
  '.github/workflows/'
]

const globToRegex = (glob: string): RegExp => new RegExp(`^${glob.replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '[^/]*').replace(/\?/g, '[^/]')}$`, 'i')

interface Rule {
  pattern: string
  /** Matches folder names only (a trailing slash). */
  dirOnly: boolean
  /** Matched from the project's top folder (a slash in the middle), not at any depth. */
  anchored: string[] | null
  name: RegExp | null
}

const RULES: Rule[] = FIXED_EXCLUDES.map((pattern) => {
  const dirOnly = pattern.endsWith('/')
  const body = dirOnly ? pattern.slice(0, -1) : pattern
  return body.includes('/')
    ? { pattern, dirOnly, anchored: body.split('/').map((s) => s.toLowerCase()), name: null }
    : { pattern, dirOnly, anchored: null, name: globToRegex(body) }
})

/**
 * A path's parts, each without trailing dots and spaces: Windows drops those, so `.env.` and `.env ` are `.env`.
 */
const segments = (path: string): string[] =>
  path
    .split('/')
    .map((p) => p.replace(/[. ]+$/, '') || p)
    .filter(Boolean)

/**
 * The fixed pattern a staged path (forward slashes, relative to the project) falls under, as git would read it, but
 * case-insensitively (Windows): `.ENV` and `ID_RSA` count. Null when none does.
 */
export function fixedExcludeOf(path: string): string | null {
  const parts = segments(path)
  for (const rule of RULES) {
    if (rule.anchored) {
      const a = rule.anchored
      // Folder pattern: the path must go into it (so it has more parts than the pattern).
      if (parts.length > a.length - (rule.dirOnly ? 0 : 1) && a.every((seg, i) => parts[i]?.toLowerCase() === seg)) return rule.pattern
      continue
    }
    // Every folder on the way, and the file name itself unless the pattern is for folders only.
    const names = rule.dirOnly ? parts.slice(0, -1) : parts
    if (names.some((n) => rule.name!.test(n))) return rule.pattern
  }
  return null
}

/** A path the owner left out (`Leave this file out`), or a file inside a folder they left out; case-insensitive. */
export const leftOutBy = (path: string, leftOut: readonly string[]): string | null => leftOutMatcher(leftOut)(path)

/** leftOutBy for many paths: the list is read once. Of several entries that match, the first in the list is the answer. */
export function leftOutMatcher(leftOut: readonly string[]): (path: string) => string | null {
  const plain = (path: string): string => segments(path).join('/').toLowerCase()
  const at = new Map<string, number>()
  leftOut.forEach((entry, i) => {
    const e = plain(entry)
    if (e && !at.has(e)) at.set(e, i)
  })
  return (path) => {
    if (!at.size) return null
    const p = plain(path)
    let first = at.get(p) ?? Infinity
    for (let i = p.indexOf('/'); i >= 0; i = p.indexOf('/', i + 1)) first = Math.min(first, at.get(p.slice(0, i)) ?? Infinity)
    return first === Infinity ? null : leftOut[first]
  }
}

/** An info/exclude line that matches exactly this path from the project's top folder. */
export const excludeLine = (path: string): string => `/${path.replace(/^\/+/, '').replace(/([*?[\]!#\\ ])/g, '\\$1')}`

// ---------- secrets in file contents ----------

export interface SecretHit {
  /** The file (relative path), or '' for the commit message. */
  file: string
  /** The line, or 0 inside a binary file (where lines mean nothing). */
  line: number
  kind: string
  /** The first 4 characters, then "…". */
  masked: string
  /** Where on its line it starts (counted in characters). */
  column?: number
}

/** A known placeholder (`your_api_key_here`, `changeme`, `xxxx`, `<token>`), or a value of one or two repeated characters. */
function isPlaceholder(value: string): boolean {
  const v = value.toLowerCase()
  if (new Set(v.replace(/[-_]/g, '')).size <= 4) return true
  return /(your|my)[-_]?(api|secret|access)?[-_]?(key|token|secret|password)|change[-_]?me|placeholder|example|dummy|sample|redacted|replace[-_]?(me|this|with)|insert[-_]|xxxx|\*\*\*\*|<[^>]*>|\.\.\.|…/.test(v)
}

/** Characters' Shannon entropy in bits per character. */
export function entropy(s: string): number {
  const counts = new Map<string, number>()
  for (const ch of s) counts.set(ch, (counts.get(ch) ?? 0) + 1)
  let h = 0
  for (const n of counts.values()) {
    const p = n / s.length
    h -= p * Math.log2(p)
  }
  return h
}

/** Exactly a reference to something else (`${API_KEY}`, `$API_KEY`, `{{ secret }}`, `%(key)s`), not a value. */
const isReference = (v: string): boolean => /^\$\{[^}]*\}$|^\$[A-Za-z_][A-Za-z0-9_]*$|^\{\{.*\}\}$|^%\([^)]*\)s?$/.test(v)

/**
 * The `password = …` rule: a long, spread-out value with letters and digits that is not a placeholder, a reference or
 * a lookup (process.env…). Short or plain passwords (`hunter2`) are not found: a known limit. Nor is the key Django writes
 * into every new project's settings.py (`django-insecure-…`): it would block the first save of each one.
 */
function looksRandom(value: string): boolean {
  if (value.length < 16 || isPlaceholder(value) || isReference(value) || value.startsWith('django-insecure-')) return false
  if (/process\.env|os\.environ|getenv|environ\[|^env\.|^config\.|^settings\./i.test(value)) return false
  return /[0-9]/.test(value) && /[A-Za-z]/.test(value) && entropy(value) >= 3.3
}

/** Reads as names put together (`keyPair2.privateKey`), not as random characters: its runs of letters are words. */
function readsAsNames(value: string): boolean {
  const words = value.match(/[A-Z]?[a-z]+|[A-Z]+/g) ?? []
  const letters = words.join('').length
  return letters >= words.length * 3 && value.replace(/[^0-9]/g, '').length * 4 <= letters
}

/** A place on the disk: `/home/me/app`, `../keys/a`, `C:\x`, `keys/server.pem`. (Base64 can start with a `/`, too.) */
const isFilePath = (v: string): boolean => /^(?:\.{1,2}[\\/]|~[\\/]|[A-Za-z]:[\\/]|\/[^+=/]+\/[^+=]*$)/.test(v) || /\.(?:pem|key|crt|cer|pub|p12|pfx|jks)$/i.test(v)
/** A web address without a sign-in in it. */
const isPlainUrl = (v: string): boolean => /^https?:\/\/[^@]*$/i.test(v)
/** `a.b.c`, `this.a?.b`, `Config::KEY2`, `$this->key`: code, or the name of a text. */
const isDottedName = (v: string): boolean => /^[A-Za-z_$][\w$]*(?:(?:\?\.|\.|::|->)[A-Za-z_$][\w$-]*)+[)\]}]*$/.test(v) && readsAsNames(v)
/** Laravel's rules for a form's field: `required|string|min:8`. */
const isFormRule = (v: string): boolean => /^[a-z_]+(?::[^|]*)?(?:\|[a-z_]+(?::[^|]*)?)+$/.test(v)

/**
 * looksRandom for the wider list of names and forms: many of those values are not the secret, but where it is or how it is
 * made. `bare`: a value without quotes in source code, so an expression.
 */
function looksSecret(value: string, name: string, bare: boolean): boolean {
  if (!looksRandom(value) || isFilePath(value) || isPlainUrl(value) || isDottedName(value) || isFormRule(value)) return false
  // A bcrypt hash can't be used as the password; new Laravel projects come with one.
  if (/^\$2[abxy]\$\d\d\$/.test(value)) return false
  // `pwd` is mostly the working folder.
  if (/^pwd/i.test(name) && /[\\/]/.test(value)) return false
  return !(bare && /^[\w$]+[)\]}]*$/.test(value) && readsAsNames(value))
}

/**
 * A password in a web address (`https://user:pass@host`): any of 3 characters or more, except a plain stand-in
 * (`password`, `pass`, `***`, `xxx`, `<…>`) or a reference (`${DB_PASS}`, `$DB_PASS`).
 */
const realUrlPassword = (v: string): boolean =>
  !isReference(v) && !/^(password|passwd|pass|pwd|secret|token)$/i.test(v) && !/^[*x.]+$/i.test(v) && !/^<.*>$/.test(v) && !/^\{\{.*\}\}$/.test(v)

interface Pattern {
  kind: string
  re: RegExp
  /** Used instead of `re` in source code (see CODE_FILE). */
  codeRe?: RegExp
  /** The part of the match that is the secret (a capture group), default the whole match. */
  group?: number
  /** `name`: the match from its start; `bare`: in source code, and not in quotes. */
  check?: (value: string, name: string, bare: boolean) => boolean
  /** Looked for inside every file's readable runs too (binary files, mixed files); the others are for text lines only. */
  token: boolean
}

// Left boundaries: a key never starts in the middle of a word (`task-list-…` is not `sk-…`).
const B = '(?<![A-Za-z0-9_-])'
const hasDigitAndLetter = (v: string): boolean => /[0-9]/.test(v) && /[A-Za-z]/.test(v)

/**
 * Files where a value without quotes is an expression, so `token = makeToken(32)` is no key. Not the kinds where an
 * unquoted value is the value itself (.env, YAML, INI, shell scripts, plain text): there everything is looked at.
 */
const CODE_FILE = /\.(?:[cm]?[jt]sx?|vue|svelte|astro|html?|pyw?|ipynb|ps[md]?1|cs|vb|java|kts?|scala|groovy|dart|swift|go|rs|rb|php|lua|c|cc|cpp|cxx|h|hh|hpp|m|mm|ex|exs|r|jl)$/i

/**
 * The start of a function call: `crypto.randomBytes(`, `list[0].take2<T>(`, PowerShell's `[Convert]::ToBase64String(`.
 * Not when a letter, digit or sign comes right after a closing bracket (`abc9(fK2m)vL4x`), nor when the text around it
 * ends inside or right after the brackets (`"…;Password=abc9(fK2mQ7vL4x;…"`, `"…?token=abc9(fK2m)"`): that is no code,
 * but a value inside a string or comment.
 */
const CALL = '(?:\\[[\\w.]+\\]::)?[A-Za-z_$][\\w$]*(?:(?:\\?\\.|\\.|::|->)[A-Za-z_$][\\w$]*|\\[\\w+\\])*(?:<[\\w.[\\]]+>)?\\((?![^\\s"\'`,;]{0,200}\\)(?:[\\w$#@%^~]|!?["\'])|[\\w$#@%^~!&*+./=-]{2,200}\\w(?:["\';]|$))'
const NAMED = '(?:password|passwd|secret|token|api[_-]?key|access[_-]?key)["\']?\\s*[:=]\\s*'
// More names, and more ways to give them a value (see looksSecret).
const MORE_NAMES = '(?:password|passwd|passphrase|(?:db|user|admin|root)[_-]?pass|(?<![a-z])pwd|secret(?:[_-]?key)?|token|(?:api|access|private|encryption|signing)[_-]?key)'
// A quote, also as it stands inside a JSON string (a notebook's lines): `\"`.
const QUOTE = '\\\\?["\']'
const MORE_NAMED = `${MORE_NAMES}(?:${QUOTE})?\\s*[:=]\\s*`
// Counted only when the value is in quotes: `key: string = "…"`, Go's `:=`, PHP's and Ruby's `=>`, `os.environ["KEY"] = "…"`.
const NAMED_QUOTED = `${MORE_NAMES}(?:${QUOTE}\\]?)?\\s*(?::\\s*string\\s*=|:=|=>|=)\\s*${QUOTE}`
// It ends before a `\"`: that backslash belongs to the quote.
const VALUE = '([^\\s"\'`,;]{15,}(?:[^\\s"\'`,;\\\\]|\\\\(?!["\'])))'

const PATTERNS: Pattern[] = [
  { kind: 'private key', re: /-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----/g, token: true },
  { kind: 'AWS access key', re: new RegExp(`${B}(?:AKIA|ASIA)[0-9A-Z]{16}(?![0-9A-Z])`, 'g'), token: true },
  { kind: 'GitHub token', re: new RegExp(`${B}(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36}(?![A-Za-z0-9])`, 'g'), token: true },
  { kind: 'GitHub token', re: new RegExp(`${B}github_pat_[A-Za-z0-9_]{50,}`, 'g'), token: true },
  { kind: 'Anthropic API key', re: new RegExp(`${B}sk-ant-[A-Za-z0-9_-]{20,}`, 'g'), token: true },
  { kind: 'OpenAI API key', re: new RegExp(`${B}sk-(?!ant-)(?:proj-)?[A-Za-z0-9_-]{20,}`, 'g'), check: hasDigitAndLetter, token: true },
  { kind: 'Slack token', re: new RegExp(`${B}xox[abprs]-[A-Za-z0-9-]{10,}`, 'g'), check: hasDigitAndLetter, token: true },
  // Whoever has the address of a webhook can post with it; its last part is the secret.
  { kind: 'Slack webhook', re: /hooks\.slack\.com\/services\/T[A-Za-z0-9]+\/B[A-Za-z0-9]+\/([A-Za-z0-9]{16,})/g, group: 1, token: true },
  { kind: 'Discord webhook', re: /discord(?:app)?\.com\/api\/(?:v\d+\/)?webhooks\/\d+\/([\w-]{60,})/g, group: 1, token: true },
  { kind: 'GitLab token', re: new RegExp(`${B}glpat-[A-Za-z0-9_-]{20,}`, 'g'), token: true },
  { kind: 'Google API key', re: new RegExp(`${B}AIza[0-9A-Za-z_-]{35}(?![0-9A-Za-z_-])`, 'g'), token: true },
  { kind: 'Stripe secret key', re: new RegExp(`${B}(?:sk|rk)_live_[0-9A-Za-z]{16,}`, 'g'), token: true },
  { kind: 'Hugging Face token', re: new RegExp(`${B}hf_[A-Za-z0-9]{30,}`, 'g'), check: hasDigitAndLetter, token: true },
  { kind: 'npm token', re: new RegExp(`${B}npm_[A-Za-z0-9]{36}(?![A-Za-z0-9])`, 'g'), token: true },
  { kind: 'SendGrid API key', re: new RegExp(`${B}SG\\.[A-Za-z0-9_-]{22}\\.[A-Za-z0-9_-]{43}(?![A-Za-z0-9_-])`, 'g'), token: true },
  { kind: 'Twilio API key', re: /(?<![A-Za-z0-9])SK[0-9a-fA-F]{32}(?![0-9a-fA-F])/g, check: hasDigitAndLetter, token: true },
  { kind: 'Azure storage key', re: /AccountKey=([A-Za-z0-9+/=]{40,})/g, group: 1, token: true },
  { kind: 'JSON web token', re: new RegExp(`${B}eyJ[A-Za-z0-9_-]{10,}\\.eyJ[A-Za-z0-9_-]{10,}\\.[A-Za-z0-9_-]{10,}`, 'g'), token: true },
  { kind: 'Google service account key', re: /"private_key_id"\s*:\s*"([0-9a-fA-F]{16,})"/g, group: 1, token: true },
  { kind: 'password in a web address', re: /(?<![A-Za-z0-9+.-])[a-z][a-z0-9+.-]*:\/\/[^:/\s@"'<>]+:([^@\s/"'<>]{3,})@/gi, group: 1, check: realUrlPassword, token: true },
  {
    kind: 'password or key',
    re: new RegExp(`${NAMED}["']?${VALUE}`, 'gi'),
    // The call is skipped by not matching at all, so a key given to it (`login({ password: "…" })`) is still looked at.
    codeRe: new RegExp(`${NAMED}(?:["']|(?!${CALL}))${VALUE}`, 'gi'),
    group: 1,
    check: looksRandom,
    token: false
  },
  {
    kind: 'password or key',
    re: new RegExp(`(?:${MORE_NAMED}(?:${QUOTE})?|${NAMED_QUOTED})${VALUE}`, 'gi'),
    codeRe: new RegExp(`(?:${MORE_NAMED}(?:${QUOTE}|(?!${CALL}))|${NAMED_QUOTED})${VALUE}`, 'gi'),
    group: 1,
    check: looksSecret,
    token: false
  }
]

const mask = (value: string): string => `${value.slice(0, 4)}…`

/**
 * A recognised key format is never skipped as a placeholder (a real token can contain "xxxx" or "example"); only one
 * whose body is a single repeated character (`ghp_xxxxxxxx…`) is plainly a stand-in.
 */
const plainStandIn = (value: string): boolean => new Set(value.replace(/^(?:[A-Za-z]+[-_]){1,3}/, '')).size <= 1

/** The places on one line already taken by a hit, kept sorted: an overlap check is a binary search. */
class Taken {
  private readonly starts: number[] = []
  private readonly ends: number[] = []

  /** Takes [a, b) unless it overlaps a place already taken. */
  take(a: number, b: number): boolean {
    let lo = 0
    let hi = this.starts.length
    while (lo < hi) {
      const mid = (lo + hi) >> 1
      if (this.starts[mid] < a) lo = mid + 1
      else hi = mid
    }
    if (lo > 0 && this.ends[lo - 1] > a) return false
    if (lo < this.starts.length && this.starts[lo] < b) return false
    this.starts.splice(lo, 0, a)
    this.ends.splice(lo, 0, b)
    return true
  }
}

/** At most this many secrets are listed per file; the rest are counted as "and more". */
export const MAX_HITS_PER_FILE = 50

export interface ScanTextOptions {
  /** Recognised key formats only (the readable runs of a file). */
  tokensOnly?: boolean
  /** The first line's number (a file read in chunks). */
  firstLine?: number
  /** Whether the file has a service account's `"private_key"` (a file read in chunks knows it from the whole file). */
  serviceAccount?: boolean
  /** Where the text starts on its first line (a long line read in pieces). */
  firstColumn?: number
  /** Stop after this many hits (default MAX_HITS_PER_FILE + 1, so the caller can tell there were more). */
  limit?: number
}

/** Secrets in one text: file:line, the kind, and the value masked. */
export function scanText(text: string, file: string, opts: ScanTextOptions = {}): SecretHit[] {
  const hits: SecretHit[] = []
  const limit = opts.limit ?? MAX_HITS_PER_FILE + 1
  const lines = text.split(/\r\n|\n|\r/)
  const patterns = opts.tokensOnly ? PATTERNS.filter((p) => p.token) : PATTERNS
  const code = CODE_FILE.test(file)
  // A service account key id counts where the same file has its private key.
  const serviceAccount = opts.serviceAccount ?? text.includes('"private_key"')
  // Whole lines, however long (a key in one-line JSON or a bundle counts): the patterns are linear.
  for (let i = 0; i < lines.length && hits.length < limit; i++) {
    const line = lines[i]
    const taken = new Taken()
    for (const p of patterns) {
      if (p.kind === 'Google service account key' && !serviceAccount) continue
      const re = (code && p.codeRe) || p.re
      re.lastIndex = 0
      for (const m of line.matchAll(re)) {
        const value = p.group ? m[p.group] : m[0]
        if (!value) continue
        const start = m.index + (p.group ? m[0].lastIndexOf(value) : 0)
        if (p.check && !p.check(value, m[0], code && !/["']/.test(line[start - 1] ?? ''))) continue
        if (p.token && p.kind !== 'private key' && plainStandIn(value)) continue
        // Each place counts once (an Anthropic key is not also an OpenAI one; a key in `token = …` not twice).
        if (!taken.take(start, start + value.length)) continue
        hits.push({ file, line: opts.tokensOnly ? 0 : (opts.firstLine ?? 1) + i, kind: p.kind, masked: p.kind === 'private key' ? '-----…' : mask(value), column: start + (i === 0 ? (opts.firstColumn ?? 0) : 0) })
        if (hits.length >= limit) return hits
      }
    }
  }
  return hits
}

// ---------- reading a file's bytes ----------

type Encoding = 'utf8' | 'utf16le' | 'utf16be'

const fatalUtf8 = new TextDecoder('utf-8', { fatal: true })

/** Valid UTF-8 from start to end (a broken sequence or a lone surrogate means it is not). */
function validUtf8(bytes: Buffer): boolean {
  try {
    fatalUtf8.decode(bytes)
    return true
  } catch {
    return false
  }
}

/** UTF-16 without a BOM: every other byte is zero across the WHOLE file (mostly-ASCII text), the other bytes never. */
function utf16Pattern(bytes: Buffer): 'utf16le' | 'utf16be' | null {
  if (bytes.length < 16 || bytes.length % 2 !== 0) return null
  let evenZero = 0
  let oddZero = 0
  for (let i = 0; i < bytes.length; i += 2) {
    if (bytes[i] === 0) evenZero++
    if (bytes[i + 1] === 0) oddZero++
  }
  const half = bytes.length / 2
  if (oddZero >= half * 0.9 && evenZero === 0) return 'utf16le'
  if (evenZero >= half * 0.9 && oddZero === 0) return 'utf16be'
  return null
}

/**
 * How a file's bytes are text, with the BOM's length; null for binary. UTF-8 only when the whole file is valid UTF-8
 * with no zero byte; UTF-16 only with a BOM or a zero-byte pattern that holds across the whole file.
 */
export function textEncoding(bytes: Buffer): { enc: Encoding; skip: number } | null {
  if (bytes.length >= 2 && bytes[0] === 0xff && bytes[1] === 0xfe) return { enc: 'utf16le', skip: 2 }
  if (bytes.length >= 2 && bytes[0] === 0xfe && bytes[1] === 0xff) return { enc: 'utf16be', skip: 2 }
  const bom = bytes.length >= 3 && bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf ? 3 : 0
  if (!bytes.includes(0) && validUtf8(bytes.subarray(bom))) return { enc: 'utf8', skip: bom }
  const u16 = utf16Pattern(bytes)
  return u16 ? { enc: u16, skip: 0 } : null
}

/** Binary formats that may be sent once their strings were checked: pictures, PDFs, archives, fonts, WebAssembly, sound and video. */
export function knownBinaryKind(b: Buffer): string | null {
  const at = (i: number, ...bytes: number[]): boolean => bytes.every((x, k) => b[i + k] === x)
  const ascii = (i: number, s: string): boolean => b.subarray(i, i + s.length).toString('latin1') === s
  if (at(0, 0x89, 0x50, 0x4e, 0x47)) return 'PNG'
  if (at(0, 0xff, 0xd8, 0xff)) return 'JPEG'
  if (ascii(0, 'GIF8')) return 'GIF'
  if (ascii(0, 'RIFF') && ascii(8, 'WEBP')) return 'WebP'
  if (ascii(0, 'RIFF') && ascii(8, 'WAVE')) return 'WAV'
  if (at(0, 0x00, 0x00, 0x01, 0x00)) return 'ICO'
  if (ascii(0, 'BM')) return 'BMP'
  if (ascii(0, '%PDF')) return 'PDF'
  if (at(0, 0x50, 0x4b, 0x03, 0x04) || at(0, 0x50, 0x4b, 0x05, 0x06)) return 'ZIP'
  if (ascii(0, 'wOFF') || ascii(0, 'wOF2')) return 'WOFF'
  if (at(0, 0x00, 0x01, 0x00, 0x00) || ascii(0, 'true') || ascii(0, 'OTTO')) return 'font'
  if (at(0, 0x00, 0x61, 0x73, 0x6d)) return 'WebAssembly'
  if (ascii(0, 'ID3') || (b[0] === 0xff && b.length > 1 && (b[1] & 0xe0) === 0xe0)) return 'MP3'
  if (ascii(4, 'ftyp')) return 'MP4'
  if (ascii(0, 'OggS')) return 'OGG'
  return null
}

const CHUNK = 4 * 1024 * 1024
const OVERLAP = 8 * 1024

export interface BlobScan {
  hits: SecretHit[]
  /** More secrets than MAX_HITS_PER_FILE were found (only the first ones are in `hits`). */
  more: boolean
  /** Null for text; for a binary file, its known format, or 'unknown' (which blocks the save). */
  binary: string | null
}

export const SCAN_TOO_LONG = 'Checking the files for passwords and keys took too long. The save stopped; nothing was sent.'

/** Lets the app's other work run between chunks; throws once the check has used up its time. */
async function breathe(deadline: number | undefined): Promise<void> {
  await new Promise<void>((r) => setImmediate(r))
  if (deadline !== undefined && Date.now() > deadline) throw new Error(SCAN_TOO_LONG)
}

/**
 * Looks through a whole file's bytes, a chunk at a time, yielding between chunks.
 * - Text (valid UTF-8, or UTF-16): every line with every pattern, with line numbers.
 * - Every file that is not UTF-8 through and through: its readable runs (ASCII, and UTF-16LE) of 8+ characters with the recognised key formats,
 *   so a key can't hide in a mixed file (an ASCII header, then UTF-16 text). In a UTF-8 file those runs are only pieces
 *   of the lines already checked with every pattern (it has no zero byte, so no UTF-16 either).
 */
export async function scanBlob(bytes: Buffer, file: string, deadline?: number): Promise<BlobScan> {
  const hits: SecretHit[] = []
  const seen = new Set<string>()
  const limit = MAX_HITS_PER_FILE
  let more = false
  // A key the line check named is not named again by the run check (same kind, same start).
  const named = new Set<string>()
  const add = (found: SecretHit[], key: (h: SecretHit) => string): void => {
    for (const h of found) {
      const k = key(h)
      if (seen.has(k) || (h.line === 0 && named.has(`${h.kind}|${h.masked}`))) continue
      seen.add(k)
      if (h.line > 0) named.add(`${h.kind}|${h.masked}`)
      if (hits.length >= limit) {
        more = true
        return
      }
      hits.push(h)
    }
  }
  const serviceAccount = bytes.includes('"private_key"') || bytes.includes(Buffer.from('"private_key"', 'utf16le'))
  const t = textEncoding(bytes)
  if (t) {
    const decoder = new StringDecoder(t.enc === 'utf8' ? 'utf8' : 'utf16le')
    let carry = ''
    let line = 1
    // Where `carry` starts on its line: a piece of a long line seen again (the overlap) gives the same places.
    let column = 0
    const scan = (text: string): void =>
      add(scanText(text, file, { firstLine: line, firstColumn: column, serviceAccount }), (h) => `${h.kind}|${h.line}|${h.column}`)
    for (let at = t.skip; at < bytes.length && !more; at += CHUNK) {
      let piece = bytes.subarray(at, Math.min(bytes.length, at + CHUNK))
      if (t.enc === 'utf16be') {
        piece = Buffer.from(piece.subarray(0, piece.length & ~1))
        piece.swap16()
      }
      const text = carry + decoder.write(piece)
      // Up to the last line end; the rest waits for the next chunk (a very long line keeps only an overlap).
      const cut = Math.max(text.lastIndexOf('\n'), text.lastIndexOf('\r'))
      if (cut < 0 && text.length <= 1024 * 1024) {
        carry = text
        continue
      }
      const done = cut < 0 ? text : text.slice(0, cut + 1)
      scan(done)
      if (cut < 0) {
        carry = text.slice(-OVERLAP)
        column += text.length - carry.length
      } else {
        column = 0
        line += (done.match(/\r\n|\n|\r/g) ?? []).length
        carry = text.slice(cut + 1)
      }
      await breathe(deadline)
    }
    if (!more) scan(carry + decoder.end())
    if (t.enc === 'utf8') {
      // A small file never got to the pause in the loop.
      await breathe(deadline)
      return { hits, more, binary: null }
    }
  }
  // The readable runs of any other file.
  for (let at = 0; at < bytes.length && !more; at += CHUNK) {
    const raw = bytes.subarray(Math.max(0, at - OVERLAP), Math.min(bytes.length, at + CHUNK)).toString('latin1')
    const runs = [...(raw.match(/[\x20-\x7e]{8,}/g) ?? []), ...(raw.match(/(?:[\x20-\x7e]\x00){8,}/g) ?? []).map((r) => r.replace(/\x00/g, ''))]
    add(scanText(runs.join('\n'), file, { tokensOnly: true, serviceAccount }), (h) => `${h.kind}|${h.masked}`)
    await breathe(deadline)
  }
  return { hits, more, binary: t ? null : (knownBinaryKind(bytes) ?? 'unknown') }
}
