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
export function leftOutBy(path: string, leftOut: readonly string[]): string | null {
  const p = segments(path).join('/').toLowerCase()
  for (const entry of leftOut) {
    const e = segments(entry).join('/').toLowerCase()
    if (!e) continue
    if (p === e || p.startsWith(`${e}/`)) return entry
  }
  return null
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
 * a lookup (process.env…). Short or plain passwords (`hunter2`) are not found: a known limit.
 */
function looksRandom(value: string): boolean {
  if (value.length < 16 || isPlaceholder(value) || isReference(value)) return false
  if (/process\.env|os\.environ|getenv|environ\[|^env\.|^config\.|^settings\./i.test(value)) return false
  return /[0-9]/.test(value) && /[A-Za-z]/.test(value) && entropy(value) >= 3.3
}

/** A password in a web address (`https://user:pass@host`): not empty, not a placeholder or a reference. */
const realUrlPassword = (v: string): boolean => !isPlaceholder(v) && !isReference(v) && !/^(password|passwd|pass|pwd|secret|token)$/i.test(v)

interface Pattern {
  kind: string
  re: RegExp
  /** The part of the match that is the secret (a capture group), default the whole match. */
  group?: number
  check?: (value: string) => boolean
  /** A pattern for a recognised key format (used inside binary files too); the others are only for text. */
  token: boolean
}

// Left boundaries: a key never starts in the middle of a word (`task-list-…` is not `sk-…`).
const B = '(?<![A-Za-z0-9_-])'
const hasDigitAndLetter = (v: string): boolean => /[0-9]/.test(v) && /[A-Za-z]/.test(v)

const PATTERNS: Pattern[] = [
  { kind: 'private key', re: /-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----/g, token: true },
  { kind: 'AWS access key', re: new RegExp(`${B}(?:AKIA|ASIA)[0-9A-Z]{16}(?![0-9A-Z])`, 'g'), token: true },
  { kind: 'GitHub token', re: new RegExp(`${B}(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36}(?![A-Za-z0-9])`, 'g'), token: true },
  { kind: 'GitHub token', re: new RegExp(`${B}github_pat_[A-Za-z0-9_]{50,}`, 'g'), token: true },
  { kind: 'Anthropic API key', re: new RegExp(`${B}sk-ant-[A-Za-z0-9_-]{20,}`, 'g'), token: true },
  { kind: 'OpenAI API key', re: new RegExp(`${B}sk-(?!ant-)(?:proj-)?[A-Za-z0-9_-]{20,}`, 'g'), check: hasDigitAndLetter, token: true },
  { kind: 'Slack token', re: new RegExp(`${B}xox[abprs]-[A-Za-z0-9-]{10,}`, 'g'), check: hasDigitAndLetter, token: true },
  { kind: 'Google API key', re: new RegExp(`${B}AIza[0-9A-Za-z_-]{35}(?![0-9A-Za-z_-])`, 'g'), token: true },
  { kind: 'Stripe secret key', re: new RegExp(`${B}(?:sk|rk)_live_[0-9A-Za-z]{16,}`, 'g'), token: true },
  { kind: 'Hugging Face token', re: new RegExp(`${B}hf_[A-Za-z0-9]{30,}`, 'g'), check: hasDigitAndLetter, token: true },
  { kind: 'npm token', re: new RegExp(`${B}npm_[A-Za-z0-9]{36}(?![A-Za-z0-9])`, 'g'), token: true },
  { kind: 'SendGrid API key', re: new RegExp(`${B}SG\\.[A-Za-z0-9_-]{22}\\.[A-Za-z0-9_-]{43}(?![A-Za-z0-9_-])`, 'g'), token: true },
  { kind: 'Twilio API key', re: /(?<![A-Za-z0-9])SK[0-9a-fA-F]{32}(?![0-9a-fA-F])/g, check: hasDigitAndLetter, token: true },
  { kind: 'Azure storage key', re: /AccountKey=([A-Za-z0-9+/=]{40,})/g, group: 1, token: true },
  { kind: 'JSON web token', re: new RegExp(`${B}eyJ[A-Za-z0-9_-]{10,}\\.eyJ[A-Za-z0-9_-]{10,}\\.[A-Za-z0-9_-]{10,}`, 'g'), token: true },
  { kind: 'Google service account key', re: /"private_key_id"\s*:\s*"([0-9a-fA-F]{16,})"/g, group: 1, token: true },
  { kind: 'password in a web address', re: /(?<![A-Za-z0-9+.-])[a-z][a-z0-9+.-]*:\/\/[^:/\s@"'<>]+:([^@\s/"'<>]{3,})@/gi, group: 1, check: realUrlPassword, token: false },
  {
    kind: 'password or key',
    re: /(?:password|passwd|secret|token|api[_-]?key|access[_-]?key)["']?\s*[:=]\s*["']?([^\s"'`,;]{16,})/gi,
    group: 1,
    check: looksRandom,
    token: false
  }
]

const mask = (value: string): string => `${value.slice(0, 4)}…`

/**
 * A recognised key format is never skipped as a placeholder (a real token can contain "xxxx" or "example"); only one
 * whose body is a single repeated character (`ghp_xxxxxxxx…`) is plainly a stand-in.
 */
const plainStandIn = (value: string): boolean => new Set(value.replace(/^(?:[A-Za-z]+[-_]){1,3}/, '')).size <= 1

/** Secrets in one text: file:line, the kind, and the value masked. `tokensOnly`: recognised key formats only (binary files). */
export function scanText(text: string, file: string, opts: { tokensOnly?: boolean; firstLine?: number } = {}): SecretHit[] {
  const hits: SecretHit[] = []
  const lines = text.split(/\r\n|\n|\r/)
  const patterns = opts.tokensOnly ? PATTERNS.filter((p) => p.token) : PATTERNS
  // A service account key id counts where the same file has its private key.
  const serviceAccount = text.includes('"private_key"')
  // Whole lines, however long (a key in one-line JSON or a bundle counts): the patterns are linear.
  lines.forEach((line, i) => {
    const taken: [number, number][] = []
    for (const p of patterns) {
      if (p.kind === 'Google service account key' && !serviceAccount) continue
      p.re.lastIndex = 0
      for (const m of line.matchAll(p.re)) {
        const value = p.group ? m[p.group] : m[0]
        if (!value) continue
        const start = m.index + (p.group ? m[0].lastIndexOf(value) : 0)
        // Each place counts once (an Anthropic key is not also an OpenAI one; a key in `token = …` not twice).
        if (taken.some(([a, b]) => start < b && start + value.length > a)) continue
        if (p.check && !p.check(value)) continue
        if (p.token && p.kind !== 'private key' && plainStandIn(value)) continue
        taken.push([start, start + value.length])
        hits.push({ file, line: opts.tokensOnly ? 0 : (opts.firstLine ?? 1) + i, kind: p.kind, masked: p.kind === 'private key' ? '-----…' : mask(value) })
      }
    }
  })
  return hits
}

// ---------- reading a file's bytes ----------

type Encoding = 'utf8' | 'utf16le' | 'utf16be'

/** How a file's bytes are text, with the BOM's length; null for binary. UTF-16 without a BOM is told by its zero bytes. */
export function textEncoding(bytes: Buffer): { enc: Encoding; skip: number } | null {
  if (bytes.length >= 2 && bytes[0] === 0xff && bytes[1] === 0xfe) return { enc: 'utf16le', skip: 2 }
  if (bytes.length >= 2 && bytes[0] === 0xfe && bytes[1] === 0xff) return { enc: 'utf16be', skip: 2 }
  if (bytes.length >= 3 && bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf) return { enc: 'utf8', skip: 3 }
  const head = bytes.subarray(0, 8000)
  if (!head.includes(0)) return { enc: 'utf8', skip: 0 }
  // Mostly ASCII text in UTF-16 has every other byte zero.
  if (head.length >= 16 && head.length % 2 === 0) {
    let even = 0
    let odd = 0
    for (let i = 0; i < head.length; i += 2) {
      if (head[i] === 0) even++
      if (head[i + 1] === 0) odd++
    }
    const half = head.length / 2
    if (odd >= half * 0.9 && even < half * 0.1) return { enc: 'utf16le', skip: 0 }
    if (even >= half * 0.9 && odd < half * 0.1) return { enc: 'utf16be', skip: 0 }
  }
  return null
}

/** A file's bytes as text (see textEncoding), or null for binary. */
export function decodeText(bytes: Buffer): string | null {
  const t = textEncoding(bytes)
  if (!t) return null
  const body = bytes.subarray(t.skip)
  if (t.enc === 'utf8') return body.toString('utf8')
  if (t.enc === 'utf16le') return body.toString('utf16le')
  const swapped = Buffer.from(body.subarray(0, body.length & ~1))
  swapped.swap16()
  return swapped.toString('utf16le')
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
  /** Null for text; for a binary file, its known format, or 'unknown' (which blocks the save). */
  binary: string | null
}

/**
 * Looks through a whole file's bytes, a chunk at a time. Text: every line, with its number. Binary: the printable runs
 * (ASCII and UTF-16) of at least 8 characters, against the recognised key formats.
 */
export function scanBlob(bytes: Buffer, file: string): BlobScan {
  const t = textEncoding(bytes)
  if (t) {
    const hits: SecretHit[] = []
    const decoder = new StringDecoder(t.enc === 'utf8' ? 'utf8' : 'utf16le')
    let carry = ''
    let line = 1
    const seen = new Set<string>()
    const scan = (text: string): void => {
      for (const h of scanText(text, file, { firstLine: line })) {
        const key = `${h.line}|${h.kind}|${h.masked}`
        if (!seen.has(key)) hits.push(h)
        seen.add(key)
      }
    }
    for (let at = t.skip; at < bytes.length; at += CHUNK) {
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
      } else {
        line += (done.match(/\r\n|\n|\r/g) ?? []).length
        carry = text.slice(cut + 1)
      }
    }
    scan(carry + decoder.end())
    return { hits, binary: null }
  }
  const hits: SecretHit[] = []
  const seen = new Set<string>()
  for (let at = 0; at < bytes.length; at += CHUNK) {
    const raw = bytes.subarray(Math.max(0, at - OVERLAP), Math.min(bytes.length, at + CHUNK)).toString('latin1')
    const runs = [...(raw.match(/[\x20-\x7e]{8,}/g) ?? []), ...(raw.match(/(?:[\x20-\x7e]\x00){8,}/g) ?? []).map((r) => r.replace(/\x00/g, ''))]
    for (const h of scanText(runs.join('\n'), file, { tokensOnly: true })) {
      const key = `${h.kind}|${h.masked}`
      if (!seen.has(key)) hits.push(h)
      seen.add(key)
    }
  }
  return { hits, binary: knownBinaryKind(bytes) ?? 'unknown' }
}
