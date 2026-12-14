// What "Save to GitHub" never sends: the fixed list of files left out, and the check for secrets in what would be sent.
// Pure functions, no files or processes.

/**
 * Always left out (written to the app's own git dir's info/exclude), and checked again after staging: a project's
 * .gitignore with `!.env` outranks info/exclude, and the model can write .gitignore.
 * `.github/workflows/` is left out because workflows would run on GitHub on push, on the owner's Actions minutes.
 */
export const FIXED_EXCLUDES = [
  'node_modules/',
  '.env',
  '.env.*',
  '*.pem',
  '*.key',
  '*.p12',
  '*.pfx',
  '*.jks',
  '*.keystore',
  '*.ppk',
  'id_rsa*',
  'id_ed25519*',
  'id_ecdsa*',
  '.npmrc',
  '.netrc',
  '.pypirc',
  '*.tfstate',
  '*.tfstate.*',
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
 * The fixed pattern a staged path (forward slashes, relative to the project) falls under, as git would read it, but
 * case-insensitively (Windows): `.ENV` and `ID_RSA` count. Null when none does.
 */
export function fixedExcludeOf(path: string): string | null {
  const parts = path.split('/').filter(Boolean)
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
  const p = path.toLowerCase()
  for (const entry of leftOut) {
    const e = entry.toLowerCase().replace(/\/+$/, '')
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
  line: number
  kind: string
  /** The first 4 characters, then "…". */
  masked: string
}

/** A value made of one or two repeated characters (`xxxx`, `0000`, `****`), or a known placeholder. */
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

/** Looks like a random token: long enough, spread out, more than one kind of character, not code or a placeholder. */
function looksRandom(value: string): boolean {
  if (value.length < 16 || isPlaceholder(value)) return false
  // Values that are code, not a literal: environment lookups, templates, calls, paths.
  if (/process\.env|os\.environ|getenv|environ\[|\$\{|\{\{|%\(|\(|\)|^\$|^env\.|^config\.|^settings\./i.test(value)) return false
  const classes = [/[a-z]/, /[A-Z]/, /[0-9]/, /[^A-Za-z0-9]/].filter((re) => re.test(value)).length
  return classes >= 2 && entropy(value) >= 3.5
}

interface Pattern {
  kind: string
  re: RegExp
  /** The part of the match that is the secret (a capture group), default the whole match. */
  group?: number
  check?: (value: string) => boolean
}

// Left boundaries: a key never starts in the middle of a word (`task-list-…` is not `sk-…`).
const B = '(?<![A-Za-z0-9_-])'
const hasDigitAndLetter = (v: string): boolean => /[0-9]/.test(v) && /[A-Za-z]/.test(v)

const PATTERNS: Pattern[] = [
  { kind: 'private key', re: /-----BEGIN [A-Z ]*PRIVATE KEY-----/g },
  { kind: 'AWS access key', re: new RegExp(`${B}(?:AKIA|ASIA)[0-9A-Z]{16}(?![0-9A-Z])`, 'g') },
  { kind: 'GitHub token', re: new RegExp(`${B}(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36}(?![A-Za-z0-9])`, 'g') },
  { kind: 'GitHub token', re: new RegExp(`${B}github_pat_[A-Za-z0-9_]{50,}`, 'g') },
  { kind: 'Anthropic API key', re: new RegExp(`${B}sk-ant-[A-Za-z0-9_-]{20,}`, 'g') },
  { kind: 'OpenAI API key', re: new RegExp(`${B}sk-(?!ant-)(?:proj-)?[A-Za-z0-9_-]{20,}`, 'g'), check: hasDigitAndLetter },
  { kind: 'Slack token', re: new RegExp(`${B}xox[abprs]-[A-Za-z0-9-]{10,}`, 'g'), check: hasDigitAndLetter },
  { kind: 'Google API key', re: new RegExp(`${B}AIza[0-9A-Za-z_-]{35}(?![0-9A-Za-z_-])`, 'g') },
  { kind: 'Stripe secret key', re: new RegExp(`${B}(?:sk|rk)_live_[0-9A-Za-z]{16,}`, 'g') },
  { kind: 'Hugging Face token', re: new RegExp(`${B}hf_[A-Za-z0-9]{30,}`, 'g'), check: hasDigitAndLetter },
  {
    kind: 'password or key',
    re: /(?:password|passwd|secret|token|api[_-]?key|access[_-]?key)["']?\s*[:=]\s*["']?([^\s"'`,;]{16,})/gi,
    group: 1,
    check: looksRandom
  }
]

const mask = (value: string): string => `${value.slice(0, 4)}…`

/** Secrets in one text: file:line, the kind, and the value masked. */
export function scanText(text: string, file: string): SecretHit[] {
  const hits: SecretHit[] = []
  const lines = text.split(/\r\n|\n|\r/)
  // Whole lines, however long (a key in one-line JSON or a bundle counts): the patterns are linear, and the size of
  // what is read at all is capped by the caller.
  lines.forEach((line, i) => {
    const taken: [number, number][] = []
    for (const p of PATTERNS) {
      p.re.lastIndex = 0
      for (const m of line.matchAll(p.re)) {
        const value = p.group ? m[p.group] : m[0]
        if (!value) continue
        const start = m.index + (p.group ? m[0].indexOf(value) : 0)
        // Each place counts once (an Anthropic key is not also an OpenAI one; a key in `token = …` not twice).
        if (taken.some(([a, b]) => start < b && start + value.length > a)) continue
        if (p.kind !== 'private key' && (p.check ? !p.check(value) : false)) continue
        if (p.kind !== 'private key' && p.kind !== 'password or key' && isPlaceholder(value.replace(/^[a-z]+[-_](?:[a-z]+[-_])?/i, ''))) continue
        taken.push([start, start + value.length])
        hits.push({ file, line: i + 1, kind: p.kind, masked: p.kind === 'private key' ? '-----…' : mask(value) })
      }
    }
  })
  return hits
}

/**
 * A file's bytes as text: UTF-8 (with or without its BOM) or UTF-16 with a BOM. Null for a binary file (a zero byte
 * near the start and no UTF-16 BOM): those are not looked at, and the confirm dialog lists them.
 */
export function decodeText(bytes: Buffer): string | null {
  if (bytes.length >= 2 && bytes[0] === 0xff && bytes[1] === 0xfe) return bytes.subarray(2).toString('utf16le')
  if (bytes.length >= 2 && bytes[0] === 0xfe && bytes[1] === 0xff) {
    const swapped = Buffer.from(bytes.subarray(2, 2 + ((bytes.length - 2) & ~1)))
    swapped.swap16()
    return swapped.toString('utf16le')
  }
  if (bytes.length >= 3 && bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf) return bytes.subarray(3).toString('utf8')
  if (bytes.subarray(0, 8000).includes(0)) return null
  return bytes.toString('utf8')
}
