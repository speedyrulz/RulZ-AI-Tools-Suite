// What a "Second look" never sends: files that hold keys, and what stands in them wherever else it turns up.
// A command may have renamed or copied such a file, so its name alone is not enough. Pure functions, no files.
import { fixedExcludeOf, MAX_HITS_PER_FILE, scanText } from '../github/secrets'
import { isBlockedName } from '../project/projectFiles'

// ---------- by name ----------

/** Not secret, only never saved to GitHub: a task that edits one of these should have it reviewed. */
const NOT_SECRET = new Set(['node_modules/', '.venv/', 'venv/', '__pycache__/', '.DS_Store', 'Thumbs.db', '.github/workflows/'])
/** Other people's packages: nothing of the owner's stands in them. */
export const PACKAGE_FOLDER = /^(node_modules|\.venv|venv|__pycache__)$/i

/** Program, page and style files: "PasswordReset.jsx" or "tokenizer.js" is work to review, not a place for keys. */
const SOURCE = /\.([mc]?[jt]s|[jt]sx|css|s[ac]ss|less|html?|vue|svelte|astro|py|rb|php|java|kt|cs|go|rs|swift|dart|lua|c|cc|cpp|h|hpp)$/i
const WORD = /secret|credential|token|password|^id_/i
/** Names that say "the keys are in here", whatever the ending. */
const ENV_COPY = /^(\.env([-_ (].*)?|env\.(local|dev|development|prod|production|staging))$/i
const KEYS_WORDS = new Set(['secret', 'secrets', 'credential', 'credentials', 'creds', 'passwords', 'apikey', 'apikeys'])
/** Words that only say whose or which keys: "db_password.py", "secrets.production.js", "firebaseCredentials.js". */
const AROUND = new Set(
  'my app api auth client server db database config settings firebase aws azure google github stripe openai service account key keys password private local dev development prod production stage staging test access'.split(' ')
)

/** Whether a source file's whole name says that it is a store of keys; one other word ("reset", "login", "box") says it is not. */
function isKeysFile(name: string): boolean {
  const words = name
    .replace(/\.[^.]+$/, '')
    .replace(/([a-z])([A-Z])/g, '$1 $2')
    .toLowerCase()
    .split(/[^a-z]+/)
    .filter(Boolean)
  if (!words.every((w) => KEYS_WORDS.has(w) || AROUND.has(w))) return false
  const all = words.join('')
  return words.some((w) => KEYS_WORDS.has(w)) || /apikeys?|accesskeys?|privatekeys?|dbpassword|databasepassword|serviceaccountkey/.test(all)
}

/** Whether a file may hold keys or passwords, judged by its name alone, so that its content is never sent. */
export function isSensitivePath(path: string): boolean {
  const parts = path.replace(/\\/g, '/').split('/')
  // The fixed list answers with its first match only, and "node_modules/" would hide a ".env" inside it.
  const excluded = fixedExcludeOf(parts.join('/')) && fixedExcludeOf(parts.filter((s) => !PACKAGE_FOLDER.test(s)).join('/'))
  if (excluded && !NOT_SECRET.has(excluded)) return true
  return parts.some((name, i) => {
    if (i === parts.length - 1) {
      if (ENV_COPY.test(name) || isKeysFile(name)) return true
      if (SOURCE.test(name) && WORD.test(name)) return false
      // A folder of design tokens or of password pages.
    } else if (/token|password/i.test(name) && !/secret|credential/i.test(name) && !name.startsWith('.')) return false
    return isBlockedName(name)
  })
}

// ---------- by content ----------

export const HIDDEN_LINE = '[this line may hold a password or key, so it is not shown]'
/** Shorter values say nothing about where they come from (as a whole line they still count). */
const MIN_CHARS = 8

/** What stands in the files that hold keys: whole lines, and values by their first MIN_CHARS characters. */
export interface PrivateText {
  lines: ReadonlySet<string>
  values: ReadonlyMap<string, readonly string[]>
}
export const NOTHING_PRIVATE: PrivateText = { lines: new Set(), values: new Map() }

const QUOTED = /(["'`])((?:\\.|(?!\1)[^\\])+)\1(\s*:)?/g

/** Whether a value could be a secret: not code, an ordinary word or words, a plain web address or a path. */
function telling(v: string): boolean {
  if (/^(process\.env|import\.meta|os\.(environ|getenv)|require\b|new\s|function\b|\$\{|[[{(])/.test(v) || /^[\w.]+\(/.test(v)) return false
  if (/^[a-z]+([ _-][a-z]+)?$/i.test(v)) return false
  if (/^\.{0,2}\/[a-z_./-]*$/i.test(v) || /^(\.{1,2}|node):?\/?[a-z][\w./-]*$/i.test(v)) return false
  // An address counts only with a sign-in or something long and random in it.
  if (/^(https?|wss?):\/\//i.test(v)) return /^\w+:\/\/[^/]*@/.test(v) || /(?=[^/?&=]*\d)[A-Za-z0-9_-]{20,}/.test(v)
  return true
}

export function privateText(contents: string[]): PrivateText {
  const lines = new Set<string>()
  const values = new Map<string, string[]>()
  const seen = new Set<string>()
  const add = (raw: string | undefined): void => {
    const v = raw?.trim() ?? ''
    if (v.length < MIN_CHARS || seen.has(v) || !telling(v)) return
    seen.add(v)
    const start = v.slice(0, MIN_CHARS)
    values.set(start, [...(values.get(start) ?? []), v])
  }
  for (const content of contents) {
    for (const raw of content.replace(/^\uFEFF/, '').split(/\r\n|\n|\r/)) {
      const line = raw.trim()
      if (!line || /^(#|\/\/)/.test(line)) continue
      // A quoted name before a colon is no value.
      const found = [...line.matchAll(QUOTED)].filter((m) => !m[3]).map((m) => m[2])
      // KEY=value, key: value and "- value", with or without a remark behind it.
      const set = /^(?:export\s+|set\s+)?["']?[\w.$-]+["']?\s*[=:]\s*(.+)$/i.exec(line)?.[1] ?? /^-\s+(.+)$/.exec(line)?.[1]
      if (set && !/^["'`]/.test(set)) found.push(set.replace(/[,;]$/, ''), set.replace(/\s+(#|\/\/).*$/, '').replace(/[,;]$/, ''))
      found.push(...[...line.matchAll(/\bpassword\s+(\S+)/gi)].map((m) => m[1]))
      // The password inside an address: postgres://user:password@host
      found.push(...[...line.matchAll(/:\/\/[^/\s:@]*:([^/\s@]+)@/g)].map((m) => m[1]))
      for (const v of found) {
        add(v)
        if (v.includes('\\')) add(v.replace(/\\(["'`\\])/g, '$1'))
      }
      // The line itself, also with a short secret, when it is a setting with a value of its own.
      if (line.length >= MIN_CHARS && found.some((v) => v.trim() && telling(v.trim()))) lines.add(line)
    }
  }
  return { lines, values }
}

/** Whether a private value stands in `line`. One pass, whatever the number of values. */
function holdsValue(line: string, { values }: PrivateText): boolean {
  if (!values.size) return false
  for (let i = 0; i + MIN_CHARS <= line.length; i++) {
    const list = values.get(line.slice(i, i + MIN_CHARS))
    if (list?.some((v) => line.startsWith(v, i))) return true
  }
  return false
}

const splitLines = (text: string): string[] => text.split(/\r\n|\n|\r/)

/** A line inside a private key: base64, its headers or nothing, perhaps as a quoted piece of a program. */
function keyBody(line: string): boolean {
  const t = line.replace(/\\[nr]/g, '').replace(/^[\s"'`+]+|[\s"'`+,;\\]+$/g, '')
  return t === '' || /^[A-Za-z0-9+/=]+$/.test(t) || /^(Proc-Type|DEK-Info):/.test(t)
}

/**
 * The lines of these versions of a file that may hold a password or key. Null when the file is mostly that (a copy of a
 * private file), or has too many to be sure of the rest.
 */
export function hiddenLines(path: string, versions: (string | null)[], secret: PrivateText): Set<string> | null {
  const hidden = new Set<string>()
  for (const text of versions) {
    if (!text) continue
    const lines = splitLines(text)
    const hits = scanText(text, path)
    if (hits.length > MAX_HITS_PER_FILE) return null
    const at = new Set(hits.map((h) => h.line - 1))
    let key = false
    lines.forEach((line, i) => {
      // Of a private key only the first line is recognised by scanText.
      if (key && /-----END [A-Z ]*PRIVATE KEY/.test(line)) {
        at.add(i)
        key = false
      } else if (key && keyBody(line)) at.add(i)
      else key = false
      if (/-----BEGIN [A-Z ]*PRIVATE KEY/.test(line) && !/-----END/.test(line)) {
        at.add(i)
        key = true
      }
      if (secret.lines.has(line.trim()) || holdsValue(line, secret)) at.add(i)
    })
    const filled = lines.filter((l) => l.trim()).length
    const gone = [...at].filter((i) => lines[i].trim())
    if (gone.length > 1 && gone.length > filled / 2) return null
    for (const i of gone) hidden.add(lines[i])
  }
  return hidden
}

/** A text with its private lines replaced. */
export function maskText(text: string, secret: PrivateText): string {
  const hidden = hiddenLines('', [text], secret)
  if (!hidden) return HIDDEN_LINE
  return hidden.size ? splitLines(text).map((l) => (hidden.has(l) ? HIDDEN_LINE : l)).join('\n') : text
}
