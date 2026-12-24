// What a report about a failed step may show: the text of a log, cleaned of anything the user would not want to share by
// accident. It hides the user's folder, logins in addresses and whatever looks like a key. Pure, and applied in main, so
// the window never gets the raw text. When in doubt a whole line goes: a report is for reading, a leaked key is for good.
import { looksLikeKey, maskLogin, TOKEN_FORMS } from '../settingsCheck'

/** The key check's time grows with the square of the length, so no more of a line than this is looked at. */
export const LINE_READ = 2000
/** This much of a line is shown. */
export const LINE_SHOWN = 500

const HIDDEN = '(hidden)'
export const LINE_HIDDEN = '(line hidden: it looks like a key)'
export const BLOCK_HIDDEN = '(private key hidden)'

// ---------- plain text ----------

const ANSI = /(?:\u001b\[|\u009b)[0-?]*[ -/]*[@-~]|\u001b\][^\u0007\u001b]*(?:\u0007|\u001b\\)?|\u001b[ -/]*[0-~]?/g
// Control characters, what turns the writing direction or cannot be seen (it could split a key), and half surrogates.
const UNSEEN = /[\u0000-\u001f\u007f-\u009f\u061c\u200b-\u200f\u2028-\u202e\u2060-\u2069\ufeff]|\p{Surrogate}/gu

/** \u00fc, as JSON and Python write it: a name or a key spelled like that would not be known again. */
const ESCAPED = /\\u([0-9a-f]{4})/gi

/** A line without colour codes and control characters, and with escaped letters written out. */
export function plain(line: string): string {
  return line.replace(ESCAPED, (_, hex: string) => String.fromCharCode(parseInt(hex, 16))).replace(ANSI, '').replace(/\t/g, '    ').replace(UNSEEN, '').trimEnd()
}

// ---------- the user's folder ----------

const literal = (s: string): string => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
/** Any run of slashes: Windows takes both, and JSON and Python write them doubled. */
const SEP = '[\\\\/]+'
/** A drive as Windows, WSL and Git Bash write it, then the Users folder. */
const USERS = `((?:(?<![A-Za-z])[A-Za-z]:|/mnt/[a-z]|/cygdrive/[a-z]|(?<![\\w.])/[a-z])${SEP}Users${SEP})`
const DONE = '(?!%USER(?:NAME|PROFILE)%)'
const WORD = '[^\\\\/:*?"<>|\\s,;]+'
/** A name with a separator behind it may have spaces: it ends where the separator is. */
const OTHER_INSIDE = new RegExp(`${USERS}${DONE}${WORD}(?: ${WORD}){0,2}(?=[\\\\/])`, 'giu')
/** Without one only the first word is taken, so the rest of a sentence stays. */
const OTHER_ALONE = new RegExp(`${USERS}${DONE}(?:[^\\\\/:*?"<>|\\s,;'()\\[\\]{}]|'(?=\\p{L}))*[^\\\\/:*?"<>|\\s,;'()\\[\\]{}.]`, 'giu')

/** The same inside a web address, where the slashes are written %5C or %2F. */
const ENCODED = /(Users(?:%5C|%2F)+)(?!%USERNAME%)(?:(?!%5C|%2F)[^\s&"'])+/gi

/** The user's folder as a pattern; null for a text that names no folder. */
function homePattern(home: string): string | null {
  const parts = home.split(/[\\/]+/).filter(Boolean)
  if (parts.length < 2) return null
  const drive = /^([A-Za-z]):$/.exec(parts[0])?.[1]
  const start = drive ? `(?:(?<![A-Za-z])${drive}:|/mnt/${drive}|/cygdrive/${drive}|(?<![\\w.])/${drive})` : `${SEP}${literal(parts[0])}`
  return [start, ...parts.slice(1).map(literal)].join(SEP)
}

function hideFolders(text: string, home: string): string {
  const pattern = homePattern(home)
  const whole = pattern ? new RegExp(`^${pattern}$`, 'iu') : null
  const other = (found: string, users: string): string => (whole?.test(found) ? '%USERPROFILE%' : `${users}%USERNAME%`)
  let t = text.replace(OTHER_INSIDE, other)
  // (not a folder that only starts with the same letters)
  if (pattern) t = t.replace(new RegExp(`${pattern}(?![\\p{L}\\p{N}_~$%-]|\\.[\\p{L}\\p{N}])`, 'giu'), '%USERPROFILE%')
  return t.replace(OTHER_ALONE, other).replace(ENCODED, '$1%USERNAME%')
}

// ---------- keys ----------

/** A key that is known by how it begins, with all of its rest. */
const TOKENS = TOKEN_FORMS.map((f) => new RegExp(`${f.source}[A-Za-z0-9_.+/=-]*`, `g${f.flags}`))
const BEARER = /\b(bearer\s+)(?:[A-Za-z0-9._~+/=-]{16,}|(?=[A-Za-z0-9._~+/=-]*\d)[A-Za-z0-9._~+/=-]{8,})/gi
const AUTHORIZATION = /(authorization\\?["']?\s*[:=]\s*\\?["']?(?:(?:bearer|token|basic|apikey|key|bot)\s+)?)[^\s"',;&}\\]+/gi
/** secret_key and token_value count too, and what stands in brackets: os.environ["HF_TOKEN"] = */
const NAMES = '(?:api[_-]?key|access[_-]?key|token|secret|password|passwd)(?:[_-](?:key|value))?'
/** "token": "x", password='x y' */
const QUOTED = new RegExp(`(${NAMES}\\\\?["']?\\]?\\s*[=:]\\s*b?\\\\?(["']))(?:(?!\\\\?\\2).)+`, 'gi')
/** api_key=x, HF_TOKEN: x */
const BARE = new RegExp(`(${NAMES}["']?\\]?\\s*([=:])\\s*)([^\\s"',;&}]+)`, 'gi')
/** --token x, and '--token', 'x' as Python prints a command */
const OPTION = /(--?(?:(?:hf|wandb|vast|civitai)[_-])?(?:api[_-]?key|token|password|secret)(?:[ =]+|\\?["'],\s*)(?:\\?["'])?)(?!-)[^\s"'\\]+/gi
/** curl -u name:password */
const USER = /((?:^|\s)(?:-u|--user)[ =]+["']?)[^\s"':]+:[^\s"']+/g
/** A login in an address inside another address: %3A%2F%2Fname%3Apassword%40 */
const ENCODED_LOGIN = /(%3A%2F%2F)(?:(?!%2F|%40)[^\s&"'])+%40/gi
/** What follows such a name in ordinary output and code, and is no key. */
const NO_KEY = /^(?:\d{1,6}|none|null|true|false|undefined|token\)?|key\)?|self\..*|[<([*$%].*|[A-Za-z_]+(?:\.[A-Za-z_]+)*[([].*)$/i
/** The Hugging Face cache names files by hash: a place, not a key. */
const NOT_CACHE = '(?<!(?:snapshots|blobs)[\\\\/])'
const HEX = new RegExp(`(?<![A-Za-z0-9])${NOT_CACHE}[0-9a-f]{48,}(?![A-Za-z0-9])`, 'gi')
const LONG_WORD = new RegExp(`(?<![A-Za-z0-9_+=-])${NOT_CACHE}[A-Za-z0-9_+=-]{32,}`, 'g')

function hideKeys(text: string): string {
  let t = text
  for (const f of TOKENS) t = t.replace(f, HIDDEN)
  t = t
    .replace(BEARER, `$1${HIDDEN}`)
    .replace(AUTHORIZATION, `$1${HIDDEN}`)
    .replace(QUOTED, `$1${HIDDEN}`)
    .replace(OPTION, `$1${HIDDEN}`)
    .replace(USER, `$1${HIDDEN}`)
    .replace(ENCODED_LOGIN, `$1${HIDDEN}%40`)
    .replace(BARE, (found, name: string, sign: string, value: string) =>
      // (after a colon a short plain word is prose: "token: expired")
      NO_KEY.test(value) || (sign === ':' && value.length < 8 && !/\d/.test(value)) ? found : `${name}${HIDDEN}`
    )
    .replace(HEX, HIDDEN)
    .replace(LONG_WORD, (word) => (looksLikeKey(word) ? HIDDEN : word))
  // What is left is asked once more, without what was hidden: if it still looks like a key, its form is not known well
  // enough to cut it out.
  return looksLikeKey(t.replaceAll('***@', '').replaceAll(HIDDEN, ' . ')) ? LINE_HIDDEN : t
}

// ---------- lines ----------

/**
 * One line, already plain. `end`: its end is what matters (the beginning was not read). A line that is too long loses
 * the word at the cut as well, so that no piece of a key is left that no longer looks like one.
 */
export function cleanLine(line: string, home: string, end = false): string {
  let t = line
  const long = t.length > LINE_READ
  if (long) t = end ? t.slice(-LINE_READ).replace(/^[^\s,;"'{}()[\]]*(?=[\s,;"'{}()[\]])/, '') : t.slice(0, LINE_READ).replace(/[^\s,;"'{}()[\]]*$/, '')
  t = hideKeys(maskLogin(hideFolders(t, home)))
  if (end) return `…${t.slice(-LINE_SHOWN).replace(/^[\udc00-\udfff]/, '')}`
  return long || t.length > LINE_SHOWN ? `${t.slice(0, LINE_SHOWN).replace(/[\ud800-\udbff]$/, '')}…` : t
}

const BEGIN = /BEGIN[A-Z0-9 ]*PRIVATE KEY/
const END = /END[A-Z0-9 ]*PRIVATE KEY/

/** Whether a line above an END line may be part of the key: base64, or a header of the block. */
const material = (line: string, last: boolean): boolean =>
  /[A-Za-z0-9+/=]{16,}$/.test(line) || /^\s*(?:(?:Proc-Type|DEK-Info|Comment|Version):.*)?$/.test(line) || (last && /(?:^|\s)[A-Za-z0-9+/]+={0,2}$/.test(line))

/** A private key over several lines becomes one line, also when its BEGIN or its END is not there. */
function hideKeyBlocks(lines: string[]): string[] {
  const out: string[] = []
  let inside = false
  for (const line of lines) {
    const begin = BEGIN.exec(line)
    const end = END.exec(line)
    if (inside) {
      if (end) inside = !!begin && begin.index > end.index
    } else if (begin || end) {
      // (the BEGIN was cut off: what is above the END and looks like the key goes with it)
      if (end && (!begin || end.index < begin.index)) {
        for (let last = true; out.length && material(out[out.length - 1], last); last = false) out.pop()
      }
      out.push(BLOCK_HIDDEN)
      inside = !!begin && (!end || end.index < begin.index)
    } else out.push(line)
  }
  return out
}

/** The last `most` lines, cleaned. The key blocks are looked for in all of them first. */
export function cleanLines(lines: readonly string[], home: string, most: number, end = false): string[] {
  const all = hideKeyBlocks(lines.map(plain))
  while (all.length && !all[all.length - 1]) all.pop()
  return all.slice(-most).map((line) => cleanLine(line, home, end))
}

/** An error's sentence, which may have several lines. */
export function cleanError(error: string, home: string): string {
  return cleanLines(error.slice(0, 20_000).split(/\r\n|\r|\n/), home, 20).join('\n')
}
