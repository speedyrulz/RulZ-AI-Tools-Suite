// Text handling that the desktop frontend does in JavaScript at the moment a workflow is queued (port of comfy-core's
// FrontendText.kt, with SlotTypes and PackMetadata). The server never sees the original text, so Studio has to do the
// same work. Each function follows the frontend (1.61.17 for the recorded cases) including its odd corners, because the
// goal is to send what the desktop would send.

// Same line terminators as a JavaScript `.`: the `//` comment stops at the end of its line.
const COMMENTS = /\/\*[\s\S]*?\*\/|\/\/[^\n\r\u2028\u2029]*/g
const ESCAPED_SYNTAX = /\\([{}|])/g

/**
 * Resolves "dynamic prompt" syntax in a text widget: `{red|green|blue}` becomes one of the options, picked at random on
 * every run. Options may nest, and `\{`, `\}` and `\|` stand for the literal characters.
 *
 * It also removes `/* ... *\/` and `// ...` comments first. That part applies to every prompt that goes through here,
 * including ones without braces, so a URL in a prompt loses everything after its `//`. The desktop behaves the same way.
 *
 * `random` is Math.random: a number from 0 up to but not including 1.
 */
export function resolveDynamicPrompt(text: string, random: () => number): string {
  const input = text.replace(COMMENTS, '')
  let result = ''
  let i = 0

  // A backslash keeps the next character as it is. JavaScript reads past the end of a string as `undefined` and
  // appends that as text, so a trailing backslash becomes "\undefined" there.
  const escape = (): string => '\\' + (i < input.length ? input[i++] : 'undefined')

  const choiceBlock = (): string => {
    const options: string[] = []
    let choice = ''
    let depth = 0
    while (i < input.length) {
      const char = input[i++]
      if (char === '\\') {
        choice += escape()
        continue
      }
      if (char === '{') depth++
      else if (char === '}') {
        if (depth === 0) break
        depth--
      } else if (char === '|' && depth === 0) {
        options.push(choice)
        choice = ''
        continue
      }
      choice += char
    }
    options.push(choice)
    // Math.floor(Math.random() * n)
    const pick = Math.min(options.length - 1, Math.floor(random() * options.length))
    return resolveDynamicPrompt(options[pick], random)
  }

  while (i < input.length) {
    const char = input[i++]
    if (char === '\\') result += escape()
    else if (char === '{') result += choiceBlock()
    else result += char
  }
  return result.replace(ESCAPED_SYNTAX, '$1')
}

const REPLACEMENT = /%([^%]+)%/g
const DATE_PART = /dd?|MM?|hh?|mm?|ss?|yyy?y?/g
// eslint-disable-next-line no-control-regex
const UNSAFE_IN_FILE_NAMES = /[/?<>\\:*|"\u0000-\u001F\u007F]/g

/**
 * Fills in the `%...%` placeholders that save nodes accept in `filename_prefix`: `%date:yyyy-MM-dd%` becomes the
 * current local date, and `%Node Name.widget%` becomes the value of that widget on the node with that "Node name for
 * S&R" or title. Anything else, including the server's own `%width%` and `%year%`, is left for the server.
 *
 * `widgetValue` looks up a widget by node name and widget name; null when there is none.
 */
export function replacePlaceholders(text: string, now: Date, widgetValue: (node: string, widget: string) => string | null): string {
  return text.replace(REPLACEMENT, (whole: string, inner: string) => {
    const parts = inner.split('.')
    if (parts.length === 2) {
      const value = widgetValue(parts[0], parts[1])
      return value === null ? whole : value.replace(UNSAFE_IN_FILE_NAMES, '_')
    }
    // The frontend looks only at the text before the first dot, so a date format cannot contain one.
    if (parts[0].startsWith('date:')) return formatDate(parts[0].slice(5), now)
    return whole
  })
}

/** `d`, `M`, `h`, `m`, `s` once or twice (zero padded), and `yy` or `yyyy`. Other text is kept. */
export function formatDate(format: string, date: Date): string {
  return format.replace(DATE_PART, (part: string) => {
    if (part === 'yy') return String(date.getFullYear()).slice(2)
    if (part === 'yyyy') return String(date.getFullYear())
    let value: number
    switch (part[0]) {
      case 'd':
        value = date.getDate()
        break
      case 'M':
        value = date.getMonth() + 1
        break
      case 'h':
        value = date.getHours()
        break
      case 'm':
        value = date.getMinutes()
        break
      case 's':
        value = date.getSeconds()
        break
      default:
        return part // "yyy" matches the pattern but has no meaning
    }
    return String(value).padStart(part.length, '0')
  })
}

/** Socket type compatibility, as litegraph decides it. */
export const SlotTypes = {
  /** An empty type, `*` and the number 0 all mean "anything". */
  isAny(type: string): boolean {
    return type === '' || type === '*' || type === '0'
  },

  /** Types match when either is "anything" or they share a name. A type may list several names, comma separated. */
  isValidConnection(a: string, b: string): boolean {
    if (SlotTypes.isAny(a) || SlotTypes.isAny(b) || a === b) return true
    const left = a.toLowerCase()
    const right = b.toLowerCase()
    if (!left.includes(',') && !right.includes(',')) return left === right
    return left.split(',').some((x) => right.split(',').some((y) => SlotTypes.isValidConnection(x, y)))
  }
}

const REPO_LIKE_ID = /^[a-zA-Z0-9](?:[a-zA-Z0-9._-]*[a-zA-Z0-9])?$/
const GITHUB_USER = /^(?!-)(?!.*--)[a-zA-Z0-9-]+(?<!-)$/
const GIT_HASH = /^[0-9a-fA-F]{4,40}$/
const SEMVER = /^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-([\da-z-]+(?:\.[\da-z-]+)*))?(?:\+([\da-z-]+(?:\.[\da-z-]+)*))?$/

function isRepoLikeId(text: string): boolean {
  return text.length >= 1 && text.length <= 100 && REPO_LIKE_ID.test(text)
}

/**
 * The node pack details the frontend copies from a node's properties into `_meta`. The server ignores them. Values that
 * fail the frontend's validation are left out there, so they are here.
 */
export const PackMetadata = {
  cnrId(value: string | null): string | null {
    return value !== null && isRepoLikeId(value) ? value : null
  },

  auxId(value: string | null): string | null {
    if (value === null) return null
    const parts = value.split('/')
    if (parts.length !== 2 || parts.some((p) => p.length === 0)) return null
    const [user, repo] = parts
    return user.length <= 39 && GITHUB_USER.test(user) && isRepoLikeId(repo) ? value : null
  },

  /** A semantic version or git hash, without a leading `v`; or the word `unknown`. */
  version(value: string | null): string | null {
    if (value === null) return null
    const stripped = value.startsWith('v') ? value.slice(1) : value
    if (SEMVER.test(stripped) || GIT_HASH.test(stripped)) return stripped
    return value === 'unknown' ? value : null
  }
}
