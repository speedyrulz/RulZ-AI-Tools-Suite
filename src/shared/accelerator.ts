// The quick-launch shortcut: which key combinations may be used, and how a key press in the Settings dialog becomes
// one. Pure, for tests and for both processes (settings.json may be edited by hand, so main checks it again).

const MODIFIERS = ['Ctrl', 'Alt', 'Shift', 'Super'] as const
type Modifier = (typeof MODIFIERS)[number]

/** What the keys are called in an accelerator, by KeyboardEvent.code (not .key: Ctrl+Alt changes .key on some layouts). */
const CODE_KEYS: Record<string, string> = {
  Space: 'Space',
  ArrowUp: 'Up',
  ArrowDown: 'Down',
  ArrowLeft: 'Left',
  ArrowRight: 'Right',
  Home: 'Home',
  End: 'End',
  PageUp: 'PageUp',
  PageDown: 'PageDown',
  Insert: 'Insert',
  Delete: 'Delete',
  Minus: '-',
  Equal: '=',
  BracketLeft: '[',
  BracketRight: ']',
  Backslash: '\\',
  Semicolon: ';',
  Quote: "'",
  Comma: ',',
  Period: '.',
  Slash: '/',
  Backquote: '`'
}

/** The keys allowed after the modifiers, in their accelerator spelling. */
function canonicalKey(token: string): string | null {
  if (/^[a-z]$/i.test(token)) return token.toUpperCase()
  if (/^[0-9]$/.test(token)) return token
  const f = /^f([1-9]|1[0-9]|2[0-4])$/i.exec(token)
  if (f) return `F${f[1]}`
  for (const name of Object.values(CODE_KEYS)) {
    if (name.toLowerCase() === token.toLowerCase()) return name
  }
  return null
}

function canonicalModifier(token: string): Modifier | null {
  const t = token.toLowerCase()
  if (t === 'ctrl' || t === 'control') return 'Ctrl'
  if (t === 'alt') return 'Alt'
  if (t === 'shift') return 'Shift'
  if (t === 'super' || t === 'meta' || t === 'win') return 'Super'
  return null
}

function join(mods: ReadonlySet<Modifier>, key: string): string {
  return [...MODIFIERS.filter((m) => mods.has(m)), key].join('+')
}

/**
 * The accelerator in its one spelling (`Ctrl+Alt+Space`), or null when it can't be used: it needs Ctrl, Alt or the
 * Windows key (Shift alone is not enough: Shift+letter is typing), each at most once, and exactly one key from the
 * allowed list at the end. Never throws.
 */
export function cleanAccelerator(value: unknown): string | null {
  if (typeof value !== 'string' || value.length > 64) return null
  const tokens = value.split('+')
  // A trailing "+" (the key itself) splits into empty tokens; '+' is not an allowed key anyway.
  if (tokens.length < 2 || tokens.some((t) => t.trim() === '')) return null
  const key = canonicalKey(tokens[tokens.length - 1].trim())
  if (!key) return null
  const mods = new Set<Modifier>()
  for (const t of tokens.slice(0, -1)) {
    const m = canonicalModifier(t.trim())
    if (!m || mods.has(m)) return null
    mods.add(m)
  }
  if (!mods.has('Ctrl') && !mods.has('Alt') && !mods.has('Super')) return null
  return join(mods, key)
}

/** How a saved accelerator is shown: the Windows key is called Win. */
export function acceleratorLabel(accelerator: string): string {
  return accelerator
    .split('+')
    .map((t) => (t === 'Super' ? 'Win' : t))
    .join('+')
}

/** The parts of a keydown the Settings dialog passes in (a DOM KeyboardEvent has them). */
export interface KeyPress {
  key: string
  code: string
  ctrlKey: boolean
  altKey: boolean
  shiftKey: boolean
  metaKey: boolean
}

/**
 * What a key press in the shortcut field means:
 * - `modifier`: only a modifier is down so far: wait for the rest.
 * - `none`: no usable combination (no modifier, Shift alone, or a key not in the list).
 * - `ok`: the accelerator to save and the text to show.
 */
export function acceleratorFromKey(
  e: KeyPress
): { kind: 'modifier' } | { kind: 'none' } | { kind: 'ok'; accelerator: string; label: string } {
  if (['Control', 'Alt', 'Shift', 'Meta', 'OS', 'AltGraph'].includes(e.key)) return { kind: 'modifier' }
  let key: string | null = null
  const code = typeof e.code === 'string' ? e.code : ''
  if (/^Key[A-Z]$/.test(code)) key = code.slice(3)
  else if (/^Digit[0-9]$/.test(code)) key = code.slice(5)
  else if (/^F([1-9]|1[0-9]|2[0-4])$/.test(code)) key = code
  else if (Object.prototype.hasOwnProperty.call(CODE_KEYS, code)) key = CODE_KEYS[code]
  if (!key) return { kind: 'none' }
  const mods = new Set<Modifier>()
  if (e.ctrlKey) mods.add('Ctrl')
  if (e.altKey) mods.add('Alt')
  if (e.shiftKey) mods.add('Shift')
  if (e.metaKey) mods.add('Super')
  const accelerator = cleanAccelerator(join(mods, key))
  return accelerator ? { kind: 'ok', accelerator, label: acceleratorLabel(accelerator) } : { kind: 'none' }
}
