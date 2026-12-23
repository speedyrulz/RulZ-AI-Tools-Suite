// Which keys the window may act on: never while the person is typing in a field or working in a menu or a box.

export interface TargetLike {
  tagName?: string
  isContentEditable?: boolean
  getAttribute?(name: string): string | null
  closest?(selector: string): unknown
}

const TEXT_TAGS = new Set(['INPUT', 'TEXTAREA', 'SELECT'])
const NON_TEXT_INPUT = new Set(['checkbox', 'radio', 'button', 'submit', 'reset', 'range', 'file', 'image', 'color'])
const PRESSABLE = new Set(['BUTTON', 'A', 'SUMMARY'])

export function isTextField(t: TargetLike | null): boolean {
  if (!t) return false
  const tag = (t.tagName ?? '').toUpperCase()
  if (tag === 'INPUT') return !NON_TEXT_INPUT.has((t.getAttribute?.('type') ?? 'text').toLowerCase())
  return TEXT_TAGS.has(tag) || t.isContentEditable === true
}

/** True when the key belongs to what has the focus, not to the file list. */
export function shouldIgnoreKey(t: TargetLike | null, key: string, ctx: { dialogOpen: boolean; menuOpen: boolean }): boolean {
  if (ctx.dialogOpen || ctx.menuOpen) return true
  if (!t) return false
  if (isTextField(t)) return true
  if (t.closest?.('[role="menu"], [role="dialog"], [role="alertdialog"]')) return true
  // Enter and Space press a focused button or link: they must not also open the selected file.
  const tag = (t.tagName ?? '').toUpperCase()
  if ((key === 'Enter' || key === ' ') && (PRESSABLE.has(tag) || t.getAttribute?.('role') === 'button' || t.getAttribute?.('role') === 'checkbox')) return true
  return false
}
