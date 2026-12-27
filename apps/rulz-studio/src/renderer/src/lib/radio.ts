// Keyboard rules of the radio group pattern (no React).

/** The index a radio group moves to for a key, or null when the key does nothing. Arrows wrap around. */
export function radioTarget(key: string, index: number, count: number): number | null {
  if (count <= 0) return null
  switch (key) {
    case 'ArrowRight':
    case 'ArrowDown':
      return (index + 1) % count
    case 'ArrowLeft':
    case 'ArrowUp':
      return (index - 1 + count) % count
    case 'Home':
      return 0
    case 'End':
      return count - 1
    default:
      return null
  }
}

/** Which radio of a group is in the tab order: the checked one, or the first when none is checked. */
export function tabbableRadio(checked: readonly boolean[]): number {
  const i = checked.indexOf(true)
  return i >= 0 ? i : 0
}
