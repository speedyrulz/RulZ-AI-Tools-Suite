// Keyboard rules of the radio group and listbox patterns (no React).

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

/** The highlighted row of a listbox after a key (-1 = none yet), or null when the key does nothing. Does not wrap. */
export function listTarget(key: string, active: number, count: number): number | null {
  if (count <= 0) return null
  switch (key) {
    case 'ArrowDown':
      return Math.min(count - 1, active + 1)
    case 'ArrowUp':
      return Math.max(0, active < 0 ? 0 : active - 1)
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
