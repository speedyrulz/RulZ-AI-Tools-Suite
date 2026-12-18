// Which folding blocks of the Train cards are open. Kept while the page is open, and over tab switches, like the choices
// in kept.ts (module-level on purpose: a reload starts with every block folded). A small external store, so a jump to a
// setting can open its block before that block is drawn.
import { useCallback, useSyncExternalStore } from 'react'

const open = new Set<string>()
const listeners = new Set<() => void>()

const emit = () => listeners.forEach((l) => l())

export function isBlockOpen(key: string): boolean {
  return open.has(key)
}

export function setBlockOpen(key: string, on: boolean): void {
  if (open.has(key) === on) return
  if (on) open.add(key)
  else open.delete(key)
  emit()
}

/** Tests: fold every block. */
export function forgetBlocks(): void {
  if (!open.size) return
  open.clear()
  emit()
}

const subscribe = (l: () => void) => {
  listeners.add(l)
  return () => {
    listeners.delete(l)
  }
}

/** The open state of one block and how to change it. */
export function useBlockOpen(key: string): [boolean, (on: boolean) => void] {
  const on = useSyncExternalStore(subscribe, () => open.has(key), () => false)
  const set = useCallback((v: boolean) => setBlockOpen(key, v), [key])
  return [on, set]
}
