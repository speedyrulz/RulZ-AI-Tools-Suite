import { useSyncExternalStore } from 'react'

export interface Toast {
  id: number
  text: string
  tone: 'ok' | 'error' | 'info'
  /** A button in the message (Undo). */
  action?: { label: string; run: () => void }
}

let toasts: Toast[] = []
let next = 1
const listeners = new Set<() => void>()

function emit(): void {
  listeners.forEach((l) => l())
}

/** A short message in the corner; it goes away after a few seconds (errors and ones with a button stay longer). Its id. */
export function toast(text: string, tone: Toast['tone'] = 'ok', action?: Toast['action']): number {
  const id = next++
  toasts = [...toasts, { id, text, tone, action }].slice(-3)
  emit()
  setTimeout(() => dismiss(id), action ? 12000 : tone === 'error' ? 9000 : 5000)
  return id
}

/** Is this message still on screen? */
export const toastShown = (id: number): boolean => toasts.some((t) => t.id === id)

export function dismiss(id: number): void {
  toasts = toasts.filter((t) => t.id !== id)
  emit()
}

export function useToasts(): Toast[] {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l)
      return () => listeners.delete(l)
    },
    () => toasts
  )
}
