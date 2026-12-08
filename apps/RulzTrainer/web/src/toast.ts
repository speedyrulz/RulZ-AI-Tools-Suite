import { useSyncExternalStore } from 'react'

export interface Toast {
  id: number
  text: string
  tone: 'ok' | 'error' | 'info'
}

let toasts: Toast[] = []
let next = 1
const listeners = new Set<() => void>()

function emit(): void {
  listeners.forEach((l) => l())
}

/** A short message in the corner; it goes away after a few seconds (errors stay longer). */
export function toast(text: string, tone: Toast['tone'] = 'ok'): void {
  const id = next++
  toasts = [...toasts, { id, text, tone }].slice(-3)
  emit()
  setTimeout(() => dismiss(id), tone === 'error' ? 9000 : 5000)
}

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
