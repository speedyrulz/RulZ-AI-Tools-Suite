import { useCallback, useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore, type RefObject } from 'react'
import type { Player, PlayerState } from './lib/player'

export const usePlayer = (player: Player): PlayerState => useSyncExternalStore(player.subscribe, player.getState)

/** A value worked out from the frame. The part is only drawn again when the value changes, not for every frame. */
export function useFromFrame<T extends string | number | boolean | null>(player: Player, pick: (frame: number) => T): T {
  return useSyncExternalStore(player.subscribe, () => pick(player.getState().frame))
}

/** Size of an element, kept up to date. */
export function useSize(ref: RefObject<HTMLElement | null>): { w: number; h: number } {
  const [size, setSize] = useState({ w: 0, h: 0 })
  const read = useCallback(() => {
    const el = ref.current
    if (el) setSize((old) => (old.w === el.clientWidth && old.h === el.clientHeight ? old : { w: el.clientWidth, h: el.clientHeight }))
  }, [ref])
  useLayoutEffect(() => {
    read()
    const el = ref.current
    if (!el) return
    const seen = new ResizeObserver(read)
    seen.observe(el)
    return () => seen.disconnect()
  }, [read, ref])
  return size
}

/** The theme that is really shown: "system" follows Windows, also when it changes. */
export function useTheme(theme: 'dark' | 'light' | 'system'): 'dark' | 'light' {
  const query = '(prefers-color-scheme: light)'
  const light = useSyncExternalStore(
    (listener) => {
      const list = window.matchMedia(query)
      list.addEventListener('change', listener)
      return () => list.removeEventListener('change', listener)
    },
    () => window.matchMedia(query).matches
  )
  const shown = theme === 'system' ? (light ? 'light' : 'dark') : theme
  useEffect(() => {
    document.documentElement.dataset.theme = shown
  }, [shown])
  return shown
}

/** The window is at least this wide. */
export function useWide(px: number): boolean {
  const query = `(min-width: ${px}px)`
  return useSyncExternalStore(
    (listener) => {
      const list = window.matchMedia(query)
      list.addEventListener('change', listener)
      return () => list.removeEventListener('change', listener)
    },
    () => window.matchMedia(query).matches
  )
}

/** Keeps the place of the keyboard in a part whose buttons can go away when they are pressed: without it the next key would move a box
 *  or step through the video. `to`: where it goes on, the last one that fits this selector. Spread the answer on the part. */
export function useKeptFocus<T extends HTMLElement>(to: string): { ref: RefObject<T | null>; onFocus(): void; onBlur(): void } {
  const ref = useRef<T>(null)
  const inside = useRef(false)
  // React tells of no blur for what it takes away itself, so `inside` still holds then.
  useEffect(() => {
    if (inside.current && document.activeElement === document.body) [...(ref.current?.querySelectorAll<HTMLElement>(to) ?? [])].at(-1)?.focus()
  })
  return { ref, onFocus: () => void (inside.current = true), onBlur: () => void (inside.current = false) }
}
