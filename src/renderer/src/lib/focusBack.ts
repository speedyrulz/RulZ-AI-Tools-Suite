import { useMemo } from 'react'

// Radix gives the keyboard focus back to the dialog's own trigger button when it closes. The launcher opens its dialogs
// from state instead, without such a button, so the focus would fall back to the top of the page each time.

/** Where the focus goes when what has it now (`from`) is covered by a dialog that closes again. */
export function placesBefore(from: Element | null): HTMLElement[] {
  if (!from || from === document.body) return []
  const places = [from as HTMLElement]
  // An item of a menu is gone by then: the button that opened the menu comes next.
  const menu = from.closest('[role="menu"]')
  const opener = menu && document.getElementById(menu.getAttribute('aria-labelledby') ?? '')
  if (opener) places.push(opener)
  return places
}

/** The two focus handlers of a Radix dialog's content. */
export function useFocusBack(onOpen?: (event: Event) => void): { onOpenAutoFocus: (e: Event) => void; onCloseAutoFocus: (e: Event) => void } {
  const place = useMemo(() => ({ before: [] as HTMLElement[] }), [])
  return {
    onOpenAutoFocus: (e) => {
      // (asked before the dialog takes the focus)
      place.before = placesBefore(document.activeElement)
      onOpen?.(e)
    },
    onCloseAutoFocus: (e) => {
      e.preventDefault()
      // Something took the focus meanwhile (another dialog): it keeps it.
      if (document.activeElement && document.activeElement !== document.body) return
      // (a button that is switched off or gone by now cannot take it: the next place is tried)
      for (const el of place.before) {
        if (!el.isConnected) continue
        el.focus()
        if (document.activeElement === el) return
      }
    }
  }
}
