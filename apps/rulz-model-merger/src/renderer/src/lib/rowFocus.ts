// Keyboard focus in a list whose rows an action moves or removes: the pressed button goes with its row (or is off at the end of
// the list), and the focus would fall to the page.
import { useLayoutEffect, useRef, type MouseEvent, type RefObject } from 'react'

export interface PressedRow {
  /** data-row of the row the button is in. */
  key: string
  /** Where that row was in the list. */
  index: number
  /** data-act of the pressed button. */
  act: string
}

/** The buttons to try first in the row, by what was pressed: at the end of the list the move button the other way is left. */
const NEXT: Record<string, string[]> = { up: ['up', 'down'], down: ['down', 'up'], retry: ['retry', 'remove'] }

/** Which button takes the focus: the row and the data-act, or null when no row has a button for it. A removed row hands over
 *  to the row that moved into its place, or to the one before it at the end of the list. */
export function rowFocusTarget(rows: { key: string; acts: string[] }[], pressed: PressedRow): { row: number; act: string } | null {
  if (rows.length === 0) return null
  const same = rows.findIndex((r) => r.key === pressed.key)
  const row = same >= 0 ? same : Math.min(Math.max(pressed.index, 0), rows.length - 1)
  const act = (NEXT[pressed.act] ?? [pressed.act]).find((a) => rows[row].acts.includes(a)) ?? rows[row].acts[0]
  return act === undefined ? null : { row, act }
}

const enabled = (row: HTMLElement): HTMLElement[] => Array.from(row.querySelectorAll<HTMLElement>('[data-act]:not(:disabled)'))

/** Put `ref` (with tabIndex -1) and `onClickCapture` on the element around the list, data-row on each row and data-act on the
 *  buttons that move or remove it. `rows` is a text that changes with the list. When no row is left, the focus goes to the
 *  [data-fallback] button, or to the element around the list. */
export function useRowFocus(rows: string): { ref: RefObject<HTMLDivElement | null>; onClickCapture: (e: MouseEvent) => void } {
  const ref = useRef<HTMLDivElement>(null)
  const pressed = useRef<(PressedRow & { from: Element }) | null>(null)
  const rowsOf = (): HTMLElement[] => Array.from(ref.current?.querySelectorAll<HTMLElement>('[data-row]') ?? [])

  useLayoutEffect(() => {
    const p = pressed.current
    if (!p || !ref.current) return
    pressed.current = null
    // The user went somewhere else while the action ran: the focus stays there.
    if (document.activeElement && document.activeElement !== document.body && document.activeElement !== p.from) return
    const list = rowsOf()
    const to = rowFocusTarget(
      list.map((r) => ({ key: r.dataset.row ?? '', acts: enabled(r).map((b) => b.dataset.act ?? '') })),
      p
    )
    const target = to ? enabled(list[to.row]).find((b) => b.dataset.act === to.act) : ref.current.querySelector<HTMLElement>('[data-fallback]:not(:disabled)')
    ;(target ?? ref.current).focus()
  }, [rows])

  const onClickCapture = (e: MouseEvent): void => {
    const button = (e.target as Element).closest<HTMLElement>('[data-act]')
    const row = button?.closest<HTMLElement>('[data-row]')
    if (button && row) pressed.current = { from: button, key: row.dataset.row ?? '', index: rowsOf().indexOf(row), act: button.dataset.act ?? '' }
  }
  return { ref, onClickCapture }
}
