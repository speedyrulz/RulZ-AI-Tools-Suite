// A pop-up menu in the guide's Menu look. It stays inside the window, the arrow keys move, Enter picks, Escape closes
// and gives the focus back. A submenu opens with the right arrow.
import { useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent } from 'react'
import type { LucideIcon } from 'lucide-react'
import { Check, ChevronRight } from 'lucide-react'

export interface MenuItem {
  id: string
  label: string
  icon?: LucideIcon
  keyText?: string
  /** A few words after the name, such as why it is dimmed. */
  note?: string
  danger?: boolean
  disabled?: boolean
  /** A choice among several: shows a tick when true. */
  checked?: boolean
  separatorBefore?: boolean
  submenu?: MenuItem[]
  onSelect?: () => void
}

interface MenuProps {
  items: MenuItem[]
  /** Window coordinates of the corner the menu opens from. */
  x: number
  y: number
  zoom: number
  label: string
  onClose: () => void
}

const MARGIN = 6

function List(props: { items: MenuItem[]; label: string; onPick: (it: MenuItem) => void; onLeave: () => void; sub?: boolean; maxHeight?: number }): React.JSX.Element {
  const [open, setOpen] = useState<string | null>(null)
  const [flip, setFlip] = useState(false)
  const ref = useRef<HTMLDivElement>(null)
  const enabled = props.items.filter((i) => !i.disabled)
  // A long list scrolls inside the window. Not one with a submenu: that would be cut off at its edge.
  const scrolls = props.maxHeight !== undefined && !props.items.some((i) => i.submenu)

  useEffect(() => {
    ref.current?.querySelector<HTMLElement>('[role^="menuitem"]:not([aria-disabled="true"])')?.focus()
  }, [])

  // a submenu that would run out of the window opens to the left instead
  useLayoutEffect(() => {
    if (open === null) return
    const sub = ref.current?.querySelector<HTMLElement>('.fm-submenu .fm-menu')
    if (sub) setFlip(sub.getBoundingClientRect().right > window.innerWidth - 6)
  }, [open])

  // (compared, not put in a selector: an id can be a folder path, with backslashes)
  const focusAt = (id: string): void => [...(ref.current?.querySelectorAll<HTMLElement>('[data-id]') ?? [])].find((n) => n.dataset.id === id)?.focus()

  const key = (e: KeyboardEvent<HTMLDivElement>): void => {
    const ids = enabled.map((i) => i.id)
    const at = ids.indexOf((document.activeElement as HTMLElement | null)?.dataset.id ?? '')
    const go = (i: number): void => {
      e.preventDefault()
      e.stopPropagation()
      const id = ids[(i + ids.length) % ids.length]
      if (id) focusAt(id)
    }
    if (e.key === 'ArrowDown') return go(at + 1)
    if (e.key === 'ArrowUp') return go(at < 0 ? ids.length - 1 : at - 1)
    if (e.key === 'Home') return go(0)
    if (e.key === 'End') return go(ids.length - 1)
    if (e.key === 'ArrowRight') {
      const it = enabled[at]
      if (it?.submenu) {
        e.preventDefault()
        e.stopPropagation()
        setOpen(it.id)
      }
      return
    }
    if (e.key === 'ArrowLeft' && props.sub) {
      e.preventDefault()
      e.stopPropagation()
      props.onLeave()
      return
    }
    if (e.key === 'Enter' || e.key === ' ') {
      const it = enabled[at]
      if (it) {
        e.preventDefault()
        e.stopPropagation()
        if (it.submenu) setOpen(it.id)
        else props.onPick(it)
      }
    }
  }

  return (
    <div className="rz-menu fm-menu" role="menu" aria-label={props.label} ref={ref} onKeyDown={key}
      style={scrolls ? { maxHeight: `${props.maxHeight}px`, overflowY: 'auto' } : undefined}
      onWheel={scrolls ? (e) => { const el = e.currentTarget; if (el.scrollHeight > el.clientHeight) e.stopPropagation() } : undefined}>
      {props.items.map((it) => {
        const Icon = it.icon
        return (
          <div key={it.id}>
            {it.separatorBefore && <div className="rz-menu__sep" role="separator" />}
            <div className="fm-menu__row">
              <div
                role={it.checked !== undefined ? 'menuitemradio' : 'menuitem'}
                aria-checked={it.checked}
                aria-disabled={it.disabled || undefined}
                aria-haspopup={it.submenu ? 'menu' : undefined}
                aria-expanded={it.submenu ? open === it.id : undefined}
                data-id={it.id}
                tabIndex={-1}
                className={`rz-menu__item${it.danger ? ' rz-menu__item--danger' : ''}${it.disabled ? ' is-disabled' : ''}`}
                onMouseEnter={(e) => { if (!it.disabled) { (e.currentTarget as HTMLElement).focus({ preventScroll: true }); setOpen(it.submenu ? it.id : null) } }}
                onClick={() => { if (it.disabled) return; if (it.submenu) setOpen(it.id); else props.onPick(it) }}
              >
                {Icon ? <Icon className="rz-icon" aria-hidden /> : <span className="rz-icon" aria-hidden />}
                <span className="fm-menu__label">{it.label}</span>
                {it.note && <span className="fm-menu__note">{it.note}</span>}
                {it.checked && <Check className="rz-icon" aria-hidden />}
                {it.keyText && <span className="rz-kbd fm-menu__kbd" aria-hidden>{it.keyText}</span>}
                {it.submenu && <ChevronRight className="rz-icon" aria-hidden />}
              </div>
              {it.submenu && open === it.id && (
                <div className={`fm-submenu${flip ? ' is-flipped' : ''}`}>
                  <List
                    sub
                    items={it.submenu}
                    label={it.label}
                    onPick={props.onPick}
                    onLeave={() => { setOpen(null); focusAt(it.id) }}
                  />
                </div>
              )}
            </div>
          </div>
        )
      })}
    </div>
  )
}

export function Menu(props: MenuProps): React.JSX.Element {
  const box = useRef<HTMLDivElement>(null)
  const [pos, setPos] = useState({ left: props.x / props.zoom, top: props.y / props.zoom })

  useLayoutEffect(() => {
    const el = box.current
    if (!el) return
    const r = el.getBoundingClientRect()
    const left = Math.max(MARGIN, Math.min(props.x, window.innerWidth - r.width - MARGIN))
    const top = Math.max(MARGIN, Math.min(props.y, window.innerHeight - r.height - MARGIN))
    setPos({ left: left / props.zoom, top: top / props.zoom })
  }, [props.x, props.y, props.zoom, props.items.length, props.items.map((i) => i.note ?? '').join()])

  useEffect(() => {
    const back = document.activeElement as HTMLElement | null
    const closeAll = (): void => props.onClose()
    window.addEventListener('resize', closeAll)
    window.addEventListener('blur', closeAll)
    return () => {
      window.removeEventListener('resize', closeAll)
      window.removeEventListener('blur', closeAll)
      const now = document.activeElement
      if (back?.isConnected && (!now || now === document.body || box.current?.contains(now))) back.focus?.()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const pick = (it: MenuItem): void => {
    props.onClose()
    it.onSelect?.()
  }

  return (
    <div
      className="fm-menu-scrim"
      onMouseDown={(e) => { if (e.target === e.currentTarget) props.onClose() }}
      onContextMenu={(e) => { e.preventDefault(); if (e.target === e.currentTarget) props.onClose() }}
      onWheel={props.onClose}
    >
      <div
        className="fm-menu-pos"
        style={{ left: pos.left, top: pos.top }}
        ref={box}
        onKeyDown={(e) => {
          if (e.key === 'Escape') {
            e.preventDefault()
            e.stopPropagation()
            props.onClose()
          } else if (e.key === 'Tab') {
            e.preventDefault()
            props.onClose()
          }
        }}
      >
        <List items={props.items} label={props.label} onPick={pick} onLeave={props.onClose} maxHeight={(window.innerHeight - 2 * MARGIN) / props.zoom} />
      </div>
    </div>
  )
}
