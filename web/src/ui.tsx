// Small shared parts of the Runs pages: state badge, check box, popup menu, dialog.
import { KeyboardEvent as RKeyboardEvent, ReactNode, RefObject, useEffect, useLayoutEffect, useRef, useState } from 'react'
import * as I from './icons'
import { navigate } from './nav'
import type { StateLook } from './runsModel'
import { setXMode, useXMode, X_MODE_TIP } from './xaxis'
import { scaleOf } from './zoom'

const STATE_ICON = { play: I.Play, clock: I.Clock, check: I.Check, stop: I.Stop, error: I.Error } as const

export function StateBadge({ look, className }: { look: StateLook; className?: string }) {
  const Icon = STATE_ICON[look.icon]
  return (
    <span className={`rz-badge ${look.cls} ${className ?? ''}`.trim()}>
      <Icon className="rz-icon" aria-hidden />
      {look.label}
    </span>
  )
}

export function CheckBox({ checked, onChange, label, dataTick }: { checked: boolean; onChange: () => void; label: string; dataTick?: string }) {
  return (
    <button type="button" className="rz-check__box" role="checkbox" aria-checked={checked} aria-label={label} data-tick={dataTick} onClick={(e) => { e.stopPropagation(); onChange() }}>
      {checked && <I.Check className="rz-icon" aria-hidden />}
    </button>
  )
}

export interface MenuItem {
  label: string
  icon?: keyof typeof I
  href?: string
  external?: boolean
  onClick?: () => void
  danger?: boolean
  disabled?: boolean
  /** A short line under the label (why it is off). */
  note?: string
  /** The tooltip of the item (the path a name stands for). */
  title?: string
  sep?: boolean
  download?: boolean
}

/**
 * The rows a menu draws. An entry marked `sep` with no label is a dividing line; one with a label is a dividing line
 * and then that item. (Until 4.142.0 such an item was drawn as the line alone, so an instance card's menu never showed
 * "Favorite this machine" or "Remove from the Fleet".)
 */
export function menuRows(items: MenuItem[]): MenuItem[] {
  return items.flatMap((it) => (it.sep && it.label ? [{ sep: true, label: '' }, { ...it, sep: false }] : [it]))
}

/** The room kept between a menu and its button, and between a menu and the window's edge. */
const MENU_GAP = 6
const MENU_EDGE = 8

/**
 * Where a menu goes: on the side it asks for when it fits there, else on the side with more room, never past the window's
 * edge. Where neither side holds it, it stands beside its button, or over it where there is no room beside it (a phone),
 * so its last items are in view; only a menu higher than the window scrolls. All in screen pixels.
 */
export function menuPlace(btn: { top: number; bottom: number; left: number; right: number }, size: { width: number; height: number }, win: { width: number; height: number }, want: { up?: boolean; left?: boolean }): { top: number; left: number; maxHeight: number } {
  const below = win.height - btn.bottom - MENU_GAP - MENU_EDGE
  const above = btn.top - MENU_GAP - MENU_EDGE
  const up = want.up ? size.height <= above || above >= below : size.height > below && above > below
  const maxHeight = Math.max(0, up ? above : below)
  const left = Math.max(MENU_EDGE, Math.min(want.left ? btn.left : btn.right - size.width, win.width - size.width - MENU_EDGE))
  if (size.height > maxHeight) {
    const room = Math.max(0, win.height - 2 * MENU_EDGE)
    const before = btn.left - MENU_GAP - size.width
    const after = btn.right + MENU_GAP
    const beside = (want.left ? [after, before] : [before, after]).find((x) => x >= MENU_EDGE && x + size.width <= win.width - MENU_EDGE)
    return { top: Math.max(MENU_EDGE, Math.min(btn.top, win.height - MENU_EDGE - size.height)), left: beside ?? left, maxHeight: room }
  }
  return { top: up ? btn.top - MENU_GAP - size.height : btn.bottom + MENU_GAP, left, maxHeight }
}

/** A button that opens a menu (ARIA menu pattern: arrows, Home/End; Escape and a chosen item return focus to the button). */
export function PopMenu(props: { label: string; icon: keyof typeof I; items: MenuItem[]; align?: 'left' | 'right'; small?: boolean; className?: string; /** A button with this text instead of the icon button. */ text?: string; /** The menu opens above its button. */ up?: boolean; /** Called when the menu is opened. */ onOpen?: () => void; /** The button is off (it opens nothing). */ disabled?: boolean }) {
  const [open, setOpen] = useState(false)
  const root = useRef<HTMLDivElement>(null)
  const btn = useRef<HTMLButtonElement>(null)
  const menu = useRef<HTMLDivElement>(null)
  // the menu is placed in the window, not in the box that holds its button: a panel that scrolls or clips would cut it off
  const place = () => {
    const m = menu.current
    const b = btn.current
    if (!m || !b) return
    const scale = scaleOf(b)
    // (fixed first: inside its box it may be narrower than it is in the window)
    Object.assign(m.style, { position: 'fixed', left: '0', right: 'auto', bottom: 'auto', overflowY: 'auto', maxWidth: `${(window.innerWidth - 2 * MENU_EDGE) / scale}px` })
    const size = { width: m.offsetWidth * scale, height: (m.scrollHeight + m.offsetHeight - m.clientHeight) * scale }
    const at = menuPlace(b.getBoundingClientRect(), size, { width: window.innerWidth, height: window.innerHeight }, { up: props.up, left: props.align === 'left' })
    Object.assign(m.style, { top: `${at.top / scale}px`, left: `${at.left / scale}px`, maxHeight: `${at.maxHeight / scale}px` })
  }
  useLayoutEffect(place)
  useEffect(() => {
    if (!open) return
    window.addEventListener('scroll', place, true)
    window.addEventListener('resize', place)
    return () => {
      window.removeEventListener('scroll', place, true)
      window.removeEventListener('resize', place)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open])
  useEffect(() => {
    if (!open) return
    menu.current?.querySelector<HTMLElement>('[role="menuitem"]:not([aria-disabled="true"])')?.focus()
    const out = (e: Event) => {
      if (root.current && !root.current.contains(e.target as Node)) setOpen(false)
    }
    document.addEventListener('mousedown', out)
    return () => document.removeEventListener('mousedown', out)
  }, [open])
  const onKeyDown = (e: RKeyboardEvent<HTMLDivElement>) => {
    if (!open) return
    if (e.key === 'Escape') {
      e.preventDefault()
      e.stopPropagation()
      setOpen(false)
      btn.current?.focus()
      return
    }
    const items = Array.from(menu.current?.querySelectorAll<HTMLElement>('[role="menuitem"]:not([aria-disabled="true"])') ?? [])
    if (!items.length) return
    const i = items.indexOf(document.activeElement as HTMLElement)
    let next = -1
    if (e.key === 'ArrowDown') next = (i + 1) % items.length
    else if (e.key === 'ArrowUp') next = (i - 1 + items.length) % items.length
    else if (e.key === 'Home') next = 0
    else if (e.key === 'End') next = items.length - 1
    if (next >= 0) {
      e.preventDefault()
      items[next].focus()
    }
  }
  const Icon = I[props.icon] as typeof I.More
  return (
    <div
      className={`rz-menuwrap ${props.className ?? ''}`.trim()}
      ref={root}
      onKeyDown={onKeyDown}
      onBlur={(e) => {
        if (open && !(e.relatedTarget instanceof Node && root.current?.contains(e.relatedTarget))) setOpen(false)
      }}
    >
      {props.text ? (
        <button ref={btn} type="button" className={`rz-btn rz-btn--secondary${props.small ? ' rz-btn--sm' : ''}`} aria-label={props.label} title={props.label} aria-haspopup="menu" aria-expanded={open} disabled={props.disabled} onClick={(e) => { e.stopPropagation(); if (!open) props.onOpen?.(); setOpen(!open) }}>
          <Icon className="rz-icon" aria-hidden />{props.text}
        </button>
      ) : (
        <button ref={btn} type="button" className={`rz-iconbtn${props.small ? ' rz-iconbtn--sm' : ''}`} aria-label={props.label} title={props.label} aria-haspopup="menu" aria-expanded={open} onClick={(e) => { e.stopPropagation(); if (!open) props.onOpen?.(); setOpen(!open) }}>
          <Icon className="rz-icon" aria-hidden />
        </button>
      )}
      {open && (
        <div className={`rz-menu rz-popmenu${props.align === 'left' ? ' rz-popmenu--left' : ''}${props.up ? ' rz-popmenu--up' : ''}`} role="menu" aria-label={props.label} ref={menu}>
          {menuRows(props.items).map((it, n) => {
            if (it.sep) return <div key={n} className="rz-menu__sep" role="separator" />
            const ItIcon = it.icon ? (I[it.icon] as typeof I.More) : null
            const cls = `rz-menu__item${it.danger ? ' rz-menu__item--danger' : ''}`
            const inner = (
              <>
                {ItIcon && <ItIcon className="rz-icon" aria-hidden />}
                <span>{it.label}{it.note && <small className="rz-menu__note">{it.note}</small>}</span>
              </>
            )
            if (it.href && !it.disabled) {
              return (
                <a key={n} className={cls} role="menuitem" tabIndex={-1} href={it.href} download={it.download || undefined} onClick={(e) => {
                  setOpen(false)
                  if (it.download) btn.current?.focus()
                  if (!it.external && !it.download && e.button === 0 && !e.ctrlKey && !e.metaKey && !e.shiftKey) {
                    e.preventDefault()
                    navigate(it.href!)
                  }
                }}>{inner}</a>
              )
            }
            return (
              <button key={n} type="button" className={cls} role="menuitem" tabIndex={-1} title={it.title} aria-disabled={it.disabled || undefined} onClick={() => {
                if (it.disabled) return
                setOpen(false)
                // before the item acts: a dialog it opens gives the focus back to where it was, and the item is gone by then
                btn.current?.focus()
                it.onClick?.()
              }}>{inner}</button>
            )
          })}
        </div>
      )}
    </div>
  )
}

/**
 * A box that scrolls by itself (a wide table on a phone, a long summary). While it holds more than fits it is a Tab
 * stop with a name, so the arrow keys can scroll it; while everything fits it is no stop at all.
 */
export function ScrollBox({ className, label = 'Table', pre, children }: { className: string; label?: string; pre?: boolean; children: ReactNode }) {
  const el = useRef<HTMLElement | null>(null)
  const [more, setMore] = useState(false)
  useEffect(() => {
    const box = el.current
    if (!box) return
    const read = () => setMore(box.scrollWidth > box.clientWidth + 1 || box.scrollHeight > box.clientHeight + 1)
    read()
    if (typeof ResizeObserver === 'undefined') return
    const ro = new ResizeObserver(read)
    ro.observe(box)
    if (box.firstElementChild) ro.observe(box.firstElementChild)
    return () => ro.disconnect()
  }, [])
  const props = { className, tabIndex: more ? 0 : undefined, role: more ? 'region' : undefined, 'aria-label': more || pre ? label : undefined }
  return pre
    ? <pre ref={(e) => { el.current = e }} {...props}>{children}</pre>
    : <div ref={(e) => { el.current = e }} {...props}>{children}</div>
}

// a player with its controls is a Tab stop too (the picture viewer's video): left out, Tab would turn round before it
const TABBABLE = 'a[href], button:not(:disabled), input:not(:disabled), select:not(:disabled), textarea:not(:disabled), summary, video[controls], audio[controls], [tabindex]:not([tabindex="-1"])'

/** The open modals, the last one on top: only it handles Escape and Tab, and the page is inert for it alone. */
const modalStack: { el: HTMLElement | null }[] = []
/** What the modals made inert (not what was inert before them). */
const madeInert = new Set<Element>()

/**
 * After any change of the stack the page is inert for exactly the modal on top: what the modals made inert is put back
 * and worked out again for it, so a lower modal that goes first cannot free the page behind the upper one.
 * Everything that is not the top box (and not on its way to the root) becomes `inert`. Toasts and live regions stay
 * live, so a live region must hold no control other than a dismissal.
 */
function refreshInert(): void {
  madeInert.forEach((e) => e.removeAttribute('inert'))
  madeInert.clear()
  const box = modalStack[modalStack.length - 1]?.el
  if (!box) return
  for (let node: HTMLElement | null = box; node && node !== document.body; node = node.parentElement) {
    for (const sib of Array.from(node.parentElement?.children ?? [])) {
      if (sib === node || sib.hasAttribute('inert') || sib.matches('.rz-toasts, [aria-live], script, style')) continue
      sib.setAttribute('inert', '')
      madeInert.add(sib)
    }
  }
}

/**
 * What a modal box needs: focus moves into it when it opens (the `data-autofocus` element, else the first button that
 * is on), Escape closes it, Tab stays inside, the page behind is inert, and the focus goes back to where it was when it
 * closes (when that element is still there).
 */
export function useModal(box: RefObject<HTMLElement | null>, onClose: () => void): void {
  const close = useRef(onClose)
  close.current = onClose
  useEffect(() => {
    const el = box.current
    const me = { el }
    modalStack.push(me)
    const back = document.activeElement as HTMLElement | null
    // (focus() on a button that is off does nothing, so a marked button that is still off is passed over)
    const first = el?.querySelector<HTMLElement>('[data-autofocus]:not(:disabled)') ?? el?.querySelector<HTMLElement>('button:not(:disabled)')
    first?.focus()
    refreshInert()
    const key = (e: KeyboardEvent) => {
      if (modalStack[modalStack.length - 1] !== me) return // only the modal on top answers
      if (e.key === 'Escape') {
        e.preventDefault()
        close.current()
        return
      }
      if (e.key !== 'Tab' || !el) return
      const tabbable = Array.from(el.querySelectorAll<HTMLElement>(TABBABLE))
      const first = tabbable[0]
      const lastOne = tabbable[tabbable.length - 1]
      if (!first) {
        e.preventDefault()
        return
      }
      const at = document.activeElement
      if (!el.contains(at) || (e.shiftKey && at === first) || (!e.shiftKey && at === lastOne)) {
        e.preventDefault()
        ;(e.shiftKey ? lastOne : first).focus()
      }
    }
    document.addEventListener('keydown', key)
    return () => {
      document.removeEventListener('keydown', key)
      const wasTop = modalStack[modalStack.length - 1] === me
      modalStack.splice(modalStack.indexOf(me), 1)
      refreshInert()
      // only the modal on top gives the focus back: a lower one that goes first must not pull it out of the upper one
      if (wasTop && back?.isConnected) back.focus?.()
    }
  }, [box])
}

/**
 * For a dialog whose step changes in place (a plan, then its confirm): the focus goes to the element that holds this ref
 * when `step` changes. Without it the pressed button is gone, or React has turned it into the next step's action, which a
 * second Enter would then press unread.
 */
export function useStepFocus<T extends HTMLElement = HTMLButtonElement>(step: unknown): RefObject<T | null> {
  const to = useRef<T>(null)
  const was = useRef(step)
  useLayoutEffect(() => {
    if (was.current === step) return
    was.current = step
    to.current?.focus()
  }, [step])
  return to
}

/**
 * A modal dialog in the guide's Dialog look. Escape and the scrim close it; for the focus see useModal. `data-autofocus`
 * never goes on a button that removes, stops, replaces or rents something: Enter would do it at once. `step`: what the
 * dialog shows now, where it has several steps: the focus goes to the title when it changes (the pressed button is gone).
 */
export function Dialog(props: { title: string; desc?: string; children?: ReactNode; foot: ReactNode; onClose: () => void; step?: string }) {
  const box = useRef<HTMLDivElement>(null)
  useModal(box, props.onClose)
  const title = useStepFocus<HTMLHeadingElement>(props.step)
  const body = useRef<HTMLDivElement>(null)
  // each step starts at its top, not where the one before was scrolled to
  useLayoutEffect(() => { body.current?.scrollTo(0, 0) }, [props.step])
  return (
    <div className="rz-overlay" onMouseDown={(e) => { if (e.target === e.currentTarget) props.onClose() }}>
      <div className="rz-dialog" role="dialog" aria-modal="true" aria-label={props.title} ref={box}>
        <div className="rz-dialog__head">
          <div>
            <h2 className="rz-dialog__title" ref={title} tabIndex={props.step == null ? undefined : -1}>{props.title}</h2>
            {props.desc && <p className="rz-dialog__desc">{props.desc}</p>}
          </div>
        </div>
        {props.children && <div className="rz-dialog__body" ref={body}>{props.children}</div>}
        <div className="rz-dialog__foot">{props.foot}</div>
      </div>
    </div>
  )
}

/** The Steps / Time switch (the classic's "Charts by"); the choice is the browser's (`rulz.xaxis`). */
export function XSwitch() {
  const mode = useXMode()
  return (
    <div className="rp-seg" role="group" aria-label="Charts by" title={X_MODE_TIP}>
      <span className="rz-faint rp-small">Charts by</span>
      {(['step', 'time'] as const).map((m) => (
        <button key={m} type="button" className="rz-chip" aria-pressed={mode === m} onClick={() => setXMode(m)}>{m === 'step' ? 'Steps' : 'Time'}</button>
      ))}
    </div>
  )
}
