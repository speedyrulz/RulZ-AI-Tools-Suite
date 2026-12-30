// Modal boxes: focus goes in when one opens, Escape closes it, Tab stays inside, the page behind is inert, and the focus goes
// back to where it was. Ported from RulZ AI Trainer's ui.tsx (Dialog), with a side panel beside it.
import { useEffect, useRef, type ReactNode, type RefObject } from 'react'
import * as I from './icons'

const TABBABLE = 'a[href], button:not(:disabled), input:not(:disabled), select:not(:disabled), textarea:not(:disabled), summary, [tabindex]:not([tabindex="-1"])'

/** The open modals, the last one on top: only it handles Escape and Tab, and the page is inert for it alone. */
const modalStack: { el: HTMLElement | null }[] = []
const madeInert = new Set<Element>()

function refreshInert(): void {
  madeInert.forEach((e) => e.removeAttribute('inert'))
  madeInert.clear()
  const box = modalStack[modalStack.length - 1]?.el
  if (!box) return
  for (let node: HTMLElement | null = box; node && node !== document.body; node = node.parentElement) {
    for (const sib of Array.from(node.parentElement?.children ?? [])) {
      if (sib === node || sib.hasAttribute('inert') || sib.matches('[aria-live], script, style')) continue
      sib.setAttribute('inert', '')
      madeInert.add(sib)
    }
  }
}

export function useModal(box: RefObject<HTMLElement | null>, onClose: () => void): void {
  const close = useRef(onClose)
  close.current = onClose
  useEffect(() => {
    const el = box.current
    const me = { el }
    modalStack.push(me)
    const back = document.activeElement as HTMLElement | null
    ;(el?.querySelector<HTMLElement>('[data-autofocus]') ?? el?.querySelector<HTMLElement>('input, button'))?.focus()
    refreshInert()
    const key = (e: KeyboardEvent): void => {
      if (modalStack[modalStack.length - 1] !== me) return
      if (e.key === 'Escape') {
        e.preventDefault()
        close.current()
        return
      }
      // An Enter still held from the button that opened the box must not press the button that has the focus now.
      if (e.key === 'Enter' && e.repeat && (e.target as HTMLElement).matches('button')) {
        e.preventDefault()
        return
      }
      if (e.key !== 'Tab' || !el) return
      const tabbable = Array.from(el.querySelectorAll<HTMLElement>(TABBABLE))
      const first = tabbable[0]
      const last = tabbable[tabbable.length - 1]
      if (!first) {
        e.preventDefault()
        return
      }
      const at = document.activeElement
      if (!el.contains(at) || (e.shiftKey && at === first) || (!e.shiftKey && at === last)) {
        e.preventDefault()
        ;(e.shiftKey ? last : first).focus()
      }
    }
    document.addEventListener('keydown', key)
    return () => {
      document.removeEventListener('keydown', key)
      const wasTop = modalStack[modalStack.length - 1] === me
      modalStack.splice(modalStack.indexOf(me), 1)
      refreshInert()
      if (wasTop && back?.isConnected) back.focus?.()
    }
  }, [box])
}

/** A modal dialog in the guide's Dialog look. Escape and a click on the scrim close it. */
export function Dialog(props: { title: string; desc?: string; id?: string; children?: ReactNode; foot: ReactNode; onClose: () => void }): React.JSX.Element {
  const box = useRef<HTMLDivElement>(null)
  useModal(box, props.onClose)
  const id = props.id ?? 'dlg'
  return (
    <div className="fl-scrim" onMouseDown={(e) => { if (e.target === e.currentTarget) props.onClose() }}>
      <div className="rz-dialog" role="dialog" aria-modal="true" aria-labelledby={`${id}-t`} aria-describedby={props.desc ? `${id}-d` : undefined} ref={box}>
        <div className="rz-dialog__head">
          <div className="fl-grow">
            <h2 className="rz-dialog__title" id={`${id}-t`}>{props.title}</h2>
            {props.desc && <p className="rz-dialog__desc" id={`${id}-d`}>{props.desc}</p>}
          </div>
          <button type="button" className="rz-iconbtn" aria-label="Close" onClick={props.onClose}><I.X className="rz-icon" aria-hidden /></button>
        </div>
        {props.children && <div className="rz-dialog__body fl-dialog-body">{props.children}</div>}
        <div className="rz-dialog__foot">{props.foot}</div>
      </div>
    </div>
  )
}

/** A panel that slides in from the right, up to 480 px wide (the whole width on a phone). */
export function SidePanel(props: { title: string; id?: string; children: ReactNode; onClose: () => void }): React.JSX.Element {
  const box = useRef<HTMLDivElement>(null)
  useModal(box, props.onClose)
  const id = props.id ?? 'panel'
  return (
    <div className="fl-scrim fl-scrim--side" onMouseDown={(e) => { if (e.target === e.currentTarget) props.onClose() }}>
      <div className="fl-side-panel" role="dialog" aria-modal="true" aria-labelledby={`${id}-t`} ref={box}>
        <div className="fl-side-panel__head">
          <h2 id={`${id}-t`} className="fl-side-panel__t">{props.title}</h2>
          <button type="button" className="rz-iconbtn" aria-label="Close" onClick={props.onClose}><I.X className="rz-icon" aria-hidden /></button>
        </div>
        {/* A Tab stop: a long text without buttons could not be scrolled with the keyboard. */}
        <div className="fl-side-panel__body" tabIndex={0} role="group" aria-labelledby={`${id}-t`}>{props.children}</div>
      </div>
    </div>
  )
}
