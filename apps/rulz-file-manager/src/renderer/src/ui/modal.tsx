// Modal boxes: the focus goes in when one opens, Escape closes it, Tab stays inside, the page behind is inert, and the focus
// goes back to where it was. The same pattern as the launcher's windows.
import { useEffect, useRef, type ReactNode, type RefObject } from 'react'
import { X } from 'lucide-react'

const TABBABLE = 'a[href], button:not(:disabled), input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex]:not([tabindex="-1"])'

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
    // The answer first: in one list the Close button would win, as it comes first in the page.
    ;(el?.querySelector<HTMLElement>('[data-autofocus]') ?? el?.querySelector<HTMLElement>('input, button'))?.focus()
    refreshInert()
    const key = (e: KeyboardEvent): void => {
      if (modalStack[modalStack.length - 1] !== me) return
      if (e.key === 'Escape') {
        e.preventDefault()
        close.current()
        return
      }
      if (e.key === 'Enter' && e.repeat) {
        e.preventDefault() // Enter still held from before the box opened is not an answer
        return
      }
      if (e.key !== 'Tab' || !el) return
      const tabbable = Array.from(el.querySelectorAll<HTMLElement>(TABBABLE))
      const first = tabbable[0]
      const last = tabbable[tabbable.length - 1]
      if (!first || !last) {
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
export function Dialog(props: { title: string; id: string; describedBy?: string; children?: ReactNode; foot: ReactNode; onClose: () => void }): React.JSX.Element {
  const box = useRef<HTMLDivElement>(null)
  useModal(box, props.onClose)
  return (
    <div className="fm-scrim" onMouseDown={(e) => { if (e.target === e.currentTarget) props.onClose() }}>
      <div className="rz-dialog fm-dialog" role="dialog" aria-modal="true" aria-labelledby={`${props.id}-t`} aria-describedby={props.describedBy} ref={box}>
        <div className="rz-dialog__head">
          <div className="fm-grow">
            <h2 className="rz-dialog__title" id={`${props.id}-t`}>{props.title}</h2>
          </div>
          <button type="button" className="rz-iconbtn" aria-label="Close" title="Close" onClick={props.onClose}><X className="rz-icon" aria-hidden /></button>
        </div>
        {props.children && <div className="rz-dialog__body fm-dialog__body">{props.children}</div>}
        <div className="rz-dialog__foot">{props.foot}</div>
      </div>
    </div>
  )
}
