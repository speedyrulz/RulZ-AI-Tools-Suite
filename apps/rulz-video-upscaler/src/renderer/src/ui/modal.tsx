// Dialogs: the focus goes in when one opens, Escape closes it, Tab stays inside, the page behind is inert, and the focus goes
// back to where it was. The same pattern as the other apps' windows.
import { useEffect, useRef, type ReactNode, type RefObject } from 'react'
import { X } from 'lucide-react'

const TABBABLE = 'a[href], button:not(:disabled), input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex]:not([tabindex="-1"])'

/** The open dialogs, the last one on top: only it handles Escape and Tab, and the page is inert for it alone. */
const stack: { el: HTMLElement | null }[] = []
const madeInert = new Set<Element>()

function refreshInert(): void {
  madeInert.forEach((e) => e.removeAttribute('inert'))
  madeInert.clear()
  const box = stack[stack.length - 1]?.el
  if (!box) return
  for (let node: HTMLElement | null = box; node && node !== document.body; node = node.parentElement) {
    for (const sib of Array.from(node.parentElement?.children ?? [])) {
      if (sib === node || sib.hasAttribute('inert') || sib.matches('[aria-live], script, style')) continue
      sib.setAttribute('inert', '')
      madeInert.add(sib)
    }
  }
}

function useModal(box: RefObject<HTMLElement | null>, onClose: () => void): void {
  const close = useRef(onClose)
  close.current = onClose
  useEffect(() => {
    const el = box.current
    const me = { el }
    stack.push(me)
    const back = document.activeElement as HTMLElement | null
    ;(el?.querySelector<HTMLElement>('[data-autofocus]') ?? el?.querySelector<HTMLElement>('input, button'))?.focus()
    refreshInert()
    const key = (e: KeyboardEvent): void => {
      if (stack[stack.length - 1] !== me) return
      if (e.key === 'Escape') {
        e.preventDefault()
        close.current()
        return
      }
      if (e.key === 'Enter' && e.repeat) {
        e.preventDefault() // Enter still held from before the dialog opened is not an answer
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
      const wasTop = stack[stack.length - 1] === me
      stack.splice(stack.indexOf(me), 1)
      refreshInert()
      if (!wasTop) return
      if (back?.isConnected) back.focus?.()
      // What had the focus can be gone with the dialog's work, such as the result that was removed.
      if (!document.activeElement || document.activeElement === document.body) {
        const under = stack[stack.length - 1]?.el
        ;(under ? under.querySelector<HTMLElement>('[data-autofocus]') : document.getElementById('vu-page'))?.focus()
      }
    }
  }, [box])
}

export function Dialog(props: { id: string; title: string; wide?: boolean; children: ReactNode; foot: ReactNode; onClose(): void }): React.JSX.Element {
  const box = useRef<HTMLDivElement>(null)
  useModal(box, props.onClose)
  return (
    <div className="vu-scrim" onMouseDown={(e) => { if (e.target === e.currentTarget) props.onClose() }}>
      <div className={`rz-dialog vu-dialog${props.wide ? ' vu-dialog--wide' : ''}`} role="dialog" aria-modal="true" aria-labelledby={`${props.id}-t`} ref={box}>
        <div className="rz-dialog__head">
          <h2 className="rz-dialog__title vu-grow" id={`${props.id}-t`}>{props.title}</h2>
          <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Close" title="Close" onClick={props.onClose}><X className="rz-icon" aria-hidden /></button>
        </div>
        <div className="rz-dialog__body vu-dialog__body">{props.children}</div>
        <div className="rz-dialog__foot">{props.foot}</div>
      </div>
    </div>
  )
}
