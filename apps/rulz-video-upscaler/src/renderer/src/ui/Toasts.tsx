import { useEffect } from 'react'
import { X } from 'lucide-react'
import type { Store, Toast } from '../store'

function One(props: { store: Store; toast: Toast }): React.JSX.Element {
  const { store, toast } = props
  useEffect(() => {
    // A problem stays until it is closed: it says what to do next.
    if (toast.tone === 'error') return
    const timer = setTimeout(() => store.closeToast(toast.id), 7000)
    return () => clearTimeout(timer)
  }, [store, toast])
  return (
    <div className={`rz-toast${toast.tone === 'error' ? ' rz-toast--error' : ''}`} role={toast.tone === 'error' ? 'alert' : undefined}>
      <span>{toast.text}</span>
      <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Close this message" onClick={() => store.closeToast(toast.id)}><X className="rz-icon" aria-hidden /></button>
    </div>
  )
}

export function Toasts(props: { store: Store; toasts: Toast[] }): React.JSX.Element {
  return <div className="vu-toasts" aria-live="polite">{props.toasts.map((t) => <One key={t.id} store={props.store} toast={t} />)}</div>
}
