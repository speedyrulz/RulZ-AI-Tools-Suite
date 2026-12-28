import { dismiss, useToasts } from './toast'
import * as I from './icons'

export function Toasts() {
  const list = useToasts()
  if (!list.length) return null
  return (
    <div className="rz-toasts" role="status" aria-live="polite">
      {list.map((t) => (
        <div key={t.id} className={`rz-toast rz-toast--${t.tone}`}>
          {t.tone === 'error' ? <I.Warn className="rz-icon" aria-hidden /> : t.tone === 'info' ? <I.Info className="rz-icon" aria-hidden /> : <I.Check className="rz-icon" aria-hidden />}
          <span>{t.text}</span>
          {t.action && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => { dismiss(t.id); t.action?.run() }}>{t.action.label}</button>}
          <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Dismiss" title="Dismiss" onClick={() => dismiss(t.id)}><I.X className="rz-icon" aria-hidden /></button>
        </div>
      ))}
    </div>
  )
}
