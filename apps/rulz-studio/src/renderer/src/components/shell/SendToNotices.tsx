import { AlertTriangle, CheckCircle2, Info, X } from 'lucide-react'
import { useEffect } from 'react'
import { useSendTo, type SendNotice } from '../../stores/sendTo'
import { Button, IconButton } from '../ui'

/** An "added" message goes by itself after this long; one that needs the user (a button, a warning) stays until dismissed. */
const OK_SHOWN_MS = 12_000

function Notice({ notice }: { notice: SendNotice }) {
  const retry = useSendTo((s) => s.retry)
  const open = useSendTo((s) => s.openInCreate)
  const dismiss = useSendTo((s) => s.dismiss)
  useEffect(() => {
    if (notice.tone !== 'ok') return
    const t = window.setTimeout(() => void dismiss(notice.id), OK_SHOWN_MS)
    return () => window.clearTimeout(t)
  }, [notice.id, notice.tone, dismiss])
  const Icon = notice.tone === 'ok' ? CheckCircle2 : notice.tone === 'warn' ? AlertTriangle : Info
  const color = notice.tone === 'ok' ? 'text-ok' : notice.tone === 'warn' ? 'text-warn-text' : 'text-muted'
  return (
    <div className="flex items-start gap-3 rounded-xl border border-border bg-panel p-3 shadow-lg">
      <Icon size={18} className={`mt-0.5 shrink-0 ${color}`} />
      <div className="min-w-0 flex-1 text-[13px]">
        <p className="break-words">{notice.text}</p>
        {notice.hint && <p className="mt-1 text-xs break-words text-muted">{notice.hint}</p>}
      </div>
      {notice.action && (
        <Button size="sm" onClick={() => void (notice.action === 'retry' ? retry(notice.id) : open(notice.id))}>
          {notice.action === 'retry' ? 'Try again' : 'Open in Create'}
        </Button>
      )}
      <IconButton label="Dismiss" className="size-8" onClick={() => void dismiss(notice.id)}>
        <X size={16} />
      </IconButton>
    </div>
  )
}

/**
 * What came of a LoRA that another RulZ app handed over (Send to). Fixed above the pages and above an open window
 * (pointer-events-auto: an open window blocks the rest of the page), so a message is never hidden by one. Messages with a
 * button are never dropped, so the list can grow taller than the window: it scrolls then.
 */
export function SendToNotices() {
  const notices = useSendTo((s) => s.notices)
  if (notices.length === 0) return null
  return (
    <div
      data-send-notice
      role="status"
      aria-live="polite"
      className="pointer-events-auto fixed top-14 left-1/2 z-[60] flex max-h-[calc(100vh-72px)] w-[min(640px,calc(100vw-32px))] -translate-x-1/2 flex-col gap-2 overflow-y-auto"
    >
      {notices.map((n) => (
        <Notice key={n.id} notice={n} />
      ))}
    </div>
  )
}
