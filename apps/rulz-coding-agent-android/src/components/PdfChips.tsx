import { File, FileText, Image, RotateCw, X } from 'lucide-react'
import type { PdfAttachment } from '@shared/pdf'
import { formatBytes } from '../lib/format'
import { usePdf } from '../stores/pdf'
import { useSending } from '../stores/sending'
import { Button, IconButton, Spinner } from './ui'

/** A PDF or a picture in a sent message: name, then pages (a picture: its size in pixels) and file size. The phone shows a picture as a chip, with no thumbnail. */
export function SentPdfChip({ pdf }: { pdf: PdfAttachment }) {
  const image = pdf.kind === 'image'
  const Icon = image ? Image : FileText
  return (
    <span className="flex max-w-full min-w-0 items-center gap-2 rounded-xl border border-border bg-panel px-2.5 py-1.5 text-[13px] text-text">
      <Icon size={15} className="shrink-0 text-muted" aria-hidden />
      <span className="min-w-0 truncate">{pdf.name}</span>
      <span className="shrink-0 text-faint tabular-nums">
        {image ? (pdf.width && pdf.height ? `${pdf.width}×${pdf.height} · ` : '') : `${pdf.pages} ${pdf.pages === 1 ? 'page' : 'pages'} · `}
        {formatBytes(pdf.bytes)}
      </span>
    </span>
  )
}

/** The PDFs and pictures waiting to go with the next message, above the text box. One that is on its way with a message can't be taken out. */
export function PdfChips() {
  const onItsWay = useSending((s) => s.files)
  const chips = usePdf((s) => s.chips)
  const remove = usePdf((s) => s.remove)
  const retry = usePdf((s) => s.retry)
  if (!chips.length) return null
  return (
    <ul className="mb-2.5 max-h-[40vh] space-y-2 overflow-y-auto" aria-label="Files to send">
      {chips.map((c) => {
        const uploading = c.state !== 'ready' && c.state !== 'error'
        const Icon = c.kind === 'image' ? Image : c.kind === 'pdf' ? FileText : File
        const pct = c.bytes ? Math.round((c.sent / c.bytes) * 100) : 0
        return (
          <li key={c.key} className="flex items-center gap-1 rounded-xl border border-border bg-panel-2 pl-3">
            <Icon size={16} className="shrink-0 text-muted" aria-hidden />
            <div className="min-w-0 flex-1 py-1.5 text-[13px]">
              <div className="flex items-baseline gap-2">
                <span className="min-w-0 truncate">{c.name}</span>
                <span className="shrink-0 text-faint tabular-nums">
                  {c.attachment && c.kind !== 'image' ? `${c.attachment.pages} ${c.attachment.pages === 1 ? 'page' : 'pages'} · ` : ''}
                  {/* A picture's size is told once it is made small: that is what is sent. */}
                  {c.bytes > 0 && formatBytes(c.bytes)}
                </span>
              </div>
              {uploading && (
                <div className="mt-1 flex items-center gap-2 text-faint" role="status">
                  <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-track">
                    <div className="h-full rounded-full bg-accent transition-all" style={{ width: `${pct}%` }} />
                  </div>
                  <span className="tabular-nums">{c.state === 'queued' ? 'Waiting' : c.state === 'preparing' ? 'Preparing' : `${pct}%`}</span>
                  {c.state !== 'queued' && <Spinner className="shrink-0" />}
                </div>
              )}
              {c.state === 'error' && (
                <div className="mt-1 flex flex-wrap items-center gap-x-2" role="alert">
                  <span className="min-w-0 text-danger-text">{c.error}</span>
                  {!c.final && (
                    <Button size="sm" variant="ghost" className="-ml-2" onClick={() => retry(c.key)}>
                      <RotateCw size={14} aria-hidden /> Try again
                    </Button>
                  )}
                </div>
              )}
              {c.note && <div className="mt-1 text-danger-text">{c.note}</div>}
            </div>
            <IconButton label={uploading ? `Cancel sending ${c.name}` : `Remove ${c.name}`} disabled={!!c.attachment && onItsWay.includes(c.attachment.id)} onClick={() => void remove(c.key)}>
              <X size={18} />
            </IconButton>
          </li>
        )
      })}
    </ul>
  )
}
