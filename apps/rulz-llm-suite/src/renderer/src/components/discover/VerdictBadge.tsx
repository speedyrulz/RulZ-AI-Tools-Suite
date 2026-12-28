import { AlertCircle, AlertTriangle, Ban, CheckCircle2, Download, HelpCircle, Loader2, RefreshCw, XCircle } from 'lucide-react'
import type { DiscoverFit } from '@shared/discover'
import type { VerdictEntry } from '../../stores/discover'
import { Badge, Button, IconButton } from '../ui'

const FIT_META: Record<DiscoverFit, { label: string; tone: 'ok' | 'warn' | 'danger' | 'neutral'; icon: typeof CheckCircle2 }> = {
  fits: { label: 'Fits', tone: 'ok', icon: CheckCircle2 },
  partial: { label: 'Partly on CPU', tone: 'warn', icon: AlertTriangle },
  wontFit: { label: "Won't fit", tone: 'danger', icon: XCircle },
  unknown: { label: 'Unknown', tone: 'neutral', icon: HelpCircle },
  afterDownload: { label: 'Fit known after download', tone: 'neutral', icon: Download },
  cannotRun: { label: "Can't run here", tone: 'danger', icon: Ban }
}

export function VerdictBadge({
  entry,
  onCheck,
  onRetry
}: {
  entry: VerdictEntry | undefined
  onCheck: () => void
  onRetry: () => void
}) {
  if (!entry) {
    return (
      <Button
        size="sm"
        variant="ghost"
        className="h-6 px-2 text-xs text-muted"
        onClick={(e) => {
          e.stopPropagation()
          onCheck()
        }}
      >
        Check fit
      </Button>
    )
  }

  if (entry.status === 'loading') {
    return (
      <Badge tone="neutral">
        <Loader2 size={12} className="animate-spin" /> Checking…
      </Badge>
    )
  }

  if (entry.status === 'error') {
    return (
      <div className="flex flex-col items-end gap-1">
        <div className="flex items-center gap-1">
          <Badge tone="danger">
            <AlertCircle size={12} /> Check failed
          </Badge>
          <IconButton
            size="sm"
            label="Retry fit check"
            className="size-6"
            onClick={(e) => {
              e.stopPropagation()
              onRetry()
            }}
          >
            <RefreshCw size={14} />
          </IconButton>
        </div>
        <div className="max-w-xs text-right text-[11px] text-danger">{entry.error}</div>
      </div>
    )
  }

  const { verdict } = entry
  const meta = FIT_META[verdict.state]
  const Icon = meta.icon

  return (
    <div className="flex flex-col items-end gap-0.5">
      <Badge tone={meta.tone}>
        <Icon size={12} /> {meta.label}
      </Badge>
      <div className="max-w-xs text-right text-[11px] leading-snug text-muted">
        {verdict.reason}
        {verdict.basis === 'fileSize' && <span className="text-faint"> (estimated from file size)</span>}
      </div>
    </div>
  )
}
