import {
  AlertCircle,
  ArrowDownToLine,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  Pause,
  Play,
  ShieldCheck,
  Trash2,
  X,
  XCircle
} from 'lucide-react'
import { useMemo, useState } from 'react'
import type { DiscoverDownload, DiscoverDownloadState } from '@shared/discover'
import { formatBytes } from '../../lib/format'
import { downloadSummary, isActiveDownload, useDiscover } from '../../stores/discover'
import { Badge, Button, Dialog, IconButton, ProgressBar } from '../ui'

const STATE_META: Record<DiscoverDownloadState, { label: string; tone: 'neutral' | 'accent' | 'warn' | 'danger' | 'ok'; icon: typeof Clock }> = {
  queued: { label: 'Queued', tone: 'neutral', icon: Clock },
  downloading: { label: 'Downloading', tone: 'accent', icon: ArrowDownToLine },
  paused: { label: 'Paused', tone: 'warn', icon: Pause },
  verifying: { label: 'Verifying', tone: 'accent', icon: ShieldCheck },
  done: { label: 'Done', tone: 'ok', icon: CheckCircle2 },
  failed: { label: 'Failed', tone: 'danger', icon: AlertCircle },
  cancelled: { label: 'Cancelled', tone: 'neutral', icon: XCircle }
}

interface DownloadGroup {
  key: string
  repo: string
  group: string
  items: DiscoverDownload[]
}

export function DownloadsPanel() {
  const downloads = useDiscover((s) => s.downloads)
  const pause = useDiscover((s) => s.pause)
  const resume = useDiscover((s) => s.resume)
  const cancel = useDiscover((s) => s.cancel)
  const clearFinished = useDiscover((s) => s.clearFinished)

  const [collapsed, setCollapsed] = useState(false)
  const [cancelTarget, setCancelTarget] = useState<DiscoverDownload | null>(null)

  const groups = useMemo<DownloadGroup[]>(() => {
    const map = new Map<string, DownloadGroup>()
    for (const d of downloads) {
      const key = `${d.repo}::${d.group}`
      const existing = map.get(key)
      if (existing) existing.items.push(d)
      else map.set(key, { key, repo: d.repo, group: d.group, items: [d] })
    }
    return [...map.values()]
  }, [downloads])

  const activeCount = useMemo(() => downloads.filter(isActiveDownload).length, [downloads])
  const summary = useMemo(() => downloadSummary(downloads), [downloads])
  const finishedCount = downloads.length - activeCount

  if (downloads.length === 0) return null

  return (
    <section aria-label="Downloads" className="shrink-0 border-t border-border bg-panel">
      <div className="flex items-center justify-between gap-3 px-5 py-2">
        <button
          type="button"
          className="flex items-center gap-2 text-xs font-semibold text-text hover:text-text"
          onClick={() => setCollapsed((c) => !c)}
        >
          {collapsed ? <ChevronUp size={14} className="text-muted" /> : <ChevronDown size={14} className="text-muted" />}
          <span>Downloads</span>
          <span className="font-normal text-muted tabular-nums">
            · {downloads.length} {downloads.length === 1 ? 'file' : 'files'}
            {summary ? ` (${summary})` : ''}
          </span>
        </button>

        {finishedCount > 0 && (
          <Button size="sm" variant="ghost" className="h-7 px-2 text-xs" onClick={() => void clearFinished()}>
            <Trash2 size={14} /> Clear finished
          </Button>
        )}
      </div>

      {!collapsed && (
        <div className="max-h-60 space-y-2 overflow-y-auto border-t border-border px-5 py-3">
          {groups.map((g) => (
            <div key={g.key} className="rounded-lg border border-border bg-bg/60 px-3 py-2">
              <div className="mb-1.5 flex items-center justify-between gap-2 text-[11px] text-faint">
                <span className="truncate font-medium text-muted" title={g.repo}>
                  {g.repo}
                </span>
                {g.items.length > 1 && <span className="shrink-0 tabular-nums">{g.items.length} files</span>}
              </div>
              <div className="divide-y divide-border/60">
                {g.items.map((d) => (
                  <DownloadRow
                    key={d.id}
                    item={d}
                    onPause={() => void pause(d.id)}
                    onResume={() => void resume(d.id)}
                    onCancel={() => setCancelTarget(d)}
                  />
                ))}
              </div>
            </div>
          ))}
        </div>
      )}

      <Dialog
        open={!!cancelTarget}
        onOpenChange={(open) => !open && setCancelTarget(null)}
        title="Cancel this download?"
        description="Any partial file saved so far will be moved to the Recycle Bin. Existing files in your models folder are not overwritten."
        footer={
          <>
            <Button variant="ghost" onClick={() => setCancelTarget(null)}>
              Keep downloading
            </Button>
            <Button
              variant="danger"
              onClick={async () => {
                const target = cancelTarget
                setCancelTarget(null)
                if (target) await cancel(target.id)
              }}
            >
              Cancel download
            </Button>
          </>
        }
      >
        {cancelTarget && <div className="px-5 py-3 font-mono text-xs break-all text-muted">{cancelTarget.name}</div>}
      </Dialog>
    </section>
  )
}

function DownloadRow({
  item,
  onPause,
  onResume,
  onCancel
}: {
  item: DiscoverDownload
  onPause: () => void
  onResume: () => void
  onCancel: () => void
}) {
  const meta = STATE_META[item.state]
  const Icon = meta.icon
  const showProgress = item.state === 'queued' || item.state === 'downloading' || item.state === 'paused' || item.state === 'verifying' || item.state === 'failed'
  const progressValue =
    item.bytesTotal > 0
      ? item.state === 'verifying'
        ? item.verifiedBytes / item.bytesTotal
        : item.bytesDone / item.bytesTotal
      : 0

  const canPause = item.state === 'queued' || item.state === 'downloading'
  const canResume = item.state === 'paused' || item.state === 'failed'
  const canCancel = isActiveDownload(item)

  return (
    <div className="flex items-start justify-between gap-3 py-2 first:pt-0.5 last:pb-0.5">
      <div className="min-w-0 flex-1 space-y-1">
        <div className="flex flex-wrap items-center gap-2">
          <span className="truncate text-xs font-medium text-text" title={item.localPath}>
            {item.name}
          </span>
          {item.role !== 'model' && (
            <Badge tone="neutral" className="h-5 px-2">
              {item.role === 'mmproj' ? 'Projector' : 'Draft'}
            </Badge>
          )}
          <Badge tone={meta.tone} className="h-5 px-2">
            <Icon size={12} /> {meta.label}
          </Badge>
        </div>

        {showProgress && (
          <div className="space-y-1">
            <ProgressBar
              value={progressValue}
              tone={item.state === 'failed' ? 'danger' : item.state === 'paused' ? 'warn' : 'accent'}
            />
            <div className="flex flex-wrap items-center gap-x-2 text-[11px] text-muted tabular-nums">
              {item.state === 'verifying' ? (
                <span>
                  Verified {formatBytes(item.verifiedBytes)} / {formatBytes(item.bytesTotal)}
                </span>
              ) : (
                <span>
                  {formatBytes(item.bytesDone)} / {formatBytes(item.bytesTotal)}
                </span>
              )}
              {item.state === 'downloading' && item.speedBps > 0 && <span>· {formatBytes(item.speedBps)}/s</span>}
            </div>
          </div>
        )}

        {item.state === 'failed' && item.error && <div className="text-xs text-danger">{item.error}</div>}
        {item.state === 'done' && item.verified === false && <div className="text-[11px] text-muted">Not checked against a hash.</div>}
        {item.note && <div className="text-[11px] text-muted">{item.note}</div>}
      </div>

      <div className="flex shrink-0 items-center gap-1">
        {canPause && (
          <IconButton size="sm" label="Pause download" className="size-7" onClick={onPause}>
            <Pause size={14} />
          </IconButton>
        )}
        {canResume && (
          <IconButton size="sm" label="Resume download" className="size-7" onClick={onResume}>
            <Play size={14} />
          </IconButton>
        )}
        {canCancel && (
          <IconButton size="sm" label="Cancel download" className="size-7" onClick={onCancel}>
            <X size={14} />
          </IconButton>
        )}
      </div>
    </div>
  )
}
