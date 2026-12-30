import type { ModelsReport, ServerModelsReport } from '@shared/modelsCheck'
import { ExternalLink, FolderOpen, RefreshCw } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { api } from '../../lib/api'
import { formatDateTime } from '../../lib/format'
import { downloadText, readinessText, sortedRecipes, summaryText, totalText } from '../../lib/modelsCheck'
import { guard } from '../../lib/notify'
import { Badge, Button, Card, StatusChip } from '../ui'

function ServerReport({ report }: { report: ServerModelsReport }) {
  const rows = sortedRecipes(report.recipes)
  const allReady = report.online && report.recipes.length > 0 && rows.every((r) => r.ok)
  const tone = !report.online ? 'warn' : allReady ? 'ok' : 'warn'
  return (
    <li className="space-y-3 rounded-lg border border-border bg-panel-2 p-3" aria-label={`Models on ${report.name}`}>
      <div className="flex flex-wrap items-center gap-3">
        <span className="min-w-0 flex-1 text-[13px] font-medium">{report.name}</span>
        <StatusChip tone={tone} label={summaryText(report)} />
        {report.modelsFolder && (
          <Button size="sm" disabled={!report.canOpenFolder} onClick={() => void guard(() => api().modelsCheck.openFolder(report.serverId))}>
            <FolderOpen size={14} />
            Open models folder
          </Button>
        )}
      </div>
      {report.modelsFolder && !report.canOpenFolder && (
        <p className="text-xs text-faint">
          The folder {report.modelsFolder} is not there now (the drive may be missing).
        </p>
      )}
      {report.online && (
        <ul className="space-y-1">
          {rows.map((r) => (
            <li key={`${r.recipeId}/${r.variantId}`} className="flex flex-wrap items-baseline gap-x-3 text-[13px]">
              <span className="font-medium">{r.label}</span>
              <span className={r.ok ? 'text-ok-text' : 'text-warn-text'}>{readinessText(r)}</span>
            </li>
          ))}
        </ul>
      )}
      {report.missingFiles.length > 0 && (
        <div className="space-y-2">
          <div className="text-[13px] font-medium">Missing model files</div>
          <ul className="space-y-2">
            {report.missingFiles.map((f) => (
              <li key={`${f.folder}/${f.file}`} className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-md border border-border bg-panel p-2">
                <div className="min-w-0 flex-1">
                  <code className="font-mono text-xs break-all">
                    models/{f.folder}/{f.file}
                  </code>
                  <div className="text-xs text-faint">Used by {f.recipes.join(', ')}</div>
                  <div className="text-xs text-muted">{downloadText(f)}</div>
                </div>
                {f.download?.gated && <Badge tone="warn">Licence click needed</Badge>}
                {f.download && (
                  <Button size="sm" onClick={() => void guard(() => api().app.openExternal(f.download!.url))}>
                    <ExternalLink size={14} />
                    Open on Hugging Face
                  </Button>
                )}
              </li>
            ))}
          </ul>
          <p className="text-xs text-muted">{totalText(report)}</p>
        </div>
      )}
    </li>
  )
}

/** Which recipes each of the user's own servers can run, and exactly which model files are missing and where to get them. */
export function ModelsCheckSection() {
  const [report, setReport] = useState<ModelsReport | undefined>(undefined)
  const [busy, setBusy] = useState(false)
  /** Counts checks, so a slow one cannot put older answers back on screen. */
  const ticket = useRef(0)

  const run = async (): Promise<void> => {
    const mine = ++ticket.current
    setBusy(true)
    const r = await guard(() => api().modelsCheck.run())
    if (mine !== ticket.current) return
    if (r) setReport(r)
    setBusy(false)
  }
  useEffect(() => {
    void run()
    return () => {
      ticket.current++
    }
  }, [])

  return (
    <Card
      title="Models"
      description="Which recipes each server can run, and which model files are missing. RulZ Render only asks the servers; it downloads nothing."
      actions={
        <Button size="sm" disabled={busy} onClick={() => void run()}>
          <RefreshCw size={14} className={busy ? 'animate-spin' : undefined} />
          Refresh
        </Button>
      }
    >
      {report === undefined ? (
        <p className="text-[13px] text-muted">{busy ? 'Checking...' : 'The check did not run.'}</p>
      ) : report.servers.length === 0 ? (
        <p className="text-[13px] text-muted">No servers to check. A rented card is handled on the Rental page.</p>
      ) : (
        <>
          <ul className="space-y-3">
            {report.servers.map((s) => (
              <ServerReport key={s.serverId} report={s} />
            ))}
          </ul>
          <p className="mt-3 text-xs text-faint">Checked {formatDateTime(report.checkedAt)}</p>
        </>
      )}
    </Card>
  )
}
