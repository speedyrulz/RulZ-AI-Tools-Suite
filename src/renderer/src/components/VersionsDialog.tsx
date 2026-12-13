import { Loader2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { AppView, VersionList, VersionOffer } from '@shared/types'
import { versionConfirm } from '@shared/versions'
import { invoke, errorMessage } from '../lib/api'
import { formatDate } from '../lib/format'
import { act } from '../stores/apps'
import { knownVersionText } from './AppCard'
import { Badge, Button, Dialog } from './ui'

/**
 * "Other versions" on an app's page: the newest releases of the app, each with Install this version. The list is asked
 * for when the dialog opens (GitHub allows 60 requests an hour without a token), not with the page.
 */
export function VersionsDialog({ view, onClose }: { view: AppView; onClose: () => void }) {
  const { app, installed } = view
  const [list, setList] = useState<VersionList | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [confirm, setConfirm] = useState<VersionOffer | null>(null)

  useEffect(() => {
    let current = true
    invoke('apps:versions', app.id).then(
      (l) => current && setList(l),
      (e) => current && setError(errorMessage(e))
    )
    return () => {
      current = false
    }
  }, [app.id])

  if (confirm) {
    const lines = versionConfirm(app.name, confirm, installed ? knownVersionText(view) : null)
    return (
      <Dialog
        open
        onOpenChange={(o) => !o && onClose()}
        title={`Install ${app.name} ${confirm.version}?`}
        footer={
          <>
            <Button variant="ghost" onClick={() => setConfirm(null)}>
              Back
            </Button>
            <Button
              variant="primary"
              onClick={() => {
                onClose()
                void act(() => invoke('apps:installVersion', app.id, confirm.tag))
              }}
            >
              Install {confirm.version}
            </Button>
          </>
        }
      >
        <div className="space-y-3 text-[13px] text-muted">
          {lines.map((line) => (
            <p key={line}>{line}</p>
          ))}
        </div>
      </Dialog>
    )
  }

  return (
    <Dialog
      open
      onOpenChange={(o) => !o && onClose()}
      title="Other versions"
      description={`The newest releases of ${app.name}. Installing one keeps your files and settings in its folder.`}
      className="w-[640px]"
      footer={
        <Button variant="ghost" onClick={onClose}>
          Close
        </Button>
      }
    >
      {error ? (
        <p className="text-[13px] text-danger-text">{error}</p>
      ) : !list ? (
        <p className="flex items-center gap-2 text-[13px] text-muted">
          <Loader2 className="size-4 animate-spin text-accent" /> Asking GitHub for the releases…
        </p>
      ) : list.rows.length === 0 ? (
        <p className="text-[13px] text-muted">No other version of {app.name} can be installed from here.</p>
      ) : (
        <ul className="space-y-2">
          {list.rows.map((r) => (
            <li key={r.tag} className="flex items-start gap-3 rounded-lg border border-border bg-panel-2 px-3.5 py-2.5">
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-[family-name:var(--font-display)] text-[14px] font-semibold text-text">{r.version}</span>
                  {r.installed && <Badge tone="ok">Installed</Badge>}
                  {r.newest && <Badge>Newest</Badge>}
                  <span className="text-xs text-faint">{formatDate(r.date)}</span>
                </div>
                {r.line && <p className="mt-0.5 truncate text-[13px] text-muted">{r.line}</p>}
              </div>
              {!r.installed && (
                <Button size="sm" className="self-center" onClick={() => setConfirm(r)}>
                  Install this version
                </Button>
              )}
            </li>
          ))}
        </ul>
      )}
      {list?.truncated && <p className="mt-3 text-xs text-faint">Older versions not shown: only the newest releases could be looked up.</p>}
    </Dialog>
  )
}
