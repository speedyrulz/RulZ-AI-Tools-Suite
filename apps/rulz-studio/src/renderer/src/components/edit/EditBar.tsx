import { AlertTriangle, Loader2, Wand2 } from 'lucide-react'
import { useMemo } from 'react'
import { canGenerate, missingLines, serverLabel, visibleChecks } from '../../lib/create'
import { EMPTY_MASK_MESSAGE, NO_SOURCE_MESSAGE, TAB_ACTIONS } from '../../lib/edit'
import { useCardView } from '../../stores/cards'
import { useEdit } from '../../stores/edit'
import { useServers } from '../../stores/servers'
import { Button } from '../ui'

/** The one red button of the page, with what stops a server from running the recipe. */
export function EditBar() {
  const tab = useEdit((s) => s.tab)
  const recipeId = useEdit((s) => s.recipeId)
  const source = useEdit((s) => s.source)
  const maskPainted = useEdit((s) => s.maskPainted)
  const checks = useEdit((s) => s.checks)
  const gpu = useEdit((s) => s.gpu)
  const submitting = useEdit((s) => s.submitting)
  const start = useEdit((s) => s.start)
  const servers = useServers((s) => s.servers)
  const statuses = useServers((s) => s.statuses)
  const view = useCardView(gpu)
  const { effective, hasTarget } = view
  const names = useMemo(() => {
    const byId = new Map(statuses.map((s) => [s.id, s]))
    return Object.fromEntries(servers.map((s) => [s.id, serverLabel(s, byId.get(s.id))]))
  }, [servers, statuses])
  const lines = checks ? missingLines(visibleChecks(checks, effective), names) : []
  const hint = !source ? NO_SOURCE_MESSAGE : tab === 'inpaint' && !maskPainted ? EMPTY_MASK_MESSAGE : null
  const allowed = canGenerate(checks, effective) && hasTarget && !!recipeId && !!source && !(tab === 'inpaint' && !maskPainted)

  return (
    <div className="space-y-2 border-t border-border bg-panel p-4">
      {lines.length > 0 && (
        <div className="space-y-1 text-xs text-warn-text">
          {lines.map((l) => (
            <p key={l} className="flex items-start gap-1.5">
              <AlertTriangle size={14} className="mt-px shrink-0" />
              {l}
            </p>
          ))}
          <p className="text-faint">
            {view.onRental
              ? 'The rental can only get the models RulZ Render knows. Choose another card or model.'
              : "Install missing files with RulZFlow's Missing models window."}
          </p>
        </div>
      )}
      {!hasTarget && (
        <p className="flex items-center gap-1.5 text-xs text-danger-text">
          <AlertTriangle size={14} />
          No server is running. Start one with RulZ ComfyUI Launcher.
        </p>
      )}
      {hint && <p className="text-center text-xs text-faint">{hint}</p>}
      <Button variant="primary" size="lg" className="w-full" disabled={!allowed || submitting} onClick={() => void start()}>
        {submitting ? <Loader2 size={16} className="animate-spin" /> : <Wand2 size={16} />}
        {TAB_ACTIONS[tab]}
      </Button>
      <p className="text-center text-xs text-faint">Ctrl+Enter</p>
    </div>
  )
}
