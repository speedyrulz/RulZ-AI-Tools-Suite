import { MemoryStick } from 'lucide-react'
import { displayName } from '@shared/modelLabels'
import { formatBytes } from '../../lib/format'
import { useModels } from '../../stores/models'
import { Button, Dialog } from '../ui'

/** "a", "a and b", "a, b and c". */
const andList = (names: string[]): string => (names.length < 2 ? (names[0] ?? '') : `${names.slice(0, -1).join(', ')} and ${names.at(-1)}`)

/** How long ago a time was, in words ("just now", "5 min ago", "2 h ago"). */
function ago(at: number): string {
  const min = Math.round((Date.now() - at) / 60_000)
  if (min < 1) return 'just now'
  if (min < 60) return `${min} min ago`
  const h = Math.round(min / 60)
  return h < 48 ? `${h} h ago` : `${Math.round(h / 24)} days ago`
}

/**
 * VRAM-aware auto-unload: a load from the window that would only fit in GPU memory after unloading idle models asks
 * here first (the models store opens it). Unload and load / Load anyway / Cancel. Focus starts on Cancel, so a stray
 * Enter never unloads anything.
 */
export function UnloadToLoadDialog() {
  const plan = useModels((s) => s.unloadPrompt)
  const answer = useModels((s) => s.answerUnloadPrompt)
  const labels = useModels((s) => s.labels)
  const name = (id: string, fallback: string): string => displayName({ id, name: fallback }, labels)
  const items = plan?.unload ?? []
  const target = plan ? name(plan.modelId, plan.modelName) : ''
  const total = items.reduce((sum, u) => sum + u.freesBytes, 0)
  return (
    <Dialog
      open={!!plan}
      onOpenChange={(o) => !o && answer('cancel')}
      title={plan ? `Unload ${andList(items.map((u) => name(u.modelId, u.modelName)))} to load ${target}?` : ''}
      footer={
        <>
          <Button autoFocus variant="ghost" onClick={() => answer('cancel')}>
            Cancel
          </Button>
          <Button variant="secondary" onClick={() => answer('anyway')}>
            Load anyway
          </Button>
          <Button variant="primary" onClick={() => answer('unload')}>
            Unload and load
          </Button>
        </>
      }
    >
      <div className="space-y-2.5 px-5 py-4 text-[13px] text-body">
        {plan?.changed && (
          <p className="rounded-md border border-warn/40 bg-warn/10 px-3 py-2 text-xs text-warn-text">
            What is loaded changed since you were asked, so these are the models to unload now.
          </p>
        )}
        <p>
          {target} does not fit in GPU memory next to the models that are loaded. Unloading these idle models, least recently used first, would make room:
        </p>
        <ul className="divide-y divide-border rounded-md border border-border bg-panel-2">
          {items.map((u) => (
            <li key={u.instanceId} className="flex items-center gap-2 px-3 py-2">
              <MemoryStick size={14} className="shrink-0 text-muted" />
              <span className="min-w-0 flex-1 truncate">{name(u.modelId, u.modelName)}</span>
              <span className="text-xs text-muted">
                frees about {formatBytes(u.freesBytes)}
                {u.gpus.length ? ` on GPU ${u.gpus.join(', ')}` : ''} · used {ago(u.lastUsedAt)}
              </span>
            </li>
          ))}
        </ul>
        {items.length > 1 && <p className="text-xs text-muted">About {formatBytes(total)} in all. These are estimates; free memory is read again before the load starts.</p>}
        <p className="text-xs text-muted">Load anyway loads it next to them, as before; it may not fit or may run partly on the CPU.</p>
      </div>
    </Dialog>
  )
}
