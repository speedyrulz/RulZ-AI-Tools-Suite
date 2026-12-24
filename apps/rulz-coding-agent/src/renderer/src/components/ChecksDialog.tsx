import { ListChecks, Play, Trash2 } from 'lucide-react'
import { useCallback, useEffect, useState } from 'react'
import { toast } from 'sonner'
import type { SavedCheckInfo } from '@shared/types'
import { errorMessage, invoke } from '../lib/api'
import { formatWhen } from '../lib/format'
import { useBusy, useWorkspace } from '../stores/workspace'
import { Badge, Button, Dialog } from './ui'

const pageText = (c: SavedCheckInfo): string => (c.pageKind === 'server' ? `${c.page} on your app's server` : c.page)

function LastResult({ check }: { check: SavedCheckInfo }) {
  const last = check.last
  if (!last) return <Badge>Not run since the last undo</Badge>
  const label = last.result === 'works' ? 'Works' : last.result === 'broken' ? 'Broken' : 'Could not run'
  const tone = last.result === 'works' ? 'ok' : last.result === 'broken' ? 'danger' : 'warn'
  return (
    <span className="flex min-w-0 items-center gap-1.5" title={last.detail}>
      <Badge tone={tone}>{label}</Badge>
      <span className="truncate">{formatWhen(last.at, 'today')}</span>
    </span>
  )
}

/**
 * "Keep what works working": the project's saved checks, with their last results. The app runs them by itself after
 * each task that changes files; here they can be run now (a small task of its own) or deleted.
 */
export function ChecksDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const project = useWorkspace((s) => s.project)
  const running = useBusy()
  // Changes when a task or one of its steps ends or is undone, not with every piece of command output (which replaces the tasks too).
  const changes = useWorkspace((s) =>
    open ? s.tasks.map((t) => `${t.id}:${t.outcome}:${t.undone ? 1 : 0}:${t.steps.filter((x) => x.status !== 'running' && x.status !== 'waiting').length}`).join('|') : ''
  )
  const [checks, setChecks] = useState<SavedCheckInfo[] | null>(null)
  const [confirm, setConfirm] = useState<SavedCheckInfo | null>(null)

  const load = useCallback(async () => {
    if (!project) return
    try {
      setChecks(await invoke('checks:list', project.path))
    } catch (e) {
      toast.error(errorMessage(e))
    }
  }, [project])

  // Read again when it opens, whenever a step or a task ends and when Undo changes the tasks (checks are saved, run and undone with them).
  useEffect(() => {
    if (open) void load()
    else setConfirm(null)
  }, [open, running, changes, load])

  const run = async (ids?: string[]): Promise<void> => {
    if (!project) return
    try {
      await invoke('checks:run', project.path, ids)
      onOpenChange(false)
    } catch (e) {
      toast.error(errorMessage(e))
    }
  }

  const remove = async (c: SavedCheckInfo): Promise<void> => {
    if (!project) return
    setConfirm(null)
    try {
      await invoke('checks:delete', project.path, c.id)
      await load()
    } catch (e) {
      toast.error(errorMessage(e))
    }
  }

  if (confirm) {
    return (
      <Dialog
        open={open}
        onOpenChange={onOpenChange}
        title="Delete this check?"
        footer={
          <>
            <Button onClick={() => setConfirm(null)}>Cancel</Button>
            <Button variant="danger" disabled={running} onClick={() => void remove(confirm)}>
              <Trash2 size={14} /> Delete
            </Button>
          </>
        }
      >
        <p className="px-5 py-4 text-sm text-muted">
          <b className="text-text">“{confirm.name}”</b> won’t run any more after your tasks. Undo doesn’t bring back a check you delete here.
        </p>
      </Dialog>
    )
  }

  const list = checks ?? []
  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      title="Saved checks"
      description="Short checks of features that worked. After every task that changes files, I run them and tell you what still works and what broke."
      className="w-[min(680px,calc(100vw-48px))]"
      footer={
        <>
          {running && <span className="mr-auto text-[12px] text-faint">Wait for the task or second look to finish to run or delete checks.</span>}
          <Button onClick={() => onOpenChange(false)}>Close</Button>
          <Button variant="primary" disabled={running || !list.length} onClick={() => void run()}>
            <Play size={14} /> Run all now
          </Button>
        </>
      }
    >
      <div className="max-h-[60vh] overflow-y-auto p-2" data-testid="checks-list">
        {checks && !list.length && (
          <p className="flex items-start gap-2 px-3 py-4 text-sm text-faint">
            <ListChecks size={16} className="mt-0.5 shrink-0" />
            No saved checks yet. When I get a feature of a web app working, I save a short check for it here.
          </p>
        )}
        {open && list.map((c) => (
          <div key={c.id} className="flex items-center gap-3 rounded-lg px-3 py-2.5 hover:bg-hover" data-testid="check-row">
            <div className="min-w-0 flex-1">
              <span className="block truncate text-[14px]">{c.name}</span>
              <span className="mt-0.5 flex min-w-0 flex-wrap items-center gap-1.5 text-[11px] text-faint">
                <span className="truncate">{pageText(c)}</span>
                <span>·</span>
                <LastResult check={c} />
              </span>
              {c.last && c.last.result !== 'works' && <span className="mt-0.5 block truncate text-[11px] text-muted">{c.last.detail}</span>}
            </div>
            <Button size="sm" disabled={running} onClick={() => void run([c.id])}>
              <Play size={13} /> Run now
            </Button>
            <Button size="sm" disabled={running} aria-label={`Delete the check ${c.name}`} onClick={() => setConfirm(c)}>
              <Trash2 size={13} /> Delete
            </Button>
          </div>
        ))}
      </div>
    </Dialog>
  )
}
