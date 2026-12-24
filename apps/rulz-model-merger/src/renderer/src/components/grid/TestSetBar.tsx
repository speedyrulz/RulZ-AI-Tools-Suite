import { AlertTriangle, FolderOpen, Pencil, RefreshCw, Save, Trash2 } from 'lucide-react'
import { useEffect, useState, type ReactNode } from 'react'
import { useShallow } from 'zustand/react/shallow'
import { TEST_SET_NAME_MAX, testSetNameProblem } from '@shared/testSets'
import { testSetMessage, testSetReasons } from '../../lib/testSets'
import { useGrid } from '../../stores/grid'
import { useTestSets } from '../../stores/testSets'
import { Button, Card, Dialog, Field, Input, SELECT_CLASS, Tooltip } from '../ui'

/**
 * A button of the bar. Off is aria-disabled, not disabled, and the tree is the same either way, so the keyboard keeps its
 * focus and reaches the tooltip with the reason.
 */
export function BarButton({ reason, hint, onClick, children }: { reason: string | null; hint: string; onClick: () => void; children: ReactNode }) {
  return (
    <Tooltip content={reason ?? hint}>
      <Button
        size="sm"
        aria-disabled={reason !== null || undefined}
        className="aria-disabled:cursor-not-allowed aria-disabled:opacity-45 aria-disabled:hover:bg-panel-2"
        onClick={() => {
          if (reason === null) onClick()
        }}
      >
        {children}
      </Button>
    </Tooltip>
  )
}

function Warning({ children }: { children: ReactNode }) {
  return (
    <p className="mt-3 flex items-start gap-1.5 text-[13px] break-words text-warn-text" role="status">
      <AlertTriangle size={14} className="mt-0.5 shrink-0" />
      {children}
    </p>
  )
}

/** The name dialog of Save as and Rename. */
function NameDialog({ mode, onClose }: { mode: 'save' | 'rename' | null; onClose: () => void }) {
  const sets = useTestSets((s) => s.sets)
  const selectedId = useTestSets((s) => s.selectedId)
  const busy = useTestSets((s) => s.busy)
  const [name, setName] = useState('')
  useEffect(() => {
    const t = useTestSets.getState()
    setName(mode === 'rename' ? (t.sets.find((s) => s.id === t.selectedId)?.name ?? '') : '')
  }, [mode])
  const problem = testSetNameProblem(name, sets, mode === 'rename' ? selectedId : null)
  const submit = async (): Promise<void> => {
    if (problem || busy) return
    const t = useTestSets.getState()
    if (await (mode === 'rename' ? t.rename(name) : t.saveAs(name))) onClose()
  }
  return (
    <Dialog
      open={mode !== null}
      onOpenChange={(o) => {
        if (!o) onClose()
      }}
      title={mode === 'rename' ? 'Rename test set' : 'Save test set'}
      footer={
        <>
          <Button onClick={onClose}>Cancel</Button>
          <Button variant="primary" disabled={problem !== null || busy} onClick={() => void submit()}>
            {mode === 'rename' ? 'Rename' : 'Save'}
          </Button>
        </>
      }
    >
      <Field label="Name" hint={problem ?? undefined}>
        <Input
          autoFocus
          aria-label="Name"
          maxLength={TEST_SET_NAME_MAX}
          value={name}
          onChange={(e) => setName(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') void submit()
          }}
        />
      </Field>
    </Dialog>
  )
}

/** Saved workflows and rows, at the top of the Sweep page's setup. */
export function TestSetBar() {
  const form = useGrid(
    useShallow((s) => ({ template: s.template, loadingTemplate: s.loadingTemplate, rowKind: s.rowKind, prompts: s.prompts, seed: s.seed, seeds: s.seeds }))
  )
  const { sets, selectedId, notice, locked, busy, mark } = useTestSets(
    useShallow((s) => ({ sets: s.sets, selectedId: s.selectedId, notice: s.notice, locked: s.locked, busy: s.busy, mark: s.mark }))
  )
  const [naming, setNaming] = useState<'save' | 'rename' | null>(null)
  const [deleting, setDeleting] = useState(false)
  const [updating, setUpdating] = useState(false)

  useEffect(() => {
    void useTestSets.getState().refresh()
  }, [])

  const selected = sets.find((s) => s.id === selectedId)
  const reasons = testSetReasons(form, { count: sets.length, selected: !!selected, locked, busy })
  const message = testSetMessage(mark, form.template)
  // Why nothing can be saved is also written out, as under the Start button.
  const why = locked ?? (busy ? null : reasons.saveAs)

  return (
    <Card title="Test set" description="A saved workflow with its prompts or seeds. The setting, its values and the merge are not part of it.">
      <div className="flex flex-wrap items-center gap-2">
        <select
          aria-label="Saved test sets"
          className={`${SELECT_CLASS} max-w-72 min-w-48 flex-1`}
          value={selected?.id ?? ''}
          disabled={sets.length === 0}
          onChange={(e) => useTestSets.getState().select(e.target.value || null)}
        >
          <option value="">{sets.length === 0 ? 'No test sets yet' : 'Choose a test set'}</option>
          {[...sets]
            .sort((a, b) => a.name.localeCompare(b.name))
            .map((s) => (
              <option key={s.id} value={s.id}>
                {s.name}
              </option>
            ))}
        </select>
        <BarButton reason={reasons.load} hint="Put the chosen set on this page" onClick={() => void useTestSets.getState().load()}>
          <FolderOpen size={14} />
          Load
        </BarButton>
        <BarButton reason={reasons.saveAs} hint="Save what is on this page as a new set" onClick={() => setNaming('save')}>
          <Save size={14} />
          Save as
        </BarButton>
        <BarButton reason={reasons.update} hint="Save what is on this page over the chosen set" onClick={() => setUpdating(true)}>
          <RefreshCw size={14} />
          Update
        </BarButton>
        <BarButton reason={reasons.rename} hint="Rename the chosen set" onClick={() => setNaming('rename')}>
          <Pencil size={14} />
          Rename
        </BarButton>
        <BarButton reason={reasons.delete} hint="Delete the chosen set" onClick={() => setDeleting(true)}>
          <Trash2 size={14} />
          Delete
        </BarButton>
      </div>
      {why && <p className="mt-2 text-xs text-muted">{locked ? why : `Save as is off: ${why}`}</p>}
      {message && <Warning>{message}</Warning>}
      {notice && <Warning>{notice}</Warning>}
      <NameDialog mode={naming} onClose={() => setNaming(null)} />
      <Dialog
        open={updating}
        onOpenChange={setUpdating}
        title="Update this test set?"
        footer={
          <>
            <Button onClick={() => setUpdating(false)}>Keep it</Button>
            <Button
              variant="danger"
              onClick={() => {
                setUpdating(false)
                void useTestSets.getState().update()
              }}
            >
              <RefreshCw size={14} />
              Update set
            </Button>
          </>
        }
      >
        <p className="text-[13px] break-words text-muted">
          &quot;{selected?.name}&quot; gets the workflow and the prompts or seeds that are on the page now. What it held before is replaced.
        </p>
      </Dialog>
      <Dialog
        open={deleting}
        onOpenChange={setDeleting}
        title="Delete this test set?"
        footer={
          <>
            <Button onClick={() => setDeleting(false)}>Keep it</Button>
            <Button
              variant="danger"
              onClick={() => {
                setDeleting(false)
                void useTestSets.getState().remove()
              }}
            >
              <Trash2 size={14} />
              Delete set
            </Button>
          </>
        }
      >
        <p className="text-[13px] break-words text-muted">&quot;{selected?.name}&quot; is removed from the app. The workflow file stays where it is.</p>
      </Dialog>
    </Card>
  )
}
