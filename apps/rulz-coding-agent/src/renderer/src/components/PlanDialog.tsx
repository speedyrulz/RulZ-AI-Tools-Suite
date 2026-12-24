import { useState } from 'react'
import { MAX_PLAN_CHARS as MAX_CHARS } from '@shared/defaults'
import { useBusy, useWorkspace } from '../stores/workspace'
import { Button, Dialog, Textarea } from './ui'

/** "Review my plan": the plan of a "Plan first" task in a box the owner can change; "Build this" starts building what it says. */
export function PlanDialog({ taskId, proposal, open, onOpenChange }: { taskId: string; proposal: string; open: boolean; onOpenChange: (open: boolean) => void }) {
  // The owner's changes live in the store, so closing the box or an update from the app doesn't reset them.
  const text = useWorkspace((s) => s.planEdits[taskId] ?? proposal)
  const setPlanEdit = useWorkspace((s) => s.setPlanEdit)
  const running = useBusy()
  const buildPlan = useWorkspace((s) => s.buildPlan)
  const [starting, setStarting] = useState(false)
  const length = text.trim().length
  // Never cut without a word: the owner shortens it.
  const over = length - MAX_CHARS

  const build = async (): Promise<void> => {
    setStarting(true)
    try {
      if (await buildPlan(taskId, text.trim())) onOpenChange(false)
    } finally {
      setStarting(false)
    }
  }

  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      title="Review my plan"
      description="Change anything you like. Nothing is built until you press Build this."
      className="w-[min(640px,calc(100vw-48px))]"
      footer={
        <>
          <Button onClick={() => onOpenChange(false)}>Close</Button>
          <Button variant="primary" disabled={!length || over > 0 || running || starting} onClick={() => void build()}>
            Build this
          </Button>
        </>
      }
    >
      <div className="px-5 py-4">
        <Textarea rows={14} aria-label="The plan" value={text} onChange={(e) => setPlanEdit(taskId, e.target.value)} />
        <div className="mt-1 text-right text-[11px] text-faint">
          {length.toLocaleString('en-US')} / {MAX_CHARS.toLocaleString('en-US')}
        </div>
        {over > 0 && (
          <p role="alert" className="mt-1 text-[13px] text-danger">
            This is too long to build by {over.toLocaleString('en-US')} {over === 1 ? 'character' : 'characters'}. Please shorten it.
          </p>
        )}
        {running && !starting && <p className="mt-1 text-[13px] text-muted">Wait for the current task or second look to finish (or press its Stop) first.</p>}
      </div>
    </Dialog>
  )
}
