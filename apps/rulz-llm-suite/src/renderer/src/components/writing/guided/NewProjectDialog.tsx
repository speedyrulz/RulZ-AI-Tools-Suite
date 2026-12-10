import { useEffect, useState } from 'react'
import { cn } from '../../../lib/format'
import { NEW_PROJECT_CHOICES } from '../../../lib/guidedForm'
import { useGuided } from '../../../stores/guided'
import { Button, Dialog, Field, Input } from '../../ui'

type Kind = 'guided' | 'blank'

/** New project: the title, and Guided story (recommended) or Blank project. */
export function NewProjectDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const [title, setTitle] = useState('')
  const [kind, setKind] = useState<Kind>('guided')
  useEffect(() => {
    if (open) {
      setTitle('')
      setKind('guided')
    }
  }, [open])
  const submit = (): void => {
    if (!title.trim()) return
    onOpenChange(false)
    void useGuided.getState().createProject(title.trim(), kind)
  }
  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      title="New project"
      footer={
        <>
          <Button variant="ghost" onClick={() => onOpenChange(false)}>
            Cancel
          </Button>
          <Button variant="primary" disabled={!title.trim()} onClick={submit}>
            Create
          </Button>
        </>
      }
    >
      <div className="space-y-4 p-5">
        <Field label="Title of the novel">
          <Input autoFocus value={title} onChange={(e) => setTitle(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && submit()} />
        </Field>
        <div role="radiogroup" aria-label="How to start" className="space-y-2">
          {NEW_PROJECT_CHOICES.map((c) => (
            <button
              key={c.id}
              type="button"
              role="radio"
              aria-checked={kind === c.id}
              onClick={() => setKind(c.id)}
              className={cn(
                'flex w-full flex-col items-start gap-1 rounded-xl border px-4 py-3 text-left focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent',
                kind === c.id ? 'border-accent bg-accent-soft' : 'border-border bg-panel hover:bg-hover'
              )}
            >
              <span className="flex items-center gap-2 text-[13px] font-semibold">
                {c.title}
                {c.recommended && <span className="rounded-full border border-accent/40 bg-accent-soft px-2 py-px text-[11px] font-medium text-accent-text">Recommended</span>}
              </span>
              <span className="text-xs text-muted">{c.text}</span>
            </button>
          ))}
        </div>
      </div>
    </Dialog>
  )
}
