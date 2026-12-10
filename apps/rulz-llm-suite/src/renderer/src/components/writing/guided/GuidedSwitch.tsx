import { BookOpenText, PenLine } from 'lucide-react'
import { useState } from 'react'
import { cn } from '../../../lib/format'
import { dirtyDrafts, useGuided, type GuidedMode } from '../../../stores/guided'
import { ConfirmDialog } from '../common'

/** Guided / Editor switch above the centre column. Leaving guided view with unsaved forms asks first. */
export function GuidedSwitch() {
  const mode = useGuided((s) => s.mode)
  const drafts = useGuided((s) => s.drafts)
  const [asking, setAsking] = useState(false)
  const unsaved = dirtyDrafts(drafts)
  const choose = (next: GuidedMode): void => {
    if (next === mode) return
    if (next === 'editor' && unsaved.length > 0) return setAsking(true)
    void useGuided.getState().setMode(next)
  }
  const tab = (id: GuidedMode, label: string, icon: React.ReactNode) => (
    <button
      type="button"
      role="tab"
      aria-selected={mode === id}
      onClick={() => choose(id)}
      className={cn(
        'inline-flex h-7 items-center gap-1.5 rounded-md px-3 text-[13px] font-medium focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent',
        mode === id ? 'bg-hover text-text' : 'text-muted hover:text-text'
      )}
    >
      {icon} {label}
    </button>
  )
  return (
    <div className="flex items-center gap-2 border-b border-border bg-panel px-4 py-1.5">
      <div role="tablist" aria-label="View" className="inline-flex gap-0.5 rounded-lg border border-border bg-panel-2 p-0.5">
        {tab('guided', 'Guided', <BookOpenText size={14} aria-hidden />)}
        {tab('editor', 'Editor', <PenLine size={14} aria-hidden />)}
      </div>
      {mode === 'guided' && unsaved.length > 0 && <span className="text-xs text-faint">{unsaved.length === 1 ? '1 form has' : `${unsaved.length} forms have`} unsaved changes</span>}
      <ConfirmDialog
        open={asking}
        onOpenChange={setAsking}
        title="Leave the guided view?"
        body={
          <>
            <p>{unsaved.length === 1 ? 'One form has' : `${unsaved.length} forms have`} changes that are not saved:</p>
            <ul className="list-disc pl-5">
              {unsaved.map((d) => (
                <li key={d.key}>{d.form.name.trim() || d.saved.name.trim() || (d.template === 'overview' ? 'Story overview' : d.template === 'style' ? 'Writing style' : 'New entry')}</li>
              ))}
            </ul>
            <p>If you leave now, those changes are lost.</p>
          </>
        }
        confirm="Leave and lose the changes"
        onConfirm={() => {
          useGuided.getState().discardAll()
          void useGuided.getState().setMode('editor')
        }}
      />
    </div>
  )
}
