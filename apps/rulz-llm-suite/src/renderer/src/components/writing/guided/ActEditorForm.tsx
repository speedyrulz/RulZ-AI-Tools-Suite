import { ArrowDown, ArrowUp, Plus, X } from 'lucide-react'
import { GUIDED_ACT_LIMITS, type GuidedActSplit } from '@shared/guided'
import { ACT_TEXT, editorCheck, type ActEditor, type ActRow } from '../../../lib/guidedActsView'
import { Button, IconButton, Input, Textarea } from '../../ui'

export interface ActEditorActions {
  onAdd: () => void
  onRemove: (key: string) => void
  onMove: (key: string, dir: -1 | 1) => void
  onEdit: (key: string, patch: Partial<Pick<ActRow, 'name' | 'summary' | 'chapters'>>) => void
  onSplit: (split: GuidedActSplit) => void
}

/**
 * The editable list of acts of a suggestion and of the accepted guide: name and what happens per act, add, remove and move,
 * the split choice and, with "Set the counts myself", a Chapters count per act with the running sum. The sentences under
 * the list are actGuideProblem's; Accept and Save stay off while one shows (the buttons are the caller's).
 */
export function ActEditorForm({ editor, storyChapters, disabled, idPrefix, actions }: { editor: ActEditor; storyChapters: number; disabled: boolean; idPrefix: string; actions: ActEditorActions }) {
  const check = editorCheck(editor, storyChapters)
  const author = editor.split === 'author'
  return (
    <div className="space-y-3">
      <ol className="space-y-2" aria-label="Acts">
        {editor.rows.map((r, i) => (
          <li key={r.key} className="space-y-2 rounded-lg border border-border bg-panel-2 p-3">
            <div className="flex items-center gap-1">
              <span className="shrink-0 text-xs text-faint tabular-nums">{i + 1}.</span>
              <Input aria-label={`${ACT_TEXT.actName} ${i + 1}`} placeholder={ACT_TEXT.actName} value={r.name} disabled={disabled} onChange={(ev) => actions.onEdit(r.key, { name: ev.target.value })} />
              {author && (
                <Input
                  aria-label={`${ACT_TEXT.chapters}, act ${i + 1}`}
                  className="w-20 shrink-0 text-right tabular-nums"
                  inputMode="numeric"
                  placeholder={ACT_TEXT.chapters}
                  value={r.chapters}
                  disabled={disabled}
                  onChange={(ev) => actions.onEdit(r.key, { chapters: ev.target.value })}
                />
              )}
              <IconButton size="sm" label="Move up" disabled={disabled || i === 0} onClick={() => actions.onMove(r.key, -1)}>
                <ArrowUp size={14} />
              </IconButton>
              <IconButton size="sm" label="Move down" disabled={disabled || i === editor.rows.length - 1} onClick={() => actions.onMove(r.key, 1)}>
                <ArrowDown size={14} />
              </IconButton>
              <IconButton size="sm" label="Remove" disabled={disabled || editor.rows.length <= 1} onClick={() => actions.onRemove(r.key)}>
                <X size={14} />
              </IconButton>
            </div>
            <Textarea aria-label={`${ACT_TEXT.whatHappens}, act ${i + 1}`} placeholder={ACT_TEXT.whatHappens} rows={3} value={r.summary} disabled={disabled} onChange={(ev) => actions.onEdit(r.key, { summary: ev.target.value })} />
          </li>
        ))}
      </ol>
      <div className="flex flex-wrap items-center gap-2">
        <Button size="sm" variant="ghost" disabled={disabled || editor.rows.length >= GUIDED_ACT_LIMITS.acts} onClick={actions.onAdd}>
          <Plus size={14} aria-hidden /> Add an act
        </Button>
        {editor.rows.length >= GUIDED_ACT_LIMITS.acts && <span className="text-xs text-faint">A story has at most {GUIDED_ACT_LIMITS.acts} acts.</span>}
      </div>

      <fieldset className="space-y-1.5" disabled={disabled}>
        <legend className="text-[13px] font-medium">{ACT_TEXT.perAct}</legend>
        <label className="flex items-start gap-2 text-[13px]">
          <input type="radio" name={`${idPrefix}-split`} className="mt-0.5 size-3.5 accent-[var(--accent)]" checked={!author} onChange={() => actions.onSplit('model')} />
          <span>
            {ACT_TEXT.model}
            <span className="block text-xs text-faint">{ACT_TEXT.modelHint}</span>
          </span>
        </label>
        <label className="flex items-start gap-2 text-[13px]">
          <input type="radio" name={`${idPrefix}-split`} className="mt-0.5 size-3.5 accent-[var(--accent)]" checked={author} onChange={() => actions.onSplit('author')} />
          <span>
            {ACT_TEXT.author}
            <span className="block text-xs text-faint">{ACT_TEXT.authorHint}</span>
          </span>
        </label>
      </fieldset>

      {author && (
        <p className="text-xs text-body tabular-nums" role="status">
          Total: {check.sum} of {storyChapters} chapters
        </p>
      )}
      {check.sumMessage && <p className="text-xs text-warn-text">{check.sumMessage}</p>}
      {check.problem && (
        <p role="alert" className="text-xs text-danger-text">
          {check.problem}
        </p>
      )}
    </div>
  )
}
