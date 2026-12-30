import { Circle, CircleCheck, CircleDashed, Inbox } from 'lucide-react'
import { useMemo } from 'react'
import { guidedChecklist, type GuidedChecklistItem, type GuidedTemplateId } from '@shared/guided'
import { itemIsActive } from '../../../lib/guidedActsView'
import { CHECK_STATUS_WORD, itemCaption } from '../../../lib/guidedForm'
import { cn } from '../../../lib/format'
import { useGuided } from '../../../stores/guided'
import { useNovel } from '../../../stores/novel'
import { Badge } from '../../ui'

function StatusBadge({ status }: { status: GuidedChecklistItem['status'] }) {
  const word = CHECK_STATUS_WORD[status]
  if (status === 'done' || status === 'ready')
    return (
      <Badge tone="ok">
        <CircleCheck size={12} aria-hidden /> {word}
      </Badge>
    )
  if (status === 'missing')
    return (
      <Badge tone="warn">
        <Circle size={12} aria-hidden /> {word}
      </Badge>
    )
  return (
    <Badge>
      <CircleDashed size={12} aria-hidden /> {word}
    </Badge>
  )
}

/** The checklist on the left of the guided view: one row per wizard, then the Chapter guide and Ready to write. */
export function Checklist() {
  const state = useNovel((s) => s.state)
  const story = useGuided((s) => s.story)
  const docs = useGuided((s) => s.docs)
  const plan = useGuided((s) => s.plan)
  const pane = useGuided((s) => s.pane)
  const drafts = useGuided((s) => s.drafts)
  const checklist = useMemo(() => (state ? guidedChecklist(state, docs, story, plan) : null), [state, docs, story, plan])
  if (!checklist) return null
  const go = (item: GuidedChecklistItem): void => {
    const g = useGuided.getState()
    if (item.id === 'chapterGuide') g.openChapters()
    else if (item.id === 'canonRules') g.openCanon()
    else if (item.id === 'actGuide') g.openActs()
    else if (item.id === 'write') g.openReady()
    else if (item.template === 'overview' || item.template === 'style') g.openWizard(item.template)
    else if (item.template) g.openList(item.template)
  }
  const activeTemplate = (): GuidedTemplateId | 'other' | null => {
    if (pane?.kind === 'list') return pane.template
    if (pane?.kind === 'wizard') return drafts[pane.key]?.template ?? null
    return null
  }
  const current = activeTemplate()
  const isActive = (item: GuidedChecklistItem): boolean => itemIsActive(item, pane?.kind ?? null, current)
  return (
    <nav aria-label="Story setup" className="flex w-64 shrink-0 flex-col gap-1 overflow-y-auto border-r border-border bg-panel p-3">
      <h2 className="px-2 pb-1 text-xs font-semibold text-faint">Story setup</h2>
      {checklist.items.map((item) => {
        const active = isActive(item)
        return (
          <button
            key={item.id}
            type="button"
            aria-current={active ? 'page' : undefined}
            onClick={() => go(item)}
            className={cn(
              'flex flex-col items-start gap-1 rounded-lg border border-transparent px-2.5 py-2 text-left text-[13px] hover:bg-hover focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent',
              active && 'border-border bg-hover text-text'
            )}
          >
            <span className="flex w-full items-center justify-between gap-2">
              <span className={cn('font-medium', active ? 'text-text' : 'text-body')}>
                {item.label}
                {item.status === 'optional' && <span className={cn('font-normal', active ? 'text-muted' : 'text-faint')}> (optional)</span>}
              </span>
              <StatusBadge status={item.status} />
            </span>
            <span className={cn('text-xs', active ? 'text-muted' : 'text-faint')}>{itemCaption(item)}</span>
          </button>
        )
      })}
      {checklist.otherEntries.length > 0 && (
        <button
          type="button"
          onClick={() => useGuided.getState().openList('other')}
          aria-current={current === 'other' ? 'page' : undefined}
          className={cn(
            'mt-2 flex items-center gap-2 rounded-lg border border-transparent px-2.5 py-2 text-left text-[13px] text-body hover:bg-hover focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent',
            current === 'other' && 'border-border bg-hover text-text'
          )}
        >
          <Inbox size={14} aria-hidden className="text-faint" />
          <span className="min-w-0 flex-1">Other entries</span>
          <span className={cn('text-xs tabular-nums', current === 'other' ? 'text-muted' : 'text-faint')}>{checklist.otherEntries.length}</span>
        </button>
      )}
    </nav>
  )
}
