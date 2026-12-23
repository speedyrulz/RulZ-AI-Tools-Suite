import { ChevronLeft, ChevronRight, CornerUpLeft, Pencil, RotateCcw, Shuffle, Trash2 } from 'lucide-react'
import { memo, type ComponentProps } from 'react'
import { newestLeaf, type AdventureNode } from '@shared/adventure'
import { isRunning } from '../../lib/adventure'
import { cn } from '../../lib/format'
import { useAdventure } from '../../stores/adventure'
import { Markdown } from '../chat/Markdown'
import { IconButton } from '../ui'

export interface PassageActions {
  onGoHere: (id: string) => void
  onSwitch: (id: string) => void
  onTryAgain: (id: string) => void
  onNewChoices: (id: string) => void
  onEdit: (id: string) => void
  onDeleteBranch: (id: string) => void
}

const small = 'size-7'

/** Off while something is written. It asks for itself, so that a start or an end does not draw every passage again. */
function IdleButton(props: Omit<ComponentProps<typeof IconButton>, 'disabled'>) {
  const busy = useAdventure((s) => isRunning(s.job))
  return <IconButton {...props} disabled={busy} />
}

/**
 * One passage of the reading column, with the toolbar that shows on hover or keyboard focus. It is not given the adventure,
 * which is a new object after every change: each passage would then be drawn again.
 */
export const PassageBlock = memo(function PassageBlock({
  node,
  sibIndex,
  sibCount,
  sibPrev,
  sibNext,
  isPosition,
  actions
}: {
  node: AdventureNode
  /** Its place among the paths from the same step (siblingIndex). */
  sibIndex: number
  sibCount: number
  sibPrev: string | null
  sibNext: string | null
  isPosition: boolean
  actions: PassageActions
}) {
  const goTo = (id: string | null): void => {
    const { adv } = useAdventure.getState()
    const leaf = adv && id ? newestLeaf(adv, id) : undefined
    if (leaf) actions.onSwitch(leaf.id)
  }
  // Only the passage you are at keeps its tools in the Tab order: a long story would otherwise put dozens of stops
  // before the choices. Earlier passages are reached with the mouse or from the Map tab.
  const tab = isPosition ? undefined : -1
  return (
    <div className="group relative">
      <div role="toolbar" aria-label="Passage tools" className="absolute -top-3 right-0 z-10 flex items-center gap-0.5 rounded-lg border border-border bg-panel px-1 py-0.5 opacity-0 shadow-sm transition-opacity group-focus-within:opacity-100 group-hover:opacity-100">
        {sibCount > 1 && (
          <>
            <IconButton label="Previous path" className={small} tabIndex={tab} disabled={!sibPrev} onClick={() => goTo(sibPrev)}>
              <ChevronLeft size={15} />
            </IconButton>
            <span className="text-[11px] text-muted tabular-nums" title="Other paths from the same step">
              Path {sibIndex + 1} of {sibCount}
            </span>
            <IconButton label="Next path" className={small} tabIndex={tab} disabled={!sibNext} onClick={() => goTo(sibNext)}>
              <ChevronRight size={15} />
            </IconButton>
          </>
        )}
        {!isPosition && (
          <IconButton label="Go back here" className={small} tabIndex={tab} onClick={() => actions.onGoHere(node.id)}>
            <CornerUpLeft size={15} />
          </IconButton>
        )}
        {isPosition && node.parentId !== null && (
          <IdleButton label="Try again" className={small} tabIndex={tab} onClick={() => actions.onTryAgain(node.id)}>
            <RotateCcw size={15} />
          </IdleButton>
        )}
        {isPosition && (
          <IdleButton label="New choices" className={small} tabIndex={tab} onClick={() => actions.onNewChoices(node.id)}>
            <Shuffle size={15} />
          </IdleButton>
        )}
        <IdleButton label="Edit" className={small} tabIndex={tab} onClick={() => actions.onEdit(node.id)}>
          <Pencil size={15} />
        </IdleButton>
        {node.parentId !== null && (
          <IdleButton label="Delete branch" className={small} tabIndex={tab} onClick={() => actions.onDeleteBranch(node.id)}>
            <Trash2 size={15} />
          </IdleButton>
        )}
      </div>
      <Markdown text={node.text} className={cn('text-[15px] leading-[1.7]', !isPosition && 'text-body')} />
      {node.edited && <div className="mt-1 text-[11px] text-faint">Edited by you</div>}
    </div>
  )
})
