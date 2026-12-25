import { MousePointerClick, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { PointedElement } from '@shared/pointed'
import { cn } from '../lib/format'
import { pointedPicture } from '../stores/pointed'
import { useWorkspace } from '../stores/workspace'

/** A part of the page the owner pointed at: its small picture when there is one, and what it is. The label is the page's text. */
export function PointedChip({ element, onRemove }: { element: PointedElement; onRemove?: () => void }) {
  const project = useWorkspace((s) => s.project?.path)
  const [picture, setPicture] = useState<string | null>(null)
  const { picture: id, label, page, textOnly } = element
  useEffect(() => {
    if (!project || !id) return
    let wanted = true
    void pointedPicture(project, id).then((url) => wanted && setPicture(url))
    return () => {
      wanted = false
    }
  }, [project, id])
  return (
    <span
      data-pointed
      className={cn('inline-flex h-8 max-w-[300px] min-w-0 items-center gap-1.5 rounded-full border border-border bg-panel-2 pl-2.5 text-[12.5px] text-text', onRemove ? 'pr-1.5' : 'pr-2.5')}
    >
      <MousePointerClick size={14} className="shrink-0 text-muted" aria-hidden />
      {picture && <img src={picture} alt="" className="h-5 max-w-12 shrink-0 rounded-sm border border-border bg-white object-contain" />}
      <span className="min-w-0 truncate" title={page ? `${label}, on ${page}` : label}>
        {label}
      </span>
      {textOnly && (
        <span className="shrink-0 text-faint" title="I sent this part in words, without its picture.">
          text only
        </span>
      )}
      {onRemove && (
        <button
          type="button"
          aria-label={`Remove ${label}`}
          title="Remove"
          onClick={onRemove}
          className="inline-flex size-5 shrink-0 items-center justify-center rounded-full text-muted transition-colors hover:bg-hover hover:text-text"
        >
          <X size={14} aria-hidden />
        </button>
      )}
    </span>
  )
}
