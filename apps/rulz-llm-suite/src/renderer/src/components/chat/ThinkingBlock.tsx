import * as Collapsible from '@radix-ui/react-collapsible'
import { Brain, ChevronRight } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { PlaceRef } from '@shared/chatSearch'
import { formatDuration } from '../../lib/format'
import { openAfterThinking } from '../../lib/thinking'

export { splitThink } from '../../lib/thinking'
import { JumpContext, Markdown } from './Markdown'

export function ThinkingBlock({
  reasoning,
  streaming,
  durationMs,
  defaultOpen,
  keepOpen,
  reveal
}: {
  reasoning: string
  /** True while the model is still producing reasoning. */
  streaming: boolean
  durationMs?: number
  defaultOpen: boolean
  /** Stay open after the model finishes thinking. */
  keepOpen: boolean
  /** A search jumped to this thinking: open it. */
  reveal?: PlaceRef | null
}) {
  const [open, setOpen] = useState(defaultOpen || streaming)
  const [startedAt] = useState(() => Date.now())
  const [, tick] = useState(0)

  useEffect(() => {
    if (!streaming) return
    const t = setInterval(() => tick((n) => n + 1), 500)
    return () => clearInterval(t)
  }, [streaming])

  useEffect(() => {
    // Not run again when `reveal` changes: closing the find bar must not fold the block.
    if (!streaming) setOpen((o) => openAfterThinking(o, { defaultOpen, keepOpen, revealed: !!reveal }))
  }, [streaming, defaultOpen, keepOpen])

  // After the effect above, which folds the block when it is first drawn.
  useEffect(() => {
    if (reveal) setOpen(true)
  }, [reveal])

  const label = streaming
    ? `Thinking… ${formatDuration(Date.now() - startedAt)}`
    : durationMs
      ? `Thought for ${formatDuration(durationMs)}`
      : 'Reasoning'

  return (
    <Collapsible.Root open={open} onOpenChange={setOpen} className="mb-3">
      <Collapsible.Trigger className="flex items-center gap-1.5 rounded-md py-0.5 text-xs text-muted hover:text-text">
        <Brain size={13} className={streaming ? 'animate-pulse text-accent' : undefined} />
        {label}
        <ChevronRight size={13} className={open ? 'rotate-90 transition-transform' : 'transition-transform'} />
      </Collapsible.Trigger>
      <Collapsible.Content>
        <div data-find="thinking" className="mt-2 border-l-2 border-border pl-3 text-[13px] text-muted">
          <JumpContext value={reveal ?? null}>
            <Markdown text={reasoning || '…'} live={streaming} />
          </JumpContext>
        </div>
      </Collapsible.Content>
    </Collapsible.Root>
  )
}
