import { ListPlus } from 'lucide-react'
import { queueAddBlock } from '../../lib/queue'
import { useQueue } from '../../stores/queue'
import { Button, Tooltip } from '../ui'

/**
 * "Add to queue", the secondary button next to a page's start button. `reason` is the page's queue reason (the start
 * button's form reasons without "a job is running"); null means the form is ready. A press while a job is being added does
 * nothing, so two quick clicks add one job.
 */
export function AddToQueueButton({ reason, onAdd, size = 'lg' }: { reason: string | null; onAdd: () => void | Promise<unknown>; size?: 'sm' | 'md' | 'lg' }) {
  const block = useQueue((s) => queueAddBlock(s.state))
  const adding = useQueue((s) => s.adding)
  const why = reason ?? block
  const button = (
    <Button size={size} disabled={why !== null || adding} onClick={() => void onAdd()}>
      <ListPlus size={size === 'sm' ? 14 : 16} />
      Add to queue
    </Button>
  )
  return why ? (
    <Tooltip content={why}>
      <span tabIndex={0} className="inline-flex">
        {button}
      </span>
    </Tooltip>
  ) : (
    button
  )
}
