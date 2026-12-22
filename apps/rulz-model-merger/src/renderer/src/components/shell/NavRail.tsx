import { Grid3x3, History, Images, Layers, ListOrdered, Merge, Server, Settings, Shrink } from 'lucide-react'
import type { ReactNode } from 'react'
import { cn } from '../../lib/format'
import { queueNavLabel, queueWaitingCount } from '../../lib/queue'
import { quantizeNavLabel, rentalsAliveCount, rentalsUnsettledCount } from '../../lib/quantVast'
import { useApp, type Page } from '../../stores/app'
import { useQueue } from '../../stores/queue'
import { useRentals } from '../../stores/quantRentals'
import { Tooltip } from '../ui'

interface Item {
  page: Page
  label: string
  icon: ReactNode
}

const TOP: Item[] = [
  { page: 'merge', label: 'Merge', icon: <Merge size={16} /> },
  { page: 'loras', label: 'LoRA merge', icon: <Layers size={16} /> },
  { page: 'quantize', label: 'Quantize', icon: <Shrink size={16} /> },
  { page: 'sweep', label: 'Sweep', icon: <Grid3x3 size={16} /> },
  { page: 'queue', label: 'Queue', icon: <ListOrdered size={16} /> },
  { page: 'results', label: 'Results', icon: <Images size={16} /> },
  { page: 'history', label: 'History', icon: <History size={16} /> }
]
const BOTTOM: Item[] = [
  { page: 'server', label: 'Server', icon: <Server size={16} /> },
  { page: 'settings', label: 'Settings', icon: <Settings size={16} /> }
]

export function NavRail() {
  const page = useApp((s) => s.page)
  const setPage = useApp((s) => s.setPage)
  const waiting = useQueue((s) => queueWaitingCount(s.state))
  // A rented machine that is still running after its run ended is seen from every page.
  const alive = useRentals((s) => rentalsAliveCount(s.rentals))
  const unsettled = useRentals((s) => rentalsUnsettledCount(s.rentals))
  const problems = useRentals((s) => s.rentals?.problems.length ?? 0)
  return <NavRailView page={page} setPage={setPage} waiting={waiting} alive={alive} unsettled={unsettled} problems={problems} />
}

interface RailProps {
  page: Page
  setPage: (p: Page) => void
  /** Jobs waiting in the queue. */
  waiting: number
  /** Rentals whose machine vast.ai still lists after their run ended: the danger badge, before anything else. */
  alive: number
  /** Open rentals that are not known to be gone: the warning badge. */
  unsettled?: number
  /** Problems with the records of rentals: the warning badge, also without an open rental. */
  problems?: number
}

export function NavRailView({ page, setPage, waiting, alive, unsettled = 0, problems = 0 }: RailProps) {
  const item = (it: Item) => {
    // The Queue item carries the number of waiting jobs, in its label as well as in the small count.
    const label = it.page === 'queue' ? queueNavLabel(waiting) : it.page === 'quantize' ? quantizeNavLabel(alive, unsettled, problems) : it.label
    const count = it.page === 'queue' && waiting > 0 ? waiting : 0
    const danger = it.page === 'quantize' && alive > 0
    const warn = it.page === 'quantize' && !danger && (unsettled > 0 || problems > 0)
    const rented = danger ? alive : unsettled
    return (
      <Tooltip key={it.page} content={label} side="right">
        <button
          aria-label={label}
          aria-current={page === it.page ? 'page' : undefined}
          onClick={() => setPage(it.page)}
          className={cn(
            'relative flex size-10 items-center justify-center rounded-lg transition-colors',
            page === it.page ? 'bg-accent-soft text-accent-text' : 'text-muted hover:bg-hover hover:text-text'
          )}
        >
          {it.icon}
          {count > 0 && (
            <span aria-hidden="true" className="absolute top-0.5 right-0.5 min-w-4 rounded-full bg-accent px-1 text-center text-[10px] leading-4 font-medium text-accent-fg">
              {count > 99 ? '99+' : count}
            </span>
          )}
          {(danger || warn) && (
            <span
              data-testid="rentals-badge"
              aria-hidden="true"
              className={cn(
                'absolute top-0.5 right-0.5 min-w-4 rounded-full border px-1 text-center text-[10px] leading-4 font-medium',
                danger ? 'border-danger-border bg-danger-bg text-danger-text' : 'border-warn/25 bg-panel text-warn-text'
              )}
            >
              {rented > 99 ? '99+' : rented || '!'}
            </span>
          )}
        </button>
      </Tooltip>
    )
  }

  return (
    <nav aria-label="Pages" className="flex w-15 shrink-0 flex-col items-center gap-1.5 border-r border-border bg-panel py-3">
      {TOP.map(item)}
      <div className="flex-1" />
      {BOTTOM.map(item)}
    </nav>
  )
}
