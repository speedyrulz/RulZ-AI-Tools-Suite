import { Brush, Clapperboard, Cloud, FlaskConical, Images, ListOrdered, Settings, Wand2, Workflow } from 'lucide-react'
import type { ReactNode } from 'react'
import { activeCount } from '../../lib/jobs'
import { cn } from '../../lib/format'
import { useApp, type Page } from '../../stores/app'
import { useJobs } from '../../stores/jobs'
import { Tooltip } from '../ui'

interface Item {
  page: Page
  label: string
  icon: ReactNode
}

const TOP: Item[] = [
  { page: 'create', label: 'Create', icon: <Wand2 size={16} /> },
  { page: 'edit', label: 'Edit', icon: <Brush size={16} /> },
  { page: 'video', label: 'Video', icon: <Clapperboard size={16} /> },
  { page: 'workflows', label: 'Workflows', icon: <Workflow size={16} /> },
  { page: 'test', label: 'Test', icon: <FlaskConical size={16} /> },
  { page: 'rental', label: 'Rental', icon: <Cloud size={16} /> },
  { page: 'queue', label: 'Queue', icon: <ListOrdered size={16} /> },
  { page: 'gallery', label: 'Gallery', icon: <Images size={16} /> }
]
const BOTTOM: Item[] = [{ page: 'settings', label: 'Settings', icon: <Settings size={16} /> }]

export function NavRail() {
  const page = useApp((s) => s.page)
  const setPage = useApp((s) => s.setPage)
  const active = useJobs((s) => activeCount(s.jobs))

  const item = (it: Item) => (
    <Tooltip key={it.page} content={it.label} side="right">
      <button
        aria-label={it.page === 'queue' && active > 0 ? `${it.label}, ${active} jobs` : it.label}
        aria-current={page === it.page ? 'page' : undefined}
        onClick={() => setPage(it.page)}
        className={cn(
          'relative flex size-10 items-center justify-center rounded-lg transition-colors',
          page === it.page ? 'bg-accent-soft text-accent-text' : 'text-muted hover:bg-hover hover:text-text'
        )}
      >
        {it.icon}
        {it.page === 'queue' && active > 0 && (
          <span className="absolute -top-0.5 -right-0.5 flex h-4 min-w-4 items-center justify-center rounded-full border border-subtle-border bg-panel-2 px-1 text-[10px] font-semibold text-text tabular-nums">
            {active}
          </span>
        )}
      </button>
    </Tooltip>
  )

  return (
    <nav aria-label="Pages" className="flex w-15 shrink-0 flex-col items-center gap-1.5 border-r border-border bg-panel py-3">
      {TOP.map(item)}
      <div className="flex-1" />
      {BOTTOM.map(item)}
    </nav>
  )
}
