import { Moon, Settings, Sun } from 'lucide-react'
import { serverSummary } from '../../lib/create'
import { useApp } from '../../stores/app'
import { useServers } from '../../stores/servers'
import { LogoMark } from '../Logo'
import { RentalChip } from '../rental/RentalChip'
import { IconButton, StatusChip } from '../ui'

export function ServerSummary() {
  const servers = useServers((s) => s.servers)
  const statuses = useServers((s) => s.statuses)
  const loaded = useServers((s) => s.loaded)
  const setPage = useApp((s) => s.setPage)
  const sum = serverSummary(servers, statuses)
  return (
    <button
      onClick={() => setPage('queue')}
      className="app-no-drag flex h-8 items-center rounded-md px-2 transition-colors hover:bg-hover"
      aria-label={`${sum.text}. Open the Queue page`}
    >
      <StatusChip tone={sum.tone} label={loaded ? sum.text : 'Checking servers'} busy={!loaded} />
    </button>
  )
}

export function TopBar() {
  const theme = useApp((s) => s.settings?.theme ?? 'dark')
  const setTheme = useApp((s) => s.setTheme)
  const setPage = useApp((s) => s.setPage)
  const dark = theme === 'dark'
  return (
    <header className="app-drag flex h-12 shrink-0 items-center gap-3 border-b border-border bg-panel px-4">
      <div className="flex items-center gap-3 select-none">
        <LogoMark className="h-6 w-auto" />
        <span className="text-[13px] font-semibold tracking-[0.2em] text-muted uppercase">RulZ Render</span>
      </div>
      <div className="flex-1" />
      <RentalChip />
      <ServerSummary />
      <div className="app-no-drag flex items-center gap-1">
        <IconButton
          label={dark ? 'Switch to light mode (Ctrl+Shift+L)' : 'Switch to dark mode (Ctrl+Shift+L)'}
          onClick={() => void setTheme(dark ? 'light' : 'dark')}
        >
          {dark ? <Sun size={16} /> : <Moon size={16} />}
        </IconButton>
        <IconButton label="Settings" onClick={() => setPage('settings')}>
          <Settings size={16} />
        </IconButton>
      </div>
    </header>
  )
}
