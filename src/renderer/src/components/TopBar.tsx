import { ArrowUpCircle, Bell, CloudCog, Cpu, Loader2, Moon, RefreshCw, Search, Settings, Stethoscope, Sun, Workflow, X } from 'lucide-react'
import type { KeyboardEvent, RefObject } from 'react'
import { workflowsOn } from '@shared/flow/settings'
import { cn } from '../lib/format'
import { LOGOS } from '../lib/theme'
import { invoke } from '../lib/api'
import { act, updatable, useApps } from '../stores/apps'
import { bellLabel, badgeText } from '../lib/jobNews'
import { useJobNews } from './JobNewsPanel'
import { Button, IconButton } from './ui'

// The window has no native title bar; this bar is the drag area, and Windows draws the
// minimize/maximize/close buttons over its right end (the 150px right padding keeps clear of them).
export function TopBar({
  query,
  onQuery,
  onHome,
  onSettings,
  onGpu,
  onMaintenance,
  onRentals,
  onNews,
  searchRef,
  onSearchKeyDown,
  onSearchFocus,
  onSearchBlur
}: {
  query: string
  onQuery: (q: string) => void
  onHome: () => void
  onSettings: () => void
  /** Opens the GPU panel. */
  onGpu: () => void
  /** Opens the Maintenance page. */
  onMaintenance: () => void
  /** Opens the Rentals page. */
  onRentals: () => void
  /** Opens the list of finished jobs. */
  onNews: () => void
  /** The search box, so Ctrl+K can put the cursor in it. */
  searchRef: RefObject<HTMLInputElement | null>
  /** Up / Down / Enter in the search box walk through the results. */
  onSearchKeyDown: (e: KeyboardEvent<HTMLInputElement>) => void
  onSearchFocus: () => void
  onSearchBlur: () => void
}) {
  const refreshing = useApps((s) => s.refreshing)
  const refresh = useApps((s) => s.refresh)
  const theme = useApps((s) => s.theme)
  const setTheme = useApps((s) => s.setTheme)
  const updates = useApps((s) => s.apps.filter(updatable).length)
  const updatingAll = useApps((s) => s.updatingAll || s.batchRunning)
  const checkingAll = useApps((s) => s.checkingAll)
  const updateAll = useApps((s) => s.updateAll)
  const unread = useJobNews((s) => s.state?.unread ?? 0)
  // Not before the settings are read: a button that was turned off would show for a moment.
  const workflows = useApps((s) => s.settings !== null && workflowsOn(s.settings.workflowsPreview))

  return (
    <header className="drag flex h-12 shrink-0 items-center gap-4 border-b border-border bg-bg pr-[150px] pl-4">
      <button onClick={onHome} className="no-drag flex cursor-pointer items-center gap-2.5" title="All apps">
        <img src={LOGOS[theme].mark} alt="RulZ" className="h-6" draggable={false} />
        {/* On one line. In a narrow window with "Update all" there is no room for it: the mark alone stays. */}
        <span
          className={cn(
            'font-[family-name:var(--font-display)] text-[13px] font-semibold tracking-[0.2em] whitespace-nowrap text-muted uppercase',
            (updates > 0 || updatingAll) && 'max-[1120px]:sr-only'
          )}
        >
          AI Tools Suite
        </span>
      </button>

      <div className="flex-1" />

      <div className="no-drag relative w-[320px]">
        <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-faint" />
        <input
          ref={searchRef}
          value={query}
          onChange={(e) => onQuery(e.target.value)}
          onKeyDown={onSearchKeyDown}
          onFocus={onSearchFocus}
          onBlur={onSearchBlur}
          placeholder="Search apps"
          aria-label="Search apps"
          title="Search apps (Ctrl+K)"
          spellCheck={false}
          className="peer h-8 w-full rounded-lg border border-border bg-panel pr-16 pl-9 text-[13px] outline-none placeholder:text-faint focus:border-accent"
        />
        {!query && (
          <kbd className="pointer-events-none absolute top-1/2 right-2 -translate-y-1/2 rounded border border-border bg-panel-2 px-1.5 font-sans text-[11px] leading-5 text-faint peer-focus:hidden">
            Ctrl K
          </kbd>
        )}
        {query && (
          <button
            onClick={() => onQuery('')}
            className="absolute top-1/2 right-2 -translate-y-1/2 cursor-pointer text-faint hover:text-text"
            aria-label="Clear search"
          >
            <X className="size-4" />
          </button>
        )}
      </div>

      <div className="no-drag flex items-center gap-1">
        {(updates > 0 || updatingAll) && (
          <Button
            variant="outline"
            size="sm"
            className="mr-1"
            disabled={updatingAll}
            // Not disabled while it looks: the keyboard focus stays here for when the dialog is closed. (A second click does nothing.)
            aria-disabled={checkingAll || undefined}
            aria-busy={checkingAll || undefined}
            title={updatingAll ? 'Updating apps one at a time' : checkingAll ? 'Looking at which apps are open' : 'Update every installed app that has a newer release'}
            onClick={() => void updateAll()}
          >
            {updatingAll || checkingAll ? <Loader2 className="size-3.5 animate-spin" /> : <ArrowUpCircle className="size-3.5" />}
            {updatingAll ? 'Updating…' : checkingAll ? 'Checking…' : `Update all (${updates})`}
          </Button>
        )}
        {workflows && (
          <Button
            variant="outline"
            size="sm"
            className="mr-1"
            title="Open the Workflows window"
            onClick={() => void act(() => invoke('workflows:open'))}
          >
            <Workflow className="size-3.5" />
            {/* In a narrow window with "Update all" beside it only the icon: the search box needs the room. */}
            <span className={cn((updates > 0 || updatingAll) && 'max-[1120px]:sr-only')}>Workflows</span>
          </Button>
        )}
        <IconButton label="Check for updates" onClick={() => void refresh()} disabled={refreshing}>
          <RefreshCw className={cn('size-4', refreshing && 'animate-spin')} />
        </IconButton>
        <IconButton
          label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
          onClick={() => void act(() => setTheme(theme === 'dark' ? 'light' : 'dark'))}
        >
          {theme === 'dark' ? <Sun className="size-4" /> : <Moon className="size-4" />}
        </IconButton>
        <IconButton label="Graphics cards (GPU)" onClick={onGpu}>
          <Cpu className="size-4" />
        </IconButton>
        <IconButton label="Maintenance" onClick={onMaintenance}>
          <Stethoscope className="size-4" />
        </IconButton>
        <IconButton label="Rentals" onClick={onRentals}>
          <CloudCog className="size-4" />
        </IconButton>
        <IconButton label={bellLabel(unread)} onClick={onNews} className="relative">
          <Bell className="size-4" />
          {unread > 0 && (
            <span
              aria-hidden
              className="pointer-events-none absolute top-0.5 right-0.5 flex h-4 min-w-4 items-center justify-center rounded-full bg-accent px-1 text-[10px] leading-none font-semibold text-accent-fg tabular-nums"
            >
              {badgeText(unread)}
            </span>
          )}
        </IconButton>
        <IconButton label="Settings" onClick={onSettings}>
          <Settings className="size-4" />
        </IconButton>
      </div>
    </header>
  )
}
