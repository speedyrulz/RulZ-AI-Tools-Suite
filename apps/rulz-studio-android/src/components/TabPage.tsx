import { Settings as SettingsIcon } from 'lucide-react'
import type { ReactNode } from 'react'
import { useUi } from '../stores/ui'
import { IconButton, TopBar } from './ui'

/** A tab's page: its title and the settings button on top, the content below (scrolls), an optional bar at the bottom. */
export function TabPage({ title, actions, children, bottom, scroll = true }: { title: string; actions?: ReactNode; children: ReactNode; bottom?: ReactNode; scroll?: boolean }) {
  const go = useUi((s) => s.go)
  return (
    <div className="flex h-full min-h-0 flex-col">
      <TopBar>
        <h1 className="flex-1 px-3 font-[family-name:var(--font-display)] text-[18px] font-semibold">{title}</h1>
        {actions}
        <IconButton label="Settings" onClick={() => go('settings')}>
          <SettingsIcon size={20} />
        </IconButton>
      </TopBar>
      <div className={scroll ? 'px-safe min-h-0 flex-1 overflow-y-auto overscroll-contain' : 'px-safe min-h-0 flex-1'}>{children}</div>
      {bottom}
    </div>
  )
}
