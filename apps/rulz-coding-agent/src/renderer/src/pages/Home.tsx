import { FolderOpen, FolderPlus, Moon, Settings, Sun, Trophy, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { toast } from 'sonner'
import type { ProjectInfo } from '@shared/types'
import { LogoWordmark } from '../components/Logo'
import { Button, IconButton, Input } from '../components/ui'
import { errorMessage, invoke } from '../lib/api'
import { whenFocusIsLost } from '../lib/focus'
import { relativeTime } from '../lib/format'
import { isDarkTheme, useApp } from '../stores/app'
import { useWorkspace } from '../stores/workspace'

export function ThemeToggle({ className }: { className?: string }) {
  const theme = useApp((s) => s.settings?.theme ?? 'dark')
  const setTheme = useApp((s) => s.setTheme)
  const dark = isDarkTheme(theme)
  return (
    <IconButton className={className} label={dark ? 'Switch to light mode' : 'Switch to dark mode'} onClick={() => void setTheme(dark ? 'light' : 'dark')}>
      {dark ? <Sun size={17} /> : <Moon size={17} />}
    </IconButton>
  )
}

export function Home() {
  const settings = useApp((s) => s.settings)!
  const setSettingsOpen = useApp((s) => s.setSettingsOpen)
  const setCodingOpen = useApp((s) => s.setCodingOpen)
  const open = useWorkspace((s) => s.open)
  const create = useWorkspace((s) => s.create)
  const [recent, setRecent] = useState<ProjectInfo[] | null>(null)
  const [listError, setListError] = useState<string | null>(null)
  const [name, setName] = useState('')
  const [parent, setParent] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const loadRecent = (): void => {
    setListError(null)
    invoke('projects:recent').then(setRecent, (e) => setListError(errorMessage(e)))
  }
  useEffect(loadRecent, [])

  const nameBox = useRef<HTMLInputElement>(null)
  const list = useRef<HTMLUListElement>(null)
  const forget = (path: string, at: number): void =>
    void invoke('projects:forget', path).then(
      (left) => {
        setRecent(left)
        // Its button went with it: the project that moved into its place, or the name field once none is left.
        whenFocusIsLost(() => {
          const rows = list.current?.querySelectorAll<HTMLElement>('[data-project]')
          const next = rows?.length ? rows[Math.min(at, rows.length - 1)] : nameBox.current
          next?.focus()
        })
      },
      (e) => toast.error(errorMessage(e))
    )

  const folder = `${(parent ?? settings.projectsDir).replace(/[\\/]+$/, '')}\\${name.trim() || '…'}`
  const createProject = async (): Promise<void> => {
    if (!name.trim()) return
    setBusy(true)
    await create(name, parent)
    setBusy(false)
  }

  return (
    <div className="flex h-full flex-col">
      <header className="flex h-14 shrink-0 items-center justify-end gap-1 border-b border-border bg-panel px-4">
        <IconButton label="Coding practice" onClick={() => setCodingOpen(true)}>
          <Trophy size={17} />
        </IconButton>
        <ThemeToggle />
        <IconButton label="Settings" onClick={() => setSettingsOpen(true)}>
          <Settings size={17} />
        </IconButton>
      </header>
      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-2xl space-y-8 px-6 py-10">
          <div className="text-center">
            <LogoWordmark className="mx-auto h-14" />
            <p className="mt-3 text-sm text-muted">Describe an app in plain English and I'll build it for you.</p>
          </div>

          <section className="rounded-xl border border-border bg-panel p-6">
            <h2 className="font-[family-name:var(--font-display)] flex items-center gap-2 text-[15px] font-semibold">
              <FolderPlus size={18} className="text-accent" /> New project
            </h2>
            <div className="mt-4 flex gap-2">
              <Input
                ref={nameBox}
                placeholder="Project name, e.g. Video Upscaler"
                value={name}
                onChange={(e) => setName(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && void createProject()}
                className="h-10 text-sm"
              />
              <Button variant="primary" className="h-10 px-5 text-sm" disabled={!name.trim() || busy} onClick={() => void createProject()}>
                Create
              </Button>
            </div>
            <div className="mt-2 flex items-center justify-between gap-3 text-xs text-faint">
              <span className="truncate">Folder: {folder}</span>
              <Button
                size="sm"
                variant="ghost"
                onClick={async () => {
                  const dir = await invoke('dialog:pickFolder', { title: 'Where should the project folder go?', defaultPath: parent ?? settings.projectsDir })
                  if (dir) setParent(dir)
                }}
              >
                Choose folder
              </Button>
            </div>
          </section>

          <section className="rounded-xl border border-border bg-panel p-6">
            <div className="flex items-center justify-between">
              <h2 className="font-[family-name:var(--font-display)] text-[15px] font-semibold">Your projects</h2>
              <Button
                onClick={async () => {
                  const dir = await invoke('dialog:pickFolder', { title: 'Open a project folder', defaultPath: settings.projectsDir })
                  if (dir) await open(dir)
                }}
              >
                <FolderOpen size={15} /> Open existing folder
              </Button>
            </div>
            {listError ? (
              <div className="mt-4 flex items-center justify-between gap-3 text-sm">
                <p className="min-w-0 break-words text-danger">I could not read your project list: {listError}</p>
                <Button onClick={loadRecent}>Try again</Button>
              </div>
            ) : !recent ? (
              <p className="mt-4 text-sm text-faint">Loading…</p>
            ) : recent.length === 0 ? (
              <p className="mt-4 text-sm text-faint">No projects yet. Create one above.</p>
            ) : (
              <ul ref={list} className="mt-3 divide-y divide-border">
                {recent.map((p, i) => (
                  <li key={p.path} className="group flex items-center gap-3 py-1">
                    <button data-project className="flex min-w-0 flex-1 items-center gap-3 rounded-md px-2 py-2 text-left hover:bg-hover" onClick={() => void open(p.path)}>
                      <FolderOpen size={17} className="shrink-0 text-accent" />
                      <span className="min-w-0 flex-1">
                        <span className="block truncate text-sm font-medium">{p.name}</span>
                        <span className="block truncate text-xs text-faint">{p.path}</span>
                      </span>
                      <span className="shrink-0 text-xs text-faint">{relativeTime(p.lastOpened)}</span>
                    </button>
                    <IconButton
                      label="Remove from this list (the folder is kept)"
                      className="opacity-0 group-hover:opacity-100 group-focus-within:opacity-100"
                      onClick={() => forget(p.path, i)}
                    >
                      <X size={14} />
                    </IconButton>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </div>
      </div>
    </div>
  )
}
