import { BookOpen, ChevronRight, PenLine, Plus, RefreshCw, Settings as SettingsIcon, Signpost } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { CaptureQueue } from '../components/CaptureQueue'
import { LogoMark } from '../components/Logo'
import { Button, IconButton, Input, Sheet, Spinner, TopBar } from '../components/ui'
import { WaitingTexts } from '../components/WaitingTexts'
import { formatNumber, relativeTime, counted } from '../lib/format'
import { streak, wordsToday } from '../lib/goals'
import { byKey, keepPlace, placeRef } from '../lib/keyPlace'
import { canOpenFromCopy, FROM_COPY_LINE, newThingsHint, NOT_ON_PHONE } from '../lib/waiting'
import { useGoals } from '../stores/goals'
import { useLink } from '../stores/link'
import { useOffline } from '../stores/offline'
import { useProject } from '../stores/project'
import { useResume } from '../stores/resume'
import { useUi } from '../stores/ui'

/** Today's words against the daily goal, and the run of days the goal was met. Shown only while a goal is set. */
function GoalCard() {
  const goal = useGoals((s) => s.goal)
  const days = useGoals((s) => s.days)
  if (goal <= 0) return null
  const now = Date.now()
  const words = wordsToday({ goal, days }, now)
  const run = streak({ goal, days }, now)
  const met = words >= goal
  return (
    <div className="space-y-2 rounded-2xl border border-border bg-panel px-4 py-3">
      <div className="flex items-baseline justify-between gap-3">
        <p className="text-[15px] font-medium">{met ? 'Goal met today' : `${formatNumber(words)} of ${formatNumber(goal)} words today`}</p>
        {run > 0 && <p className="shrink-0 text-[13px] text-muted">{run === 1 ? '1 day in a row' : `${run} days in a row`}</p>}
      </div>
      <div className="h-1.5 overflow-hidden rounded-full bg-track" role="progressbar" aria-label="Words today" aria-valuemin={0} aria-valuemax={goal} aria-valuenow={Math.min(words, goal)}>
        <div className="h-full bg-accent transition-[width]" style={{ width: `${Math.min(100, Math.round((words / goal) * 100))}%` }} />
      </div>
    </div>
  )
}

/** The projects in the computer's Writing folder: open one, or start a new one. */
export function Projects() {
  const projects = useProject((s) => s.projects)
  const loading = useProject((s) => s.listLoading)
  const error = useProject((s) => s.listError)
  // The list comes from the phone's copy: only projects that were opened on this phone before can be opened.
  const listFromCopy = useProject((s) => s.listFromCopy)
  const copies = useOffline((s) => s.projects)
  const copiesKnown = useOffline((s) => s.loaded)
  const connected = useLink((s) => s.state.kind === 'connected')
  const loadList = useProject((s) => s.loadList)
  const go = useUi((s) => s.go)
  const computer = useLink((s) => s.computers.find((c) => c.id === s.currentId))
  const last = useResume((s) => (computer ? s.data.last[computer.id] : undefined))
  const [creating, setCreating] = useState(false)
  const [title, setTitle] = useState('')
  const [opening, setOpening] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  // A ref as well: a second Enter can arrive before the screen has re-rendered with busy set.
  const creatingNow = useRef(false)

  useEffect(() => void loadList(), [loadList])

  /** `keys`: opened with a key, so the keyboard's place goes to the opened page's back button. */
  const open = async (folder: string, keys: boolean): Promise<void> => {
    setOpening(folder)
    try {
      if (await useProject.getState().open(folder)) {
        keepPlace(keys ? 'back' : null)
        go('workspace')
      }
    } finally {
      setOpening(null)
    }
  }

  /** Whether the project can't be opened now: the list is from the phone and there is no copy of it. */
  const noCopyOf = (folder: string): boolean => !canOpenFromCopy({ listFromCopy, loaded: copiesKnown, copies, folder })
  // Where the owner was last. Not shown when that project is gone, or another one is in its folder now.
  const lastProject = last && projects.find((p) => p.folder === last.folder && (last.projectId === undefined || p.id === last.projectId))

  const create = async (keys = false): Promise<void> => {
    if (creatingNow.current || busy || !title.trim()) return
    creatingNow.current = true
    setBusy(true)
    try {
      if (await useProject.getState().create(title)) {
        setCreating(false)
        setTitle('')
        keepPlace(keys ? 'back' : null)
        go('workspace')
      }
    } finally {
      creatingNow.current = false
      setBusy(false)
    }
  }

  return (
    <div className="flex h-full flex-col">
      <TopBar>
        <div className="flex size-11 items-center justify-center">
          <LogoMark className="h-6" />
        </div>
        <div className="min-w-0 flex-1 px-1">
          <h1 className="font-[family-name:var(--font-display)] text-[17px] font-semibold">Projects</h1>
          <p className="truncate text-[12px] text-faint">On {computer?.name ?? 'your computer'}</p>
        </div>
        <IconButton label="Refresh" onClick={() => void loadList()} disabled={loading}>
          {loading ? <Spinner /> : <RefreshCw size={19} />}
        </IconButton>
        <IconButton label="Settings" onClick={() => go('settings')}>
          <SettingsIcon size={20} />
        </IconButton>
      </TopBar>
      <div className="px-safe pb-safe min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-lg space-y-3 px-4 py-4">
          {last && lastProject && (
            <button className="flex w-full items-center gap-3 rounded-2xl border border-border bg-panel px-4 py-3.5 text-left active:bg-hover disabled:opacity-60" disabled={!!opening || noCopyOf(last.folder)} onClick={(e) => void open(last.folder, byKey(e))}>
              <PenLine size={21} className="shrink-0 text-accent" />
              <span className="min-w-0 flex-1">
                <span className="block truncate text-[16px] font-medium">Continue</span>
                <span className="block truncate text-[13px] text-faint">{noCopyOf(last.folder) ? NOT_ON_PHONE : `${lastProject.title} · ${last.sceneTitle}`}</span>
              </span>
              {opening === last.folder ? <Spinner className="text-accent" /> : <ChevronRight size={18} className="shrink-0 text-muted" />}
            </button>
          )}
          <GoalCard />
          <CaptureQueue />
          <WaitingTexts />
          <Button className="w-full" disabled={!connected} onClick={() => go('adventures')}><Signpost size={18} /> Adventures</Button>
          <Button size="lg" variant="primary" className="w-full" disabled={!connected} onClick={() => setCreating(true)}>
            <Plus size={18} /> New project
          </Button>
          {newThingsHint(connected) && <p className="px-1 text-[12.5px] text-muted">{newThingsHint(connected)}</p>}
          {error && <p className="rounded-lg border border-danger-border bg-danger-bg p-3 text-[14px] text-danger-text">{error}</p>}
          {!loading && !error && projects.length === 0 && <p className="py-10 text-center text-[14px] text-faint">No projects yet. Start one here, or in the Writing page on the computer.</p>}
          {listFromCopy && projects.length > 0 && <p className="px-1 text-[12.5px] text-faint">{FROM_COPY_LINE}</p>}
          {projects.map((p) => {
            const noCopy = noCopyOf(p.folder)
            return (
            <button ref={placeRef(`project:${p.folder}`)} key={p.folder} className="flex w-full items-center gap-3 rounded-2xl border border-border bg-panel px-4 py-3.5 text-left active:bg-hover disabled:opacity-60" disabled={!!opening || noCopy} onClick={(e) => void open(p.folder, byKey(e))}>
              <BookOpen size={21} className="shrink-0 text-accent" />
              <span className="min-w-0 flex-1">
                <span className="block truncate text-[16px] font-medium">{p.title}</span>
                <span className="block truncate text-[13px] text-faint">
                  {noCopy ? NOT_ON_PHONE : `${counted(p.words, 'word')} · ${relativeTime(Date.parse(p.updatedAt) || 0)}`}
                </span>
              </span>
              {opening === p.folder && <Spinner className="text-accent" />}
            </button>
            )
          })}
        </div>
      </div>
      <Sheet
        open={creating}
        onOpenChange={setCreating}
        title="New project"
        description="It is made in the Writing folder on the computer."
        footer={
          <>
            <Button onClick={() => setCreating(false)}>Cancel</Button>
            <Button variant="primary" disabled={!title.trim() || busy} onClick={(e) => void create(byKey(e))}>
              Create
            </Button>
          </>
        }
      >
        <div className="px-4 pb-4">
          <Input autoFocus value={title} onChange={(e) => setTitle(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && void create()} placeholder="Title of the story" />
        </div>
      </Sheet>
    </div>
  )
}
