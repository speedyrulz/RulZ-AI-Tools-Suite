import { ArrowLeft, BookMarked, ListChecks, ListTree, Maximize2, MessagesSquare, Minimize2, PenLine, ScanSearch, Search, Settings as SettingsIcon, SquareStack } from 'lucide-react'
import { useEffect, useState } from 'react'
import { OfflineStrip } from '../components/LinkStatus'
import { ModeLine } from '../components/ModeLine'
import { BibleTab } from '../components/BibleTab'
import { CheckTab } from '../components/CheckTab'
import { ConflictSheet, SaveBadge } from '../components/EditorParts'
import { GuidedTab } from '../components/GuidedTab'
import { InterviewTab } from '../components/InterviewTab'
import { JobsSheet } from '../components/JobCards'
import { NeedsComputer } from '../components/NeedsComputer'
import { OutlineSheet } from '../components/OutlineSheet'
import { ReadingBar } from '../components/ReadAloud'
import { SearchSheet } from '../components/SearchSheet'
import { StateTab } from '../components/StateTab'
import { WriteTab } from '../components/WriteTab'
import { Button, IconButton, Sheet, TopBar } from '../components/ui'
import { cn } from '../lib/format'
import { byKey, keepPlace, placeRef } from '../lib/keyPlace'
import { flatScenes, scenePath, stillOpenAfterRefusal } from '../lib/outlineOps'
import { needsTab } from '../lib/waiting'
import { hasUnsent } from '../stores/draftSync'
import { useScene } from '../stores/editor'
import { useGuided } from '../stores/guided'
import { useJobs } from '../stores/jobs'
import { useLink } from '../stores/link'
import { useProject } from '../stores/project'
import { useResume } from '../stores/resume'
import { sceneFor } from '../lib/resume'
import { useUi, type Tab } from '../stores/ui'

const TABS: { id: Tab; label: string; icon: typeof PenLine }[] = [
  { id: 'write', label: 'Write', icon: PenLine },
  { id: 'guided', label: 'Guided', icon: ListChecks },
  { id: 'bible', label: 'Bible', icon: BookMarked },
  { id: 'state', label: 'State', icon: SquareStack },
  { id: 'check', label: 'Check', icon: ScanSearch },
  { id: 'interview', label: 'Interview', icon: MessagesSquare }
]

/**
 * Leaves the project: unsaved text is sent first, then the computer is told the project is closed. Resolves false
 * (and stays) while a conflict on the open scene waits for an answer.
 */
export async function leaveProject(): Promise<boolean> {
  // Unsaved wizard text is asked about first; cancelling keeps everything where it is.
  if (!(await useGuided.getState().askLeave())) return false
  if (!(await useScene.getState().leave())) return false
  await useProject.getState().close()
  useGuided.getState().reset()
  useUi.getState().setScene(null)
  return true
}

function LeaveGuidedSheet() {
  const ask = useGuided((s) => s.leaveAsk)
  const answer = useGuided((s) => s.answerLeave)
  return (
    <Sheet
      open={ask !== null}
      onOpenChange={(o) => !o && answer(false)}
      title="Leave with unsaved changes?"
      description="A guided form has changes that are not saved. Leaving the project drops them."
      footer={
        <>
          <Button onClick={() => answer(false)}>Stay</Button>
          <Button variant="danger" onClick={() => answer(true)}>
            Discard and leave
          </Button>
        </>
      }
    />
  )
}

export function Workspace() {
  const state = useProject((s) => s.state)
  const tab = useUi((s) => s.tab)
  const setTab = useUi((s) => s.setTab)
  const sceneId = useUi((s) => s.sceneId)
  const setScene = useUi((s) => s.setScene)
  const go = useUi((s) => s.go)
  const setOutlineOpen = useUi((s) => s.setOutlineOpen)
  const focus = useUi((s) => s.focus)
  const setFocus = useUi((s) => s.setFocus)
  const [searchOpen, setSearchOpen] = useState(false)
  // The project comes from the phone's copy (not open on the computer): Write and Bible work, the other tabs need the computer.
  // (Not set when the connection merely drops: those tabs hold unsaved forms and stay as they are.)
  const fromCopy = useProject((s) => s.fromCopy)
  const copyRefused = useProject((s) => s.copyRefused)
  const folder = state?.folder
  const outline = state?.outline
  const projectId = state?.project.id

  // The results the computer still holds for this project (from before the app was closed or the phone slept).
  useEffect(() => {
    if (folder && !fromCopy) void useJobs.getState().refresh(folder)
  }, [folder, fromCopy])

  // Choose the scene: the one written last, else the first. A scene that is gone (deleted, or removed on the
  // computer) is replaced by the first one.
  useEffect(() => {
    if (!folder || !outline) return
    const all = flatScenes(outline)
    if (sceneId && all.some((s) => s.scene.id === sceneId)) return
    let cancelled = false
    void useResume.getState().ready().then(() => {
      if (cancelled) return
      const wanted = sceneFor(useResume.getState().data, useLink.getState().currentId ?? '', folder, projectId)
      setScene(all.find((s) => s.scene.id === wanted)?.scene.id ?? all[0]?.scene.id ?? null)
    })
    return () => {
      cancelled = true
    }
  }, [folder, outline, projectId, sceneId, setScene])

  // Open the scene's file when the scene changes.
  const found = outline && sceneId ? flatScenes(outline).find((s) => s.scene.id === sceneId) : undefined
  const path = found ? scenePath(found.scene) : null
  useEffect(() => {
    if (!folder || !path) return
    void useScene.getState().open(folder, path).then((ok) => {
      if (ok) return
      const now = useProject.getState().state?.outline
      if (!now || !sceneId) return
      const scenes = flatScenes(now).map((s) => ({ id: s.scene.id, path: scenePath(s.scene) }))
      const back = stillOpenAfterRefusal(scenes, { folder, id: sceneId }, useUi.getState().sceneId, useScene.getState().buffer)
      if (back) setScene(back)
    })
    // sceneId is what picks path.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [folder, path])

  // Remember the scene that is open, by the name it has now (it can be renamed while it is open).
  const isOpen = useScene((s) => !!s.buffer && s.buffer.folder === folder && s.buffer.path === path)
  const title = found?.scene.title
  useEffect(() => {
    const { computerId } = useScene.getState()
    if (isOpen && computerId && folder && sceneId && title !== undefined) useResume.getState().setLast(computerId, { folder, projectId, sceneId, sceneTitle: title })
  }, [isOpen, folder, projectId, sceneId, title])

  /** The editor was closed by the owner's choice about a scene removed on the computer: the scene on screen is opened now. */
  const afterGone = (closedPath: string): void => {
    const project = useProject.getState().state
    const id = useUi.getState().sceneId
    const open = project && id ? flatScenes(project.outline).find((s) => s.scene.id === id) : undefined
    // The same scene still in the outline stays closed while its text waits here (its panel says so), and opens empty once
    // the text was thrown away. A gone one is replaced by the effect above.
    if (project && open && (scenePath(open.scene) !== closedPath || !hasUnsent(project.folder, closedPath))) void useScene.getState().open(project.folder, scenePath(open.scene))
  }

  if (!state) return null

  // Focus mode only exists on the Write tab.
  const focused = focus && tab === 'write'

  return (
    <div className={cn('flex h-full flex-col', focused && 'pt-safe pb-safe')}>
      {focused && (
        <IconButton
          label="Leave focus mode"
          className="fixed right-2 z-40 border border-border bg-panel opacity-40 transition-opacity active:opacity-100 focus-visible:opacity-100"
          style={{ top: 'calc(var(--safe-area-inset-top, env(safe-area-inset-top, 0px)) + 8px)' }}
          onClick={() => setFocus(false)}
        >
          <Minimize2 size={20} />
        </IconButton>
      )}
      {!focused && (
      <>
      <TopBar>
        <IconButton
          ref={placeRef('back')}
          label="Back to projects"
          onClick={async (e) => {
            // Asked for before leaving: the list is drawn as soon as the project is closed.
            keepPlace(byKey(e) ? `project:${state.folder}` : null)
            if (await leaveProject()) go('projects')
            else keepPlace(null)
          }}
        >
          <ArrowLeft size={21} />
        </IconButton>
        <button className="min-w-0 flex-1 rounded-lg py-1 text-left active:bg-hover" onClick={() => setOutlineOpen(true)}>
          <div className="truncate font-[family-name:var(--font-display)] text-[16px] font-semibold">{state.project.title}</div>
          <div className="truncate text-[12px] text-faint">{found ? `${found.chapterTitle} · ${found.scene.title}` : 'Choose a scene'}</div>
        </button>
        <SaveBadge store={useScene} />
        {tab === 'write' && (
          <IconButton label="Focus mode" onClick={() => setFocus(true)}>
            <Maximize2 size={20} />
          </IconButton>
        )}
        <IconButton label="Search the project" onClick={() => setSearchOpen(true)}>
          <Search size={20} />
        </IconButton>
        {/* On a narrow phone the Write tab leaves this to the title and the scene's own row, so the project name fits. */}
        <IconButton label="Chapters and scenes" className={tab === 'write' ? 'max-[430px]:hidden' : undefined} onClick={() => setOutlineOpen(true)}>
          <ListTree size={20} />
        </IconButton>
        <IconButton label="Settings" onClick={() => go('settings')}>
          <SettingsIcon size={20} />
        </IconButton>
      </TopBar>
      <OfflineStrip />
      <ModeLine mode="writing" modelId={state.project.modelId} />
      {fromCopy && copyRefused && (
        <p role="status" className="shrink-0 border-b border-border bg-panel px-4 py-2 text-[12.5px] text-warn">
          Your computer couldn’t open this project: {copyRefused} It stays open from the copy on this phone, and what you write is kept here.
        </p>
      )}
      </>
      )}
      <div className="px-safe min-h-0 flex-1">
        {tab === 'write' && <WriteTab />}
        {tab === 'bible' && <BibleTab />}
        {needsTab(tab, fromCopy) ? (
          <NeedsComputer feature={tab as 'guided' | 'state' | 'check' | 'interview'} />
        ) : (
          <>
            {tab === 'state' && <StateTab />}
            {tab === 'check' && <CheckTab />}
            {tab === 'interview' && <InterviewTab />}
            {tab === 'guided' && <GuidedTab />}
          </>
        )}
      </div>
      <ReadingBar />
      {!focused && (
        <nav className="pb-safe px-safe shrink-0 border-t border-border bg-panel">
          <div className="grid grid-cols-6">
            {TABS.map((t) => (
              <button key={t.id} aria-current={tab === t.id ? 'page' : undefined} className={cn('flex h-14 flex-col items-center justify-center gap-0.5 text-[11.5px]', tab === t.id ? 'text-accent-text' : 'text-muted active:bg-hover')} onClick={() => setTab(t.id)}>
                <t.icon size={20} />
                {t.label}
              </button>
            ))}
          </div>
        </nav>
      )}
      <OutlineSheet />
      <JobsSheet />
      <SearchSheet open={searchOpen} onOpenChange={setSearchOpen} />
      <ConflictSheet store={useScene} onClosed={afterGone} />
      <LeaveGuidedSheet />
    </div>
  )
}
