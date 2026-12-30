import { ArrowLeft, ArrowUp, Binary, Brain, Check, ChevronDown, ChevronRight, Clock, Copy, CornerDownRight, FolderOpen, Github, SlidersHorizontal, History, ListChecks, ListPlus, LoaderCircle, MessageSquarePlus, NotebookPen, Package, Paperclip, Pencil, Play, Redo2, RotateCcw, ScanSearch, Settings, Sparkles, Square, Trash2, Trophy, Undo2, Wrench, X } from 'lucide-react'
import { toast } from 'sonner'
import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState, type DragEvent } from 'react'
import { flushSync } from 'react-dom'
import { ApprovalDialog } from '../components/ApprovalDialog'
import { ContextMeter } from '../components/ContextMeter'
import { CostMeter } from '../components/CostMeter'
import { DraftMeter } from '../components/DraftMeter'
import { HistoryDialog } from '../components/HistoryDialog'
import { NotesDialog } from '../components/NotesDialog'
import { PlanDialog } from '../components/PlanDialog'
import { ChecksDialog } from '../components/ChecksDialog'
import { GithubDialog } from '../components/GithubDialog'
import { PdfChip } from '../components/PdfChips'
import { PointedChip } from '../components/PointedChip'
import { QueuePanel } from '../components/QueuePanel'
import { ReDialog, useReOverview } from '../components/ReDialog'
import { LogoMark } from '../components/Logo'
import { Markdown } from '../components/Markdown'
import { ConnectionHelp } from '../components/NotConnected'
import { RunPanel } from '../components/RunPanel'
import { ReviewCard, SecondLookBar } from '../components/SecondLook'
import { SidePanel } from '../components/SidePanel'
import { modelLabel, rentalText } from '../components/common'
import { ReloadBar } from '../components/ReloadBar'
import { Badge, Button, Dialog, DropdownMenu, IconButton, Kbd, Select, Textarea, Tooltip } from '../components/ui'
import { errorMessage, invoke } from '../lib/api'
import { EARLIER_MARGIN, EARLIER_STEP, hiddenAtFirst, SHOW_ALL_EVENT, thoughtPieces } from '../lib/conversation'
import { whenFocusIsLost } from '../lib/focus'
import { cn } from '../lib/format'
import { activeModelId, chosenRentalGone, useApp } from '../stores/app'
import { chipsOf, useAttachments } from '../stores/attachments'
import { useDrafts } from '../stores/drafts'
import { REVIEW_WAIT, undoableTask, useBusy, useWorkspace } from '../stores/workspace'
import { FOCUS_EVENT, pointedOf, usePointed, usePointing } from '../stores/pointed'
import { useQueue } from '../stores/queue'
import { ThemeToggle } from './Home'
import { undosLostWith, whyNotDelete, whyNotRedo } from '@shared/history'
import { CLOUD_NOTE, CLOUD_NOTICE, cloudText, RENTAL_NOTE } from '@shared/modes'
import { attachedLabelOf, MAX_IMAGES_PER_MESSAGE, MAX_PDFS_PER_MESSAGE } from '@shared/pdf'
import type { ReadOnlyMode, StuckHelperModel, TimelineItem } from '@shared/types'
import { splitThink, thinkingOpen } from '@shared/think'

type Mode = ReadOnlyMode | 'build'

/** The choices beside Send, what each does in one line, and what the empty box asks. */
const MODES: { value: Mode; label: string; hint: string; placeholder: string }[] = [
  { value: 'build', label: 'Build', hint: 'I change files and run things to do what you ask', placeholder: 'What should I build or change?' },
  { value: 'ask', label: 'Just ask', hint: 'I read your project and answer. I change nothing and run nothing', placeholder: 'What do you want to know about this project?' },
  { value: 'plan', label: 'Plan first', hint: 'I read your project and write a plan. Nothing is built until you approve it', placeholder: 'What should I plan?' }
]

/** The small line above a request that wasn't started as a plain build. */
const MODE_CAPTIONS: Record<Mode, string> = { ask: 'Just asking', plan: 'Plan first', build: 'Building your approved plan' }

const EXAMPLES = [
  'Make a simple to-do list desktop app',
  'Make a calculator website with big buttons',
  'Make a video upscaler with a drag-and-drop window'
]

export function Workspace() {
  const connected = useApp((s) => s.connection.status === 'connected')
  const running = useWorkspace((s) => s.running)
  const prompt = useWorkspace((s) => s.prompt)
  const stop = useWorkspace((s) => s.stop)
  const projectPath = useWorkspace((s) => s.project?.path)
  const pointing = usePointing((s) => !!projectPath && s.project === projectPath)

  // Esc stops the task (or first the wait for a click in the preview). Dialogs and menus handle their own Esc first: Radix closes the layer and
  // marks the key as handled, and by the time it gets here the dialog may already be gone.
  useEffect(() => {
    const onKey = (e: KeyboardEvent): void => {
      if (e.key !== 'Escape' || e.defaultPrevented) return
      if (document.querySelector('[role="dialog"], [role="menu"]')) return
      if (pointing) usePointing.getState().cancel()
      else if (running && prompt?.kind !== 'approval') stop()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [running, prompt, stop, pointing])

  return (
    <div className="flex h-full flex-col">
      <TopBar />
      {!connected && (
        <div className="border-b border-border bg-panel-2 px-6 py-4">
          <ConnectionHelp compact />
        </div>
      )}
      <div className="flex min-h-0 flex-1">
        <div className="flex min-w-0 flex-1 flex-col">
          {/* Two keys: with the same one, React leaves the old project's conversation on screen. */}
          <Conversation key={`conversation:${projectPath}`} />
          <PromptCard />
          <Composer key={`composer:${projectPath}`} />
          <RunPanel />
        </div>
        <SidePanel />
      </div>
      <ApprovalDialog />
    </div>
  )
}

function TopBar() {
  const project = useWorkspace((s) => s.project)!
  const running = useWorkspace((s) => s.running)
  // A second look is no task, but the buttons that need an idle project wait for it too.
  const reviewing = useWorkspace((s) => !!s.reviewing)
  const busy = running || reviewing
  const tip = (text: string): string => (reviewing ? REVIEW_WAIT : text)
  // Only what the bar shows: the tasks and the run change with every piece of output.
  const undoTask = useWorkspace((s) => undoableTask(s.tasks))
  // Which task is the last one is about to change.
  const bringingBack = useWorkspace((s) => s.bringingBack)
  const appRunning = useWorkspace((s) => !!s.run?.running)
  const close = useWorkspace((s) => s.close)
  const startRun = useWorkspace((s) => s.startRun)
  const stopRun = useWorkspace((s) => s.stopRun)
  const undo = useWorkspace((s) => s.undo)
  const share = useWorkspace((s) => s.share)
  const check = useWorkspace((s) => s.check)
  const memory = useWorkspace((s) => s.memory)
  const setSettingsOpen = useApp((s) => s.setSettingsOpen)
  const setCodingOpen = useApp((s) => s.setCodingOpen)
  // The task the confirmation names: that one is undone, even if the list changes while it is open.
  const [confirmUndo, setConfirmUndo] = useState<{ id: string; title: string } | null>(null)
  // Undoing it would then take newer work with it.
  const undoStale = useWorkspace((s) => !!confirmUndo && undoableTask(s.tasks)?.id !== confirmUndo.id)
  const [historyOpen, setHistoryOpen] = useState(false)
  const [notesOpen, setNotesOpen] = useState(false)
  const [checksOpen, setChecksOpen] = useState(false)
  const [reOpen, setReOpen] = useState(false)
  const [confirmShare, setConfirmShare] = useState(false)
  const [githubOpen, setGithubOpen] = useState(false)
  // Labels show only where all of them fit beside the project name and the model (tests/e2e/top-bar.e2e.ts measures it);
  // narrower windows keep the icons (the aria-label and the tooltip name the button).
  const label = (text: string) => <span className="hidden min-[1840px]:inline">{text}</span>

  return (
    <header className="flex h-14 shrink-0 items-center gap-1.5 min-[1280px]:gap-3 border-b border-border bg-panel px-3">
      <Tooltip content={tip('Back to your projects')}>
        <button
          className="flex shrink-0 items-center gap-2 rounded-lg px-2 py-1.5 text-muted hover:bg-hover hover:text-text disabled:opacity-40"
          onClick={() => void close()}
          disabled={busy}
          aria-label="Back to your projects"
        >
          <ArrowLeft size={16} />
          <LogoMark className="w-7" />
        </button>
      </Tooltip>
      <div className="min-w-[5.5rem] shrink-[8]">
        <div className="truncate text-[15px] font-semibold">{project.name}</div>
        <div className="truncate text-[11px] text-faint">{project.path}</div>
      </div>
      <ModelChip />
      <div className="flex-1" />
      {/* Below 1100 px the button keeps only its icon, so the project and model names have the room. */}
      <Tooltip content={appRunning ? 'Stop my app' : 'Run my app'}>
        <span>
          {appRunning ? (
            <Button variant="danger" className="h-9.5 px-4 text-sm" aria-label="Stop my app" onClick={() => void stopRun()}>
              <Square size={14} fill="currentColor" /> <span className="max-[1099px]:hidden">Stop my app</span>
            </Button>
          ) : (
            <Button variant="primary" className="h-9.5 px-4 text-sm" aria-label="Run my app" onClick={() => void startRun()} disabled={running}>
              <Play size={15} fill="currentColor" /> <span className="max-[1099px]:hidden">Run my app</span>
            </Button>
          )}
        </span>
      </Tooltip>
      <Tooltip content={tip('Make your app into a file you can give to other people')}>
        <span>
          <Button className="h-9.5 px-3 text-sm" aria-label="Share my app" disabled={busy} onClick={() => setConfirmShare(true)}>
            <Package size={15} /> {label('Share my app')}
          </Button>
        </span>
      </Tooltip>
      <Tooltip content={tip('Back up this project to a private repository in your GitHub account')}>
        <span>
          <Button className="h-9.5 px-3 text-sm" aria-label="Save to GitHub" disabled={busy} onClick={() => setGithubOpen(true)}>
            <Github size={15} /> {label('Save to GitHub')}
          </Button>
        </span>
      </Tooltip>
      <Tooltip content={tip('Run your app and try it out, without changing anything')}>
        <span>
          <Button className="h-9.5 px-3 text-sm" aria-label="Check my app" disabled={busy} onClick={() => void check()}>
            <ScanSearch size={15} /> {label('Check my app')}
          </Button>
        </span>
      </Tooltip>
      <Tooltip content={tip(undoTask ? `Put the project back to how it was before “${undoTask.title}”` : 'Nothing to undo yet')}>
        <span>
          <Button className="h-9.5 px-3 text-sm" aria-label="Undo last task" disabled={!undoTask || busy || bringingBack} onClick={() => undoTask && setConfirmUndo(undoTask)}>
            <Undo2 size={15} /> {label('Undo last task')}
          </Button>
        </span>
      </Tooltip>
      <Tooltip content="See every task and go back to before any of them">
        <Button className="h-9.5 px-3 text-sm" aria-label="History" onClick={() => setHistoryOpen(true)}>
          <History size={15} /> {label('History')}
        </Button>
      </Tooltip>
      <Tooltip content={memory ? 'Things I always remember for this project (you have notes)' : 'Things I should always remember for this project'}>
        <Button className={cn('h-9.5 px-3 text-sm', memory && 'border-accent/50')} aria-label="Notes" onClick={() => setNotesOpen(true)}>
          <NotebookPen size={15} /> {label('Notes')}
        </Button>
      </Tooltip>
      <Tooltip content="Saved checks: features that worked, tried again after every task that changes files">
        <Button className="h-9.5 px-3 text-sm" aria-label="Checks" onClick={() => setChecksOpen(true)}>
          <ListChecks size={15} /> {label('Checks')}
        </Button>
      </Tooltip>
      <Tooltip content="Reverse engineering: analyse or clone a program, practice tasks, and the sessions done so far">
        <Button className="h-9.5 px-3 text-sm" aria-label="Reverse engineering" onClick={() => setReOpen(true)}>
          <Binary size={15} /> {label('Reverse engineering')}
        </Button>
      </Tooltip>
      <Tooltip content="Coding practice: small web pages the model builds on its own, graded by the app, and a scoreboard of models and settings">
        <Button className="h-9.5 px-3 text-sm" aria-label="Coding practice" onClick={() => setCodingOpen(true)}>
          <Trophy size={15} /> {label('Coding practice')}
        </Button>
      </Tooltip>
      <ReDialog open={reOpen} onOpenChange={setReOpen} />
      <HistoryDialog open={historyOpen} onOpenChange={setHistoryOpen} />
      <NotesDialog open={notesOpen} onOpenChange={setNotesOpen} />
      <ChecksDialog open={checksOpen} onOpenChange={setChecksOpen} />
      <GithubDialog open={githubOpen} onOpenChange={setGithubOpen} />
      <Dialog
        open={confirmShare}
        onOpenChange={setConfirmShare}
        title="Share your app?"
        footer={
          <>
            <Button onClick={() => setConfirmShare(false)}>Cancel</Button>
            <Button
              variant="primary"
              onClick={() => {
                setConfirmShare(false)
                void share()
              }}
            >
              <Package size={14} /> Package it
            </Button>
          </>
        }
      >
        <div className="space-y-2 px-5 py-4 text-sm text-muted">
          <p>
            I'll package your app into one file you can give to other people: a program (<b className="text-text">.exe</b>) for desktop apps, or a{' '}
            <b className="text-text">.zip</b> for websites. They won't need to install anything else.
          </p>
          <p>This can take a few minutes, and the first time I may need to download packaging tools. I'll ask before running commands, as usual.</p>
        </div>
      </Dialog>
      <ThemeToggle className="shrink-0" />
      <IconButton className="shrink-0" label="Settings" onClick={() => setSettingsOpen(true)}>
        <Settings size={17} />
      </IconButton>
      <Dialog
        open={!!confirmUndo}
        onOpenChange={(open) => !open && setConfirmUndo(null)}
        title="Undo the last task?"
        footer={
          <>
            <Button onClick={() => setConfirmUndo(null)}>Cancel</Button>
            <Button
              variant="primary"
              disabled={busy || bringingBack || undoStale}
              onClick={() => {
                setConfirmUndo(null)
                if (confirmUndo) void undo(confirmUndo.id)
              }}
            >
              <Undo2 size={14} /> Undo
            </Button>
          </>
        }
      >
        <p className="px-5 py-4 text-sm text-muted">
          This puts your project back to exactly how it was before <b className="text-text">“{confirmUndo?.title}”</b>. Everything that task added or
          changed will be removed.
        </p>
        {undoStale && <p className="px-5 pb-4 text-sm text-warn">Your project has changed since you opened this. Close this box and try again.</p>}
      </Dialog>
    </header>
  )
}

function ModelChip() {
  const settings = useApp((s) => s.settings)
  const connection = useApp((s) => s.connection)
  const activity = useApp((s) => s.activity)
  const setSettingsOpen = useApp((s) => s.setSettingsOpen)
  const update = useApp((s) => s.updateSettings)
  const busy = useBusy()
  const id = activeModelId(settings, connection)
  const model = connection.models.find((m) => m.id === id)
  const connected = connection.status === 'connected'

  const gone = chosenRentalGone(settings, connection)
  let dot = <span className="size-2 shrink-0 rounded-full bg-faint/60" />
  let status = 'Loads when you start'
  if (!connected) {
    dot = <span className="size-2 shrink-0 rounded-full bg-danger" />
    status = 'Not connected'
  } else if (gone) {
    dot = <span className="size-2 shrink-0 rounded-full bg-danger" />
    status = model ? 'Choose it again' : settings?.modelCloud ? 'Not on OpenRouter now' : 'Not on a rental now'
  } else if (model?.cloud) {
    dot = <span className="size-2 shrink-0 rounded-full bg-warn" />
    status = 'Your code goes to OpenRouter'
  } else if (model?.rental) {
    dot = <span className="size-2 shrink-0 rounded-full bg-warn" />
    status = model.rental.reconnecting ? 'Rental reconnecting…' : 'Ready on a rental'
  } else if (activity === 'loading') {
    dot = <LoaderCircle size={13} className="shrink-0 animate-spin text-accent" />
    status = 'Loading…'
  } else if (model?.loaded) {
    dot = <span className="size-2 shrink-0 rounded-full bg-ok" />
    status = 'Ready'
  }

  // A narrow window keeps the model's name over a status that is nothing to act on; the tooltip still says it.
  const calm = connected && !gone && !model?.cloud && !model?.rental
  const name = id ? modelLabel(id) : 'No model'
  const notice = gone ?? (model?.cloud ? CLOUD_NOTICE : model?.rental ? RENTAL_NOTE : undefined)

  const sorted = [...connection.models].sort((a, b) => Number(b.loaded) - Number(a.loaded) || a.id.localeCompare(b.id))
  return (
    <DropdownMenu
      align="start"
      trigger={
        <button
          aria-label="Change the AI model"
          title={notice ? `${name}. ${notice}` : `${name} (${status})`}
          className="ml-2 flex h-9 max-w-[340px] min-w-32 items-center gap-2 rounded-lg border border-border bg-panel-2 px-3 text-left transition-colors hover:border-accent/60"
        >
          {dot}
          <span className="min-w-0 truncate text-[13px]">{name}</span>
          <span className={cn('max-w-[55%] shrink-0 truncate text-[11px] text-faint', calm && 'max-[1279px]:hidden min-[1840px]:max-[2099px]:hidden')}>{status}</span>
          <ChevronDown size={13} className="shrink-0 text-faint" />
        </button>
      }
      items={[
        // Switching mid-task would change models between steps, so it waits for the task to end.
        ...sorted.map((m) => ({
          label: `${modelLabel(m.id)}${m.cloud ? `  (${cloudText(m)})` : m.rental ? `  (${rentalText(m)})` : m.loaded ? '  (ready)' : ''}`,
          icon: <Check size={13} className={m.id === id ? 'text-accent' : 'invisible'} />,
          disabled: busy,
          onSelect: () => void update({ model: m.id })
        })),
        ...(sorted.length ? (['sep'] as const) : []),
        { label: 'Model settings…', icon: <SlidersHorizontal size={13} />, onSelect: () => setSettingsOpen(true) }
      ]}
    />
  )
}

function Conversation() {
  const timeline = useWorkspace((s) => s.timeline)
  const running = useWorkspace((s) => s.running)
  const status = useWorkspace((s) => s.status)
  const reviewing = useWorkspace((s) => s.reviewing)
  /** Its button under the conversation appears once the task has ended. */
  const lastFiles = useWorkspace((s) => s.tasks.at(-1)?.files.length ?? 0)
  const busy = running || !!reviewing
  const ref = useRef<HTMLDivElement>(null)
  const stick = useRef(true)
  const [editing, setEditing] = useState<string | null>(null)
  /** The message being added to "Things to always remember". */
  const [remember, setRemember] = useState<string | null>(null)
  /**
   * How many of the oldest messages are not on the page yet. Laying out hundreds at once freezes the window for a second
   * or more, so a project opens at its newest ones, and the earlier ones are added while the owner scrolls up. It only
   * goes down (another project gets a Conversation of its own).
   */
  const [hidden, setHidden] = useState(() => hiddenAtFirst(timeline.length))
  /** The first message shown before earlier ones were added, and where it was: it is put back there. */
  const anchor = useRef<{ node: Element; top: number } | null>(null)

  const showEarlier = (count: number): void => {
    const node = ref.current?.firstElementChild?.firstElementChild
    if (node) anchor.current = { node, top: node.getBoundingClientRect().top }
    setHidden((n) => Math.max(0, n - count))
  }

  useLayoutEffect(() => {
    const el = ref.current
    if (!el || !anchor.current) return
    const { node, top } = anchor.current
    anchor.current = null
    if (node.isConnected) el.scrollTop += node.getBoundingClientRect().top - top
  }, [hidden])

  useLayoutEffect(() => {
    const el = ref.current
    if (el && stick.current) el.scrollTop = el.scrollHeight
  }, [timeline, status, running, hidden, reviewing?.taskId, lastFiles])

  // Too little to scroll (short messages, a tall window, some deleted): the owner could not get to the earlier ones.
  useLayoutEffect(() => {
    const el = ref.current
    if (!el || !hidden || el.scrollHeight >= el.clientHeight + EARLIER_MARGIN) return
    // Deleting a request with hundreds of messages can leave fewer than were hidden: straight to the newest of what is
    // left. Step by step would be more updates in a row than React allows, and it would close the whole window's page.
    showEarlier(Math.max(EARLIER_STEP, hidden - hiddenAtFirst(timeline.length)))
  }, [timeline, hidden])

  // A jump needs everything there: to a request from the queue, or to the top with the Home key.
  useEffect(() => {
    if (!hidden) return
    const showAll = (): void => flushSync(() => showEarlier(Infinity))
    const onKey = (e: KeyboardEvent): void => {
      const t = e.target
      if (e.key === 'Home' && !(t instanceof HTMLElement && t.closest('input, textarea, [contenteditable], [role="dialog"], [role="menu"]'))) showAll()
    }
    window.addEventListener(SHOW_ALL_EVENT, showAll)
    window.addEventListener('keydown', onKey)
    return () => {
      window.removeEventListener(SHOW_ALL_EVENT, showAll)
      window.removeEventListener('keydown', onKey)
    }
  }, [hidden])

  if (!timeline.length && !running) return <EmptyState />

  // Once thoughts stream in, their own block replaces the "Thinking…" line.
  const last = timeline[timeline.length - 1]
  const thoughtsShown =
    running && status.phase === 'thinking' && last?.kind === 'assistant' && !!(last.reasoning || splitThink(last.text).reasoning)

  return (
    <>
      <div
        ref={ref}
        className="min-h-0 flex-1 overflow-y-auto"
        onScroll={(e) => {
          const el = e.currentTarget
          stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80
          if (hidden > 0 && !anchor.current && el.scrollTop < EARLIER_MARGIN) showEarlier(EARLIER_STEP)
        }}
        onPointerDown={(e) => {
          // The scroll bar is about to be dragged: adding messages meanwhile would pull the page away under the pointer.
          const el = e.currentTarget
          if (hidden > 0 && e.target === el && e.nativeEvent.offsetX >= el.clientWidth) showEarlier(Infinity)
        }}
      >
        <div className="mx-auto max-w-3xl space-y-5 px-6 py-6">
          {(hidden ? timeline.slice(Math.min(hidden, timeline.length - 1)) : timeline).map((item) => {
            if (item.kind === 'user') {
              if (editing === item.id) return <EditRequest key={item.id} item={item} onClose={() => setEditing(null)} />
              return <UserItem key={item.id} item={item} onEdit={setEditing} onRemember={setRemember} />
            }
            if (item.kind === 'assistant') {
              const streaming = running && item.id === last?.id
              return <AssistantItem key={item.id} item={item} streaming={streaming} thinking={streaming && status.phase === 'thinking'} />
            }
            return <NoticeItem key={item.id} item={item} running={busy} />
          })}
          {running && status.phase !== 'idle' && !thoughtsShown && (
            <div className="flex items-center gap-2.5 pl-9 text-[13px] text-muted">
              {status.phase === 'waiting' ? (
                <span className="size-2 rounded-full bg-warn" />
              ) : (
                <LoaderCircle size={15} className="animate-spin text-accent" />
              )}
              {status.text}
            </div>
          )}
          <SecondLookBar />
        </div>
      </div>
      <NotesDialog open={remember !== null} onOpenChange={(open) => !open && setRemember(null)} add={remember ?? ''} />
    </>
  )
}

/** A request or a note. Memoised, like the replies: streamed text must not re-render the whole conversation. */
const UserItem = memo(function UserItem({
  item,
  onEdit,
  onRemember
}: {
  item: Extract<TimelineItem, { kind: 'user' }>
  onEdit: (id: string) => void
  onRemember: (text: string) => void
}) {
  return (
    <div className="group flex flex-col items-end gap-1" data-task-request={item.taskId}>
      {item.note && (
        <span className="flex items-center gap-1 text-[11px] text-faint">
          <CornerDownRight size={12} />
          {item.note === 'cut' ? 'Note: stopped my reply to add this' : 'Note added while I was working'}
        </span>
      )}
      {item.mode && <span className="text-[11px] text-faint">{MODE_CAPTIONS[item.mode]}</span>}
      {item.mode === 'build' && <ApprovedPlan taskId={item.taskId} />}
      {item.attachments?.length ? (
        <div className="flex max-w-[85%] flex-wrap justify-end gap-1.5">
          {item.attachments.map((a) => (
            <PdfChip key={a.id} name={a.name} pages={a.pages} image={a.kind === 'image'} width={a.width} height={a.height} />
          ))}
        </div>
      ) : null}
      <div className="max-w-[85%] rounded-2xl rounded-br-md bg-accent-soft px-4 py-2.5 text-[14px] whitespace-pre-wrap">{item.text}</div>
      {item.pointed?.length ? (
        <div className="flex max-w-[85%] flex-wrap justify-end gap-1.5" role="group" aria-label="Parts of your page you pointed at">
          {item.pointed.map((p, i) => (
            <PointedChip key={i} element={p} />
          ))}
        </div>
      ) : null}
      <MessageActions item={item} copyText={item.text} onEdit={() => onEdit(item.id)} onRemember={item.text.trim() ? () => onRemember(item.text) : undefined} />
    </div>
  )
})

/** The plan a "Build this" request follows, folded away. Its own component, so only these messages watch the tasks. */
function ApprovedPlan({ taskId }: { taskId: string }) {
  const plan = useWorkspace((s) => s.tasks.find((t) => t.id === taskId)?.request?.approvedPlan)
  const [open, setOpen] = useState(false)
  if (!plan) return null
  return (
    <div className="flex max-w-[85%] flex-col items-end gap-1">
      <button type="button" className="flex items-center gap-1 text-[12px] text-muted hover:text-text" aria-expanded={open} onClick={() => setOpen(!open)}>
        <ChevronRight size={12} className={cn('shrink-0 transition-transform', open && 'rotate-90')} />
        The plan I follow
      </button>
      {open && <div className="max-h-72 overflow-y-auto rounded-lg border border-border bg-panel-2 px-3 py-2 text-[13px] whitespace-pre-wrap text-muted">{plan}</div>}
    </div>
  )
}

/** "Review plan" under a "Plan first" notice; nothing when the task has no plan (any more). */
function ReviewPlan({ taskId, running }: { taskId: string; running: boolean }) {
  const proposal = useWorkspace((s) => s.tasks.find((t) => t.id === taskId)?.proposal)
  const [open, setOpen] = useState(false)
  if (!proposal) return null
  return (
    <>
      <Button size="sm" className="mt-1.5" disabled={running} onClick={() => setOpen(true)}>
        <ListChecks size={13} /> Review plan
      </Button>
      <PlanDialog taskId={taskId} proposal={proposal} open={open} onOpenChange={setOpen} />
    </>
  )
}

/** "Bring it back" under the notice of the newest undo. Whether the files allow it is only looked at on the press. */
function BringBack({ noticeId, waiting }: { noticeId: string; waiting: boolean }) {
  const offered = useWorkspace((s) => s.undos.at(-1)?.notice === noticeId && !s.undos.at(-1)?.noGit && !s.undos.at(-1)?.lost)
  const busy = useWorkspace((s) => s.bringingBack)
  const reviewing = useWorkspace((s) => !!s.reviewing)
  const bringBack = useWorkspace((s) => s.bringBack)
  const queueRunning = useQueue((s) => s.queue?.state === 'running')
  if (!offered) return null
  const wait = reviewing
    ? REVIEW_WAIT
    : waiting
      ? 'Wait for the task to finish (or press Stop) first.'
      : queueRunning
        ? 'The queue is running: wait for it to finish, or pause it first.'
        : null
  return (
    <Tooltip content={wait ?? 'I put back exactly what this undo took away. If your files changed since, I tell you and change nothing.'} side="bottom">
      <span className="mt-1.5 inline-block">
        <Button size="sm" disabled={busy || !!wait} aria-busy={busy} onClick={() => void bringBack(noticeId)}>
          {busy ? <LoaderCircle size={13} className="animate-spin" /> : <Redo2 size={13} />} {busy ? 'Bringing it back…' : 'Bring it back'}
        </Button>
      </span>
    </Tooltip>
  )
}

/** `running`: a task or a second look goes on, so the buttons wait. */
const NoticeItem = memo(function NoticeItem({ item, running }: { item: Extract<TimelineItem, { kind: 'notice' }>; running: boolean }) {
  const fixCheck = useWorkspace((s) => s.fixCheck)
  const changedOnPurpose = useWorkspace((s) => s.changedOnPurpose)
  const report = useWorkspace((s) => (item.review ? s.tasks.find((t) => t.id === item.taskId)?.review : undefined))
  // A task too old to be kept leaves the notice's own words.
  if (report) return <ReviewCard taskId={item.taskId!} report={report} />
  return (
    <div
      className={cn(
        'mx-auto max-w-[90%] rounded-lg border px-3.5 py-2 text-center text-[13px]',
        item.tone === 'error' && 'border-danger/30 bg-danger/10 text-danger',
        item.tone === 'warn' && 'border-warn/30 bg-warn/10 text-warn',
        item.tone === 'ok' && 'border-ok/30 bg-ok/10 text-ok',
        item.tone === 'info' && 'border-border bg-panel-2 text-muted'
      )}
    >
      <Markdown text={item.text} />
      {item.reveal && (
        <Button size="sm" className="mt-1.5" onClick={() => void invoke('shell:showItem', item.reveal!).catch((e) => toast.error(errorMessage(e)))}>
          <FolderOpen size={13} /> Show in folder
        </Button>
      )}
      {item.fixCheck && item.taskId && (
        <Button size="sm" className="mt-1.5" disabled={running} onClick={() => void fixCheck(item.taskId!)}>
          <Wrench size={13} /> Fix these
        </Button>
      )}
      {item.reviewPlan && item.taskId && <ReviewPlan taskId={item.taskId} running={running} />}
      {item.changedOnPurpose && item.taskId && (
        <Button size="sm" className="mt-1.5 ml-1.5" disabled={running} onClick={() => void changedOnPurpose(item.taskId!)}>
          <Check size={13} /> This changed on purpose
        </Button>
      )}
      <BringBack noticeId={item.id} waiting={running} />
    </div>
  )
})

/**
 * One reply. Memoised: while a reply streams only that one re-renders, not the whole conversation.
 * `streaming`: it is the reply being written now; `thinking`: the agent is still in its thinking phase.
 */
const AssistantItem = memo(function AssistantItem({
  item,
  streaming,
  thinking
}: {
  item: Extract<TimelineItem, { kind: 'assistant' }>
  streaming: boolean
  thinking: boolean
}) {
  const inline = splitThink(item.text)
  const reasoning = [item.reasoning?.trim(), inline.reasoning].filter(Boolean).join('\n\n')
  const live = thinking && !inline.answer
  return (
    <div className="group flex gap-3">
      <span className="mt-1 w-6 shrink-0">
        <LogoMark className="w-6" alt="" />
      </span>
      <div className="min-w-0 flex-1 space-y-2">
        {reasoning && <ThinkingBlock text={reasoning} live={live} />}
        {inline.answer && <Markdown text={inline.answer} className="text-[14px]" live={streaming} />}
        {!streaming && <MessageActions item={item} copyText={inline.answer} />}
      </div>
    </div>
  )
})

/**
 * Copy, Delete, and (on the latest request) Edit and Run again. A Delete that can't be used says
 * why when clicked, rather than being greyed out with no reason.
 */
function MessageActions({ item, copyText, onEdit, onRemember }: { item: TimelineItem; copyText: string; onEdit?: () => void; onRemember?: () => void }) {
  const deleteItem = useWorkspace((s) => s.deleteItem)
  const redo = useWorkspace((s) => s.redo)
  const [copied, setCopied] = useState(false)
  const [confirmDelete, setConfirmDelete] = useState(false)
  const isUser = item.kind === 'user'
  // Derived values, not the whole timeline: streamed text then doesn't re-render every message's actions. These run for
  // every message at every change, so the conversation is searched only for a request, and never while a task runs
  // (the answer is then the same for all, and a reply's never depends on the rest).
  const noDelete = useWorkspace((s) =>
    s.reviewing ? REVIEW_WAIT : isUser && !s.running ? whyNotDelete(s.timeline, s.tasks, item.id, false) : whyNotDelete([item], [], item.id, s.running)
  )
  const canRedo = useWorkspace((s) => isUser && !s.running && !s.reviewing && s.tasks.at(-1)?.id === item.taskId && !whyNotRedo(s.timeline, s.tasks, item.id, false))
  const undoesFiles = useWorkspace((s) => {
    // Only the redo buttons use it.
    if (!isUser || s.running) return false
    const task = s.tasks.find((t) => t.id === item.taskId)
    return !!task?.files.length && !task.undone
  })

  const undosLost = useWorkspace((s) => (confirmDelete && isUser ? undosLostWith(s.undos, item.taskId) : 0))
  const noGit = useWorkspace((s) => !!s.undos.at(-1)?.noGit)
  const lost = useWorkspace((s) => !!s.undos.at(-1)?.lost)

  const copy = (): void => {
    void navigator.clipboard.writeText(copyText)
    setCopied(true)
    setTimeout(() => setCopied(false), 1200)
  }

  return (
    <div className={cn('flex items-center gap-0.5 opacity-0 transition-opacity group-hover:opacity-100 focus-within:opacity-100', isUser && 'justify-end')}>
      {copyText && (
        <IconButton label={copied ? 'Copied' : 'Copy'} onClick={copy}>
          {copied ? <Check size={13} /> : <Copy size={13} />}
        </IconButton>
      )}
      {onRemember && (
        <IconButton label="Remember this" onClick={onRemember}>
          <NotebookPen size={13} />
        </IconButton>
      )}
      {canRedo && onEdit && item.kind === 'user' && (
        <>
          <IconButton label={undoesFiles ? 'Edit and run again (undoes this task’s file changes first)' : 'Edit and run again'} onClick={onEdit} data-edit-request>
            <Pencil size={13} />
          </IconButton>
          <IconButton label={undoesFiles ? 'Run again (undoes this task’s file changes first)' : 'Run again'} onClick={() => void redo(item.taskId)}>
            <RotateCcw size={13} />
          </IconButton>
        </>
      )}
      <IconButton
        label={noDelete ?? (isUser ? 'Delete this request and my replies to it' : 'Delete this reply')}
        className={cn(noDelete && 'opacity-40')}
        aria-disabled={!!noDelete}
        onClick={() => (noDelete ? toast(noDelete) : setConfirmDelete(true))}
      >
        <Trash2 size={13} />
      </IconButton>
      {confirmDelete && (
        <Dialog
          open
          onOpenChange={setConfirmDelete}
          title={isUser ? 'Delete this request?' : 'Delete this reply?'}
          footer={
            <>
              <Button onClick={() => setConfirmDelete(false)}>Cancel</Button>
              <Button
                variant="danger"
                onClick={() => {
                  setConfirmDelete(false)
                  void deleteItem(item.id)
                }}
              >
                <Trash2 size={14} /> Delete
              </Button>
            </>
          }
        >
          <div className="space-y-2 px-5 py-4 text-sm">
            <p className="text-muted">
              {isUser
                ? 'This removes the request, your notes and my replies to it from the conversation, and I forget them. History still lists the task and its steps. This can’t be undone.'
                : 'This removes the reply from the conversation and I forget what it said. The steps I took stay. This can’t be undone.'}
            </p>
            {undosLost > 0 && (
              <p className="text-warn">
                {lost
                  ? 'You undid this request, and right now I can’t bring its work back. Even if that changes later, after deleting it you can’t'
                  : `You undid this request, and ${noGit ? 'once I find Git for Windows again you can' : 'right now you can still'} bring its work back. After deleting it you can’t`}
                {undosLost > 1 ? ', and neither can you bring back what you undid before that' : ''}.
              </p>
            )}
          </div>
        </Dialog>
      )}
    </div>
  )
}

/** Edits the latest request in place; "Run again" undoes its file changes first, then runs the new text. */
function EditRequest({ item, onClose }: { item: Extract<TimelineItem, { kind: 'user' }>; onClose: () => void }) {
  const pdfCount = item.attachments?.length ?? 0
  // A message of PDFs and pictures only shows a label as its text; editing starts from an empty box.
  const [text, setText] = useState(pdfCount && item.text === attachedLabelOf(item.attachments ?? []) ? '' : item.text)
  const ref = useRef<HTMLTextAreaElement>(null)
  const redo = useWorkspace((s) => s.redo)
  const running = useBusy()
  // Leaving without running it again: the focus goes back to the pencil that opened this.
  const cancel = (): void => {
    onClose()
    setTimeout(() => document.querySelector<HTMLElement>('[data-edit-request]')?.focus(), 0)
  }
  const task = useWorkspace((s) => s.tasks.find((t) => t.id === item.taskId))
  const undoesFiles = !!task?.files.length && !task.undone
  const stays = item.mode === 'ask' ? ' It stays a question.' : item.mode === 'plan' ? ' It stays a request for a plan.' : item.mode === 'build' ? ' It keeps the approved plan.' : ''
  const parts = item.pointed?.length ? (item.pointed.length === 1 ? ' The part you pointed at stays with it.' : ' The parts you pointed at stay with it.') : ''
  useEffect(() => {
    const el = ref.current
    if (!el) return
    el.focus()
    el.setSelectionRange(el.value.length, el.value.length)
  }, [])
  const submit = async (): Promise<void> => {
    if ((!text.trim() && !pdfCount) || running) return
    // The editor stays open when the call fails (redo shows the error), so the edited text is not lost.
    if (await redo(item.taskId, text)) {
      onClose()
      whenFocusIsLost(() => window.dispatchEvent(new Event(FOCUS_EVENT)))
    }
  }
  return (
    <div className="ml-auto w-[85%] space-y-2 rounded-xl border border-accent/40 bg-panel p-3">
      <Textarea
        ref={ref}
        value={text}
        rows={Math.min(14, Math.max(3, text.split('\n').length))}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Escape') {
            e.preventDefault() // handled here: it must not also stop a running task
            cancel()
          }
          if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) void submit()
        }}
        aria-label="Edit your request"
      />
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] text-faint">
          {undoesFiles ? `Running it again first undoes what “${task!.title}” changed in your files.` : 'Runs as a new task.'}
          {stays}
          {parts}
        </span>
        <div className="flex gap-2">
          <Button size="sm" onClick={cancel}>
            Cancel
          </Button>
          <Button size="sm" variant="primary" disabled={(!text.trim() && !pdfCount) || running} onClick={() => void submit()}>
            <RotateCcw size={13} /> Run again
          </Button>
        </div>
      </div>
    </div>
  )
}

/** The model's thinking above a reply: open while it streams, folded away once the answer starts (unless the owner keeps it open). */
function ThinkingBlock({ text, live }: { text: string; live: boolean }) {
  const keepOpen = useApp((s) => s.settings?.keepThinkingOpen ?? false)
  const [chosen, setChosen] = useState<boolean | null>(null)
  const [wasLive, setWasLive] = useState(live)
  if (live && !wasLive) setWasLive(true)
  const open = thinkingOpen(chosen, live, wasLive, keepOpen)
  const body = useRef<HTMLDivElement>(null)
  const pieces = useMemo(() => (open ? thoughtPieces(text) : []), [text, open])
  useLayoutEffect(() => {
    if (live && open && body.current) body.current.scrollTop = body.current.scrollHeight
  }, [text, live, open])
  return (
    <div className="rounded-lg border border-border bg-panel-2/60 text-[13px]">
      <button
        type="button"
        className="flex w-full items-center gap-1.5 px-3 py-1.5 text-left text-muted hover:text-text"
        onClick={() => setChosen(!open)}
        aria-expanded={open}
      >
        <ChevronRight size={13} className={cn('shrink-0 transition-transform', open && 'rotate-90')} />
        {live ? <LoaderCircle size={13} className="animate-spin text-accent" /> : <Brain size={13} />}
        {live ? 'Thinking…' : 'Thought process'}
      </button>
      {open && (
        <div ref={body} className="max-h-72 overflow-y-auto border-t border-border px-3 py-2 whitespace-pre-wrap text-muted">
          {pieces.map((p, i) => (
            <ThoughtPiece key={i} text={p} />
          ))}
        </div>
      )}
    </div>
  )
}

/** One piece of the thoughts. Memoised: while more stream in, only the last piece changes and is laid out again. */
const ThoughtPiece = memo(function ThoughtPiece({ text }: { text: string }) {
  return <div>{text}</div>
})

function EmptyState() {
  const project = useWorkspace((s) => s.project)!
  const connected = useApp((s) => s.connection.status === 'connected')
  const modelId = useApp((s) => activeModelId(s.settings, s.connection))
  const re = useReOverview(connected, modelId)
  const [reOpen, setReOpen] = useState<null | 'start' | 'practice' | 'sessions'>(null)
  const done = re.data?.sessions.length ?? 0
  const solved = re.data?.sessions.filter((s) => s.outcome === 'solved').length ?? 0
  const practice = re.data?.practice.tasks.length ?? 0
  const unsolved = re.data?.practice.tasks.filter((t) => t.solved === 0).length ?? 0
  return (
    <div className="flex min-h-0 flex-1 items-center justify-center overflow-y-auto p-8">
      <div className="max-w-lg text-center">
        <LogoMark className="mx-auto w-14" />
        <h2 className="font-[family-name:var(--font-display)] mt-4 text-lg font-semibold">What should I build in “{project.name}”?</h2>
        <p className="mt-2 text-sm text-muted">Describe it in your own words below. Here are some ideas:</p>
        <div className="mt-4 flex flex-col gap-2">
          {EXAMPLES.map((ex) => (
            <button
              key={ex}
              className="rounded-lg border border-border bg-panel px-4 py-2.5 text-left text-sm hover:border-accent/60"
              onClick={() => window.dispatchEvent(new CustomEvent('rulz:fill', { detail: ex }))}
            >
              {ex}
            </button>
          ))}
        </div>
        {re.data && (
          <div className="mt-6 rounded-lg border border-border bg-panel p-4 text-left">
            <div className="flex items-center gap-2 text-sm font-semibold">
              <Binary size={15} className="text-accent" /> Or reverse-engineer a program
            </div>
            <div className="mt-1 text-[12.5px] text-muted">
              {done} session{done === 1 ? '' : 's'} done ({solved} solved) · {practice} practice task{practice === 1 ? '' : 's'} ({unsolved} not solved yet)
            </div>
            <div className="mt-3 flex flex-wrap gap-2">
              <Button onClick={() => setReOpen('start')}>Analyse or clone…</Button>
              <Button onClick={() => setReOpen('practice')} disabled={!practice}>
                Practice tasks
              </Button>
              <Button onClick={() => setReOpen('sessions')} disabled={!done}>
                Sessions done
              </Button>
            </div>
          </div>
        )}
        <ReDialog open={!!reOpen} onOpenChange={(o) => !o && setReOpen(null)} initialTab={reOpen ?? 'start'} />
      </div>
    </div>
  )
}

/** The loop guard or the step limit paused the task. */
function PromptCard() {
  const prompt = useWorkspace((s) => s.prompt)
  const answer = useWorkspace((s) => s.answer)
  const [changing, setChanging] = useState(false)
  const [text, setText] = useState('')
  const [helping, setHelping] = useState(false)
  const [helper, setHelper] = useState('')
  useEffect(() => {
    setChanging(false)
    setText('')
    setHelping(false)
    setHelper('')
  }, [prompt?.id])

  if (prompt?.kind === 'question') {
    return (
      <div className="mx-auto w-full max-w-3xl px-6">
        <div className="rounded-lg border border-accent/40 bg-accent-soft/40 px-4 py-2.5 text-[13px]">I asked you a question above. Type your answer below.</div>
      </div>
    )
  }
  if (prompt?.kind !== 'stuck') return null
  const limit = prompt.reason === 'limit'
  // Only a computer that offers other models (0.29.0 or later, not at the step limit) gets the third choice.
  const others = prompt.others ?? []
  const chosen = others.find((m) => m.id === helper)
  return (
    <div className="mx-auto w-full max-w-3xl px-6">
      <div className="rounded-xl border border-warn/40 bg-warn/10 p-4">
        <p className="text-sm">{prompt.message}</p>
        {changing && (
          <Textarea
            className="mt-3"
            rows={2}
            autoFocus
            placeholder="Optional: tell me what to try instead"
            value={text}
            onChange={(e) => setText(e.target.value)}
          />
        )}
        {helping && others.length > 0 && (
          <div className="mt-3 space-y-2">
            <div className="text-[13px] text-muted">Another model carries on this task from here. Your model setting stays as it is: the next task uses it again.</div>
            <Select autoFocus aria-label="Model to get help from" value={helper} onChange={(e) => setHelper(e.target.value)} className="h-10 text-sm">
              <option value="">Choose a model</option>
              {others.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                  {helperMarker(m) ? `  (${helperMarker(m)})` : ''}
                </option>
              ))}
            </Select>
            {chosen && chosen.where !== 'local' && (
              <div className="rounded-lg border border-warn/40 bg-warn/10 p-3 text-[13px]">
                <div className="mb-1 flex items-center gap-2">
                  <Badge tone="warn">{helperMarker(chosen)}</Badge>
                </div>
                {chosen.where === 'cloud' ? CLOUD_NOTE : RENTAL_NOTE}
              </div>
            )}
          </div>
        )}
        <div className="mt-3 flex flex-wrap gap-2">
          <Button variant="primary" onClick={() => answer({ kind: 'stuck', decision: 'continue' })}>
            Keep going
          </Button>
          {!limit &&
            (changing ? (
              <Button onClick={() => answer({ kind: 'stuck', decision: 'change', text })}>Try that</Button>
            ) : (
              <Button onClick={() => setChanging(true)}>Try another way</Button>
            ))}
          {others.length > 0 &&
            (helping ? (
              <Button
                disabled={!chosen}
                onClick={() => chosen && answer({ kind: 'stuck', decision: 'helper', model: chosen.id, ...(chosen.where !== 'local' ? { offMachineOk: true } : {}) })}
              >
                <Sparkles size={14} />
                {chosen?.where === 'cloud' ? 'Yes, send this task to OpenRouter' : chosen?.where === 'rental' ? 'Yes, use the rented computer' : 'Use this model'}
              </Button>
            ) : (
              <Button onClick={() => setHelping(true)}>
                <Sparkles size={14} /> Get help from another model
              </Button>
            ))}
          <Button variant="ghost" onClick={() => answer({ kind: 'stuck', decision: 'stop' })}>
            Stop
          </Button>
        </div>
      </div>
    </div>
  )
}

/** "Rented computer" / "OpenRouter, costs money" next to a model offered to carry on a stuck task; empty for one on this computer. */
function helperMarker(m: StuckHelperModel): string {
  return m.where === 'cloud' ? 'OpenRouter, costs money' : m.where === 'rental' ? 'Rented computer' : ''
}

function Composer() {
  const running = useWorkspace((s) => s.running)
  const reviewing = useWorkspace((s) => !!s.reviewing)
  const prompt = useWorkspace((s) => s.prompt)
  const send = useWorkspace((s) => s.send)
  const stop = useWorkspace((s) => s.stop)
  const notes = useWorkspace((s) => s.notes)
  const addNote = useWorkspace((s) => s.addNote)
  const cancelNote = useWorkspace((s) => s.cancelNote)
  const interrupt = useWorkspace((s) => s.interrupt)
  const connected = useApp((s) => s.connection.status === 'connected')
  const projectPath = useWorkspace((s) => s.project?.path)
  const chips = useAttachments((s) => chipsOf(s, projectPath))
  const attachFiles = useAttachments((s) => s.attachFiles)
  const attachPaths = useAttachments((s) => s.attachPaths)
  const removeChip = useAttachments((s) => s.remove)
  const clearSent = useAttachments((s) => s.clearSent)
  const pointed = usePointed((s) => pointedOf(s, projectPath))
  const removePointed = usePointed((s) => s.remove)
  const clearPointed = usePointed((s) => s.clearSent)
  const addToQueue = useQueue((s) => s.add)
  const queueState = useQueue((s) => s.queue?.state)
  const mode = useWorkspace((s) => s.mode)
  const setMode = useWorkspace((s) => s.setMode)
  const chosen = MODES.find((m) => m.value === mode)!
  const text = useDrafts((s) => s.byProject[projectPath ?? ''] ?? '')
  const setDraft = useDrafts((s) => s.setDraft)
  const setText = (next: string | ((current: string) => string)): void => setDraft(projectPath ?? '', next)
  const [dragging, setDragging] = useState(false)
  const dragDepth = useRef(0)
  const ref = useRef<HTMLTextAreaElement>(null)
  const answering = prompt?.kind === 'question'
  const questionId = answering ? prompt.id : undefined
  /** The question the text in the box was typed to answer, if any. */
  const draftFor = useRef<string | undefined>(undefined)
  /** The question I asked the owner to read before their text goes as its answer. The text itself may still be a note. */
  const toldOf = useRef<string | undefined>(undefined)
  /** One send at a time: the box now keeps its text until the send went through. */
  const sending = useRef(false)
  /** While a task runs, what's typed is a note for it (unless it is answering my question). */
  const noting = running && !answering
  /** PDFs go only with the message that starts a task, not with a note or an answer. */
  const canAttach = connected && !!projectPath && !running && !answering
  const ready = chips.filter((c) => c.id)
  const reading = chips.some((c) => c.busy)
  const starting = !noting && !answering
  /** A note can't carry a part of the page, so while a task runs such a request goes into the queue. */
  const toQueue = noting && pointed.length > 0
  // The text may be empty when PDFs go along; a PDF still being read waits.
  const canSend = connected && !reviewing && (!!text.trim() || (starting && ready.length > 0)) && !(starting && reading)

  useEffect(() => {
    const fill = (e: Event): void => {
      const idea = (e as CustomEvent<string>).detail
      // An idea never replaces what the owner typed, only another idea.
      setText((current) => (current.trim() && !EXAMPLES.includes(current) ? `${current}\n${idea}` : idea))
      ref.current?.focus()
    }
    const focus = (): void => ref.current?.focus()
    window.addEventListener('rulz:fill', fill)
    window.addEventListener(FOCUS_EVENT, focus)
    return () => {
      window.removeEventListener('rulz:fill', fill)
      window.removeEventListener(FOCUS_EVENT, focus)
    }
  }, [])
  useEffect(() => {
    if (!questionId) return
    // An answer typed for an earlier question (answered on the phone meanwhile) isn't one for this.
    if (draftFor.current && draftFor.current !== questionId) {
      setText('')
      draftFor.current = undefined
    }
    ref.current?.focus()
  }, [questionId])

  /** `now` cuts the model's current reply short so the note applies at once. */
  const submit = async (now = false): Promise<void> => {
    if (toQueue) return queueIt()
    if (!canSend || sending.current) return
    // Typed before my question came: the owner may not have read it yet, so Enter alone does not answer it.
    if (answering && draftFor.current !== questionId && toldOf.current !== questionId) {
      toldOf.current = questionId
      toast.error('I asked you something meanwhile: read my question first. Press Enter again to send this as your answer.')
      return
    }
    const sent = text
    // The box is emptied only once it went through (a task can't start while another one runs).
    sending.current = true
    const sentIds = starting ? ready.map((c) => c.id!) : []
    const parts = noting ? [] : pointed
    let ok = false
    try {
      ok = noting ? await addNote(sent, now) : await send(sent, questionId, sentIds, starting && mode !== 'build' ? mode : undefined, parts.map((p) => p.element))
    } finally {
      sending.current = false
    }
    if (ok) {
      setText((current) => (current === sent ? '' : current))
      draftFor.current = undefined
      // The chips go only once the start went through; after a failed start they stay.
      if (sentIds.length && projectPath) clearSent(projectPath, sentIds)
      if (parts.length && projectPath) clearPointed(projectPath, parts.map((p) => p.key))
    }
  }

  /** Queued requests carry text and parts of the page, no files; adding is allowed at any time, also while a task or the queue runs. */
  // They are always built: a question or a plan can't wait in the queue (for a note the choice is not shown).
  const canQueue = connected && !!projectPath && !answering && !!text.trim() && chips.length === 0 && ((noting && !toQueue) || mode === 'build')
  const queueIt = async (): Promise<void> => {
    if (!canQueue || sending.current) return
    const sent = text
    sending.current = true
    try {
      if (await addToQueue(sent, pointed.map((p) => p.element))) {
        setText((current) => (current === sent ? '' : current))
        if (pointed.length) clearPointed(projectPath, pointed.map((p) => p.key))
      }
    } finally {
      sending.current = false
    }
  }

  const partsNamed = pointed.length === 1 ? 'this part' : 'these parts'
  const toQueueHint = chips.length
    ? 'Requests in the queue can’t have files. Remove them, or wait until I’m done.'
    : mode !== 'build'
      ? 'I’m working, and the queue only takes Build requests. Choose Build, or wait until I’m done.'
      : queueState === 'running'
        ? 'I’m working, so this waits its turn in the queue.'
        : `I’m working, so this goes in the queue. Press ${queueState === 'paused' ? 'Start again' : 'Start queue'} when I’m done.`

  const pickPdfs = async (): Promise<void> => {
    if (!canAttach || !projectPath) return
    try {
      const paths = await invoke('dialog:pickPdfs', { title: 'Attach files', images: true })
      if (paths.length) attachPaths(projectPath, paths)
    } catch (e) {
      toast.error(errorMessage(e))
    }
  }

  const onDrop = (e: DragEvent): void => {
    e.preventDefault()
    dragDepth.current = 0
    setDragging(false)
    const files = [...e.dataTransfer.files]
    if (!files.length) return
    if (!canAttach || !projectPath) {
      toast.error(running ? 'Files can be attached when you start a task, not while one is running.' : 'Files can’t be attached right now.')
      return
    }
    attachFiles(projectPath, files)
  }

  return (
    <div className="mx-auto w-full max-w-3xl px-6 pt-3 pb-5">
      <ReloadBar mode="coding" className="mb-2" />
      <QueuePanel />
      {running && notes.length > 0 && (
        <div className="mb-2 flex flex-col gap-1.5">
          {notes.map((n) => (
            <div key={n.id} className="flex items-center gap-2 rounded-lg border border-dashed border-border bg-panel-2 py-1 pr-1 pl-3 text-[13px]">
              <Clock size={14} className="shrink-0 text-faint" />
              <span className="shrink-0 text-faint">Before my next step:</span>
              <span className="min-w-0 flex-1 truncate">{n.text}</span>
              <IconButton label="Send now: stop my current reply so this applies at once (running commands keep going)" onClick={interrupt}>
                <CornerDownRight size={14} />
              </IconButton>
              <IconButton label="Don't send this note" onClick={() => cancelNote(n.id)}>
                <X size={14} />
              </IconButton>
            </div>
          ))}
        </div>
      )}
      <div
        className={cn(
          'rounded-xl border bg-panel p-2 transition-colors focus-within:border-accent focus-within:ring-1 focus-within:ring-accent',
          answering ? 'border-accent/60' : 'border-border',
          dragging && 'border-accent ring-1 ring-accent/40'
        )}
        onDragEnter={(e) => {
          if (!e.dataTransfer.types.includes('Files')) return
          e.preventDefault()
          dragDepth.current++
          setDragging(true)
        }}
        onDragOver={(e) => {
          if (e.dataTransfer.types.includes('Files')) e.preventDefault()
        }}
        onDragLeave={() => {
          dragDepth.current = Math.max(0, dragDepth.current - 1)
          if (!dragDepth.current) setDragging(false)
        }}
        onDrop={onDrop}
      >
        {chips.length > 0 && (
          <div className="flex flex-wrap gap-1.5 px-1 pt-0.5 pb-1.5" aria-label="Attached files">
            {chips.map((c) => (
              <PdfChip key={c.key} name={c.name} pages={c.pages} image={c.image} width={c.width} height={c.height} busy={c.busy} onRemove={() => void removeChip(projectPath!, c.key)} />
            ))}
          </div>
        )}
        {pointed.length > 0 && (
          <div className="flex flex-wrap gap-1.5 px-1 pt-0.5 pb-1.5" role="group" aria-label="Parts of your page">
            {pointed.map((p) => (
              <PointedChip key={p.key} element={p.element} onRemove={() => removePointed(projectPath!, p.key)} />
            ))}
          </div>
        )}
        {toQueue && <p className="px-2 pb-1 text-[12px] text-muted">{toQueueHint}</p>}
        <textarea
          ref={ref}
          value={text}
          onChange={(e) => {
            setText(e.target.value)
            draftFor.current = questionId
          }}
          onKeyDown={(e) => {
            if (e.nativeEvent.isComposing) return
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault()
              void submit(e.ctrlKey || e.metaKey)
            }
          }}
          rows={3}
          placeholder={answering ? 'Type your answer…' : pointed.length ? (mode === 'ask' ? `What do you want to know about ${partsNamed}?` : `What should I do with ${partsNamed}? For example: make this bigger`) : running ? 'I’m working on it… add a note and I’ll take it into account before my next step.' : chosen.placeholder}
          className="max-h-60 min-h-[76px] w-full resize-none bg-transparent px-2 py-1.5 text-[15px] leading-relaxed placeholder:text-faint focus:outline-none"
          aria-label={answering ? 'Your answer' : 'What should I build or change?'}
        />
        {/* In a narrow window the buttons move to a second line rather than past the edge. */}
        <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-1.5 px-1">
          <div className={cn('flex flex-auto items-center gap-1', starting || toQueue ? 'min-w-40' : 'min-w-9')}>
            <IconButton label="Attach PDFs and pictures" disabled={!canAttach || chips.length >= MAX_PDFS_PER_MESSAGE + MAX_IMAGES_PER_MESSAGE} onClick={() => void pickPdfs()}>
              <Paperclip size={16} />
            </IconButton>
            {(starting || toQueue) && (
              <Tooltip content={chosen.hint}>
                <div className="w-28 shrink-0">
                  <Select aria-label="What to do with this message" value={mode} onChange={(e) => setMode(e.target.value as Mode)}>
                    {MODES.map((m) => (
                      <option key={m.value} value={m.value}>
                        {m.label}
                      </option>
                    ))}
                  </Select>
                </div>
              </Tooltip>
            )}
            <span className="min-w-0 text-[11px] text-faint">
              {reviewing ? (
                'Send waits for the second look.'
              ) : toQueue ? null : noting ? (
                <>
                  <Kbd>Enter</Kbd> add note · <Kbd>Ctrl+Enter</Kbd> send now · <Kbd>Esc</Kbd> to stop
                </>
              ) : (
                <>
                  <Kbd>Enter</Kbd> to send · <Kbd>Shift+Enter</Kbd> new line{running && <> · <Kbd>Esc</Kbd> to stop</>}
                </>
              )}
            </span>
          </div>
          <div className="ml-auto flex flex-wrap items-center justify-end gap-x-3 gap-y-1.5">
            <DraftMeter />
            <CostMeter />
            <ContextMeter />
            {!answering &&
              !toQueue &&
              (noting ? (
                // While a task runs the row is full (Now, Add note, Stop): the icon alone.
                <IconButton label="Add to queue" disabled={!canQueue} onClick={() => void queueIt()}>
                  <ListPlus size={16} />
                </IconButton>
              ) : (
                <Tooltip content={mode !== 'build' ? 'Only Build requests can be queued' : chips.length ? 'Queued requests can’t have attachments' : 'Run this after the tasks before it, one after another'}>
                  <span>
                    <Button className="h-10 px-3 text-sm" disabled={!canQueue} onClick={() => void queueIt()}>
                      <ListPlus size={15} /> Add to queue
                    </Button>
                  </span>
                </Tooltip>
              ))}
            {toQueue && (
              <Button variant="primary" className="h-10 px-4 text-sm" disabled={!canQueue} onClick={() => void queueIt()}>
                <ListPlus size={15} /> Add to queue
              </Button>
            )}
            {noting && !toQueue && (
              <>
                <Tooltip content="Stop my current reply and apply this note now (running commands keep going) · Ctrl+Enter">
                  <Button className="h-10 px-3 text-sm" disabled={!canSend} onClick={() => submit(true)} aria-label="Send now">
                    <CornerDownRight size={15} /> Now
                  </Button>
                </Tooltip>
                <Tooltip content="I'll read this before my next step · Enter">
                  <Button variant="primary" className="h-10 px-4 text-sm" disabled={!canSend} onClick={() => submit()}>
                    <MessageSquarePlus size={15} /> Add note
                  </Button>
                </Tooltip>
              </>
            )}
            {running && (
              <Button variant="danger" className="h-10 px-5 text-sm" onClick={stop}>
                <Square size={14} fill="currentColor" /> Stop
              </Button>
            )}
            {(!running || answering) && (
              // The reason is on the span: a disabled button gets no hover.
              <span title={reviewing ? REVIEW_WAIT : undefined}>
                <Button variant="primary" className="h-10 px-5 text-sm" disabled={!canSend} onClick={() => submit()}>
                  <ArrowUp size={16} /> {answering ? 'Answer' : 'Send'}
                </Button>
              </span>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
