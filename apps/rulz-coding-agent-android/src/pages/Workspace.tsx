import type { PromptAnswer, TimelineItem } from '@shared/types'
import { ArrowLeft, ArrowUp, Binary, Brain, Check, ChevronDown, ChevronRight, Clock, Cloud, CornerDownRight, EllipsisVertical, MessageSquarePlus, Paperclip, Server, SlidersHorizontal, History, ListPlus, LoaderCircle, NotebookPen, Package, Play, ScanSearch, Settings, Sparkles, Square, Trophy, Undo2, Wrench, X } from 'lucide-react'
import { memo, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { flushSync } from 'react-dom'
import { splitThink, thinkingOpen } from '@shared/think'
import { CloudBadge, modelLabel, RentalBadge, RentalGoneNote, sortedModels } from '../components/common'
import { PdfChips, SentPdfChip } from '../components/PdfChips'
import { FileBrowser } from '../components/FileBrowser'
import { TextBlocks } from '../components/TextBlocks'
import { useBrowseSupported } from '../stores/browse'
import { ReloadBar } from '../components/ReloadBar'
import { sourceOf, usePdf } from '../stores/pdf'
import { toast } from 'sonner'
import { LogoMark } from '../components/Logo'
import { MessageActions } from '../components/MessageActions'
import { QuickPrompts } from '../components/QuickPrompts'
import { QueueBar, QueueSheet, useQueueSync } from '../components/QueueSheet'
import { Markdown } from '../components/Markdown'
import { CodingSheet } from '../components/CodingSheet'
import { HistorySheet, NotesSheet } from '../components/ProjectSheets'
import { ReSheet, useReOverview, type ReTab } from '../components/ReSheet'
import { RunningLine } from '../components/RunningLine'
import { RunView } from '../components/RunView'
import { CostReadout, DraftReadout, FileCount, FileList, PlanList, ReviewCard, StepList, TaskPicker } from '../components/TaskViews'
import { Badge, Button, IconButton, Sheet, Spinner, Textarea, TopBar } from '../components/ui'
import { cn, formatTokens } from '../lib/format'
import { composerMode, visibleNotes } from '../lib/composerLogic'
import { firstShown, olderStart, PAGE } from '../lib/chatWindow'
import { helperAnswer, helperChoices, helperMarker, helperWarning } from '../lib/stuckHelp'
import { withQuickPrompt } from '../lib/quickPrompts'
import { useNotesSupported, usePicturesSupported, useQueueSupported } from '../stores/computerVersion'
import { activeModelId, chosenRentalGone, useApp } from '../stores/app'
import { draftOf, selectDraft, useComposer } from '../stores/composer'
import { useUi, type Tab } from '../stores/ui'
import { undoableTask, useWorkspace } from '../stores/workspace'
import { useQueue } from '../stores/queue'
import { useSending } from '../stores/sending'

const EXAMPLES = ['Make a simple to-do list desktop app', 'Make a calculator website with big buttons', 'Make a video upscaler with a drag-and-drop window']

export function Workspace() {
  const tab = useUi((s) => s.tab)
  const connected = useApp((s) => s.connection.status === 'connected' || s.connection.status === 'checking')

  return (
    <div className="flex h-full flex-col">
      <Header />
      {!connected && <LlmBanner />}
      <Tabs />
      <div className="px-safe flex min-h-0 flex-1 flex-col">
        {tab === 'chat' && (
          <>
            <Conversation />
            <PromptCard />
            <Composer />
          </>
        )}
        {tab !== 'chat' && (
          <div className="pb-safe min-h-0 flex-1 overflow-y-auto overscroll-contain">
            {tab === 'steps' && (
              <>
                <TaskPicker />
                <DraftReadout />
                <CostReadout />
                <PlanList />
                <StepList />
              </>
            )}
            {tab === 'files' && (
              <>
                <TaskPicker />
                <FileList />
              </>
            )}
            {tab === 'browse' && <FileBrowser />}
            {tab === 'app' && <RunView />}
          </div>
        )}
      </div>
    </div>
  )
}

function Header() {
  const project = useWorkspace((s) => s.project)!
  const go = useUi((s) => s.go)
  const [menu, setMenu] = useState(false)
  return (
    <TopBar tall>
      <IconButton label="Your projects" onClick={() => go('projects')}>
        <ArrowLeft size={21} />
      </IconButton>
      <div className="min-w-0 flex-1 px-1">
        <div className="truncate text-[16px] leading-tight font-semibold">{project.name}</div>
        <ModelLine />
      </div>
      <IconButton label="More" onClick={() => setMenu(true)}>
        <EllipsisVertical size={21} />
      </IconButton>
      <MoreSheet open={menu} onOpenChange={setMenu} />
    </TopBar>
  )
}

/** Quick switch: the models on the computer, ready ones first, and a way to their settings. */
function ModelSheet({ open, onOpenChange, current, memory }: { open: boolean; onOpenChange: (open: boolean) => void; memory?: string; current: string }) {
  const models = useApp((s) => s.connection.models)
  const update = useApp((s) => s.updateSettings)
  const running = useWorkspace((s) => s.running)
  const go = useUi((s) => s.go)
  const setModelSettingsOpen = useUi((s) => s.setModelSettingsOpen)
  // The model may have been changed on the computer: ask, so the tick is on the one in use.
  useEffect(() => {
    if (open) void useApp.getState().refreshSettings()
  }, [open])
  const sorted = sortedModels(models)
  return (
    <Sheet open={open} onOpenChange={onOpenChange} title="AI model" description={running ? 'You can switch once the task is done.' : undefined}>
      <div className="pb-2">
        {memory && <p className="px-5 pb-2 text-[13px] text-muted">{memory}</p>}
        {sorted.map((m) => (
          <button
            key={m.id}
            className="flex w-full items-center gap-3 px-5 py-3.5 text-left text-[16px] active:bg-hover disabled:opacity-40"
            disabled={running}
            onClick={() => {
              onOpenChange(false)
              // Always sent: `current` can be older than a change made on the computer.
              void update({ model: m.id })
            }}
          >
            <Check size={18} className={m.id === current ? 'text-accent' : 'invisible'} />
            <span className="min-w-0">
              <span className="block truncate">{modelLabel(m.id)}</span>
              {m.cloud ? (
                <span className="mt-0.5 flex max-w-full">
                  <CloudBadge model={m} />
                </span>
              ) : m.rental ? (
                <span className="mt-0.5 flex max-w-full">
                  <RentalBadge model={m} />
                </span>
              ) : (
                m.loaded && <span className="block text-[12px] text-ok-text">Ready{m.loadedContext ? `, ${formatTokens(m.loadedContext)} context` : ''}</span>
              )}
            </span>
          </button>
        ))}
        {!sorted.length && <p className="px-5 py-3 text-[14px] text-muted">The computer isn't connected to RulZ LLM Suite, so there are no models to choose from.</p>}
        <button
          className="flex w-full items-center gap-3 border-t border-border px-5 py-3.5 text-left text-[16px] active:bg-hover"
          onClick={() => {
            onOpenChange(false)
            setModelSettingsOpen(true)
            go('settings')
          }}
        >
          <SlidersHorizontal size={18} className="text-muted" />
          Model settings
        </button>
      </div>
    </Sheet>
  )
}

function ModelLine() {
  const [open, setOpen] = useState(false)
  const settings = useApp((s) => s.settings)
  const connection = useApp((s) => s.connection)
  const activity = useApp((s) => s.activity)
  const context = useWorkspace((s) => s.context)
  const id = activeModelId(settings, connection)
  const model = connection.models.find((m) => m.id === id)
  const gone = chosenRentalGone(settings, connection)
  let dot = <span className="size-1.5 shrink-0 rounded-full bg-faint/60" />
  if (connection.status !== 'connected') dot = <span className="size-1.5 shrink-0 rounded-full bg-danger" />
  else if (gone) dot = <span className="size-1.5 shrink-0 rounded-full bg-danger" />
  else if (model?.cloud) dot = <Cloud size={11} className="shrink-0 text-muted" aria-hidden />
  else if (model?.rental) dot = <Server size={11} className="shrink-0 text-muted" aria-hidden />
  else if (activity === 'loading') dot = <LoaderCircle size={11} className="shrink-0 animate-spin text-accent" />
  else if (model?.loaded) dot = <span className="size-1.5 shrink-0 rounded-full bg-ok" />
  // The dot in words, where the text beside it doesn't say it.
  const state = connection.status !== 'connected' ? 'not connected' : gone || !id || model?.cloud || model?.rental ? '' : activity === 'loading' ? 'loading' : model?.loaded ? 'ready' : 'not loaded'
  const pct = context?.size ? Math.round(Math.min(1, context.used / context.size) * 100) : null
  // Where the model is, or what is wrong with it. A model on this computer needs no words for that.
  const where = gone
    ? model ? 'Choose it again' : settings?.modelCloud ? 'Not on OpenRouter now' : 'Not on a rental now'
    : model?.cloud ? 'Sent to OpenRouter' : model?.rental ? (model.rental.reconnecting ? 'Rental reconnecting' : 'On a rental') : ''
  const status = !!where || pct !== null
  return (
    <>
      {/* The touch area reaches up over the project name, and further down when there is no status line under the model. */}
      <button className={cn('relative flex max-w-full min-w-0 flex-col text-left text-faint after:absolute after:inset-x-0 after:-top-5 after:-bottom-1.5', !status && 'after:-bottom-4')} onClick={() => setOpen(true)}>
        <span className="sr-only">Change the AI model: </span>
        {/* The line height is set on the lines: the button's own font comes from the page (styles.css). 17px at the normal
            15px text, and it grows with the phone's text size. */}
        <span className="flex max-w-full items-center gap-1.5 leading-[calc(17/15)]">
          {dot}
          <span className="truncate">{id ? modelLabel(id) : 'No model'}</span>
          {state && <span className="sr-only">, {state} </span>}
          <ChevronDown size={12} className="shrink-0" />
        </span>
        {status && (
          // On a narrow phone the words are cut before the memory share is.
          <span className="flex max-w-full leading-[calc(17/15)]">
            {where && <span className="truncate">{where}</span>}
            {pct !== null && (
              <span className={cn('shrink-0 whitespace-pre', pct >= 85 ? 'text-danger-text' : pct >= 60 && 'text-warn-text')}>
                {/* The size is left to the model sheet on a narrow phone. */}
                {where ? ' · memory ' : 'Memory '}{pct}%<span className="max-[439px]:sr-only"> of {formatTokens(context!.size)}</span>
              </span>
            )}
          </span>
        )}
      </button>
      <ModelSheet open={open} onOpenChange={setOpen} current={id} memory={pct === null ? undefined : `${pct}% of its ${formatTokens(context!.size)} memory is in use.`} />
    </>
  )
}

/** The computer can't reach RulZ LLM Suite. */
function LlmBanner() {
  const reconnect = useApp((s) => s.reconnect)
  return (
    <div className="flex items-center gap-2 border-b border-danger/30 bg-danger/10 px-3 py-2 text-[13px] text-danger-text">
      <span className="min-w-0 flex-1">The computer can't reach RulZ LLM Suite. Start its server there.</span>
      <Button size="sm" variant="ghost" className="h-8 text-danger-text" onClick={() => void reconnect()}>
        Try again
      </Button>
    </div>
  )
}

function Tabs() {
  const tab = useUi((s) => s.tab)
  const setTab = useUi((s) => s.setTab)
  const running = useWorkspace((s) => s.running)
  const appRunning = useWorkspace((s) => !!s.run?.running)
  const browse = useBrowseSupported()
  const item = (t: Tab, label: ReactNode) => (
    <button
      key={t}
      role="tab"
      aria-selected={tab === t}
      onClick={() => setTab(t)}
      className={cn('flex h-11 flex-1 items-center justify-center gap-1.5 border-b-2 text-[14px]', tab === t ? 'border-accent font-medium text-text' : 'border-transparent text-muted')}
    >
      {label}
    </button>
  )
  return (
    <nav role="tablist" className="px-safe flex shrink-0 border-b border-border bg-panel">
      {item('chat', 'Chat')}
      {item('steps', <>Steps {running && <LoaderCircle size={13} className="animate-spin text-accent" />}</>)}
      {item('files', <>Files <FileCount /></>)}
      {browse && item('browse', 'Browse')}
      {item('app', <>App {appRunning && <span className="size-2 rounded-full bg-ok" />}</>)}
    </nav>
  )
}

function MoreSheet({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const running = useWorkspace((s) => s.running)
  // Not the whole tasks or run: this stays mounted, and both change with every piece of output.
  const undoTask = useWorkspace((s) => undoableTask(s.tasks))
  const appRunning = useWorkspace((s) => !!s.run?.running)
  const memory = useWorkspace((s) => s.memory)
  const startRun = useWorkspace((s) => s.startRun)
  const stopRun = useWorkspace((s) => s.stopRun)
  const undo = useWorkspace((s) => s.undo)
  const share = useWorkspace((s) => s.share)
  const check = useWorkspace((s) => s.check)
  const go = useUi((s) => s.go)
  const setTab = useUi((s) => s.setTab)
  const [sheet, setSheet] = useState<'undo' | 'share' | 'history' | 'notes' | 're' | 'coding' | null>(null)
  // Nothing left to undo while it asks (undone on the computer, or a newer task without a restore point).
  useEffect(() => {
    if (sheet === 'undo' && !undoTask) setSheet(null)
  }, [sheet, undoTask])

  const row = (icon: ReactNode, label: string, onClick: () => void, opts: { disabled?: boolean; hint?: string } = {}) => (
    <button
      className="flex w-full items-center gap-4 px-5 py-3.5 text-left text-[16px] active:bg-hover disabled:opacity-40"
      disabled={opts.disabled}
      onClick={() => {
        onOpenChange(false)
        onClick()
      }}
    >
      <span className="text-muted">{icon}</span>
      <span className="min-w-0">
        <span className="block">{label}</span>
        {opts.hint && <span className="block truncate text-[12px] text-faint">{opts.hint}</span>}
      </span>
    </button>
  )

  return (
    <>
      <Sheet open={open} onOpenChange={onOpenChange} title="Project">
        <div className="pb-2">
          {appRunning
            ? row(<Square size={19} />, 'Stop my app', () => void stopRun())
            : row(<Play size={19} />, 'Run my app', () => {
                setTab('app')
                void startRun()
              }, { disabled: running })}
          {row(<Package size={19} />, 'Share my app', () => setSheet('share'), { disabled: running, hint: 'Make it one file to give to other people' })}
          {row(<ScanSearch size={19} />, 'Check my app', () => {
            setTab('chat')
            void check()
          }, { disabled: running, hint: 'Run it and try it out, without changing anything' })}
          {row(<Undo2 size={19} />, 'Undo last task', () => setSheet('undo'), { disabled: !undoTask || running, hint: undoTask ? `“${undoTask.title}”` : 'Nothing to undo yet' })}
          {row(<Binary size={19} />, 'Reverse engineering', () => setSheet('re'), { hint: 'Analyse or clone a program, practice tasks, sessions done' })}
          {row(<Trophy size={19} />, 'Coding practice', () => setSheet('coding'), { hint: 'Scoreboard of models and settings (runs start on the computer)' })}
          {row(<History size={19} />, 'History', () => setSheet('history'))}
          {row(<NotebookPen size={19} />, 'Notes', () => setSheet('notes'), { hint: memory ? 'You have notes for this project' : 'Things I should always remember' })}
          {row(<Settings size={19} />, 'Settings', () => go('settings'))}
        </div>
      </Sheet>
      <ReSheet open={sheet === 're'} onOpenChange={(o) => setSheet(o ? 're' : null)} />
      <CodingSheet open={sheet === 'coding'} onOpenChange={(o) => setSheet(o ? 'coding' : null)} />
      <HistorySheet open={sheet === 'history'} onOpenChange={(o) => setSheet(o ? 'history' : null)} />
      <NotesSheet open={sheet === 'notes'} onOpenChange={(o) => setSheet(o ? 'notes' : null)} />
      <Sheet
        open={sheet === 'undo'}
        onOpenChange={(o) => !o && setSheet(null)}
        title="Undo the last task?"
        footer={
          <>
            <Button onClick={() => setSheet(null)}>Cancel</Button>
            <Button
              variant="primary"
              onClick={() => {
                setSheet(null)
                void undo()
              }}
            >
              <Undo2 size={15} /> Undo
            </Button>
          </>
        }
      >
        <p className="px-4 pb-4 text-[15px] text-muted">
          This puts your project back to exactly how it was before <b className="text-text">“{undoTask?.title}”</b>. Everything that task added or changed will be
          removed.
        </p>
      </Sheet>
      <Sheet
        open={sheet === 'share'}
        onOpenChange={(o) => !o && setSheet(null)}
        title="Share your app?"
        footer={
          <>
            <Button onClick={() => setSheet(null)}>Cancel</Button>
            <Button
              variant="primary"
              onClick={() => {
                setSheet(null)
                setTab('chat')
                void share()
              }}
            >
              <Package size={15} /> Package it
            </Button>
          </>
        }
      >
        <div className="space-y-2 px-4 pb-4 text-[15px] text-muted">
          <p>
            I'll package your app into one file on the computer: a program (<b className="text-text">.exe</b>) for desktop apps, or a{' '}
            <b className="text-text">.zip</b> for websites.
          </p>
          <p>This can take a few minutes. I'll ask before running commands, as usual.</p>
        </div>
      </Sheet>
    </>
  )
}

/**
 * The chat. Only the newest messages are on the page; older ones are added while scrolling up to them. A long
 * conversation would otherwise take seconds to open, and slow down every tap and every piece of a reply.
 */
function Conversation() {
  const timeline = useWorkspace((s) => s.timeline)
  const running = useWorkspace((s) => s.running)
  const status = useWorkspace((s) => s.status)
  const ref = useRef<HTMLDivElement>(null)
  const stick = useRef(true)
  // The oldest message on the page, by id: new ones coming in never push it off.
  const [first, setFirst] = useState<string | undefined>(() => timeline[olderStart(timeline.length)]?.id)
  const before = useRef(timeline)
  const start = firstShown(timeline, first, before.current)

  useLayoutEffect(() => {
    before.current = timeline
    const el = ref.current
    if (!el) return
    if (stick.current) el.scrollTop = el.scrollHeight
    // Too little to scroll: nothing would ever ask for the older ones.
    if (start > 0 && el.scrollHeight < el.clientHeight * 2) setFirst(timeline[olderStart(start)].id)
    // Following a long run at the end: the oldest go again.
    else if (stick.current && timeline.length - start > PAGE * 5) setFirst(timeline[olderStart(timeline.length)].id)
    else if (timeline[start]?.id !== first) setFirst(timeline[start]?.id)
  }, [timeline, status, running, start, first])

  /** Adds older messages above, with what is being read staying where it is. */
  const showOlder = (el: HTMLDivElement): void => {
    const height = el.scrollHeight
    const top = el.scrollTop
    // Moved by hand here (the browser's own anchoring does nothing at the very top).
    el.style.overflowAnchor = 'none'
    flushSync(() => setFirst(timeline[olderStart(start)].id))
    el.scrollTop = top + el.scrollHeight - height
    requestAnimationFrame(() => (el.style.overflowAnchor = ''))
  }

  if (!timeline.length && !running) return <EmptyState />

  // Once thoughts stream in, their own box replaces the "Thinking…" line.
  const last = timeline[timeline.length - 1]
  const thoughtsShown =
    running && status.phase === 'thinking' && last?.kind === 'assistant' && !!(last.reasoning || splitThink(last.text).reasoning)

  return (
    <div
      ref={ref}
      className="min-h-0 flex-1 overflow-y-auto overscroll-contain"
      onScroll={(e) => {
        const el = e.currentTarget
        stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80
        if (start > 0 && !stick.current && el.scrollTop < el.clientHeight * 1.5) showOlder(el)
      }}
    >
      <div className="space-y-4 px-4 py-4">
        {(start ? timeline.slice(start) : timeline).map((item) => <ChatItem key={item.id} item={item} streaming={running && item.id === last.id} thinking={running && status.phase === 'thinking' && item.id === last.id} />)}
        {running && status.phase !== 'idle' && <RunningLine text={thoughtsShown ? undefined : status.text} waiting={status.phase === 'waiting'} />}
        <ReviewCard />
      </div>
    </div>
  )
}

const ChatItem = memo(function ChatItem({ item, streaming, thinking }: { item: TimelineItem; streaming: boolean; thinking: boolean }) {
  if (item.kind === 'user') {
    return (
      <MessageActions item={item} align="end">
        <div className="flex max-w-[84%] min-w-0 flex-col items-end gap-1.5">
          {item.note && (
            <span className="flex items-center gap-1 text-[11px] text-faint">
              <CornerDownRight size={12} aria-hidden />
              {item.note === 'cut' ? 'Note: stopped my reply to add this' : 'Note added while I was working'}
            </span>
          )}
          {!!item.attachments?.length && (
            <div className="flex max-w-full flex-col items-end gap-1.5">
              {item.attachments.map((p) => (
                <SentPdfChip key={p.id} pdf={p} />
              ))}
            </div>
          )}
          {(item.text.trim() || !item.attachments?.length) && (
            <div className="rounded-2xl rounded-br-md bg-accent-soft px-3.5 py-2.5 text-[15px] whitespace-pre-wrap">{item.text}</div>
          )}
        </div>
      </MessageActions>
    )
  }
  if (item.kind === 'assistant') {
    const inline = splitThink(item.text)
    const reasoning = [item.reasoning?.trim(), inline.reasoning].filter(Boolean).join('\n\n')
    if (!reasoning && !inline.answer) return null
    const live = thinking && !inline.answer
    return (
      <MessageActions item={item} align="start">
        <div className="flex gap-2.5">
          <span className="mt-1 w-5 shrink-0">
            <LogoMark className="w-5" />
          </span>
          <div className="min-w-0 flex-1 space-y-2">
            {reasoning && <ThinkingBox text={reasoning} live={live} />}
            {inline.answer && <Markdown text={inline.answer} className="text-[15px]" streaming={streaming} />}
          </div>
        </div>
      </MessageActions>
    )
  }
  return (
    <div
      className={cn(
        'rounded-lg border px-3 py-2 text-center text-[13px]',
        item.tone === 'error' && 'border-danger/30 bg-danger/10 text-danger-text',
        item.tone === 'warn' && 'border-warn/30 bg-warn/10 text-warn-text',
        item.tone === 'ok' && 'border-ok/30 bg-ok/10 text-ok-text',
        item.tone === 'info' && 'border-border bg-panel-2 text-muted'
      )}
    >
      <Markdown text={item.text} />
      {item.reveal && <p className="mt-1 font-mono text-[11px] break-all text-faint">{item.reveal}</p>}
      {item.fixCheck && item.taskId && <FixCheckButton taskId={item.taskId} />}
      {item.changedOnPurpose && item.taskId && <ChangedOnPurposeButton taskId={item.taskId} />}
    </div>
  )
})

/** The "Fix these" button of a check that found problems: starts a task that fixes them. */
function FixCheckButton({ taskId }: { taskId: string }) {
  const running = useWorkspace((s) => s.running)
  const fixCheck = useWorkspace((s) => s.fixCheck)
  return (
    <Button className="mt-2" disabled={running} onClick={() => void fixCheck(taskId)}>
      <Wrench size={15} /> Fix these
    </Button>
  )
}

/** "This changed on purpose" on saved checks that broke: retires them (the owner asked for that change). */
function ChangedOnPurposeButton({ taskId }: { taskId: string }) {
  const running = useWorkspace((s) => s.running)
  const changedOnPurpose = useWorkspace((s) => s.changedOnPurpose)
  return (
    <Button className="mt-2 ml-2" disabled={running} onClick={() => void changedOnPurpose(taskId)}>
      <Check size={15} /> This changed on purpose
    </Button>
  )
}

/** The model's thinking above a reply: open while it streams, folded away once the answer starts (unless the computer's setting keeps it open). */
function ThinkingBox({ text, live }: { text: string; live: boolean }) {
  const keepOpen = useApp((s) => s.settings?.keepThinkingOpen ?? false)
  const [chosen, setChosen] = useState<boolean | null>(null)
  const [wasLive, setWasLive] = useState(live)
  if (live && !wasLive) setWasLive(true)
  const open = thinkingOpen(chosen, live, wasLive, keepOpen)
  const body = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    if (live && open && body.current) body.current.scrollTop = body.current.scrollHeight
  }, [text, live, open])
  return (
    <div className="rounded-lg border border-border bg-panel-2/60 text-[14px]">
      <button type="button" className="flex min-h-10 w-full items-center gap-2 px-3 py-2 text-left text-muted" onClick={() => setChosen(!open)} aria-expanded={open}>
        <ChevronRight size={15} className={cn('shrink-0 transition-transform', open && 'rotate-90')} />
        {live ? <LoaderCircle size={15} className="animate-spin text-accent" /> : <Brain size={15} />}
        {live ? 'Thinking…' : 'Thought process'}
      </button>
      {open && (
        <div ref={body} className="max-h-72 overflow-y-auto overscroll-contain border-t border-border px-3 py-2 whitespace-pre-wrap text-muted">
          <TextBlocks text={text} />
        </div>
      )}
    </div>
  )
}

function EmptyState() {
  const project = useWorkspace((s) => s.project)!
  const connected = useApp((s) => s.connection.status === 'connected')
  const modelId = useApp((s) => activeModelId(s.settings, s.connection))
  const re = useReOverview(connected, modelId)
  const [reOpen, setReOpen] = useState<ReTab | null>(null)
  const done = re.data?.sessions.length ?? 0
  const solved = re.data?.sessions.filter((s) => s.outcome === 'solved').length ?? 0
  const practice = re.data?.practice.tasks.length ?? 0
  const unsolved = re.data?.practice.tasks.filter((t) => t.solved === 0).length ?? 0
  return (
    <div className="flex min-h-0 flex-1 items-center justify-center overflow-y-auto p-6">
      <div className="max-w-md text-center">
        <LogoMark className="mx-auto w-12" />
        <h2 className="font-[family-name:var(--font-display)] mt-3 text-[17px] font-semibold">What should I build in “{project.name}”?</h2>
        <p className="mt-1.5 text-[14px] text-muted">Describe it in your own words below. Some ideas:</p>
        <div className="mt-3 flex flex-col gap-2">
          {EXAMPLES.map((ex) => (
            <button
              key={ex}
              className="rounded-xl border border-border bg-panel px-4 py-3 text-left text-[14px] active:border-accent/60"
              onClick={() => window.dispatchEvent(new CustomEvent('rulz:fill', { detail: ex }))}
            >
              {ex}
            </button>
          ))}
        </div>
        {re.data && (
          <div className="mt-5 rounded-xl border border-border bg-panel p-4 text-left">
            <div className="flex items-center gap-2 text-[15px] font-semibold">
              <Binary size={16} className="text-accent" /> Or reverse-engineer a program
            </div>
            <div className="mt-1 text-[13px] text-muted">
              {done} session{done === 1 ? '' : 's'} done ({solved} solved) · {practice} practice task{practice === 1 ? '' : 's'} ({unsolved} not solved)
            </div>
            <div className="mt-3 flex flex-wrap gap-2">
              <Button size="sm" onClick={() => setReOpen('start')}>
                Analyse or clone
              </Button>
              <Button size="sm" onClick={() => setReOpen('practice')} disabled={!practice}>
                Practice
              </Button>
              <Button size="sm" onClick={() => setReOpen('sessions')} disabled={!done}>
                Done
              </Button>
            </div>
          </div>
        )}
        <ReSheet open={!!reOpen} onOpenChange={(o) => !o && setReOpen(null)} initialTab={reOpen ?? 'start'} />
      </div>
    </div>
  )
}

/** The agent asked a question, or the loop guard or step limit paused the task. */
function PromptCard() {
  const prompt = useWorkspace((s) => s.prompt)
  const sendAnswer = useWorkspace((s) => s.answer)
  // "Try another way" lives in a store, for this pause only: a tab switch unmounts this card, and a failed send takes the
  // question away for a moment.
  const tryOther = useComposer((s) => s.tryOther)
  const setTryOther = useComposer((s) => s.setTryOther)
  const changing = !!prompt && tryOther?.promptId === prompt.id
  const text = changing ? tryOther.text : ''
  const [helping, setHelping] = useState(false)
  const [helper, setHelper] = useState('')
  useEffect(() => {
    setHelping(false)
    setHelper('')
  }, [prompt?.id])

  if (prompt?.kind === 'question') {
    return <div className="mx-4 rounded-lg border border-accent/40 bg-accent-soft/40 px-3.5 py-2.5 text-[14px]">I asked you a question above. Type your answer below.</div>
  }
  if (prompt?.kind !== 'stuck') return null
  const answer = async (promptId: string, a: PromptAnswer): Promise<void> => {
    if ((await sendAnswer(promptId, a)) && useComposer.getState().tryOther?.promptId === promptId) setTryOther(null)
  }
  const limit = prompt.reason === 'limit'
  // Offered only when the computer sent other models (0.29.0 or later, never at the step limit).
  const others = helperChoices(prompt)
  const chosen = others.find((m) => m.id === helper)
  return (
    <div className="mx-4 rounded-xl border border-warn/40 bg-warn/10 p-3.5">
      <p className="text-[15px]">{prompt.message}</p>
      {changing && (
        <Textarea className="mt-3" rows={2} autoFocus={!text} placeholder="Optional: tell me what to try instead" value={text} onChange={(e) => setTryOther({ promptId: prompt.id, text: e.target.value })} />
      )}
      <div className="mt-3 flex flex-wrap gap-2">
        <Button variant="primary" onClick={() => answer(prompt.id, { kind: 'stuck', decision: 'continue' })}>
          Keep going
        </Button>
        {!limit &&
          (changing ? (
            <Button onClick={() => answer(prompt.id, { kind: 'stuck', decision: 'change', text })}>Try that</Button>
          ) : (
            <Button onClick={() => setTryOther({ promptId: prompt.id, text: '' })}>Try another way</Button>
          ))}
        {others.length > 0 && (
          <Button onClick={() => setHelping(true)}>
            <Sparkles size={16} aria-hidden /> Get help from another model
          </Button>
        )}
        <Button variant="ghost" onClick={() => answer(prompt.id, { kind: 'stuck', decision: 'stop' })}>
          Stop
        </Button>
      </div>
      <Sheet
        open={helping && others.length > 0}
        onOpenChange={(o) => {
          setHelping(o)
          if (!o) setHelper('')
        }}
        title="Get help from another model"
        description="It carries on this task from here. Your model setting stays as it is: the next task uses it again."
        footer={
          <Button
            variant="primary"
            disabled={!chosen}
            onClick={() => {
              if (!chosen) return
              setHelping(false)
              void answer(prompt.id, helperAnswer(chosen))
            }}
          >
            <Sparkles size={16} aria-hidden />
            {chosen?.where === 'cloud' ? 'Yes, send this task to OpenRouter' : chosen?.where === 'rental' ? 'Yes, use the rented computer' : 'Use this model'}
          </Button>
        }
      >
        <div className="grid gap-2 px-4 pb-4" role="radiogroup" aria-label="Model to get help from">
          {others.map((m) => (
            <button
              key={m.id}
              role="radio"
              aria-checked={helper === m.id}
              onClick={() => setHelper(m.id)}
              className={cn(
                'flex min-h-11 items-center gap-2 rounded-lg border px-3.5 py-2.5 text-left text-[15px] transition-colors',
                helper === m.id ? 'border-accent bg-accent-soft/50' : 'border-border bg-panel-2 active:bg-hover'
              )}
            >
              <span className="min-w-0 flex-1 truncate">{m.label}</span>
              {helperMarker(m) && <Badge tone="warn">{helperMarker(m)}</Badge>}
            </button>
          ))}
          {chosen && helperWarning(chosen) && <div className="rounded-lg border border-warn/40 bg-warn/10 p-3 text-[13px]">{helperWarning(chosen)}</div>}
        </div>
      </Sheet>
    </div>
  )
}

/** Says what the wait is for, once it is one: most tasks start at once. */
function StartingNote() {
  const [shown, setShown] = useState(false)
  useEffect(() => {
    const timer = setTimeout(() => setShown(true), 1500)
    return () => clearTimeout(timer)
  }, [])
  return (
    <p role="status" className={shown ? '-mt-1 pb-2 text-[12px] leading-snug text-faint' : 'sr-only'}>
      {shown && 'Waiting for your computer to start. If it has to load the model first, this can take a few minutes.'}
    </p>
  )
}

function Composer() {
  const running = useWorkspace((s) => s.running)
  const prompt = useWorkspace((s) => s.prompt)
  const send = useWorkspace((s) => s.send)
  const stop = useWorkspace((s) => s.stop)
  const notes = useWorkspace((s) => s.notes)
  const addNote = useWorkspace((s) => s.addNote)
  const cancelNote = useWorkspace((s) => s.cancelNote)
  const interrupt = useWorkspace((s) => s.interrupt)
  const notesSupported = useNotesSupported()
  const llmReady = useApp((s) => s.connection.status === 'connected')
  // A chosen model that was on a rental and is gone: nothing starts, and no other model takes its place.
  const rentalGone = useApp((s) => chosenRentalGone(s.settings, s.connection) !== null)
  // The draft lives in a store (per project): this component unmounts when another tab or Settings is shown.
  const projectPath = useWorkspace((s) => s.project?.path ?? '')
  const text = useComposer(selectDraft(projectPath))
  const setText = (value: string): void => useComposer.getState().setDraft(projectPath, value, questionId)
  const ref = useRef<HTMLTextAreaElement>(null)
  const fileRef = useRef<HTMLInputElement>(null)
  const answering = prompt?.kind === 'question'
  const questionId = answering ? prompt.id : undefined
  // While a task runs, what is typed is a note for it (RulZ Coding Agent 0.11.0 or later; an older computer keeps the box as it was).
  const noting = composerMode(running, answering, notesSupported) === 'note'
  const waiting = visibleNotes(notes, running, notesSupported)
  const pdfChips = usePdf((s) => s.chips)
  const pdfOlder = usePdf((s) => s.older)
  const pdfBlocked = pdfChips.some((c) => c.state !== 'ready')
  const pdfIds = pdfChips.flatMap((c) => (c.state === 'ready' && c.attachment ? [c.attachment.id] : []))
  // No attaching while a task runs or a question is open: files only go with the message that starts a task.
  const pictures = usePicturesSupported()
  const canAttach = !pdfOlder && !running && !prompt
  const sending = useSending((s) => s.project !== null)
  // Files are on their way with a message of this project: the computer may be loading the model to look at them.
  const starting = useSending((s) => s.files.length > 0 && s.project === projectPath)
  const canSend = noting ? !!text.trim() : llmReady && (answering ? !!text.trim() : (!!text.trim() || pdfIds.length > 0) && !pdfBlocked) && (!running || answering) && (answering || !rentalGone)
  // The task queue (RulZ Coding Agent 0.29.0): a request can be added at any time, without attachments.
  const queueSupported = useQueueSupported()
  useQueueSync()
  const [queueOpen, setQueueOpen] = useState(false)
  const canQueue = queueSupported && !answering && !!text.trim() && pdfChips.length === 0
  const queueIt = async (): Promise<void> => {
    if (!canQueue || !useSending.getState().begin(projectPath)) return
    const sent = text
    try {
      if ((await useQueue.getState().add(sent)) && draftOf(projectPath) === sent) setText('')
    } finally {
      useSending.getState().end()
    }
  }

  useEffect(() => {
    const fill = (e: Event): void => {
      const idea = (e as CustomEvent<string>).detail
      const current = draftOf(projectPath)
      // An idea never replaces what the owner typed, only another idea.
      useComposer.getState().setDraft(projectPath, EXAMPLES.includes(current) ? idea : withQuickPrompt(current, idea))
      ref.current?.focus()
    }
    window.addEventListener('rulz:fill', fill)
    return () => window.removeEventListener('rulz:fill', fill)
  }, [projectPath])
  // Before the screen is drawn: a saved answer to an earlier question never shows under this one.
  useLayoutEffect(() => {
    if (questionId) useComposer.getState().dropOldAnswer(projectPath, questionId)
  }, [projectPath, questionId])
  // Grows with the text, up to about six lines.
  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, 168)}px`
  }, [text])

  /** `now` cuts the model's current reply short so the note applies at once. */
  const submit = async (now = false): Promise<void> => {
    // A double tap must not start the task twice.
    if (!canSend || useSending.getState().project !== null) return
    const sent = text
    if (noting) {
      useSending.getState().begin(projectPath)
      try {
        if (await addNote(sent, now) && draftOf(projectPath) === sent) setText('')
      } finally {
        useSending.getState().end()
      }
      return
    }
    const ids = answering ? [] : usePdf.getState().ids()
    if (!answering && usePdf.getState().blocked()) return
    useSending.getState().begin(projectPath, ids)
    try {
      if (await send(sent, answering ? prompt.id : undefined, ids)) {
        if (draftOf(projectPath) === sent) setText('')
        // The chips go only after the task started.
        if (ids.length) usePdf.getState().clearSent(ids)
      }
    } finally {
      useSending.getState().end()
    }
  }

  const pick = (files: FileList | null): void => {
    if (!files?.length) return
    const problems = usePdf.getState().add([...files].map(sourceOf))
    for (const p of problems) toast.error(p)
  }

  return (
    <div className="pb-safe shrink-0 border-t border-border bg-panel px-3 pt-2.5">
      <ReloadBar mode="coding" className="mb-2.5" />
      <RentalGoneNote className="mb-2.5" />
      {queueSupported && (
        <>
          <QueueBar onOpen={() => setQueueOpen(true)} />
          <QueueSheet open={queueOpen} onOpenChange={setQueueOpen} />
        </>
      )}
      <PdfChips />
      {starting && <StartingNote />}
      {waiting.length > 0 && (
        <div className="mb-2.5 flex flex-col gap-1.5" aria-label="Notes waiting for my next step">
          {waiting.map((n) => (
            <div key={n.id} className="flex items-center gap-1.5 rounded-lg border border-dashed border-border bg-panel-2 py-1 pr-1 pl-3 text-[13px]">
              <Clock size={14} className="shrink-0 text-faint" aria-hidden />
              <span className="min-w-0 flex-1">
                <span className="block text-[11px] text-faint">Before my next step</span>
                <span className="block truncate">{n.text}</span>
              </span>
              <IconButton className="size-9" label="Send now: stop my current reply so this applies at once (running commands keep going)" onClick={interrupt}>
                <CornerDownRight size={16} />
              </IconButton>
              <IconButton className="size-9" label="Don’t send this note" onClick={() => cancelNote(n.id)}>
                <X size={16} />
              </IconButton>
            </div>
          ))}
        </div>
      )}
      <QuickPrompts
        text={text}
        onPick={(p) => {
          setText(withQuickPrompt(text, p))
          ref.current?.focus()
        }}
      />
      <div className="flex items-end gap-2 pb-2.5">
        {!pdfOlder && !noting && (
          <>
            <input
              ref={fileRef}
              type="file"
              accept={pictures ? 'application/pdf,image/png,image/jpeg,image/webp' : 'application/pdf'}
              multiple
              hidden
              onChange={(e) => {
                pick(e.target.files)
                e.target.value = ''
              }}
            />
            <IconButton label={pictures ? 'Attach PDF or picture' : 'Attach PDF'} disabled={!canAttach} onClick={() => fileRef.current?.click()}>
              <Paperclip size={20} />
            </IconButton>
          </>
        )}
        <textarea
          ref={ref}
          value={text}
          onChange={(e) => setText(e.target.value)}
          rows={1}
          placeholder={answering ? 'Type your answer…' : noting ? 'Note for the agent: I’ll take it into account before my next step.' : running ? 'I’m working on it…' : 'What should I build or change?'}
          className={cn(
            'max-h-42 min-h-11 flex-1 resize-none rounded-2xl border bg-panel-2 px-3.5 py-2.5 text-[16px] leading-snug placeholder:text-faint',
            answering ? 'border-accent/60' : 'border-border focus:border-accent'
          )}
          aria-label={noting ? 'Note for the agent' : 'What should I build or change?'}
        />
        {canQueue && !noting && (
          <IconButton label="Add to queue" disabled={sending} onClick={() => void queueIt()}>
            <ListPlus size={21} />
          </IconButton>
        )}
        {noting ? null : running && !answering ? (
          <Button variant="danger" className="size-11 shrink-0 rounded-full px-0" aria-label="Stop" onClick={stop}>
            <Square size={16} fill="currentColor" />
          </Button>
        ) : (
          <Button variant="primary" className="size-11 shrink-0 rounded-full px-0" aria-label={answering ? 'Answer' : 'Send'} disabled={!canSend || sending} onClick={() => void submit()}>
            {starting ? <Spinner /> : <ArrowUp size={20} />}
          </Button>
        )}
      </div>
      {noting && (
        <div className="-mt-1 pb-2.5">
          <p className="pb-1.5 text-[12px] leading-snug text-faint">Send now cuts my current reply short so the note applies at once.</p>
          <div className="flex items-center justify-end gap-2">
            {queueSupported && (
              <IconButton className="size-9" label="Add to queue" disabled={!canQueue || sending} onClick={() => void queueIt()}>
                <ListPlus size={18} />
              </IconButton>
            )}
            <Button size="sm" aria-label="Send now: cut my current reply short so the note applies at once" disabled={!canSend || sending} onClick={() => void submit(true)}>
              <CornerDownRight size={15} /> Send now
            </Button>
            <Button size="sm" variant="primary" disabled={!canSend || sending} onClick={() => void submit()}>
              <MessageSquarePlus size={15} /> Add note
            </Button>
            <Button variant="danger" size="sm" className="size-9 shrink-0 rounded-full px-0" aria-label="Stop" onClick={stop}>
              <Square size={14} fill="currentColor" />
            </Button>
          </div>
        </div>
      )}
    </div>
  )
}
