import { ArrowDown, Database, Download, Forward, PanelRight, PanelRightClose, Upload } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { useFileDrop } from '../../hooks/useFileDrop'
import { cn, formatCompact, formatTokens } from '../../lib/format'
import { useApp } from '../../stores/app'
import { isPoolChat, useChat } from '../../stores/chat'
import { useModels } from '../../stores/models'
import { LogoWordmark } from '../Logo'
import { ModeReloadBar } from '../models/ModeReloadBar'
import { Button, DropdownMenu, IconButton, Tooltip, useFocusAfter } from '../ui'
import { exportItems } from './ConversationList'
import { Composer, type ComposerHandle } from './Composer'
import { FindBar } from './FindBar'
import { HandoffDialogs, useHandoffTrigger } from './Handoff'
import { MessageList } from './MessageList'
import { PoolBanner, ReBanner } from './ReBanner'

export function ChatView() {
  const current = useChat((s) => s.current)
  const generation = useChat((s) => s.generation)
  const rename = useChat((s) => s.rename)
  const setHandoffConfirm = useChat((s) => s.setHandoffConfirm)
  const exportTraining = useChat((s) => s.exportTraining)
  const handoffBusy = useChat((s) => !!s.handoff)
  const poolOwned = useChat((s) => isPoolChat(s, s.current?.id))
  const activeModelId = useModels((s) => s.activeModelId)
  useHandoffTrigger()
  const panelOpen = useApp((s) => s.settings?.rightPanelOpen ?? true)
  const updateSettings = useApp((s) => s.updateSettings)
  const composer = useRef<ComposerHandle>(null)
  const scroller = useRef<HTMLDivElement>(null)
  const pinned = useRef(true)
  const [showJump, setShowJump] = useState(false)
  const drag = useFileDrop((files) => void composer.current?.addFiles(files))
  /** The chat whose title is being changed. */
  const [renaming, setRenaming] = useState<string | null>(null)
  const titleButton = useRef<HTMLButtonElement>(null)
  useFocusAfter(!!renaming, () => titleButton.current)

  const streamingId = generation && generation.conversationId === current?.id ? generation.messageId : null

  // Keep the view pinned to the bottom while streaming unless the user scrolled up.
  useEffect(() => {
    const el = scroller.current
    if (el && pinned.current) el.scrollTop = el.scrollHeight
  }, [current?.messages])

  useEffect(() => {
    setRenaming(null)
    pinned.current = true
    const el = scroller.current
    if (el) el.scrollTop = el.scrollHeight
    composer.current?.focus()
  }, [current?.id])

  // A deleted message takes the focus with it: it goes to the message box.
  const count = useRef({ id: current?.id, n: current?.messages.length ?? 0 })
  useEffect(() => {
    const before = count.current
    count.current = { id: current?.id, n: current?.messages.length ?? 0 }
    const lost = !document.activeElement || document.activeElement === document.body
    if (before.id === current?.id && count.current.n < before.n && lost) composer.current?.focus()
  }, [current?.messages.length])

  const dropHint = drag.active && (
    <div className="pointer-events-none absolute inset-3 flex flex-col items-center justify-center gap-2 rounded-2xl border-2 border-dashed border-accent bg-bg/85 text-accent-text">
      <Upload size={28} />
      <div className="text-sm font-medium">Drop images, PDFs, Office or text files to attach</div>
    </div>
  )

  if (!current) {
    // Typing here starts a new chat, so the composer is always available.
    return (
      <div className="relative flex h-full flex-col" {...drag.handlers}>
        <div className="min-h-0 flex-1">
          <EmptyState />
        </div>
        <Composer ref={composer} />
        {dropHint}
      </div>
    )
  }

  return (
    <div className="relative flex h-full min-w-0 flex-col" {...drag.handlers}>
      <div className="flex h-12 shrink-0 items-center gap-3 border-b border-border px-5">
        {renaming === current.id ? (
          <TitleInput key={current.id} title={current.title} onRename={(title) => void rename(current.id, title)} onClose={() => setRenaming(null)} />
        ) : (
          <button ref={titleButton} className="min-w-0 truncate text-sm font-medium hover:text-accent-text" onClick={() => setRenaming(current.id)} title="Rename">
            {current.title}
          </button>
        )}
        <div className="flex-1" />
        <ContextMeter />
        <DropdownMenu
          trigger={
            <IconButton label="Export" disabled={!current.messages.length}>
              <Download size={17} />
            </IconButton>
          }
          items={[
            ...exportItems({ type: 'chat', id: current.id }),
            'sep',
            { label: 'Export training data from all chats…', icon: <Database size={13} />, onSelect: () => void exportTraining({ type: 'all' }) }
          ]}
        />
        <IconButton
          label="Hand off to a new chat"
          onClick={() => setHandoffConfirm('manual')}
          disabled={!current.messages.length || !!generation || handoffBusy}
        >
          <Forward size={17} />
        </IconButton>
        <IconButton
          label={panelOpen ? 'Hide chat settings (Ctrl+B)' : 'Show chat settings (Ctrl+B)'}
          onClick={() => void updateSettings({ rightPanelOpen: !panelOpen })}
        >
          {panelOpen ? <PanelRightClose size={17} /> : <PanelRight size={17} />}
        </IconButton>
      </div>

      <ReBanner conv={current} />
      <PoolBanner id={current.id} />
      {!poolOwned && <ModeReloadBar modelId={activeModelId ?? current.modelId} mode={current.re ? 're' : 'chat'} />}

      <FindBar messages={current.messages} scroller={scroller} onClose={() => composer.current?.focus()} />
      <div
        ref={scroller}
        // relative: the hidden copies of formulas are placed absolutely, and would make the page longer than the window.
        className="relative min-h-0 flex-1 overflow-y-auto"
        onScroll={(e) => {
          const el = e.currentTarget
          const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 80
          pinned.current = atBottom
          setShowJump(!atBottom)
        }}
      >
        {current.messages.length === 0 ? (
          <EmptyState />
        ) : (
          <MessageList
            key={current.id}
            messages={current.messages}
            streamingId={streamingId}
            promptProgress={generation?.promptProgress ?? null}
            scroller={scroller}
            pinned={pinned}
          />
        )}
      </div>

      {showJump && (
        <button
          className="absolute bottom-[calc(var(--composer-height)+12px)] left-1/2 flex -translate-x-1/2 items-center gap-1 rounded-full border border-border bg-panel px-3 py-1 text-xs text-muted shadow-lg hover:text-text"
          onClick={() => {
            const el = scroller.current
            if (el) el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' })
          }}
        >
          <ArrowDown size={13} /> Jump to latest
        </button>
      )}

      <Composer ref={composer} />
      <HandoffDialogs />

      {dropHint}
    </div>
  )
}

/**
 * The title as a text box. Leaving it saves the new title, also when another chat opens under it (Ctrl+N): React reports no
 * blur for a field it takes away.
 */
function TitleInput({ title, onRename, onClose }: { title: string; onRename: (title: string) => void; onClose: () => void }) {
  const [draft, setDraft] = useState(title)
  // null: nothing to save. Given out of render, so what runs at the end is the rename of the chat this opened for.
  const pending = useRef<(() => void) | null>(null)
  const save = (): void => {
    const run = pending.current
    pending.current = null
    run?.()
  }
  useEffect(() => save, [])
  return (
    <input
      autoFocus
      aria-label="Chat title"
      value={draft}
      className="h-8 flex-1 rounded-md border border-accent bg-panel-2 px-2 text-sm focus:outline-none"
      onChange={(e) => {
        const text = e.target.value
        setDraft(text)
        pending.current = text === title ? null : () => onRename(text)
      }}
      onBlur={() => {
        save()
        onClose()
      }}
      onKeyDown={(e) => {
        if (e.key === 'Enter') e.currentTarget.blur()
        if (e.key === 'Escape') {
          // Handled here: Esc cancels the rename, it doesn't stop a reply.
          e.preventDefault()
          pending.current = null
          e.currentTarget.blur()
        }
      }}
    />
  )
}

function ContextMeter() {
  const tokenCount = useChat((s) => s.tokenCount)
  const refresh = useChat((s) => s.refreshTokenCount)
  const activeModelId = useModels((s) => s.activeModelId)
  const inst = useModels((s) => s.instances.find((i) => i.modelId === s.activeModelId && i.status === 'ready'))
  const ctx = inst?.contextLength ?? null

  useEffect(() => {
    refresh()
  }, [activeModelId, inst?.instanceId, refresh])

  if (!ctx) return null
  const used = tokenCount ?? 0
  const frac = Math.min(1, used / ctx)
  return (
    <Tooltip content={`${used.toLocaleString()} of ${ctx.toLocaleString()} context tokens used`}>
      <div className="flex items-center gap-2 text-[11px] text-muted tabular-nums">
        <div className="h-1.5 w-24 overflow-hidden rounded-full bg-track">
          <div className={cn('h-full rounded-full', frac > 0.9 ? 'bg-danger' : frac > 0.7 ? 'bg-warn' : 'bg-accent')} style={{ width: `${frac * 100}%` }} />
        </div>
        {tokenCount === null ? '—' : formatCompact(used)} / {formatTokens(ctx)}
      </div>
    </Tooltip>
  )
}

function EmptyState() {
  const activeModelId = useModels((s) => s.activeModelId)
  const models = useModels((s) => s.models)
  const scanned = useModels((s) => s.scanned)
  const openPicker = useApp((s) => s.openPicker)
  const setPage = useApp((s) => s.setPage)
  return (
    <div className="flex h-full flex-col items-center justify-center gap-4 px-6 text-center">
      <div className="flex flex-col items-center gap-2 select-none">
        <LogoWordmark className="w-72" />
        <div className="text-xs font-semibold tracking-[0.35em] text-muted uppercase">LLM Suite</div>
      </div>
      <div>
        <div className="mt-1 text-sm text-muted">
          {activeModelId
            ? 'Ask anything. Drop images or files to attach them.'
            : models.length
              ? `${models.length} ${models.length === 1 ? 'model' : 'models'} ready.`
              : scanned
                ? 'No models found yet.'
                : 'Looking for models…'}
        </div>
      </div>
      {!activeModelId && models.length > 0 && (
        <button className="rounded-lg bg-accent px-4 py-2 text-sm font-medium text-accent-fg hover:bg-accent-fill-hover" onClick={() => openPicker()}>
          Load a model <span>(Ctrl+L)</span>
        </button>
      )}
      {!activeModelId && scanned && !models.length && (
        <Button variant="primary" onClick={() => setPage('discover')}>
          <Download size={15} /> Find a model to download
        </Button>
      )}
    </div>
  )
}
