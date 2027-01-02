import { BookMarked, Check, ChevronLeft, ChevronRight, Copy, CornerDownRight, FastForward, FileText, GitBranch, Pencil, Percent, RotateCcw, ThumbsDown, ThumbsUp, Trash2, TriangleAlert, Volume2, VolumeX, LoaderCircle } from 'lucide-react'
import { memo, useEffect, useLayoutEffect, useRef, useState, type ComponentProps, type Ref } from 'react'
import type { PlaceRef } from '@shared/chatSearch'
import { withVersion, type ChatMessage, type GenerationStats } from '@shared/types'
import { costText } from '../../lib/cloud'
import { cn, formatBytes, formatDuration, formatNumber, runningPercent } from '../../lib/format'
import { versionSpot, type VersionSpot } from '../../lib/replyVersions'
import { useApp } from '../../stores/app'
import { toast } from 'sonner'
import { chatBenchRefusal, isChatBusy, isPoolChat, isWritingHere, useChat } from '../../stores/chat'
import { useModels } from '../../stores/models'
import { usePrompts } from '../../stores/prompts'
import { Button, IconButton, ProgressBar, Textarea, Tooltip, useFocusAfter } from '../ui'
import { JumpContext, Markdown } from './Markdown'
import { splitThink, ThinkingBlock } from './ThinkingBlock'
import { TokenProbsView } from './TokenProbs'
import { ToolCallBlock } from './ToolCalls'
import { RagNote, RagSources } from '../rag/RagSources'
import { useVoice } from '../../stores/voice'

const STOP_REASONS: Record<string, string> = {
  stop: 'Finished',
  length: 'Hit the token limit',
  tool_calls: 'Called tools',
  stopped: 'Stopped',
  error: 'Error'
}

/** Reads a reply aloud (0.81.0), or stops it. */
function ReadAloudButton({ id, text, disabled }: { id: string; text: string; disabled?: boolean }) {
  const speaking = useVoice((s) => s.speakingId === id)
  const preparing = useVoice((s) => s.speakingId === id && s.preparing)
  return (
    <IconButton
      size="sm"
      label={speaking ? 'Stop reading' : 'Read aloud'}
      active={speaking}
      disabled={disabled}
      onClick={() => (speaking ? useVoice.getState().stop() : void useVoice.getState().speak(id, text))}
    >
      {preparing ? <LoaderCircle size={13} className="animate-spin" /> : speaking ? <VolumeX size={13} /> : <Volume2 size={13} />}
    </IconButton>
  )
}

function StatsLine({ stats }: { stats: GenerationStats }) {
  // [name for the tooltip, value, the word shown before a value that does not say what it is]
  const parts: [string, string, string?][] = []
  if (stats.tokensPerSecond) parts.push(['Speed', `${stats.tokensPerSecond.toFixed(1)} tok/s`])
  if (stats.predictedTokens) parts.push(['Generated', `${formatNumber(stats.predictedTokens)} tokens`, 'reply'])
  if (stats.ttftMs !== undefined) parts.push(['Time to first token', formatDuration(stats.ttftMs), 'first token'])
  if (stats.promptTokens) {
    parts.push(['Prompt', `${formatNumber(stats.promptTokens)} tokens${stats.cachedTokens ? ` (${formatNumber(stats.cachedTokens)} cached)` : ''}`, 'prompt'])
  }
  const cost = costText(stats.costMicro)
  if (cost) parts.push(['Cost at OpenRouter', cost])
  if (stats.stopReason) parts.push(['Stop reason', STOP_REASONS[stats.stopReason] ?? stats.stopReason])
  return (
    <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-0.5 text-[11px] text-faint">
      {parts.map(([label, value, word]) => (
        <Tooltip key={label} content={label}>
          <span className="tabular-nums">{word ? `${word} ${value}` : value}</span>
        </Tooltip>
      ))}
      {stats.modelName && <span className="truncate">{stats.modelName}</span>}
    </div>
  )
}

/**
 * A button that is off while a reply is written, also while a model auto-loads for a send: a second reply would start
 * alongside it. It asks for itself, so that a start or an end draws a few buttons again and not every message.
 */
function IdleButton({ disabled, ...props }: ComponentProps<typeof IconButton>) {
  const busy = useChat(isChatBusy)
  return <IconButton {...props} disabled={busy || disabled} />
}

/** "2 of 3" with arrows that show the other versions of a regenerated reply; they change nothing in the chat. */
function VersionArrows({ spot, onView, ref }: { spot: VersionSpot; onView: (id: string) => void; ref: Ref<HTMLDivElement> }) {
  // A reply being written in this chat ends the look at another version (viewEnds); one in another chat does not matter.
  const writing = useChat(isWritingHere)
  // aria-disabled and not disabled: a disabled button loses the keyboard focus, so stepping to the first or last version would.
  const arrow = (id: string | undefined): Pick<ComponentProps<typeof IconButton>, 'aria-disabled' | 'className' | 'onClick'> => ({
    'aria-disabled': writing || !id,
    className: 'aria-disabled:pointer-events-none aria-disabled:opacity-40',
    onClick: () => !writing && id && onView(id)
  })
  return (
    <div ref={ref} className="flex items-center">
      <IconButton size="sm" label="Previous version" {...arrow(spot.previous)}>
        <ChevronLeft size={13} />
      </IconButton>
      <span className="text-[11px] tabular-nums text-faint" aria-live="polite" aria-atomic="true">
        {`${spot.n} of ${spot.of}`}
      </span>
      <IconButton size="sm" label="Next version" {...arrow(spot.next)}>
        <ChevronRight size={13} />
      </IconButton>
    </div>
  )
}

/** Under another version of a reply: says it is not the one in the chat, and on the last reply offers to use it. */
function OtherVersionNote({ messageId, versionId, isLast, onBack }: { messageId: string; versionId: string; isLast: boolean; onBack: () => void }) {
  const poolOwned = useChat((s) => isPoolChat(s, s.current?.id))
  const busy = useChat(isChatBusy)
  // A practice chat was graded on the reply it has.
  const practice = useChat((s) => !!s.current?.re?.practice)
  return (
    <div className="mt-2 flex flex-wrap items-center gap-2 text-xs text-muted">
      <span>This version is not the reply in the chat.{!isLast && !practice && ' To use it, press Back, branch into a new chat from this reply, and choose this version there.'}</span>
      {isLast && !practice && (
        <Button size="sm" disabled={poolOwned || busy} onClick={() => useChat.getState().restoreReply(messageId, versionId)}>
          Use this reply
        </Button>
      )}
      <Button size="sm" variant="ghost" onClick={onBack}>
        Back
      </Button>
    </div>
  )
}

export const MessageItem = memo(function MessageItem({
  message,
  isLast,
  streaming,
  promptProgress,
  reveal
}: {
  message: ChatMessage
  isLast: boolean
  streaming: boolean
  promptProgress: number | null
  /** The part of this message a search jumped to, a new object per jump (stores/find.ts, show). */
  reveal?: PlaceRef | null
}) {
  const [editing, setEditing] = useState(false)
  // Back to Edit once the editor has closed.
  const editButton = useRef<HTMLButtonElement>(null)
  useFocusAfter(editing, () => editButton.current)
  const [copied, setCopied] = useState(false)
  const [showProbs, setShowProbs] = useState(false)
  // The version of the reply on screen; null = the one in the chat. A reply being written in this chat goes back to that one.
  const [viewId, setViewId] = useState<string | null>(null)
  const viewEnds = useChat((s) => viewId !== null && isWritingHere(s))
  useEffect(() => {
    if (viewEnds) setViewId(null)
  }, [viewEnds])
  // Only the chat's own reply is searched, so a jump shows that one; before the list scrolls to the match.
  useLayoutEffect(() => {
    if (reveal) setViewId(null)
  }, [reveal])
  const arrows = useRef<HTMLDivElement>(null)
  // The chat's reply is being read aloud: its Stop button stays while another version is on screen.
  const reading = useVoice((s) => s.speakingId === message.id)
  const spot = streaming ? null : versionSpot(message, viewEnds ? null : viewId)
  const other = !!spot?.other && viewId !== null
  const shown = other ? withVersion(message, viewId) : message
  const expandThinking = useApp((s) => s.settings?.expandThinking ?? false)
  const keepThinkingOpen = useApp((s) => s.settings?.keepThinkingOpen ?? false)
  // A batch run writes this chat in the main process: nothing here may change it.
  const poolOwned = useChat((s) => isPoolChat(s, s.current?.id))
  // An error of a reply from an OpenRouter model (limit, key, credits) is fixed on the OpenRouter page.
  const fromCloud = useModels((s) => s.models.some((m) => m.cloud && (m.cloud.slug === shown.stats?.modelName || m.id === s.activeModelId)))
  const { regenerate, continueMessage, deleteMessage, branchFrom, rateMessage } = useChat.getState()
  const isUser = message.role === 'user'

  let reasoning = shown.reasoning ?? ''
  let content = shown.content
  let reasoningOpen = streaming && !content
  if (!reasoning && !isUser) {
    const split = splitThink(content)
    if (split) {
      reasoning = split.reasoning
      content = split.content
      reasoningOpen = streaming && split.open
    }
  }

  const copy = (): void => {
    void navigator.clipboard.writeText(content)
    setCopied(true)
    setTimeout(() => setCopied(false), 1200)
  }

  // Thumbs go on finished text replies; a rated one stays visible, the other actions show on hover.
  const rateable = !isUser && !streaming && !message.toolCalls?.length && !!content.trim() && !message.error
  const actions = (
    <div className={cn('flex items-center gap-0.5', isUser && 'justify-end')}>
    {spot && <VersionArrows ref={arrows} spot={spot} onView={(id) => setViewId(id === message.id ? null : id)} />}
    <div className={cn('flex items-center gap-0.5 opacity-0 transition-opacity group-hover:opacity-100 focus-within:opacity-100', isUser && 'justify-end')}>
      <IconButton size="sm" label={copied ? 'Copied' : 'Copy'} onClick={copy}>
        {copied ? <Check size={13} /> : <Copy size={13} />}
      </IconButton>
      {isUser && content.trim() && (
        <IconButton size="sm" label="Save as prompt" onClick={() => usePrompts.getState().openLibrary(content)}>
          <BookMarked size={13} />
        </IconButton>
      )}
      {/* These act on the reply in the chat, so another version on screen has none of them. */}
      {!other && (
        <>
          <IconButton ref={editButton} size="sm" label="Edit" onClick={() => setEditing(true)} disabled={streaming || poolOwned}>
            <Pencil size={13} />
          </IconButton>
          <IdleButton size="sm" label={isUser ? 'Resend' : 'Regenerate'} onClick={() => void regenerate(message.id)} disabled={poolOwned}>
            <RotateCcw size={13} />
          </IdleButton>
          {!isUser && isLast && (
            <IdleButton size="sm" label="Continue" onClick={() => void continueMessage(message.id)} disabled={poolOwned}>
              <FastForward size={13} />
            </IdleButton>
          )}
          {!isUser && content.trim() && <ReadAloudButton id={message.id} text={content} disabled={streaming} />}
          {!isUser && !!message.tokenProbs?.length && (
            <IconButton size="sm" label={showProbs ? 'Hide token probabilities' : 'Token probabilities'} active={showProbs} onClick={() => setShowProbs(!showProbs)}>
              <Percent size={13} />
            </IconButton>
          )}
          <IconButton size="sm" label="Branch into a new chat" onClick={() => void branchFrom(message.id)} disabled={streaming}>
            <GitBranch size={13} />
          </IconButton>
          <IdleButton size="sm" label={isUser ? 'Delete with its reply' : 'Delete'} onClick={() => deleteMessage(message.id)} disabled={poolOwned}>
            <Trash2 size={13} />
          </IdleButton>
        </>
      )}
      {other && reading && <ReadAloudButton id={message.id} text={message.content} />}
    </div>
    {rateable && !other && (
      <div className={cn('flex items-center gap-0.5 transition-opacity', !message.rating && 'opacity-0 group-hover:opacity-100 focus-within:opacity-100')}>
        <IconButton size="sm" label={message.rating === 'up' ? 'Good reply (click to clear)' : 'Good reply'} active={message.rating === 'up'} onClick={() => rateMessage(message.id, 'up')} disabled={poolOwned}>
          <ThumbsUp size={13} />
        </IconButton>
        <IconButton size="sm" label={message.rating === 'down' ? 'Bad reply (click to clear)' : 'Bad reply'} active={message.rating === 'down'} onClick={() => rateMessage(message.id, 'down')} disabled={poolOwned}>
          <ThumbsDown size={13} />
        </IconButton>
      </div>
    )}
    </div>
  )

  if (editing) {
    return <EditBox message={message} onClose={() => setEditing(false)} />
  }

  if (isUser) {
    return (
      <div className="group flex flex-col items-end gap-1">
        {message.attachments?.length ? (
          <div className="flex max-w-[85%] flex-wrap justify-end gap-2">
            {message.attachments.map((a) =>
              a.kind === 'image' && a.dataUrl ? (
                <img key={a.id} src={a.dataUrl} alt={a.name} className="max-h-48 max-w-64 rounded-lg border border-border object-cover" />
              ) : (
                <div key={a.id} data-block={a.id} className="flex items-center gap-1.5 rounded-lg border border-border bg-panel-2 px-2.5 py-1.5 text-xs">
                  <FileText size={13} className="text-muted" />
                  <span data-find="attachment">{a.name}</span>
                  <span className="text-faint">{formatBytes(a.sizeBytes)}</span>
                </div>
              )
            )}
          </div>
        ) : null}
        {message.content && (
          <div data-find="content" className="max-w-[85%] rounded-2xl rounded-br-md bg-panel-2 px-4 py-2.5 whitespace-pre-wrap">{message.content}</div>
        )}
        {actions}
      </div>
    )
  }

  const waiting = streaming && !content && !reasoning && !message.toolCalls?.length
  // No margin above its first part, and no empty text before a tool call: that margin merges with the gap between two messages,
  // but not while each message is a box of its own (MessageList), and the chat would move when that ends.
  return (
    <div className="group [&>:first-child]:mt-0">
      {reasoning && (
        <ThinkingBlock
          key={shown.id}
          reasoning={reasoning}
          streaming={reasoningOpen}
          durationMs={shown.reasoningMs}
          defaultOpen={expandThinking}
          keepOpen={keepThinkingOpen}
          reveal={reveal?.field === 'thinking' ? reveal : null}
        />
      )}
      {waiting &&
        (promptProgress !== null ? (
          <div className="flex items-center gap-2 text-xs text-muted">
            Processing prompt… {runningPercent(promptProgress)}%
            <ProgressBar value={promptProgress} className="w-40" />
          </div>
        ) : (
          <div className="flex gap-1 py-2">
            {[0, 1, 2].map((i) => (
              <span key={i} className="typing-dot size-1.5 rounded-full bg-muted" style={{ animationDelay: `${i * 0.18}s` }} />
            ))}
          </div>
        ))}
      {showProbs && !streaming && !other && message.tokenProbs?.length ? (
        <TokenProbsView message={message} />
      ) : (
        /\S/.test(content) && (
          <JumpContext value={reveal?.field === 'content' ? reveal : null}>
            <Markdown text={content} live={streaming} find={other ? undefined : 'content'} />
          </JumpContext>
        )
      )}
      {message.toolCalls?.map((c) => <ToolCallBlock key={c.id} call={c} reveal={reveal?.block === c.id ? reveal : null} />)}
      {shown.interrupted && (
        <div className="mt-1 flex items-center gap-1.5 text-xs text-faint">
          <CornerDownRight size={13} />
          Stopped here to add your note; the model saw its thinking so far.
        </div>
      )}
      {shown.error && (
        <div className="mt-2 flex items-start gap-2 rounded-lg border border-danger/40 bg-danger/10 px-3 py-2 text-xs text-danger-text">
          <TriangleAlert size={14} className="mt-px shrink-0" />
          <span className="min-w-0 flex-1 whitespace-pre-wrap">{shown.error}</span>
          {fromCloud && (
            <button className="shrink-0 underline underline-offset-2 hover:text-text" onClick={() => useApp.getState().setPage('openrouter')}>
              Open the OpenRouter page
            </button>
          )}
        </div>
      )}
      {!streaming && !!shown.ragSources?.length && <RagSources key={shown.id} sources={shown.ragSources} />}
      {!streaming && !message.toolCalls?.length && shown.ragNote && <RagNote text={shown.ragNote} />}
      {!streaming && shown.stats && <StatsLine stats={shown.stats} />}
      {other && (
        <OtherVersionNote
          messageId={message.id}
          versionId={shown.id}
          isLast={isLast}
          onBack={() => {
            setViewId(null)
            // Back goes away with the note.
            arrows.current?.querySelector('button')?.focus()
          }}
        />
      )}
      {!streaming && <div className="mt-1">{actions}</div>}
    </div>
  )
})

function EditBox({ message, onClose }: { message: ChatMessage; onClose: () => void }) {
  const [text, setText] = useState(message.content)
  const ref = useRef<HTMLTextAreaElement>(null)
  const editMessage = useChat((s) => s.editMessage)
  const busy = useChat(isChatBusy)
  useEffect(() => {
    const el = ref.current
    if (!el) return
    el.focus()
    el.setSelectionRange(el.value.length, el.value.length)
  }, [])
  return (
    <div className="space-y-2 rounded-xl border border-accent/40 bg-panel p-3">
      <Textarea
        ref={ref}
        aria-label="Edit message"
        value={text}
        rows={Math.min(16, Math.max(3, text.split('\n').length))}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Escape') {
            // Handled here: Esc cancels the edit, it doesn't stop a reply.
            e.preventDefault()
            onClose()
          }
        }}
      />
      <div className="flex justify-end gap-2">
        <Button size="sm" variant="ghost" onClick={onClose}>
          Cancel
        </Button>
        <Button
          size="sm"
          onClick={() => {
            void editMessage(message.id, text, false)
            onClose()
          }}
        >
          Save
        </Button>
        {message.role === 'user' && (
          <Button
            size="sm"
            variant="primary"
            disabled={busy}
            onClick={() => {
              // A refused send keeps the editor open with the text, rather than dropping the edit.
              const refusal = chatBenchRefusal(useModels.getState().activeModelId ?? useChat.getState().current?.modelId)
              if (refusal) return void toast(refusal)
              void editMessage(message.id, text, true)
              onClose()
            }}
          >
            Save & send
          </Button>
        )}
      </div>
    </div>
  )
}
