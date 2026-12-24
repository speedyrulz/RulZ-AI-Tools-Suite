import { BookMarked, Check, Copy, CornerDownRight, FastForward, FileText, GitBranch, Pencil, Percent, RotateCcw, ThumbsDown, ThumbsUp, Trash2, TriangleAlert, Volume2, VolumeX, LoaderCircle } from 'lucide-react'
import { memo, useEffect, useRef, useState, type ComponentProps } from 'react'
import type { PlaceRef } from '@shared/chatSearch'
import type { ChatMessage, GenerationStats } from '@shared/types'
import { costText } from '../../lib/cloud'
import { cn, formatBytes, formatDuration, formatNumber } from '../../lib/format'
import { useApp } from '../../stores/app'
import { toast } from 'sonner'
import { chatBenchRefusal, isChatBusy, isPoolChat, useChat } from '../../stores/chat'
import { useModels } from '../../stores/models'
import { usePrompts } from '../../stores/prompts'
import { Button, IconButton, ProgressBar, Textarea, Tooltip } from '../ui'
import { JumpContext, Markdown } from './Markdown'
import { splitThink, ThinkingBlock } from './ThinkingBlock'
import { TokenProbsView } from './TokenProbs'
import { ToolCallBlock } from './ToolCalls'
import { RagSources } from '../rag/RagSources'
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
  const parts: [string, string][] = []
  if (stats.tokensPerSecond) parts.push(['Speed', `${stats.tokensPerSecond.toFixed(1)} tok/s`])
  if (stats.predictedTokens) parts.push(['Generated', `${formatNumber(stats.predictedTokens)} tokens`])
  if (stats.ttftMs !== undefined) parts.push(['Time to first token', formatDuration(stats.ttftMs)])
  if (stats.promptTokens) {
    parts.push(['Prompt', `${formatNumber(stats.promptTokens)} tokens${stats.cachedTokens ? ` (${formatNumber(stats.cachedTokens)} cached)` : ''}`])
  }
  const cost = costText(stats.costMicro)
  if (cost) parts.push(['Cost at OpenRouter', cost])
  if (stats.stopReason) parts.push(['Stop reason', STOP_REASONS[stats.stopReason] ?? stats.stopReason])
  return (
    <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-0.5 text-[11px] text-faint">
      {parts.map(([label, value]) => (
        <Tooltip key={label} content={label}>
          <span className="tabular-nums">{value}</span>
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
  const [copied, setCopied] = useState(false)
  const [showProbs, setShowProbs] = useState(false)
  const expandThinking = useApp((s) => s.settings?.expandThinking ?? false)
  const keepThinkingOpen = useApp((s) => s.settings?.keepThinkingOpen ?? false)
  // A batch run writes this chat in the main process: nothing here may change it.
  const poolOwned = useChat((s) => isPoolChat(s, s.current?.id))
  // An error of a reply from an OpenRouter model (limit, key, credits) is fixed on the OpenRouter page.
  const fromCloud = useModels((s) => s.models.some((m) => m.cloud && (m.cloud.slug === message.stats?.modelName || m.id === s.activeModelId)))
  const { regenerate, continueMessage, deleteMessage, branchFrom, rateMessage } = useChat.getState()
  const isUser = message.role === 'user'

  let reasoning = message.reasoning ?? ''
  let content = message.content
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
    <div className={cn('flex items-center gap-0.5 opacity-0 transition-opacity group-hover:opacity-100', isUser && 'justify-end')}>
      <IconButton size="sm" label={copied ? 'Copied' : 'Copy'} onClick={copy}>
        {copied ? <Check size={13} /> : <Copy size={13} />}
      </IconButton>
      {isUser && content.trim() && (
        <IconButton size="sm" label="Save as prompt" onClick={() => usePrompts.getState().openLibrary(content)}>
          <BookMarked size={13} />
        </IconButton>
      )}
      <IconButton size="sm" label="Edit" onClick={() => setEditing(true)} disabled={streaming || poolOwned}>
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
    </div>
    {rateable && (
      <div className={cn('flex items-center gap-0.5 transition-opacity', !message.rating && 'opacity-0 group-hover:opacity-100')}>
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
  return (
    <div className="group">
      {reasoning && (
        <ThinkingBlock
          reasoning={reasoning}
          streaming={reasoningOpen}
          durationMs={message.reasoningMs}
          defaultOpen={expandThinking}
          keepOpen={keepThinkingOpen}
          reveal={reveal?.field === 'thinking' ? reveal : null}
        />
      )}
      {waiting &&
        (promptProgress !== null ? (
          <div className="flex items-center gap-2 text-xs text-muted">
            Processing prompt… {Math.round(promptProgress * 100)}%
            <ProgressBar value={promptProgress} className="w-40" />
          </div>
        ) : (
          <div className="flex gap-1 py-2">
            {[0, 1, 2].map((i) => (
              <span key={i} className="typing-dot size-1.5 rounded-full bg-muted" style={{ animationDelay: `${i * 0.18}s` }} />
            ))}
          </div>
        ))}
      {showProbs && !streaming && message.tokenProbs?.length ? (
        <TokenProbsView message={message} />
      ) : (
        content && (
          <JumpContext value={reveal?.field === 'content' ? reveal : null}>
            <Markdown text={content} live={streaming} find="content" />
          </JumpContext>
        )
      )}
      {message.toolCalls?.map((c) => <ToolCallBlock key={c.id} call={c} reveal={reveal?.block === c.id ? reveal : null} />)}
      {message.interrupted && (
        <div className="mt-1 flex items-center gap-1.5 text-xs text-faint">
          <CornerDownRight size={13} />
          Stopped here to add your note; the model saw its thinking so far.
        </div>
      )}
      {message.error && (
        <div className="mt-2 flex items-start gap-2 rounded-lg border border-danger/40 bg-danger/10 px-3 py-2 text-xs text-danger">
          <TriangleAlert size={14} className="mt-px shrink-0" />
          <span className="min-w-0 flex-1 whitespace-pre-wrap">{message.error}</span>
          {fromCloud && (
            <button className="shrink-0 underline underline-offset-2 hover:text-text" onClick={() => useApp.getState().setPage('openrouter')}>
              Open the OpenRouter page
            </button>
          )}
        </div>
      )}
      {!streaming && !!message.ragSources?.length && <RagSources sources={message.ragSources} />}
      {!streaming && message.stats && <StatsLine stats={message.stats} />}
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
