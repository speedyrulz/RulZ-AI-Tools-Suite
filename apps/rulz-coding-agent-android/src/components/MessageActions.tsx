import { Copy, EllipsisVertical, Pencil, RotateCcw, Trash2 } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { toast } from 'sonner'
import type { TimelineItem } from '@shared/types'
import { copyToClipboard } from '../lib/clipboard'
import { cn } from '../lib/format'
import { copyTextOf, editStartText, hasMessageActions, messageActions } from '../lib/history'
import { useMessageChangesSupported } from '../stores/computerVersion'
import { useWorkspace } from '../stores/workspace'
import { Button, Sheet, Textarea } from './ui'
import { useLongPress } from './useLongPress'

/**
 * A message in the chat with its actions: a small "more" button beside it, and a long press on it, open a sheet with
 * Copy and, when the computer is RulZ Coding Agent 0.12.0 or later, Delete and (on the latest request) Run again and Edit.
 */
export function MessageActions({ item, align, children }: { item: TimelineItem; align: 'start' | 'end'; children: ReactNode }) {
  const canChange = useMessageChangesSupported()
  const [open, setOpen] = useState(false)
  const press = useLongPress(() => setOpen(true))
  if (!hasMessageActions(item, canChange)) return <>{children}</>
  const button = (
    <button
      type="button"
      aria-label="Message actions"
      title="Message actions"
      className="inline-flex size-8 shrink-0 items-center justify-center rounded-full text-faint transition-colors active:bg-hover"
      onClick={() => setOpen(true)}
    >
      <EllipsisVertical size={16} />
    </button>
  )
  // The sheet is outside the pressable box: events inside a portal still bubble through React's tree.
  return (
    <>
      <div className={cn('flex items-start gap-0.5 select-none [-webkit-touch-callout:none]', align === 'end' && 'justify-end')} {...press}>
        {align === 'end' ? (
          <>
            {button}
            {children}
          </>
        ) : (
          <>
            <div className="min-w-0 flex-1">{children}</div>
            {button}
          </>
        )}
      </div>
      {open && <MessageSheet item={item} onClose={() => setOpen(false)} />}
    </>
  )
}

type View = 'menu' | 'delete' | 'edit'

function MessageSheet({ item, onClose }: { item: TimelineItem; onClose: () => void }) {
  const timeline = useWorkspace((s) => s.timeline)
  const tasks = useWorkspace((s) => s.tasks)
  const running = useWorkspace((s) => s.running)
  const deleteItem = useWorkspace((s) => s.deleteItem)
  const redo = useWorkspace((s) => s.redo)
  const canChange = useMessageChangesSupported()
  const [view, setView] = useState<View>('menu')
  const [busy, setBusy] = useState(false)
  const [text, setText] = useState(item.kind === 'user' ? editStartText(item) : '')
  const acts = messageActions(timeline, tasks, item, running, canChange)
  const isUser = item.kind === 'user'
  const pdfs = item.kind === 'user' ? (item.attachments?.length ?? 0) : 0
  const task = tasks.find((t) => t.id === (item.kind === 'notice' ? '' : item.taskId))

  const copy = async (): Promise<void> => {
    onClose()
    if (await copyToClipboard(copyTextOf(item))) toast.success('Copied.')
    else toast.error('The phone wouldn’t copy that. Try again.')
  }
  const runAgain = async (newText?: string): Promise<void> => {
    if (busy) return
    setBusy(true)
    try {
      // On a failure the store shows the computer's message; the sheet stays so an edited text is not lost.
      if (item.taskId && (await redo(item.taskId, newText))) onClose()
    } finally {
      setBusy(false)
    }
  }
  const remove = async (): Promise<void> => {
    if (busy) return
    setBusy(true)
    try {
      if (await deleteItem(item.id)) onClose()
    } finally {
      setBusy(false)
    }
  }

  const row = (icon: ReactNode, label: string, onClick: () => void, opts: { disabled?: boolean; hint?: string } = {}) => (
    <button className="flex w-full items-center gap-4 px-5 py-3.5 text-left text-[16px] active:bg-hover disabled:opacity-45" disabled={opts.disabled} onClick={onClick}>
      <span className="text-muted">{icon}</span>
      <span className="min-w-0">
        <span className="block">{label}</span>
        {opts.hint && <span className="block text-[12px] text-faint">{opts.hint}</span>}
      </span>
    </button>
  )

  if (view === 'delete') {
    return (
      <Sheet
        open
        onOpenChange={(o) => !o && onClose()}
        title={isUser ? 'Delete this request?' : 'Delete this reply?'}
        footer={
          <>
            <Button onClick={() => setView('menu')}>Cancel</Button>
            <Button variant="danger" disabled={busy} onClick={() => void remove()}>
              <Trash2 size={15} /> Delete
            </Button>
          </>
        }
      >
        <p className="px-4 pb-4 text-[15px] text-muted">
          {isUser
            ? 'This removes the request, your notes and my replies to it from the conversation, and I forget them. History still lists the task and its steps. This can’t be undone.'
            : 'This removes the reply from the conversation and I forget what it said. The steps I took stay. This can’t be undone.'}
        </p>
      </Sheet>
    )
  }

  if (view === 'edit') {
    return (
      <Sheet
        open
        // Back or a tap outside keeps a changed text, as Cancel does.
        onOpenChange={(o) => {
          if (o) return
          if (item.kind === 'user' && text !== editStartText(item)) setView('menu')
          else onClose()
        }}
        title="Edit and run again"
        description={acts.undoesFiles ? `Running it again first undoes what “${task?.title}” changed in your files.` : 'Runs as a new task.'}
        footer={
          <>
            <Button onClick={() => setView('menu')}>Cancel</Button>
            <Button variant="primary" disabled={busy || !acts.redo || !text.trim()} onClick={() => void runAgain(text)}>
              <RotateCcw size={15} /> Run again
            </Button>
          </>
        }
      >
        <div className="px-4 pb-4">
          <Textarea value={text} rows={Math.min(10, Math.max(4, text.split('\n').length))} autoFocus onChange={(e) => setText(e.target.value)} aria-label="Edit your request" />
          {!text.trim() && (
            <p className="pt-1.5 text-[12px] leading-snug text-faint">
              Type what I should do{pdfs ? ' (the attached files go with it again)' : ''}. To run it unchanged, use Run again instead.
            </p>
          )}
        </div>
      </Sheet>
    )
  }

  const undoHint = acts.undoesFiles ? `First undoes what “${task?.title}” changed in your files.` : 'Runs as a new task.'
  return (
    <Sheet open onOpenChange={(o) => !o && onClose()} title={isUser ? 'Your message' : 'My reply'}>
      <div className="pb-2">
        {acts.copy && row(<Copy size={19} />, 'Copy', () => void copy())}
        {acts.redo && row(<Pencil size={19} />, 'Edit and run again', () => setView('edit'), { hint: undoHint })}
        {acts.redo && row(<RotateCcw size={19} />, 'Run again', () => void runAgain(), { disabled: busy, hint: undoHint })}
        {acts.delete &&
          row(<Trash2 size={19} />, isUser ? 'Delete request' : 'Delete reply', () => setView('delete'), {
            disabled: !!acts.deleteWhy,
            hint: acts.deleteWhy ?? (isUser ? 'Also deletes my replies to it' : undefined)
          })}
      </div>
    </Sheet>
  )
}
