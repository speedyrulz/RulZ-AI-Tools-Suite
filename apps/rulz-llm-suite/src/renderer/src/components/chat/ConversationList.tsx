import * as Collapsible from '@radix-ui/react-collapsible'
import { ChevronRight, Copy, Database, Ellipsis, FileJson, FileText, Folder, FolderCheck, FolderCog, FolderInput, FolderPlus, Pencil, Pin, PinOff, Plus, Search, Trash2 } from 'lucide-react'
import { memo, useEffect, useMemo, useRef, useState } from 'react'
import type { ChatExportScope, ConversationSummary } from '@shared/types'
import { SEARCH_MAX_CHARS } from '@shared/chatSearch'
import { cn, relativeTime } from '../../lib/format'
import { useGrowOnScroll } from '../../hooks/useGrowOnScroll'
import { useChat } from '../../stores/chat'
import { Button, Dialog, DropdownMenu, IconButton, Input, Select, useFocusAfter, type MenuItem } from '../ui'
import { ProjectDialog, RenameFolderDialog } from './ProjectDialog'
import { SearchResults } from './SearchResults'

export function ConversationList() {
  const summaries = useChat((s) => s.summaries)
  const folders = useChat((s) => s.folders)
  const newChat = useChat((s) => s.newChat)
  const addFolder = useChat((s) => s.addFolder)
  const removeFolder = useChat((s) => s.removeFolder)
  const [query, setQuery] = useState('')
  const [folderDialog, setFolderDialog] = useState(false)
  const [folderName, setFolderName] = useState('')
  // Here and not in the folder's own section, which goes when its folder is renamed or deleted.
  const [asked, setAsked] = useState<{ what: 'settings' | 'rename' | 'delete'; folder: string } | null>(null)
  const closeAsked = (): void => setAsked(null)
  const { loadFolderProjects } = useChat.getState()
  const createFolder = (): void => {
    if (!folderName.trim()) return
    void addFolder(folderName)
    setFolderName('')
    setFolderDialog(false)
  }

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    return q ? summaries.filter((s) => s.title.toLowerCase().includes(q)) : summaries
  }, [summaries, query])

  const pinned = filtered.filter((s) => s.pinned)
  const loose = filtered.filter((s) => !s.pinned && (!s.folder || !folders.includes(s.folder)))

  return (
    <aside className="flex w-64 shrink-0 flex-col border-r border-border bg-panel">
      <div className="flex items-center gap-1.5 p-3 pb-2">
        <Button variant="primary" className="flex-1" onClick={() => void newChat()}>
          <Plus size={15} /> New chat
        </Button>
        <IconButton label="New folder" onClick={() => setFolderDialog(true)}>
          <FolderPlus size={16} />
        </IconButton>
      </div>
      <div className="px-3 pb-2">
        <div className="relative">
          <Search size={13} className="absolute top-1/2 left-2.5 -translate-y-1/2 text-faint" />
          <Input className="h-8 pl-7.5" placeholder="Search chats" aria-label="Search chats" maxLength={SEARCH_MAX_CHARS} value={query} onChange={(e) => setQuery(e.target.value)} />
        </div>
      </div>
      <div className="min-h-0 flex-1 space-y-3 overflow-y-auto px-2 pb-3">
        {pinned.length > 0 && <Section title="Pinned" items={pinned} folders={folders} />}
        {folders.map((f) => {
          const items = filtered.filter((s) => !s.pinned && s.folder === f)
          if (query && !items.length) return null
          return (
            <FolderSection
              key={f}
              name={f}
              items={items}
              folders={folders}
              onSettings={() => void loadFolderProjects().then((ok) => ok && setAsked({ what: 'settings', folder: f }))}
              onRename={() => setAsked({ what: 'rename', folder: f })}
              onRemove={() => void loadFolderProjects().then((ok) => ok && (useChat.getState().folderProjects.has(f) ? setAsked({ what: 'delete', folder: f }) : void removeFolder(f)))}
            />
          )
        })}
        <Section title={folders.length || pinned.length ? 'Chats' : undefined} items={loose} folders={folders} />
        {filtered.length === 0 && <div className="px-3 py-6 text-center text-xs text-faint">{query ? 'No matching titles' : 'No chats yet'}</div>}
        <SearchResults query={query} />
      </div>

      <Dialog
        open={folderDialog}
        onOpenChange={setFolderDialog}
        title="New folder"
        footer={
          <>
            <Button variant="ghost" onClick={() => setFolderDialog(false)}>
              Cancel
            </Button>
            <Button
              variant="primary"
              disabled={!folderName.trim()}
              onClick={createFolder}
            >
              Create
            </Button>
          </>
        }
      >
        <div className="p-5">
          <Input autoFocus placeholder="Folder name" value={folderName} onChange={(e) => setFolderName(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && !e.nativeEvent.isComposing && createFolder()} />
        </div>
      </Dialog>
      {asked?.what === 'settings' && <ProjectDialog folder={asked.folder} onClose={closeAsked} />}
      {asked?.what === 'rename' && <RenameFolderDialog folder={asked.folder} onClose={closeAsked} />}
      {asked?.what === 'delete' && (
        <Dialog
          open
          onOpenChange={(open) => !open && closeAsked()}
          title="Delete folder?"
          description={`The project settings of "${asked.folder}" are deleted with it. Its chats are kept, with the settings they have now.`}
          footer={
            <>
              <Button variant="ghost" onClick={closeAsked}>
                Cancel
              </Button>
              <Button
                variant="danger"
                onClick={() => {
                  void removeFolder(asked.folder)
                  closeAsked()
                }}
              >
                Delete
              </Button>
            </>
          }
        />
      )}
    </aside>
  )
}

/** The export entries of a chat or a folder menu. */
export function exportItems(scope: ChatExportScope): MenuItem[] {
  const { exportChats, exportTraining } = useChat.getState()
  return [
    { label: 'Export as Markdown', icon: <FileText size={13} />, onSelect: () => void exportChats(scope, 'markdown') },
    { label: 'Export as JSON', icon: <FileJson size={13} />, onSelect: () => void exportChats(scope, 'json') },
    { label: 'Export training data…', icon: <Database size={13} />, onSelect: () => void exportTraining(scope) }
  ]
}

function Section({ title, items, folders }: { title?: string; items: ConversationSummary[]; folders: string[] }) {
  if (!items.length) return null
  return (
    <div>
      {title && <div className="px-2 pb-1 text-[11px] font-medium text-faint">{title}</div>}
      <div className="space-y-px">
        <ChatRows items={items} folders={folders} />
      </div>
    </div>
  )
}

function FolderSection({
  name,
  items,
  folders,
  onSettings,
  onRename,
  onRemove
}: {
  name: string
  items: ConversationSummary[]
  folders: string[]
  onSettings: () => void
  onRename: () => void
  onRemove: () => void
}) {
  const newChat = useChat((s) => s.newChat)
  const [open, setOpen] = useState(true)
  return (
    <Collapsible.Root open={open} onOpenChange={setOpen}>
      <div className="group flex items-center">
        <Collapsible.Trigger className="flex min-w-0 flex-1 items-center gap-1 rounded-md px-1.5 py-1 text-[12px] font-medium text-muted hover:text-text">
          <ChevronRight size={13} className={cn('shrink-0 transition-transform', open && 'rotate-90')} />
          <Folder size={13} className="shrink-0" />
          <span className="truncate">{name}</span>
          <span className="text-faint">{items.length}</span>
        </Collapsible.Trigger>
        <IconButton
          label={`New chat in ${name}`}
          className="size-auto shrink-0 rounded p-1 text-faint opacity-0 group-hover:opacity-100 focus-visible:opacity-100"
          onClick={() => {
            setOpen(true)
            void newChat(name)
          }}
        >
          <Plus size={14} />
        </IconButton>
        <DropdownMenu
          trigger={
            <button
              className="shrink-0 rounded p-1 text-faint opacity-0 group-hover:opacity-100 hover:bg-hover hover:text-text focus-visible:opacity-100 data-[state=open]:opacity-100"
              aria-label={`Folder options: ${name}`}
            >
              <Ellipsis size={14} />
            </button>
          }
          items={[
            { label: 'Project settings…', icon: <FolderCog size={13} />, onSelect: onSettings, takesFocus: true },
            { label: 'Rename', icon: <Pencil size={13} />, onSelect: onRename, takesFocus: true },
            'sep',
            ...exportItems({ type: 'folder', folder: name }).map((i) => ({ ...i, disabled: !items.length })),
            'sep',
            { label: 'Delete folder (keeps chats)', icon: <Trash2 size={13} />, onSelect: onRemove, danger: true, takesFocus: true }
          ]}
        />
      </div>
      <Collapsible.Content className="ml-3 space-y-px border-l border-border pl-1">
        <ChatRows items={items} folders={folders} />
        {items.length === 0 && <div className="px-2 py-1 text-[11px] text-faint">Empty</div>}
      </Collapsible.Content>
    </Collapsible.Root>
  )
}

/** The rows get the open chat, the replying chat and their age from here, so only the rows where one of them changed render again. */
function ChatRows({ items, folders }: { items: ConversationSummary[]; folders: string[] }) {
  const currentId = useChat((s) => s.current?.id)
  const generatingId = useChat((s) => s.generation?.conversationId)
  const projects = useChat((s) => s.folderProjects)
  // Only the rows near the visible part: thousands of saved chats took a second of work at every start, and much memory.
  const { shown, rest } = useGrowOnScroll(items.length, 40, 80, 48.5)
  return (
    <>
      {items.slice(0, shown).map((s) => (
        <ChatRow
          key={s.id}
          summary={s}
          folders={folders}
          active={currentId === s.id}
          generating={generatingId === s.id}
          hasProject={!!s.folder && !s.reOutcome && folders.includes(s.folder) && projects.has(s.folder)}
          age={relativeTime(s.updatedAt)}
        />
      ))}
      {shown < items.length && <div {...rest} />}
    </>
  )
}

const ChatRow = memo(function ChatRow({
  summary,
  folders,
  active,
  generating,
  hasProject,
  age
}: {
  summary: ConversationSummary
  folders: string[]
  active: boolean
  generating: boolean
  /** Its folder has project settings it can take. */
  hasProject: boolean
  age: string
}) {
  const { open, rename, togglePin, duplicate, remove, applyProjectSettings } = useChat.getState()
  const [renaming, setRenaming] = useState(false)
  const cancelRename = useRef(false)
  const row = useRef<HTMLButtonElement>(null)
  useFocusAfter(renaming, () => row.current)
  const [confirmDelete, setConfirmDelete] = useState(false)
  const [moving, setMoving] = useState(false)
  // The dialogs are only made once one is asked for: most rows never need them. They stay, so that closing one is animated.
  const [dialogs, setDialogs] = useState(false)
  const ask = (show: (open: boolean) => void): void => {
    setDialogs(true)
    show(true)
  }

  const items: (MenuItem | 'sep')[] = [
    { label: 'Rename', icon: <Pencil size={13} />, onSelect: () => setRenaming(true), takesFocus: true },
    {
      label: summary.pinned ? 'Unpin' : 'Pin',
      icon: summary.pinned ? <PinOff size={13} /> : <Pin size={13} />,
      onSelect: () => void togglePin(summary.id)
    },
    { label: 'Move to folder…', icon: <FolderInput size={13} />, onSelect: () => ask(setMoving), disabled: !folders.length, takesFocus: true },
    ...(hasProject ? [{ label: 'Apply project settings', icon: <FolderCheck size={13} />, onSelect: () => void applyProjectSettings(summary.id) }] : []),
    { label: 'Duplicate', icon: <Copy size={13} />, onSelect: () => void duplicate(summary.id) },
    'sep',
    ...exportItems({ type: 'chat', id: summary.id }),
    'sep',
    { label: 'Delete', icon: <Trash2 size={13} />, onSelect: () => ask(setConfirmDelete), danger: true, takesFocus: true }
  ]

  return (
    <>
      <div
        className={cn(
          'group flex cursor-default items-center gap-1 rounded-md py-1.5 pr-1 pl-2.5 transition-colors',
          active ? 'bg-hover' : 'hover:bg-hover/60'
        )}
        onClick={() => !renaming && void open(summary.id)}
        onDoubleClick={() => setRenaming(true)}
      >
        {renaming ? (
          <input
            autoFocus
            defaultValue={summary.title}
            className="h-6 min-w-0 flex-1 rounded border border-accent bg-panel-2 px-1.5 text-[13px] focus:outline-none"
            onClick={(e) => e.stopPropagation()}
            onBlur={(e) => {
              if (!cancelRename.current) void rename(summary.id, e.target.value)
              cancelRename.current = false
              setRenaming(false)
            }}
            onKeyDown={(e) => {
              if (e.key === 'Enter') e.currentTarget.blur()
              if (e.key === 'Escape') {
                // Handled here: Esc cancels the rename, it doesn't stop a reply.
                e.preventDefault()
                cancelRename.current = true
                e.currentTarget.blur()
              }
            }}
          />
        ) : (
          // The click goes on to the row, which opens the chat.
          <button ref={row} type="button" aria-current={active ? 'true' : undefined} className="min-w-0 flex-1 cursor-default rounded text-left">
            <span className={cn('block truncate text-[13px]', active ? 'text-text' : 'text-text/85')}>{summary.title}</span>
            <span className={cn('flex items-center gap-1 text-xs', active ? 'text-muted' : 'text-faint group-hover:text-muted')}>
              {generating && <span className="size-1.5 animate-pulse rounded-full bg-accent" />}
              {summary.reOutcome && (
                <span
                  className={cn(
                    'rounded px-1 font-semibold',
                    summary.reOutcome === 'solved' ? 'bg-ok/15 text-ok-text' : summary.reOutcome === 'failed' ? 'bg-danger/15 text-danger-text' : 'text-accent-text ring-1 ring-accent/40 ring-inset'
                  )}
                  title={`Reverse engineering session (${summary.reOutcome})`}
                >
                  RE
                </span>
              )}
              {age} · {summary.messageCount} {summary.messageCount === 1 ? 'msg' : 'msgs'}
            </span>
          </button>
        )}
        <div onClick={(e) => e.stopPropagation()}>
          <DropdownMenu
            trigger={
              <button
                className={cn('rounded p-1 text-faint hover:bg-panel hover:text-text', active ? 'opacity-100' : 'opacity-0 group-hover:opacity-100 focus-visible:opacity-100 data-[state=open]:opacity-100')}
                aria-label="Chat options"
              >
                <Ellipsis size={14} />
              </button>
            }
            items={items}
          />
        </div>
      </div>

      {dialogs && (
        <>
          <Dialog
            open={confirmDelete}
            onOpenChange={setConfirmDelete}
            title="Delete chat?"
            description={`"${summary.title}" will be moved to the Recycle Bin.`}
            footer={
              <>
                <Button variant="ghost" onClick={() => setConfirmDelete(false)}>
                  Cancel
                </Button>
                <Button
                  variant="danger"
                  onClick={() => {
                    setConfirmDelete(false)
                    void remove(summary.id)
                  }}
                >
                  Delete
                </Button>
              </>
            }
          />
          <MoveDialog open={moving} onOpenChange={setMoving} summary={summary} folders={folders} />
        </>
      )}
    </>
  )
})

function MoveDialog({
  open,
  onOpenChange,
  summary,
  folders
}: {
  open: boolean
  onOpenChange: (o: boolean) => void
  summary: ConversationSummary
  folders: string[]
}) {
  const moveToFolder = useChat((s) => s.moveToFolder)
  const [target, setTarget] = useState(summary.folder ?? '')
  // The chat's folder can have changed or been renamed since the dialog was last open.
  useEffect(() => {
    if (open) setTarget(summary.folder && folders.includes(summary.folder) ? summary.folder : '')
  }, [open, summary.folder, folders])
  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      title="Move to folder"
      footer={
        <>
          <Button variant="ghost" onClick={() => onOpenChange(false)}>
            Cancel
          </Button>
          <Button
            variant="primary"
            onClick={() => {
              void moveToFolder(summary.id, target || null)
              onOpenChange(false)
            }}
          >
            Move
          </Button>
        </>
      }
    >
      <div className="p-5">
        <Select autoFocus aria-label="Folder" value={target} onChange={(e) => setTarget(e.target.value)}>
          <option value="">No folder</option>
          {folders.map((f) => (
            <option key={f} value={f}>
              {f}
            </option>
          ))}
        </Select>
      </div>
    </Dialog>
  )
}
