import { AlertTriangle, ArrowDown, ArrowUp, ChevronRight, Ellipsis, FilePlus2, FolderInput, GripVertical, Pencil, Plus, ScanSearch, Trash2 } from 'lucide-react'
import { memo, useMemo, useRef, useState, type ReactNode } from 'react'
import type { NovelChapter, NovelOutline, NovelScene, OutlineOp } from '@shared/novel'
import { cn, formatNumber } from '../../lib/format'
import { scenePath } from '../../lib/novelRun'
import { liveWords, useNovel, type PatchResult } from '../../stores/novel'
import { Button, DropdownMenu, IconButton, Input, Tooltip, useFocusAfter, type MenuItem } from '../ui'
import { ConfirmDialog, NameDialog, STATUS_LABELS, StatusIcon } from './common'
import { sceneMove, sceneNudge } from './outlineMoves'

const SCENE_MIME = 'application/x-rulz-scene'
const CHAPTER_MIME = 'application/x-rulz-chapter'

type Renaming = { kind: 'scene' | 'chapter'; id: string } | null
type Deleting = { kind: 'scene' | 'chapter'; id: string; label: string; detail: string } | null

export function OutlineTree() {
  const outline = useNovel((s) => s.state?.outline)
  const orphans = useNovel((s) => s.state?.orphans ?? [])
  const blocked = useNovel((s) => !!s.state?.blocked)
  const target = useNovel((s) => s.target)
  const checkRun = useNovel((s) => s.checkRun)
  const pending = useNovel((s) => s.pending)
  const checking = useNovel((s) => !!s.gen || !!s.checkRun)
  const [renaming, setRenaming] = useState<Renaming>(null)
  const [deleting, setDeleting] = useState<Deleting>(null)
  const [adding, setAdding] = useState<{ chapterId: string | null } | null>(null)
  const [collapsed, setCollapsed] = useState<Set<string>>(new Set())
  const [dropAt, setDropAt] = useState<string | null>(null)
  const tree = useRef<HTMLDivElement>(null)
  const renamed = useRef<string | null>(null)
  if (renaming) renamed.current = renaming.id
  useFocusAfter(!!renaming, () => tree.current?.querySelector<HTMLElement>(`[data-title="${renamed.current}"]`))
  const sceneActions = useMemo<SceneActions>(() => {
    const change = (make: (outline: NovelOutline) => OutlineOp | null): void => {
      const { state, patch } = useNovel.getState()
      const op = state && make(state.outline)
      if (op) void patch([op])
    }
    const move: SceneActions['move'] = (sceneId, toChapterId, beforeSceneId) => change((o) => sceneMove(o, sceneId, toChapterId, beforeSceneId))
    return {
      startRename: (id) => setRenaming({ kind: 'scene', id }),
      rename: async (id, v, was) => {
        const r = await useNovel.getState().setScene(id, 'title', v, { was })
        if (r !== 'conflict') setRenaming(null)
        return r
      },
      endRename: () => setRenaming(null),
      dragOver: (id) => setDropAt(`s:${id}`),
      dragLeave: (id) => setDropAt((d) => (d === `s:${id}` ? null : d)),
      drop: (sceneId, toChapterId, beforeSceneId) => {
        setDropAt(null)
        move(sceneId, toChapterId, beforeSceneId)
      },
      move,
      nudge: (sceneId, dir) => change((o) => sceneNudge(o, sceneId, dir)),
      askDelete: (scene) => setDeleting({ kind: 'scene', id: scene.id, label: scene.title, detail: 'its text file' })
    }
  }, [])
  const store = useNovel.getState()
  if (!outline) return null

  const toggle = (id: string): void =>
    setCollapsed((c) => {
      const n = new Set(c)
      if (n.has(id)) n.delete(id)
      else n.add(id)
      return n
    })

  // Moves use the position in the destination after the item has left its old place.
  const moveChapterTo = (chapterId: string, beforeChapterId: string | null): void => {
    if (chapterId === beforeChapterId) return
    const rest = outline.chapters.filter((c) => c.id !== chapterId)
    const index = beforeChapterId ? rest.findIndex((c) => c.id === beforeChapterId) : rest.length
    void store.patch([{ op: 'moveChapter', chapterId, index: index < 0 ? rest.length : index }])
  }

  // A rename sends the title it started from as the expectation; on a conflict the input stays open (Use mine / Discard mine).
  const renameField = (value: string, commit: (v: string, was: string) => Promise<PatchResult>): ReactNode => (
    <RenameInput
      value={value}
      onCommit={async (v, was) => {
        const r = await commit(v, was)
        if (r !== 'conflict') setRenaming(null)
        return r
      }}
      onCancel={() => setRenaming(null)}
    />
  )

  return (
    <div className="min-h-0">
      <div className="flex items-center justify-between px-3 pt-3 pb-1">
        <h2 className="text-xs font-semibold text-faint">Outline</h2>
        <IconButton size="sm" label="Add chapter" disabled={blocked} onClick={() => setAdding({ chapterId: null })}>
          <Plus size={14} />
        </IconButton>
      </div>
      <div ref={tree} className="space-y-0.5 px-2 pb-2" role="tree" aria-label="Outline">
        {outline.chapters.length === 0 && <div className="px-2 py-3 text-xs text-faint">No chapters yet.</div>}
        {outline.chapters.map((chapter, ci) => {
          const open = !collapsed.has(chapter.id)
          const chapterItems: (MenuItem | 'sep')[] = [
            { label: 'Rename', icon: <Pencil size={13} />, takesFocus: true, onSelect: () => setRenaming({ kind: 'chapter', id: chapter.id }) },
            { label: 'Add scene', icon: <FilePlus2 size={13} />, takesFocus: true, onSelect: () => setAdding({ chapterId: chapter.id }) },
            { label: 'Check chapter', icon: <ScanSearch size={13} />, disabled: checking || !!pending, onSelect: () => void store.checkChapter(chapter.id) },
            { label: 'Move up', icon: <ArrowUp size={13} />, disabled: ci === 0, onSelect: () => void store.patch([{ op: 'moveChapter', chapterId: chapter.id, index: ci - 1 }]) },
            { label: 'Move down', icon: <ArrowDown size={13} />, disabled: ci === outline.chapters.length - 1, onSelect: () => void store.patch([{ op: 'moveChapter', chapterId: chapter.id, index: ci + 1 }]) },
            'sep',
            {
              label: 'Delete chapter…',
              icon: <Trash2 size={13} />,
              danger: true,
              takesFocus: true,
              disabled: outline.chapters.length <= 1,
              onSelect: () => setDeleting({ kind: 'chapter', id: chapter.id, label: chapter.title, detail: `${chapter.scenes.length} ${chapter.scenes.length === 1 ? 'scene' : 'scenes'}` })
            }
          ]
          return (
            <div key={chapter.id} role="treeitem" aria-expanded={open}>
              <div
                draggable={!blocked && renaming?.id !== chapter.id}
                onDragStart={(e) => {
                  e.dataTransfer.setData(CHAPTER_MIME, chapter.id)
                  e.dataTransfer.effectAllowed = 'move'
                }}
                onDragOver={(e) => {
                  if (e.dataTransfer.types.includes(CHAPTER_MIME) || e.dataTransfer.types.includes(SCENE_MIME)) {
                    e.preventDefault()
                    setDropAt(`c:${chapter.id}`)
                  }
                }}
                onDragLeave={() => setDropAt((d) => (d === `c:${chapter.id}` ? null : d))}
                onDrop={(e) => {
                  e.preventDefault()
                  setDropAt(null)
                  const sid = e.dataTransfer.getData(SCENE_MIME)
                  const cid = e.dataTransfer.getData(CHAPTER_MIME)
                  if (sid) sceneActions.move(sid, chapter.id, null)
                  else if (cid) moveChapterTo(cid, chapter.id)
                }}
                className={cn('group flex items-center rounded-md', dropAt === `c:${chapter.id}` && 'bg-accent-soft ring-1 ring-accent/50')}
              >
                {renaming?.kind === 'chapter' && renaming.id === chapter.id ? (
                  <div className="flex min-w-0 flex-1 items-center gap-1 px-1.5 py-1">
                    <ChevronRight size={13} className={cn('shrink-0 text-faint', open && 'rotate-90')} />
                    {renameField(chapter.title, (v, was) => store.setChapter(chapter.id, 'title', v, { was }))}
                  </div>
                ) : (
                  <button
                    data-title={chapter.id}
                    className="flex min-w-0 flex-1 items-center gap-1 rounded-md px-1.5 py-1.5 text-left text-[13px] font-medium hover:bg-hover"
                    onClick={() => toggle(chapter.id)}
                    aria-label={`${open ? 'Collapse' : 'Expand'} ${chapter.title}`}
                  >
                    <ChevronRight size={13} className={cn('shrink-0 text-faint transition-transform', open && 'rotate-90')} />
                    <span className="truncate">{chapter.title}</span>
                    {chapter.act && <span className="shrink-0 text-[11px] font-normal text-faint">{chapter.act}</span>}
                  </button>
                )}
                {checkRun?.chapterId === chapter.id && (
                  <span className="flex shrink-0 items-center gap-1 pr-1 text-[11px] text-muted" role="status">
                    Checking {checkRun.index + 1} of {checkRun.sceneIds.length}
                    <button className="rounded px-1 text-[11px] text-link hover:bg-hover" onClick={() => store.stop()}>
                      Stop
                    </button>
                  </span>
                )}
                <ChapterWords chapter={chapter} />
                <DropdownMenu
                  trigger={
                    <button className="rounded p-1 text-faint opacity-0 group-hover:opacity-100 hover:bg-hover hover:text-text focus-visible:opacity-100 data-[state=open]:opacity-100" aria-label={`Options for ${chapter.title}`} disabled={blocked}>
                      <Ellipsis size={14} />
                    </button>
                  }
                  items={chapterItems}
                />
              </div>
              {open && (
                <div role="group" className="ml-3 space-y-px border-l border-border pl-1">
                  {chapter.scenes.map((scene, si) => (
                    <SceneRow
                      key={scene.id}
                      scene={scene}
                      chapterId={chapter.id}
                      chapters={outline.chapters}
                      first={ci === 0 && si === 0}
                      last={ci === outline.chapters.length - 1 && si === chapter.scenes.length - 1}
                      only={chapter.scenes.length <= 1}
                      selected={target?.kind === 'scene' && target.id === scene.id}
                      renaming={renaming?.kind === 'scene' && renaming.id === scene.id}
                      dropHere={dropAt === `s:${scene.id}`}
                      blocked={blocked}
                      actions={sceneActions}
                    />
                  ))}
                  <button className="flex w-full items-center gap-1.5 rounded-md px-2 py-1 text-left text-xs text-faint hover:bg-hover hover:text-text disabled:opacity-40" disabled={blocked} onClick={() => setAdding({ chapterId: chapter.id })}>
                    <Plus size={12} /> Add scene
                  </button>
                </div>
              )}
            </div>
          )
        })}
        {orphans.length > 0 && (
          <div className="mt-3 border-t border-border pt-2">
            <div className="px-1.5 pb-1 text-xs font-semibold text-faint">Not in outline</div>
            {orphans.map((file) => (
              <div key={file} className="flex items-center gap-1 rounded-md px-1.5 py-1 text-[13px]">
                <span className="min-w-0 flex-1 truncate font-mono text-xs text-muted" title={file}>
                  {file.replace(/^manuscript\//, '')}
                </span>
                <DropdownMenu
                  trigger={
                    <Button size="sm" variant="ghost" disabled={blocked || outline.chapters.length === 0}>
                      Add to outline
                    </Button>
                  }
                  items={outline.chapters.map((c) => ({ label: `Add to ${c.title}`, onSelect: () => void store.adoptFile(file.replace(/^manuscript\//, ''), c.id) }))}
                />
              </div>
            ))}
          </div>
        )}
      </div>
      <NameDialog
        open={!!adding}
        onOpenChange={(o) => !o && setAdding(null)}
        title={adding?.chapterId ? 'Add scene' : 'Add chapter'}
        label="Title"
        confirm="Add"
        onSubmit={(title) => {
          if (adding?.chapterId) void store.addScene(adding.chapterId, title)
          else void store.addChapter(title)
        }}
      />
      <ConfirmDialog
        open={!!deleting}
        onOpenChange={(o) => !o && setDeleting(null)}
        title={deleting?.kind === 'chapter' ? 'Delete this chapter?' : 'Delete this scene?'}
        body={
          <>
            <p>
              <strong>{deleting?.label}</strong> ({deleting?.detail}) moves to the project trash. You can bring it back from Trash in the project menu.
            </p>
          </>
        }
        confirm="Delete"
        onConfirm={() => {
          if (!deleting) return
          if (deleting.kind === 'scene') void store.deleteScene(deleting.id)
          else void store.deleteChapter(deleting.id)
        }}
      />
    </div>
  )
}

function ChapterWords({ chapter }: { chapter: NovelChapter }) {
  const words = useNovel((s) => chapter.scenes.reduce((n, sc) => n + liveWords(s, scenePath(sc)), 0))
  return <span className="shrink-0 pr-1 text-[11px] text-faint tabular-nums">{formatNumber(words)}</span>
}

function RenameInput({ value, onCommit, onCancel }: { value: string; onCommit: (v: string, was: string) => Promise<PatchResult>; onCancel: () => void }) {
  const [v, setV] = useState(value)
  const [conflict, setConflict] = useState(false)
  // The title the field started from; the expectation of the commit.
  const began = useRef(value)
  const busy = useRef(false)
  const send = (text: string): void => {
    if (busy.current) return
    busy.current = true
    void onCommit(text, began.current).then((r) => {
      busy.current = false
      if (r === 'conflict') setConflict(true)
    })
  }
  const submit = (): void => {
    if (conflict) return
    if (v.trim() && v.trim() !== began.current) send(v.trim())
    else onCancel()
  }
  return (
    <>
      <Input
        autoFocus
        className="h-7 min-w-0 flex-1"
        aria-label="New title"
        value={v}
        onClick={(e) => e.stopPropagation()}
        onChange={(e) => setV(e.target.value)}
        onBlur={submit}
        onKeyDown={(e) => {
          e.stopPropagation()
          if (e.key === 'Enter') submit()
          else if (e.key === 'Escape') onCancel()
        }}
      />
      {conflict && (
        <span role="alert" className="flex shrink-0 items-center gap-1 text-[11px] text-warn-text">
          Changed on another screen
          <button
            className="rounded px-1 text-link hover:bg-hover"
            onClick={() => {
              // Based on the title shown now (the project was reloaded).
              began.current = value
              setConflict(false)
              send(v.trim())
            }}
          >
            Use mine
          </button>
          <button className="rounded px-1 text-link hover:bg-hover" onClick={onCancel}>
            Discard mine
          </button>
        </span>
      )}
    </>
  )
}

/** What a row can do. One object for the life of the tree, so it must read the outline when it runs. */
interface SceneActions {
  startRename: (sceneId: string) => void
  rename: (sceneId: string, v: string, was: string) => Promise<PatchResult>
  endRename: () => void
  dragOver: (sceneId: string) => void
  dragLeave: (sceneId: string) => void
  drop: (sceneId: string, toChapterId: string, beforeSceneId: string) => void
  move: (sceneId: string, toChapterId: string, beforeSceneId: string | null) => void
  nudge: (sceneId: string, dir: -1 | 1) => void
  askDelete: (scene: NovelScene) => void
}

// Memoised: a long outline has hundreds of rows, each with a menu, and a selection or a drag changes two of them.
const SceneRow = memo(function SceneRow({
  scene,
  chapterId,
  chapters,
  first,
  last,
  only,
  selected,
  renaming,
  dropHere,
  blocked,
  actions
}: {
  scene: NovelScene
  chapterId: string
  chapters: NovelChapter[]
  /** The first scene of the book, the last one, and the only one of its chapter. */
  first: boolean
  last: boolean
  only: boolean
  selected: boolean
  renaming: boolean
  dropHere: boolean
  blocked: boolean
  actions: SceneActions
}) {
  const path = scenePath(scene)
  const words = useNovel((s) => liveWords(s, path))
  const missing = useNovel((s) => s.state?.missing.includes(path) ?? false)
  const dirty = useNovel((s) => !!s.buffers[path]?.dirty)
  const menu: (MenuItem | 'sep')[] = [
    { label: 'Rename', icon: <Pencil size={13} />, takesFocus: true, onSelect: () => actions.startRename(scene.id) },
    { label: 'Move up', icon: <ArrowUp size={13} />, disabled: first, onSelect: () => actions.nudge(scene.id, -1) },
    { label: 'Move down', icon: <ArrowDown size={13} />, disabled: last, onSelect: () => actions.nudge(scene.id, 1) },
    ...(chapters.length > 1
      ? [
          'sep' as const,
          ...chapters
            .filter((c) => c.id !== chapterId)
            .map((c) => ({ label: `Move to ${c.title}`, icon: <FolderInput size={13} />, onSelect: () => actions.move(scene.id, c.id, null) }))
        ]
      : []),
    'sep' as const,
    { label: 'Delete scene…', icon: <Trash2 size={13} />, danger: true, takesFocus: true, disabled: only, onSelect: () => actions.askDelete(scene) }
  ]
  return (
    <div
      role="treeitem"
      aria-selected={selected}
      draggable={!blocked && !renaming}
      onDragStart={(e) => {
        e.dataTransfer.setData(SCENE_MIME, scene.id)
        e.dataTransfer.effectAllowed = 'move'
      }}
      onDragOver={(e) => {
        if (e.dataTransfer.types.includes(SCENE_MIME)) {
          e.preventDefault()
          e.stopPropagation()
          actions.dragOver(scene.id)
        }
      }}
      onDragLeave={() => actions.dragLeave(scene.id)}
      onDrop={(e) => {
        const sid = e.dataTransfer.getData(SCENE_MIME)
        if (sid) {
          e.preventDefault()
          e.stopPropagation()
          actions.drop(sid, chapterId, scene.id)
        }
      }}
      className={cn('group flex items-center rounded-md', selected ? 'bg-hover text-text' : 'text-body hover:bg-hover', dropHere && 'ring-1 ring-accent/60')}
    >
      <GripVertical size={12} className="shrink-0 cursor-grab text-faint opacity-0 group-hover:opacity-60" aria-hidden />
      {renaming ? (
        <div className="flex min-w-0 flex-1 items-center gap-1.5 py-1 pr-1">
          <StatusIcon status={scene.status} className="shrink-0" />
          <RenameInput value={scene.title} onCommit={(v, was) => actions.rename(scene.id, v, was)} onCancel={actions.endRename} />
        </div>
      ) : (
        <button data-title={scene.id} className="flex min-w-0 flex-1 items-center gap-1.5 py-1.5 pr-1 text-left text-[13px]" onClick={() => void useNovel.getState().selectScene(scene.id)}>
          <Tooltip content={STATUS_LABELS[scene.status]}>
            <span className="shrink-0" aria-label={`Status: ${STATUS_LABELS[scene.status]}`}>
              <StatusIcon status={scene.status} />
            </span>
          </Tooltip>
          <span className="min-w-0 flex-1 truncate">{scene.title}</span>
          {missing && (
            <span className="flex shrink-0 items-center gap-1 text-[11px] text-danger-text">
              <AlertTriangle size={12} /> File missing
            </span>
          )}
          {dirty && <span className={cn('shrink-0 text-[11px]', selected ? 'text-muted' : 'text-faint group-hover:text-muted')}>edited</span>}
        </button>
      )}
      <span className={cn('shrink-0 pr-1 text-[11px] tabular-nums', selected ? 'text-muted' : 'text-faint group-hover:text-muted')}>{formatNumber(words)}</span>
      <DropdownMenu
        trigger={
          <button className="rounded p-1 text-faint opacity-0 group-hover:opacity-100 hover:bg-hover hover:text-text focus-visible:opacity-100 data-[state=open]:opacity-100" aria-label={`Options for ${scene.title}`} disabled={blocked}>
            <Ellipsis size={14} />
          </button>
        }
        items={menu}
      />
    </div>
  )
})
