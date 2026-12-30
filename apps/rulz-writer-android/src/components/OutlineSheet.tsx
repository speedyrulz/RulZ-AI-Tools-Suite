import { ArrowDown, ArrowUp, ChevronRight, Ellipsis, FolderInput, ListPlus, Plus, Search, Share2, Smartphone, Sparkles, Square, Trash2, Undo2, Volume2, X } from 'lucide-react'
import { memo, useCallback, useDeferredValue, useEffect, useMemo, useRef, useState } from 'react'
import { toast } from 'sonner'
import type { NovelChapter, NovelScene, SceneStatus } from '@shared/novel'
import { findChapter, findScene } from '@shared/novelOutline'
import { chapterOfKey, skippedLine } from '../lib/chapterListen'
import { scenePath, SCENE_STATUSES, addChapterOps, addSceneOps, chapterEdit, moveChapterOps, moveProblem, moveSceneOps, renameChapterEdit, renameSceneEdit, sceneEdit, setBeatsEdit, setStatusOps, statusLabel, type OutlineEdit } from '../lib/outlineOps'
import { cn, formatNumber, counted } from '../lib/format'
import { filterOutline, type FilteredChapter } from '../lib/outlineFilter'
import { stopReading, useSpeech } from '../lib/speech'
import { needsComputerLine } from '../lib/waiting'
import { startPlanChapters, startPlanScenes, startSummarizeChapter, startSummarizeScene } from '../stores/actions'
import { listenToChapter, useChapterListen } from '../stores/chapterListen'
import { useHasUnsent } from '../stores/draftSync'
import { useManuscriptExport } from '../stores/manuscriptExport'
import { useProject } from '../stores/project'
import { useUi } from '../stores/ui'
import { EditSheet } from './EditSheet'
import { ExportSheet } from './ExportSheet'
import { MoveSceneSheet } from './MoveSceneSheet'
import { WhyOff } from './NeedsComputer'
import { Badge, Button, Field, IconButton, Input, Select, Sheet, Textarea } from './ui'

type Menu = { kind: 'scene'; id: string } | { kind: 'chapter'; id: string } | { kind: 'project' } | null
// `before` is the value shown when editing began: it goes with the edit as the compare-and-set `expect`, and
// `conflict` is set when the computer says the field changed on another screen (Use mine / Discard mine).
// `key` tells one opening of the sheet from the next, also for the same field.
type FieldAsk = { kind: 'rename-scene' | 'rename-chapter' | 'beats'; key: number; id: string; value: string; before: string; conflict?: boolean }
type Ask =
  | FieldAsk
  | { kind: 'new-chapter'; value: string }
  | { kind: 'new-scene'; chapterId: string; value: string }
  | { kind: 'plan-chapters'; count: number; note: string }
  | { kind: 'plan-scenes'; chapterId: string; count: number; note: string }
  | { kind: 'delete-scene'; id: string }
  | { kind: 'delete-chapter'; id: string }
  | null

const FILTERED = 'Clear the filter to move up or down.'

let asked = 0

/**
 * What the sheet shows once the computer answered the edit sent from `sent` (`saved`: the value it was given). The sheet
 * can be typed in, closed and opened for something else while the answer is awaited: newer text stays, and goes with the
 * next Done; another sheet is left alone.
 */
export function afterEdit(now: Ask, sent: FieldAsk, saved: string, result: 'ok' | 'conflict' | 'error'): Ask {
  if (!now || !('key' in now) || now.key !== sent.key || result === 'error') return now
  if (result === 'conflict') return { ...now, conflict: true }
  return now.value === sent.value ? null : { ...now, before: saved, conflict: false }
}

/**
 * What the sheet shows after a request with typed text (a new title, a note for the AI) did not go through: the text
 * again, so it need not be typed twice. Only where it was typed: in the same project, with the outline still open, no
 * other sheet opened meanwhile, and its chapter still there.
 */
export function askAgain(now: Ask, sent: NonNullable<Ask>, here: { sameProject: boolean; outlineOpen: boolean; hasChapter: (id: string) => boolean }): Ask {
  if (now || !here.sameProject || !here.outlineOpen) return now
  return 'chapterId' in sent && !here.hasChapter(sent.chapterId) ? now : sent
}

/** A mark on a scene whose text is on this phone and not on the computer yet. */
function UnsentMark({ folder, path }: { folder: string; path: string }) {
  const unsent = useHasUnsent(folder, path)
  if (!unsent) return null
  return (
    <span className="shrink-0 text-warn" title="Text not on your computer yet">
      <Smartphone size={14} aria-hidden />
      <span className="sr-only">Text not on your computer yet</span>
    </span>
  )
}

const statusTone = (s: SceneStatus): 'neutral' | 'warn' | 'ok' | 'accent' => (s === 'revised' ? 'ok' : s === 'draft' ? 'accent' : s === 'beats' ? 'warn' : 'neutral')

/**
 * The rows of the outline. Apart from the sheet, which holds what is typed in the fields over it: a book has a thousand
 * rows, and they are not drawn again for every key.
 */
const ChapterList = memo(function ChapterList({
  chapters,
  words,
  folder,
  sceneId,
  fromCopy,
  listening,
  skippedIn,
  skipped,
  onPick,
  onMenu,
  onAsk
}: {
  chapters: FilteredChapter[]
  words: Record<string, number>
  folder: string
  sceneId: string | null
  fromCopy: boolean
  /** The chapter that is being read aloud. */
  listening: string | null
  /** The chapter listened to last, and the names of its scenes that were skipped. */
  skippedIn: string | null
  skipped: string[]
  onPick: (id: string) => void
  onMenu: (menu: Menu) => void
  onAsk: (ask: Ask) => void
}) {
  return chapters.map(({ chapter, number, scenes }) => (
    <section key={chapter.id} className="rounded-2xl border border-border bg-panel p-1.5">
      <div className="flex items-center">
        <button className="min-w-0 flex-1 rounded-xl px-3 py-2.5 text-left active:bg-hover disabled:pointer-events-none" disabled={fromCopy} onClick={() => onMenu({ kind: 'chapter', id: chapter.id })}>
          <div className="truncate text-[16px] font-medium">
            {number}. {chapter.title}
          </div>
          {(chapter.act || chapter.summary) && <div className="truncate text-[12.5px] text-faint">{[chapter.act, chapter.summary].filter(Boolean).join(' · ')}</div>}
        </button>
        {/* Reading only, so also for a project opened from the phone's copy. */}
        <IconButton
          label={listening === chapter.id ? `Stop listening to ${chapter.title}` : `Listen to ${chapter.title}`}
          className={cn(listening === chapter.id && 'bg-accent-soft text-accent-text')}
          onClick={() => (listening === chapter.id ? stopReading() : void listenToChapter(chapter.id))}
        >
          {listening === chapter.id ? <Square size={16} fill="currentColor" /> : <Volume2 size={18} />}
        </IconButton>
        <IconButton label={`Options for ${chapter.title}`} disabled={fromCopy} onClick={() => onMenu({ kind: 'chapter', id: chapter.id })}>
          <Ellipsis size={18} />
        </IconButton>
      </div>
      {skippedIn === chapter.id && skipped.length > 0 && <p className="px-3 pb-1.5 text-[12.5px] break-words text-warn">{skippedLine(skipped)}</p>}
      {scenes.map((scene) => (
        <div key={scene.id} className={cn('flex items-center rounded-xl', scene.id === sceneId && 'bg-accent-soft')}>
          <button aria-current={scene.id === sceneId ? 'true' : undefined} className="flex min-w-0 flex-1 items-center gap-2 px-3 py-2.5 text-left active:bg-hover" onClick={() => onPick(scene.id)}>
            <ChevronRight size={15} className="shrink-0 text-faint" />
            <span className="min-w-0 flex-1 truncate text-[15px]">{scene.title}</span>
            <UnsentMark folder={folder} path={scenePath(scene)} />
            <span className={cn('shrink-0 text-[12px]', scene.id === sceneId ? 'text-muted' : 'text-faint')}>{formatNumber(words[scenePath(scene)] ?? 0)} w</span>
            <Badge tone={statusTone(scene.status)}>{statusLabel(scene.status)}</Badge>
          </button>
          <IconButton label={`Options for ${scene.title}`} disabled={fromCopy} onClick={() => onMenu({ kind: 'scene', id: scene.id })}>
            <Ellipsis size={18} />
          </IconButton>
        </div>
      ))}
      <div className="px-1 pt-0.5 pb-1">
        <Button size="sm" variant="ghost" disabled={fromCopy} onClick={() => onAsk({ kind: 'new-scene', chapterId: chapter.id, value: '' })}>
          <ListPlus size={15} /> Add a scene
        </Button>
      </div>
    </section>
  ))
})

/**
 * Puts the current scene in the middle of the sheet. A ref of the sheet's content, so it runs once each time the sheet
 * appears and never moves the list under the finger later.
 */
function showCurrent(content: HTMLDivElement | null): void {
  const row = content?.querySelector<HTMLElement>('[aria-current="true"]')
  const box = content?.parentElement
  if (!row || !box) return
  box.scrollTop += row.getBoundingClientRect().top - box.getBoundingClientRect().top - (box.clientHeight - row.offsetHeight) / 2
}

/** The chapters and scenes of the open project: pick a scene to write, and change the outline. */
export function OutlineSheet() {
  const open = useUi((s) => s.outlineOpen)
  const setOpen = useUi((s) => s.setOutlineOpen)
  const sceneId = useUi((s) => s.sceneId)
  const setScene = useUi((s) => s.setScene)
  const state = useProject((s) => s.state)
  const patch = useProject((s) => s.patchOutline)
  const patchChecked = useProject((s) => s.patchOutlineChecked)
  // The project comes from the phone's copy: scenes can be chosen and written, but the outline is changed by the computer.
  const fromCopy = useProject((s) => s.fromCopy)
  const [menu, setMenu] = useState<Menu>(null)
  const [ask, setAsk] = useState<Ask>(null)
  const [trashOpen, setTrashOpen] = useState(false)
  /** The scene being moved to another chapter. */
  const [moving, setMoving] = useState<string | null>(null)
  const [query, setQuery] = useState('')
  const [status, setStatus] = useState<SceneStatus | ''>('')
  const listening = useSpeech((s) => (s.reading ? chapterOfKey(s.key) : null))
  const skippedIn = useChapterListen((s) => s.chapterId)
  const skipped = useChapterListen((s) => s.skipped)
  // The field answers at once; a long list follows.
  const wanted = useDeferredValue(query)
  const list = useMemo(() => (state ? filterOutline(state.outline, wanted, status) : null), [state, wanted, status])
  const filtering = query.trim() !== '' || status !== ''
  const content = useRef<HTMLDivElement | null>(null)
  const attach = useCallback((node: HTMLDivElement | null) => {
    content.current = node
    showCurrent(node)
  }, [])
  /** A changed filter starts its list at the top. */
  const toTop = (): void => {
    const box = content.current?.parentElement
    if (box) box.scrollTop = 0
  }
  // The filter does not outlive the sheet, or the project.
  const folder = state?.folder
  useEffect(() => {
    setQuery('')
    setStatus('')
  }, [open, folder])
  // One edit at a time: a second tap or Enter while the first is in flight would send the same change again.
  const sending = useRef(false)
  const pick = useCallback(
    (id: string): void => {
      setScene(id)
      setOpen(false)
    },
    [setScene, setOpen]
  )
  if (!state || !list) return null
  const { outline } = state

  const run = async (ops: OutlineEdit['ops'] | null): Promise<boolean> => (ops ? patch(ops) : false)
  const sceneOf = (id: string): NovelScene | undefined => outline.chapters.flatMap((c) => c.scenes).find((s) => s.id === id)
  const chapterOf = (id: string): NovelChapter | undefined => outline.chapters.find((c) => c.id === id)

  /** Sends a field edit with its expectation. A conflict keeps the sheet open with the author's text. */
  const sendEdit = async (a: FieldAsk, edit: OutlineEdit): Promise<void> => {
    const [op] = edit.ops
    if (!op) return setAsk(null)
    const result = await patchChecked(edit.ops, edit.expect)
    // (The value sent can differ from the one typed: an empty title gets a placeholder.)
    setAsk((now) => afterEdit(now, a, 'value' in op ? String(op.value) : a.value, result))
  }

  const editOf = (a: FieldAsk): OutlineEdit =>
    a.kind === 'rename-scene' ? renameSceneEdit(a.id, a.value, a.before) : a.kind === 'rename-chapter' ? renameChapterEdit(a.id, a.value, a.before) : setBeatsEdit(a.id, a.value, a.before)

  /** Use mine: the same change, expected to start from what is on the computer now. */
  const useMine = async (): Promise<void> => {
    const a = ask
    if (sending.current || !a || (a.kind !== 'rename-scene' && a.kind !== 'rename-chapter' && a.kind !== 'beats')) return
    const latest = useProject.getState().state!.outline
    let edit: OutlineEdit | null = null
    if (a.kind === 'rename-chapter') {
      const now = findChapter(latest, a.id)
      edit = now ? chapterEdit(a.id, { title: a.before }, { title: a.value }, { title: now.chapter.title }) : null
    } else {
      const now = findScene(latest, a.id)
      const field = a.kind === 'beats' ? 'beats' : 'title'
      edit = now ? sceneEdit(a.id, { [field]: a.before }, { [field]: a.value }, { [field]: now.scene[field] }) : null
    }
    if (!edit) {
      toast.error('This is no longer in the outline.')
      return setAsk(null)
    }
    sending.current = true
    try {
      await sendEdit(a, edit)
    } finally {
      sending.current = false
    }
  }

  const submit = async (): Promise<void> => {
    if (!ask || sending.current) return
    sending.current = true
    try {
      await submitAsk(ask)
    } finally {
      sending.current = false
    }
  }

  const submitAsk = async (a: NonNullable<Ask>): Promise<void> => {
    if ('key' in a) return sendEdit(a, editOf(a))
    setAsk(null)
    const giveBack = (): void => {
      const now = useProject.getState().state
      const here = { sameProject: now?.folder === state.folder, outlineOpen: useUi.getState().outlineOpen, hasChapter: (id: string) => !!now && !!findChapter(now.outline, id) }
      setAsk((shown) => askAgain(shown, a, here))
    }
    if (a.kind === 'new-chapter') {
      const made = addChapterOps(a.value)
      if (await patch(made.ops)) pick(made.sceneId)
      else giveBack()
    } else if (a.kind === 'new-scene') {
      const made = addSceneOps(a.chapterId, a.value)
      if (await patch(made.ops)) pick(made.sceneId)
      else giveBack()
    } else if (a.kind === 'plan-chapters') {
      if (!(await startPlanChapters(a.count, a.note))) giveBack()
    } else if (a.kind === 'plan-scenes') {
      if (!(await startPlanScenes(a.chapterId, a.count, a.note))) giveBack()
    } else if (a.kind === 'delete-scene') {
      if (await useProject.getState().deleteScene(a.id)) toast.success('Moved to the trash.')
    } else if (a.kind === 'delete-chapter') {
      if (await useProject.getState().deleteChapter(a.id)) toast.success('Moved to the trash.')
    }
  }

  const menuScene = menu?.kind === 'scene' ? sceneOf(menu.id) : undefined
  const menuChapter = menu?.kind === 'chapter' ? chapterOf(menu.id) : undefined

  return (
    <>
      <Sheet
        full
        open={open}
        onOpenChange={setOpen}
        title="Chapters and scenes"
        description={state.project.title}
      >
        <div ref={attach} className="space-y-3 px-3 pb-6">
          {outline.chapters.length > 0 && (
            // Stays at the top: the sheet opens further down, at the current scene.
            <div className="sticky top-0 z-10 -mx-3 bg-panel px-3 pb-2">
              <div className="flex gap-2">
                <div className="relative min-w-0 flex-1">
                  <Search size={16} className="pointer-events-none absolute top-3.5 left-3 text-faint" aria-hidden />
                  <Input aria-label="Find a scene" placeholder="Find a scene" enterKeyHint="search" className="pr-10 pl-9" value={query} onChange={(e) => (setQuery(e.target.value), toTop())} />
                  {query && (
                    <IconButton label="Clear the text" className="absolute top-0 right-0" onClick={() => (setQuery(''), toTop())}>
                      <X size={16} />
                    </IconButton>
                  )}
                </div>
                <div className="w-32 shrink-0">
                  <Select aria-label="Status" value={status} onChange={(e) => (setStatus(e.target.value as SceneStatus | ''), toTop())}>
                    <option value="">All scenes</option>
                    {SCENE_STATUSES.map((s) => (
                      <option key={s.value} value={s.value}>
                        {s.label}
                      </option>
                    ))}
                  </Select>
                </div>
              </div>
              {filtering && (
                <p className="px-1 pt-1.5 text-[12.5px] text-faint" role="status">
                  {formatNumber(list.shown)} of {counted(list.total, 'scene')}
                </p>
              )}
            </div>
          )}
          <div className="grid grid-cols-2 gap-2 px-1">
            <Button size="sm" disabled={fromCopy} onClick={() => setAsk({ kind: 'new-chapter', value: '' })}>
              <Plus size={15} /> Chapter
            </Button>
            <Button size="sm" disabled={fromCopy} onClick={() => setAsk({ kind: 'plan-chapters', count: 5, note: '' })}>
              <Sparkles size={15} /> Plan chapters
            </Button>
            <Button size="sm" variant="ghost" disabled={fromCopy} onClick={() => setTrashOpen(true)}>
              <Trash2 size={15} /> Trash
            </Button>
            {/* Reading only, so also for a project opened from the phone's copy. */}
            <Button size="sm" variant="ghost" disabled={!outline.chapters.length} onClick={() => useManuscriptExport.getState().openSheet()}>
              <Share2 size={15} /> Export
            </Button>
          </div>
          {fromCopy && <WhyOff className="px-2">{needsComputerLine('outline')}</WhyOff>}
          {state.blocked && <p className="rounded-lg border border-danger-border bg-danger-bg p-3 text-[14px] text-danger-text">The computer couldn’t read this project’s files ({state.blocked}). It is read-only until that is fixed there.</p>}
          {outline.chapters.length === 0 && <p className="px-2 py-8 text-center text-[14px] text-faint">No chapters yet. Add one, or plan them with the AI.</p>}
          {filtering && list.chapters.length === 0 && outline.chapters.length > 0 && <p className="px-2 py-8 text-center text-[14px] text-faint">No scene matches. Try other words or another status.</p>}
          <ChapterList chapters={list.chapters} words={state.words} folder={state.folder} sceneId={sceneId} fromCopy={fromCopy} listening={listening} skippedIn={skippedIn} skipped={skipped} onPick={pick} onMenu={setMenu} onAsk={setAsk} />
          {state.missing.length > 0 && <p className="px-2 text-[12.5px] text-warn">Missing on the computer: {state.missing.join(', ')}.</p>}
          {state.orphans.length > 0 && <p className="px-2 text-[12.5px] text-faint">Not in the outline: {state.orphans.join(', ')}. Add them on the computer.</p>}
        </div>
      </Sheet>

      <Sheet open={!!menuScene} onOpenChange={(o) => !o && setMenu(null)} title={menuScene?.title ?? ''} description="Scene">
        {menuScene && menu?.kind === 'scene' && (
          <div className="space-y-4 px-4 pb-5">
            <Field label="Status">
              <Select value={menuScene.status} onChange={(e) => void run(setStatusOps(menuScene.id, e.target.value as SceneStatus))}>
                {SCENE_STATUSES.map((s) => (
                  <option key={s.value} value={s.value}>
                    {s.label}
                  </option>
                ))}
              </Select>
            </Field>
            {menuScene.summary && <p className="text-[13.5px] text-muted">{menuScene.summary}</p>}
            <div className="grid grid-cols-2 gap-2">
              <Button onClick={() => (setMenu(null), setAsk({ kind: 'rename-scene', key: ++asked, id: menuScene.id, value: menuScene.title, before: menuScene.title }))}>Rename</Button>
              <Button onClick={() => (setMenu(null), setAsk({ kind: 'beats', key: ++asked, id: menuScene.id, value: menuScene.beats, before: menuScene.beats }))}>Edit beats</Button>
              <Button disabled={filtering || !moveSceneOps(outline, menuScene.id, -1)} onClick={() => void run(moveSceneOps(outline, menuScene.id, -1))}>
                <ArrowUp size={16} /> Move up
              </Button>
              <Button disabled={filtering || !moveSceneOps(outline, menuScene.id, 1)} onClick={() => void run(moveSceneOps(outline, menuScene.id, 1))}>
                <ArrowDown size={16} /> Move down
              </Button>
              <Button className="col-span-2" disabled={!!moveProblem(outline, menuScene.id)} onClick={() => (setMenu(null), setMoving(menuScene.id))}>
                <FolderInput size={16} /> Move to chapter
              </Button>
              {moveProblem(outline, menuScene.id) && <p className="col-span-2 text-[12.5px] text-faint">{moveProblem(outline, menuScene.id)}</p>}
              {filtering && <p className="col-span-2 text-[12.5px] text-faint">{FILTERED}</p>}
              <Button onClick={() => (setMenu(null), void startSummarizeScene(menuScene.id))}>
                <Sparkles size={16} /> Summarize
              </Button>
              <Button variant="danger" onClick={() => (setMenu(null), setAsk({ kind: 'delete-scene', id: menuScene.id }))}>
                <Trash2 size={16} /> Delete
              </Button>
            </div>
          </div>
        )}
      </Sheet>

      <Sheet open={!!menuChapter} onOpenChange={(o) => !o && setMenu(null)} title={menuChapter?.title ?? ''} description="Chapter">
        {menuChapter && (
          <div className="space-y-4 px-4 pb-5">
            {menuChapter.summary && <p className="text-[13.5px] text-muted">{menuChapter.summary}</p>}
            <div className="grid grid-cols-2 gap-2">
              <Button onClick={() => (setMenu(null), setAsk({ kind: 'rename-chapter', key: ++asked, id: menuChapter.id, value: menuChapter.title, before: menuChapter.title }))}>Rename</Button>
              <Button onClick={() => (setMenu(null), setAsk({ kind: 'new-scene', chapterId: menuChapter.id, value: '' }))}>
                <Plus size={16} /> Add a scene
              </Button>
              <Button disabled={filtering || !moveChapterOps(outline, menuChapter.id, -1)} onClick={() => void run(moveChapterOps(outline, menuChapter.id, -1))}>
                <ArrowUp size={16} /> Move up
              </Button>
              <Button disabled={filtering || !moveChapterOps(outline, menuChapter.id, 1)} onClick={() => void run(moveChapterOps(outline, menuChapter.id, 1))}>
                <ArrowDown size={16} /> Move down
              </Button>
              {filtering && <p className="col-span-2 text-[12.5px] text-faint">{FILTERED}</p>}
              <Button onClick={() => (setMenu(null), void startSummarizeChapter(menuChapter.id))}>
                <Sparkles size={16} /> Summarize
              </Button>
              <Button onClick={() => (setMenu(null), setAsk({ kind: 'plan-scenes', chapterId: menuChapter.id, count: 4, note: '' }))}>
                <Sparkles size={16} /> Plan scenes
              </Button>
              <Button variant="danger" className="col-span-2" onClick={() => (setMenu(null), setAsk({ kind: 'delete-chapter', id: menuChapter.id }))}>
                <Trash2 size={16} /> Delete chapter
              </Button>
            </div>
          </div>
        )}
      </Sheet>

      <MoveSceneSheet sceneId={moving} onClose={() => setMoving(null)} />
      <AskSheet ask={ask} setAsk={setAsk} onSubmit={() => void submit()} onUseMine={() => void useMine()} sceneTitle={(id) => sceneOf(id)?.title ?? 'this scene'} chapterTitle={(id) => chapterOf(id)?.title ?? 'this chapter'} sceneCount={(id) => chapterOf(id)?.scenes.length ?? 0} />
      <TrashSheet open={trashOpen} onOpenChange={setTrashOpen} />
      <ExportSheet />
    </>
  )
}

/** Beats or a note were typed: closing the sheet asks first. (A title or a number is quickly typed again.) */
export function holdsText(ask: Ask): boolean {
  if (ask?.kind === 'beats') return ask.value !== ask.before
  return (ask?.kind === 'plan-chapters' || ask?.kind === 'plan-scenes') && ask.note.trim() !== ''
}

function AskSheet({
  ask,
  setAsk,
  onSubmit,
  onUseMine,
  sceneTitle,
  chapterTitle,
  sceneCount
}: {
  ask: Ask
  setAsk: (a: Ask) => void
  onSubmit: () => void
  onUseMine: () => void
  sceneTitle: (id: string) => string
  chapterTitle: (id: string) => string
  sceneCount: (id: string) => number
}) {
  const title =
    ask?.kind === 'rename-scene'
      ? 'Rename scene'
      : ask?.kind === 'rename-chapter'
        ? 'Rename chapter'
        : ask?.kind === 'new-chapter'
          ? 'New chapter'
          : ask?.kind === 'new-scene'
            ? 'New scene'
            : ask?.kind === 'beats'
              ? 'Beats'
              : ask?.kind === 'plan-chapters'
                ? 'Plan chapters'
                : ask?.kind === 'plan-scenes'
                  ? `Plan scenes for “${chapterTitle(ask.chapterId)}”`
                  : ask?.kind === 'delete-scene'
                    ? `Delete “${sceneTitle(ask.id)}”?`
                    : ask?.kind === 'delete-chapter'
                      ? `Delete “${chapterTitle(ask.id)}”?`
                      : ''
  const destructive = ask?.kind === 'delete-scene' || ask?.kind === 'delete-chapter'
  const conflict = (ask?.kind === 'rename-scene' || ask?.kind === 'rename-chapter' || ask?.kind === 'beats') && ask.conflict === true
  return (
    <EditSheet
      open={!!ask}
      changed={holdsText(ask)}
      onClose={() => setAsk(null)}
      title={title}
      description={conflict ? 'This changed on another screen. Your text is still here. Use it to replace what is there now, or discard it.' : undefined}
      footer={(close) =>
        conflict ? (
          <>
            <Button onClick={() => setAsk(null)}>Discard mine</Button>
            <Button variant="primary" onClick={onUseMine}>
              Use mine
            </Button>
          </>
        ) : (
          <>
            <Button onClick={close}>Cancel</Button>
            <Button variant={destructive ? 'danger' : 'primary'} onClick={onSubmit}>
              {destructive ? 'Move to trash' : ask?.kind === 'plan-chapters' || ask?.kind === 'plan-scenes' ? 'Ask the AI' : 'Done'}
            </Button>
          </>
        )
      }
    >
      <div className="space-y-4 px-4 pb-4">
        {(ask?.kind === 'rename-scene' || ask?.kind === 'rename-chapter' || ask?.kind === 'new-chapter' || ask?.kind === 'new-scene') && (
          <Input autoFocus value={ask.value} onChange={(e) => setAsk({ ...ask, value: e.target.value })} onKeyDown={(e) => e.key === 'Enter' && onSubmit()} placeholder="Title" />
        )}
        {ask?.kind === 'beats' && <Textarea autoFocus rows={8} value={ask.value} onChange={(e) => setAsk({ ...ask, value: e.target.value })} placeholder="What happens in this scene" />}
        {(ask?.kind === 'plan-chapters' || ask?.kind === 'plan-scenes') && (
          <>
            <Field label={ask.kind === 'plan-chapters' ? 'How many chapters' : 'How many scenes'}>
              <Input type="number" inputMode="numeric" min={1} max={30} value={ask.count} onChange={(e) => setAsk({ ...ask, count: Math.max(1, Math.min(30, Math.round(Number(e.target.value)) || 1)) })} />
            </Field>
            <Field label="Note" hint="Optional. Say what you want, for example “end on a cliffhanger”.">
              <Textarea rows={3} value={ask.note} onChange={(e) => setAsk({ ...ask, note: e.target.value })} />
            </Field>
          </>
        )}
        {ask?.kind === 'delete-scene' && <p className="text-[15px] text-muted">The scene’s text goes to this project’s trash on the computer. You can restore it from Trash. A chapter always keeps at least one scene.</p>}
        {ask?.kind === 'delete-chapter' && <p className="text-[15px] text-muted">The chapter and its {counted(sceneCount(ask.id), 'scene')} go to this project’s trash on the computer. You can restore them from Trash.</p>}
      </div>
    </EditSheet>
  )
}

type TrashStatus = 'loading' | 'failed' | 'ready'

/** The line in the trash sheet; null when the list speaks for itself. "Empty" is only said when the computer said so. */
export function trashLine(status: TrashStatus, count: number): string | null {
  if (status === 'failed') return count > 0 ? 'The trash could not be read again. This is the list from before.' : 'The trash could not be read.'
  if (count > 0) return null
  return status === 'loading' ? 'Loading…' : 'The trash is empty.'
}

function TrashSheet({ open, onOpenChange }: { open: boolean; onOpenChange: (o: boolean) => void }) {
  const trash = useProject((s) => s.trash)
  const load = useProject((s) => s.loadTrash)
  const restore = useProject((s) => s.restore)
  const [status, setStatus] = useState<TrashStatus>('loading')
  const [tries, setTries] = useState(0)
  useEffect(() => {
    if (!open) return
    let current = true
    setStatus('loading')
    void load().then((ok) => current && setStatus(ok ? 'ready' : 'failed'))
    return () => {
      current = false
    }
  }, [open, load, tries])
  const line = trashLine(status, trash.length)
  return (
    <Sheet open={open} onOpenChange={onOpenChange} title="Trash" description="Deleted scenes, chapters and story bible entries. The computer keeps them until the trash is emptied there.">
      <div className="space-y-2 px-4 pb-5">
        {line && <p className="py-6 text-center text-[14px] text-faint">{line}</p>}
        {status === 'failed' && (
          <Button className="w-full" onClick={() => setTries((n) => n + 1)}>
            Try again
          </Button>
        )}
        {trash.map((item) => (
          <div key={item.id} className="flex items-center gap-2 rounded-xl border border-border bg-panel-2 p-3">
            <div className="min-w-0 flex-1">
              <div className="truncate text-[15px]">{item.label}</div>
              <div className="text-[12px] text-faint">{new Date(item.deletedAt).toLocaleString()}</div>
            </div>
            <Button size="sm" onClick={() => void restore(item.id).then((ok) => {
              if (!ok) return
              toast.success('Restored.')
              // Read again here too, so a line about an earlier failed read goes away.
              setTries((n) => n + 1)
            })}>
              <Undo2 size={15} /> Restore
            </Button>
          </div>
        ))}
      </div>
    </Sheet>
  )
}
