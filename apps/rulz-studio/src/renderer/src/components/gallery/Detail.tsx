import {
  Brush,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Clapperboard,
  Columns2,
  Dices,
  ExternalLink,
  FlaskConical,
  FolderOpen,
  ImageIcon,
  Images,
  Layers,
  LayoutGrid,
  Send,
  Shuffle,
  Star,
  StretchHorizontal,
  Trash2,
  Undo2,
  Wand2,
  X
} from 'lucide-react'
import { extendProblem, isVideoTask } from '@shared/video'
import { useEffect, useRef, useState } from 'react'
import { api } from '../../lib/api'
import { splitFile, cn, formatDateTime, formatSeconds, secondsBetween } from '../../lib/format'
import { TAB_LABELS, canReseed, isEditTab, visibleTabs } from '../../lib/edit'
import { slotLabel } from '../../lib/create'
import { detailRows } from '../../lib/gallery'
import { isWorkflowItem } from '../../lib/workflows'
import { guard } from '../../lib/notify'
import { useApp } from '../../stores/app'
import { useCatalog } from '../../stores/catalog'
import { useCreate } from '../../stores/create'
import { unsentMask, useEdit } from '../../stores/edit'
import { useGallery } from '../../stores/gallery'
import { useTests } from '../../stores/tests'
import { useVideo } from '../../stores/video'
import { useWorkflows } from '../../stores/workflows'
import { ClipUpscaleControl } from '../upscale/ClipUpscale'
import { Badge, Button, Checkbox, ConfirmDialog, Dialog, Input, Spinner, Tooltip } from '../ui'
import { WorkflowSettingsRows } from '../workflows/ChangedValues'
import { useMaskQuestion } from '../edit/MaskQuestion'
import { Compare } from './Compare'
import { DETAIL_KEYS_HINT, handleDetailKey } from './keys'
import { NO_ORIGINAL, NO_ORIGINAL_CLIP, useOriginal, type Original } from './original'
import type { WindowItem } from '@shared/ipc'

export function RatingStars({ value, onChange, label = 'Rating' }: { value: number; onChange: (n: number) => void; label?: string }) {
  return (
    // plain toggle buttons: the arrow keys here go to the next picture, so this is not a radio group
    <div role="group" aria-label={label} className="flex items-center gap-0.5">
      {[1, 2, 3, 4, 5].map((n) => (
        <button
          key={n}
          type="button"
          aria-pressed={value === n}
          aria-label={`${n} star${n === 1 ? '' : 's'}`}
          onClick={() => onChange(value === n ? 0 : n)}
          className="rounded p-1 text-muted transition-colors hover:text-text"
        >
          <Star size={18} className={cn(n <= value && 'fill-warn text-warn')} />
        </button>
      ))}
    </div>
  )
}

function TagEditor({ item }: { item: WindowItem }) {
  const suggestions = useGallery((s) => s.tags)
  // one tag at a time, on the newest tags: two quick adds both stay
  const addTag = useGallery((s) => s.addTag)
  const removeTag = useGallery((s) => s.removeTag)
  const [text, setText] = useState('')
  const input = useRef<HTMLInputElement>(null)
  const add = (): void => {
    const t = text.trim()
    setText('')
    if (t) void addTag(item.id, t)
  }
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap gap-1.5">
        {item.tags.map((t) => (
          <Badge key={t}>
            {t}
            <button aria-label={`Remove tag ${t}`} onClick={() => {
                void removeTag(item.id, t)
                // this button goes away with its tag
                input.current?.focus()
              }}
            >
              <X size={12} />
            </button>
          </Badge>
        ))}
        {item.tags.length === 0 && <span className="text-xs text-faint">No tags</span>}
      </div>
      <div className="flex gap-2">
        <Input
          ref={input}
          aria-label="Add a tag"
          placeholder="Add a tag"
          list="studio-tag-suggestions"
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') add()
          }}
        />
        <datalist id="studio-tag-suggestions">
          {suggestions.filter((t) => !item.tags.includes(t)).map((t) => (
            <option key={t} value={t} />
          ))}
        </datalist>
        <Button size="sm" onClick={add} disabled={!text.trim()}>
          Add
        </Button>
      </div>
    </div>
  )
}

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="grid grid-cols-[120px_1fr] gap-3 py-1.5 text-[13px]">
      <dt className="text-faint">{label}</dt>
      <dd className="min-w-0 break-words text-body">{children}</dd>
    </div>
  )
}

function Settings({ item }: { item: WindowItem }) {
  const t = item.timings
  const byWorkflow = isWorkflowItem(item)
  const recipe = useCatalog((s) => s.recipes.find((r) => r.id === item.settings.recipeId))
  return (
    <dl className="divide-y divide-border">
      {detailRows(item).map((r) => (
        <Row key={r.label} label={r.label}>
          <span className={cn(r.label === 'Seed' && 'font-mono tabular-nums')}>{r.value}</span>
        </Row>
      ))}
      {byWorkflow ? (
        <WorkflowSettingsRows item={item} />
      ) : (
        <>
          <Row label="Models">
            <ul className="space-y-0.5">
              {Object.entries(item.settings.models).map(([slot, file]) => (
                <li key={slot} title={file}>
                  <span className="text-faint">{slotLabel(recipe, slot)}: </span>
                  {splitFile(file).name}
                </li>
              ))}
            </ul>
          </Row>
          <Row label="LoRAs">
            {item.settings.loras.length === 0 ? (
              <span className="text-faint">None</span>
            ) : (
              <ul className="space-y-1">
                {item.settings.loras.map((l) => (
                  <li key={l.file}>
                    {splitFile(l.file).name} <span className="text-faint tabular-nums">at {l.strength}</span>
                    {l.triggers.length > 0 && <div className="text-xs text-faint">Trigger words: {l.triggers.join(', ')}</div>}
                  </li>
                ))}
              </ul>
            )}
          </Row>
        </>
      )}
      {item.upscaled ? (
        // no server rendered it, so there are no times of a job
        <Row label="Finished">{formatDateTime(item.createdAt)}</Row>
      ) : (
        <>
          <Row label="Queued">{formatDateTime(t.queuedAt)}</Row>
          <Row label="Started">{formatDateTime(t.startedAt)}</Row>
          <Row label="Finished">{formatDateTime(t.finishedAt)}</Row>
          <Row label="Seconds">
            <span className="tabular-nums">
              {formatSeconds(t.execS ?? secondsBetween(t.startedAt, t.finishedAt))} to render, {formatSeconds(secondsBetween(t.queuedAt, t.finishedAt))} in all
            </span>
          </Row>
        </>
      )}
    </dl>
  )
}

/** What a grid picture is: the test it belongs to, its size, and ways to its pictures. */
export function GridInfo({ item }: { item: WindowItem }) {
  const test = useTests((s) => s.tests.find((t) => t.run.id === item.testId))
  const showTest = useGallery((s) => s.showTest)
  const showInTestPage = useTests((s) => s.showInTestPage)
  const testId = item.testId ?? item.batchId
  // the grid's own copy of the test keeps the labels after the test is removed from the Test page
  const run = test?.run ?? item.test
  return (
    <div className="space-y-2 rounded-lg border border-border bg-panel-2 p-3">
      <div className="flex items-center gap-2 text-[13px] font-medium">
        <LayoutGrid size={16} />
        {run ? run.spec.name : 'LoRA test grid'}
      </div>
      <p className="text-xs text-muted tabular-nums">
        {run ? `${run.cols.length} columns x ${run.rows.length} rows, ${run.cells.length} pictures` : ''}
        {!test && (run ? ' · removed from the Test page; its pictures and this grid are kept.' : 'This test was removed from the Test page, but its pictures and this grid are kept.')}
      </p>
      <div className="flex flex-wrap gap-2">
        <Button size="sm" onClick={() => showTest(testId)}>
          <Images size={14} />
          Show pictures
        </Button>
        <Button size="sm" disabled={!test} onClick={() => showInTestPage(testId)}>
          <FlaskConical size={14} />
          Open in Test page
        </Button>
      </div>
    </div>
  )
}

/** Runs a request once at a time: a second call while one is running does nothing. `onOk` runs when it returned true. */
export async function runOnce(
  inFlight: { current: boolean },
  setBusy: (busy: boolean) => void,
  fn: () => Promise<boolean>,
  onOk?: () => void
): Promise<void> {
  if (inFlight.current) return
  inFlight.current = true
  setBusy(true)
  try {
    if ((await fn()) && onOk) onOk()
  } finally {
    inFlight.current = false
    setBusy(false)
  }
}

export function Actions({ item, onClose }: { item: WindowItem; onClose: () => void }) {
  const targets = useApp((s) => s.targets)
  const openWithItem = useTests((s) => s.openWithItem)
  const isGrid = item.kind === 'grid'
  const isVideo = item.kind === 'video'
  const makeVideo = useVideo((s) => s.openWithPicture)
  const canMakeVideo = useCatalog((s) => s.recipes.some((r) => r.task === 'reference-to-video'))
  const extendClip = useVideo((s) => s.openWithClip)
  const canExtend = useCatalog((s) => s.recipes.some((r) => r.task === 'extend-video'))
  const applyItem = useCreate((s) => s.applyItem)
  const applyPattern = useCreate((s) => s.applyPattern)
  const sameNew = useCreate((s) => s.sameWithNewSeed)
  const variations = useCreate((s) => s.variations)
  const recipes = useCatalog((s) => s.recipes)
  const openEdit = useEdit((s) => s.openWithItem)
  const mask = useMaskQuestion()
  // A picture a workflow made is redone from the Workflows page: it has no recipe, and no seed this page could change.
  const byWorkflow = isWorkflowItem(item)
  const openWorkflow = useWorkflows((s) => s.openFromItem)
  const reseed = !byWorkflow && canReseed(recipes.find((r) => r.id === item.settings.recipeId))
  // Only a clip a video recipe made can be extended (not a workflow's video, whatever model it used, and not an upscaled one).
  const extendable = isVideo && !item.upscaled && !byWorkflow && canExtend && isVideoTask(recipes.find((r) => r.id === item.settings.recipeId)?.task)
  const extendBlocked = extendable && item.video ? extendProblem(item.video.frames) : null
  const [editOpen, setEditOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const inFlight = useRef(false)
  const requestDelete = useGallery((s) => s.requestDelete)
  const showBatch = useGallery((s) => s.showBatch)
  const openDetail = useGallery((s) => s.openDetail)
  // One batch per click: both buttons are off while a request runs, so a double-click cannot queue two.
  // A clip's "same with a new seed" moves to the Video page: the picture closes, or it would open again on the next visit.
  const run = (fn: () => Promise<boolean>, closeAfter: boolean): Promise<void> => runOnce(inFlight, setBusy, fn, closeAfter ? onClose : undefined)
  const extendButton = (
    <Button disabled={busy || extendBlocked !== null} onClick={() => void run(() => extendClip(item), true)}>
      <StretchHorizontal size={16} />
      Extend
    </Button>
  )

  const gated = (ok: boolean, label: string, button: React.ReactNode): React.ReactNode =>
    isVideo ? (
      <Tooltip content={`${label} takes pictures only, not videos`}>
        <span tabIndex={0}>{button}</span>
      </Tooltip>
    ) : ok ? (
      button
    ) : (
      <Tooltip content={`${label} is not installed`}>
        <span tabIndex={0}>{button}</span>
      </Tooltip>
    )

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-2">
        <Button
          onClick={() => {
            // The Workflows page closes this window when the form could be opened; if not, the reason is shown and this stays.
            if (byWorkflow) {
              void openWorkflow(item).then((ok) => {
                if (ok) onClose()
              })
              return
            }
            const use = (): void => {
              applyItem(item)
              onClose()
            }
            // An edit's settings bring its picture to the Edit page: a painted mask on another one (or under the edit's
            // own saved mask) would be lost.
            const task = recipes.find((r) => r.id === item.settings.recipeId)?.task
            const { source } = useEdit.getState()
            const keepsMask = item.settings.values.image === source?.ref && (item.sourceItemId ?? null) === source?.itemId && !item.settings.values.mask
            if (task && isEditTab(task) && !keepsMask && unsentMask(useEdit.getState())) void mask.confirm().then((ok) => ok && use())
            else use()
          }}
        >
          <Wand2 size={16} />
          Use these settings
        </Button>
        {!isGrid && !isVideo && !byWorkflow && item.promptPattern && (
          <Button
            onClick={() => {
              applyPattern(item)
              onClose()
            }}
          >
            <Shuffle size={16} />
            Use the pattern
          </Button>
        )}
        {!isGrid && reseed && (
          <Button disabled={busy} onClick={() => void run(() => sameNew(item), isVideo)}>
            <Dices size={16} />
            Same with a new seed
          </Button>
        )}
        {!isGrid && !isVideo && reseed && (
          <Button disabled={busy} onClick={() => void run(() => variations(item), false)}>
            <Layers size={16} />
            Variations
          </Button>
        )}
        {!isVideo && !byWorkflow && (
          <Button onClick={() => openWithItem(item)}>
            <FlaskConical size={16} />
            Test these settings
          </Button>
        )}
        {!isGrid && !isVideo && canMakeVideo && (
          <Button
            onClick={() =>
              void makeVideo(item).then((ok) => {
                if (ok) onClose()
              })
            }
          >
            <Clapperboard size={16} />
            Make a video
          </Button>
        )}
        {extendable &&
          (extendBlocked ? (
            <Tooltip content={extendBlocked}>
              <span tabIndex={0}>{extendButton}</span>
            </Tooltip>
          ) : (
            extendButton
          ))}
        <ClipUpscaleControl item={item} onShow={(id) => void openDetail(id)} />
        {!isGrid && !isVideo && (
          <Button aria-expanded={editOpen} onClick={() => setEditOpen((o) => !o)}>
            <Brush size={16} />
            Edit
            <ChevronDown size={14} className={cn('transition-transform', editOpen && 'rotate-180')} />
          </Button>
        )}
      </div>
      {!isGrid && editOpen && (
        <div role="group" aria-label="Edit this picture" className="flex flex-wrap gap-2 rounded-lg border border-border bg-sunken p-2">
          {visibleTabs(recipes).map((tab) => (
            <Button
              key={tab}
              size="sm"
              onClick={() =>
                void openEdit(item, tab, mask.confirm).then((ok) => {
                  if (ok) onClose()
                })
              }
            >
              {TAB_LABELS[tab]}
            </Button>
          ))}
        </div>
      )}
      {mask.question}
      <div className="flex flex-wrap gap-2">
        {gated(
          !!targets.imageTournament,
          'Image Tournament',
          <Button disabled={isVideo || !targets.imageTournament} onClick={() => void guard(() => api().handoff.imageTournament([item.id]))}>
            <Send size={16} />
            Send to Image Tournament
          </Button>
        )}
        {gated(
          !!targets.imageGrid,
          'Image Grid',
          <Button disabled={isVideo || !targets.imageGrid} onClick={() => void guard(() => api().handoff.imageGrid([item.id]))}>
            <Images size={16} />
            Send to Image Grid
          </Button>
        )}
        <Button onClick={() => void guard(() => api().handoff.openInComfy(item.id))}>
          <ExternalLink size={16} />
          Open in ComfyUI
        </Button>
        <Button onClick={() => void guard(() => api().library.reveal(item.id))}>
          <FolderOpen size={16} />
          Show in folder
        </Button>
        {!isGrid && item.batchId && (
          <Button onClick={() => showBatch(item.batchId)}>
            <Layers size={16} />
            Show batch
          </Button>
        )}
        <Button
          variant="danger"
          // The button stays while the next picture opens: a held Enter must not recycle one after the other.
          onKeyDown={(e) => {
            if (e.repeat) e.preventDefault()
          }}
          onClick={() => void requestDelete(item.id)}
        >
          <Trash2 size={16} />
          Move to Recycle Bin
        </Button>
      </div>
    </div>
  )
}

/** The question before the first delete from the detail view; it can be told not to come back in this window. */
function DeleteConfirm({ item }: { item: WindowItem | null }) {
  const id = useGallery((s) => s.confirmDelete)
  const answer = useGallery((s) => s.answerDelete)
  const cancel = useGallery((s) => s.cancelDelete)
  const [dontAsk, setDontAsk] = useState(false)
  return (
    <ConfirmDialog
      open={id !== null}
      onOpenChange={(open) => {
        if (!open) cancel()
      }}
      title="Move to Recycle Bin"
      confirmLabel="Move to Recycle Bin"
      danger
      onConfirm={async () => {
        if (id) await answer(id, dontAsk)
      }}
    >
      <div className="space-y-3">
        <p>The {item?.kind === 'video' ? 'clip' : 'picture'} and its settings file go to the Recycle Bin. You can restore them from there.</p>
        <Checkbox checked={dontAsk} onChange={setDontAsk}>
          Do not ask again while this window is open
        </Checkbox>
      </div>
    </ConfirmDialog>
  )
}

/** Show original and Compare, for a picture made from another one. Without `onCompare` (a clip) there is no Compare. */
export function OriginalButtons({ original, comparing = false, onCompare }: { original: Original; comparing?: boolean; onCompare?: () => void }) {
  const openOriginal = useGallery((s) => s.openOriginal)
  const gone = original.before === null
  const sourceId = original.sourceId
  return (
    <div className="space-y-1">
      <div className="flex flex-wrap gap-2">
        {(sourceId || gone) && (
          <Button size="sm" disabled={!sourceId} onClick={() => sourceId && void openOriginal(sourceId)}>
            <ImageIcon size={14} />
            Show original
          </Button>
        )}
        {onCompare && (
          <Button size="sm" disabled={gone} aria-pressed={comparing} onClick={onCompare}>
            <Columns2 size={14} />
            {comparing ? 'Close compare' : 'Compare'}
          </Button>
        )}
      </div>
      {gone && <p className="text-xs text-faint">{onCompare ? NO_ORIGINAL : NO_ORIGINAL_CLIP}</p>}
    </div>
  )
}

/** The left column. Keyed by picture, so leaving a picture closes its comparison. */
function Media({ item }: { item: WindowItem }) {
  const original = useOriginal(item)
  const [comparing, setComparing] = useState(false)
  const url = api().library.mediaUrl(item.id)
  return (
    <div className="min-w-0 space-y-3">
      {comparing && original?.before ? (
        <Compare before={original.before} after={url} width={item.width} height={item.height} />
      ) : (
        <div className="flex max-h-[70vh] items-center justify-center overflow-hidden rounded-xl border border-border bg-media">
          {item.kind === 'video' ? (
            <video src={url} controls className="max-h-[70vh] w-full object-contain" aria-label="The clip" />
          ) : (
            <img src={url} alt={String(item.settings.values.prompt ?? 'Picture')} className="max-h-[70vh] w-full object-contain" />
          )}
        </div>
      )}
      {original && <OriginalButtons original={original} comparing={comparing} onCompare={item.kind === 'video' ? undefined : () => setComparing((c) => !c)} />}
    </div>
  )
}

/** Puts the open picture into the Gallery's selection, and shows that it is in it. */
export function MarkButton({ id }: { id: string }) {
  const marked = useGallery((s) => s.selected.includes(id))
  const toggle = useGallery((s) => s.toggleSelected)
  return (
    <Button size="sm" aria-pressed={marked} className={cn(marked && 'border-accent text-accent-text')} onClick={() => toggle(id)}>
      {marked && <Check size={14} />}
      {marked ? 'Marked' : 'Mark'}
    </Button>
  )
}

/** The culling keys, while the detail view is the window on top. */
function useDetailKeys(open: boolean): void {
  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent): void =>
      handleDetailKey(e, useGallery.getState(), document.querySelectorAll('[role="dialog"]').length)
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open])
}

/** Whether Previous and Next can do anything: the picture must be in the loaded list and not at that end of it. At the
 *  end of what is loaded, Next still works while there are more pictures (`total`) to read. */
export function stepAvailable(items: ReadonlyArray<{ id: string }>, detailId: string | null, total = items.length): { prev: boolean; next: boolean } {
  const i = items.findIndex((x) => x.id === detailId)
  return { prev: i > 0, next: i >= 0 && (i < items.length - 1 || items.length < total) }
}

export function DetailDialog() {
  const detailId = useGallery((s) => s.detailId)
  const items = useGallery((s) => s.items)
  const total = useGallery((s) => s.total)
  const can = stepAvailable(items, detailId, total)
  useDetailKeys(detailId !== null)
  const backTo = useGallery((s) => s.backTo)
  const openDetail = useGallery((s) => s.openDetail)
  const item = useGallery((s) => s.detail)
  const close = useGallery((s) => s.closeDetail)
  const step = useGallery((s) => s.step)
  const setRating = useGallery((s) => s.setRating)

  return (
    <Dialog
      open={detailId !== null}
      onOpenChange={(open) => {
        if (!open) close()
      }}
      size="xl"
      title={item ? item.recipeLabel : 'Picture'}
      footer={
        <>
          <span className="mr-auto self-center text-xs text-faint">{DETAIL_KEYS_HINT}</span>
          {backTo && (
            <Button onClick={() => void openDetail(backTo)}>
              <Undo2 size={16} />
              Back to the result
            </Button>
          )}
          <Button disabled={!can.prev} onClick={() => void step(-1)}>
            <ChevronLeft size={16} />
            Previous
          </Button>
          <Button disabled={!can.next} onClick={() => void step(1)}>
            Next
            <ChevronRight size={16} />
          </Button>
        </>
      }
    >
      {!item ? (
        <div className="flex items-center gap-2 text-[13px] text-muted">
          <Spinner /> Loading
        </div>
      ) : (
        <div className="grid gap-6 lg:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
          <Media key={item.id} item={item} />
          <div className="min-w-0 space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <RatingStars value={item.rating} onChange={(n) => void setRating(item.id, n)} />
              <MarkButton id={item.id} />
            </div>
            {item.kind === 'grid' && <GridInfo item={item} />}
            <TagEditor item={item} />
            <Actions item={item} onClose={close} />
            <Settings item={item} />
          </div>
        </div>
      )}
      <DeleteConfirm item={item} />
    </Dialog>
  )
}
