import type { LibraryItem } from '@shared/types'
import { Images, Send, Tag, Trash2, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import { DetailDialog, RatingStars } from '../components/gallery/Detail'
import { Grid } from '../components/gallery/Grid'
import { Toolbar } from '../components/gallery/Toolbar'
import { Button, ConfirmDialog, EmptyState, Input, Select, Tooltip } from '../components/ui'
import { api } from '../lib/api'
import { guard } from '../lib/notify'
import { useApp } from '../stores/app'
import { useGallery } from '../stores/gallery'

/** Stars and tags for every selected picture; the result is one line, however many there are. */
// It has no store hooks of its own: it is only there with a selection, and SelectionBar's hooks must not depend on that.
export function BulkEdit({
  selected,
  items,
  tags,
  busy,
  rateMany,
  tagMany
}: {
  selected: string[]
  items: LibraryItem[]
  tags: string[]
  busy: boolean
  rateMany: (ids: string[], rating: number) => Promise<void>
  tagMany: (ids: string[], tag: string, mode: 'add' | 'remove') => Promise<void>
}) {
  const [text, setText] = useState('')
  // The tags the selected pictures carry; every tag when some of them are not on the loaded list, or the list would lie.
  const loaded = items.filter((i) => selected.includes(i.id))
  const removable = loaded.length === selected.length ? [...new Set(loaded.flatMap((i) => i.tags))].sort() : tags
  const add = (): void => {
    const t = text.trim()
    if (!t || busy) return
    setText('')
    void tagMany(selected, t, 'add')
  }
  return (
    <fieldset disabled={busy} className="flex flex-wrap items-center gap-2">
      <RatingStars label="Rate the selected pictures" value={0} onChange={(n) => void rateMany(selected, n)} />
      <Button size="sm" variant="ghost" onClick={() => void rateMany(selected, 0)}>
        Clear rating
      </Button>
      <Input
        aria-label="Tag to add to the selected pictures"
        placeholder="Tag"
        list="studio-bulk-tags"
        className="h-8 w-32"
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Enter') add()
        }}
      />
      <datalist id="studio-bulk-tags">
        {tags.map((t) => (
          <option key={t} value={t} />
        ))}
      </datalist>
      <Button size="sm" disabled={!text.trim()} onClick={add}>
        <Tag size={14} />
        Add tag
      </Button>
      <Select
        aria-label="Remove tag"
        className="h-8 w-36"
        value=""
        disabled={removable.length === 0}
        onChange={(e) => void tagMany(selected, e.target.value, 'remove')}
      >
        <option value="">Remove tag</option>
        {removable.map((t) => (
          <option key={t} value={t}>
            {t}
          </option>
        ))}
      </Select>
    </fieldset>
  )
}

function SelectionBar() {
  const selected = useGallery((s) => s.selected)
  const clear = useGallery((s) => s.clearSelection)
  const trash = useGallery((s) => s.trash)
  const targets = useApp((s) => s.targets)
  const items = useGallery((s) => s.items)
  const tags = useGallery((s) => s.tags)
  const busy = useGallery((s) => s.bulkBusy)
  const rateMany = useGallery((s) => s.rateMany)
  const tagMany = useGallery((s) => s.tagMany)
  const [confirm, setConfirm] = useState(false)
  // Every hook is called above: an early return before one changes the hook count when the first picture is selected.
  if (selected.length === 0) return null
  const n = selected.length
  const noun = n === 1 ? 'picture' : 'pictures'
  const hasVideo = items.some((i) => i.kind === 'video' && selected.includes(i.id))
  const disabledTip = (label: string): string => (hasVideo ? `${label} takes pictures only: deselect the videos` : `${label} is not installed`)
  return (
    <div className="flex flex-wrap items-center gap-3 border-b border-border bg-panel-2 px-6 py-2">
      <span className="text-[13px] font-medium tabular-nums">{n} selected</span>
      <BulkEdit selected={selected} items={items} tags={tags} busy={busy} rateMany={rateMany} tagMany={tagMany} />
      <Tooltip content={targets.imageTournament && !hasVideo ? 'Send the selected pictures' : disabledTip('Image Tournament')}>
        <span tabIndex={0}>
          <Button size="sm" disabled={hasVideo || !targets.imageTournament} onClick={() => void guard(() => api().handoff.imageTournament(selected))}>
            <Send size={14} />
            Send to Image Tournament
          </Button>
        </span>
      </Tooltip>
      <Tooltip content={targets.imageGrid && !hasVideo ? 'Send the selected pictures' : disabledTip('Image Grid')}>
        <span tabIndex={0}>
          <Button size="sm" disabled={hasVideo || !targets.imageGrid} onClick={() => void guard(() => api().handoff.imageGrid(selected))}>
            <Images size={14} />
            Send to Image Grid
          </Button>
        </span>
      </Tooltip>
      <Button size="sm" variant="danger" onClick={() => setConfirm(true)}>
        <Trash2 size={14} />
        Move to Recycle Bin
      </Button>
      <Button size="sm" variant="ghost" onClick={clear}>
        <X size={14} />
        Clear selection
      </Button>
      <ConfirmDialog
        open={confirm}
        onOpenChange={setConfirm}
        title="Move to Recycle Bin"
        confirmLabel="Move to Recycle Bin"
        danger
        onConfirm={async () => {
          await trash(selected)
        }}
      >
        {n} {noun} and their settings files go to the Recycle Bin. You can restore them from there.
      </ConfirmDialog>
    </div>
  )
}

export function GalleryPage() {
  const load = useGallery((s) => s.load)
  const loadTags = useGallery((s) => s.loadTags)
  const items = useGallery((s) => s.items)
  const loading = useGallery((s) => s.loading)

  useEffect(() => {
    void load()
    void loadTags()
  }, [load, loadTags])

  return (
    <div className="flex h-full min-h-0 flex-col">
      <Toolbar />
      <SelectionBar />
      <div className="min-h-0 flex-1 overflow-y-auto">
        {items.length === 0 && !loading ? (
          <div className="p-8">
            <EmptyState icon={<Images size={28} />} title="No pictures here">
              Pictures you make with Create are kept here with every setting. Change the filters if you expect more.
            </EmptyState>
          </div>
        ) : (
          <Grid />
        )}
      </div>
      <DetailDialog />
    </div>
  )
}
