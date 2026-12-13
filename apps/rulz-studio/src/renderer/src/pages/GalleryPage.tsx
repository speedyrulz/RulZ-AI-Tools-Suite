import { Images, Send, Trash2, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import { DetailDialog } from '../components/gallery/Detail'
import { Grid } from '../components/gallery/Grid'
import { Toolbar } from '../components/gallery/Toolbar'
import { Button, ConfirmDialog, EmptyState, Tooltip } from '../components/ui'
import { api } from '../lib/api'
import { guard } from '../lib/notify'
import { useApp } from '../stores/app'
import { useGallery } from '../stores/gallery'

function SelectionBar() {
  const selected = useGallery((s) => s.selected)
  const clear = useGallery((s) => s.clearSelection)
  const trash = useGallery((s) => s.trash)
  const targets = useApp((s) => s.targets)
  const items = useGallery((s) => s.items)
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
