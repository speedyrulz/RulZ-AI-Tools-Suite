import { MoreHorizontal, Pencil, Plus, Signpost, Trash2 } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import type { AdventureMeta } from '@shared/adventure'
import { relativeTime } from '../../lib/format'
import { useAdventure } from '../../stores/adventure'
import { useModels } from '../../stores/models'
import { ModeReloadBar } from '../models/ModeReloadBar'
import { Badge, Button, DropdownMenu } from '../ui'
import { ConfirmDialog, NameDialog } from '../writing/common'
import { NewAdventureDialog } from './NewAdventureDialog'
import { FOCUS } from './parts'

export function AdventureList({ returnTo }: { returnTo?: string } = {}) {
  const list = useAdventure((s) => s.list)
  const loaded = useAdventure((s) => s.listLoaded)
  const unread = useAdventure((s) => s.unread)
  const opening = useAdventure((s) => s.opening)
  const activeModelId = useModels((s) => s.activeModelId)
  const [creating, setCreating] = useState(false)
  const [renaming, setRenaming] = useState<AdventureMeta | null>(null)
  const [deleting, setDeleting] = useState<AdventureMeta | null>(null)
  const store = useAdventure.getState()
  const back = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    if (!document.activeElement || document.activeElement === document.body) back.current?.focus({ preventScroll: true })
  }, [])

  return (
    <div className="flex h-full flex-col">
      <ModeReloadBar modelId={activeModelId} mode="adventure" />
      <div className="min-h-0 flex-1 overflow-y-auto">
      <div className="mx-auto max-w-2xl space-y-6 px-6 py-10">
        <div>
          <h1 className="font-[family-name:var(--font-display)] text-lg font-semibold">Adventure</h1>
          <p className="mt-1 text-[13px] text-muted">
            Play a choose-your-own-adventure story with your local model. It writes a passage and offers choices, or you type what you do. Every path is kept, so you can go back and try another.
          </p>
        </div>
        <div>
          <Button variant="primary" onClick={() => setCreating(true)}>
            <Plus size={15} aria-hidden /> New adventure
          </Button>
        </div>
        <section>
          <h2 className="mb-2 text-xs font-semibold text-faint">Your adventures</h2>
          {unread > 0 && (
            <div role="status" className="mb-2 flex items-center gap-3 text-[13px] text-warn-text">
              <span className="min-w-0 flex-1">
                {unread === 1 ? '1 adventure' : `${unread} adventures`} could not be read, so {unread === 1 ? 'it is' : 'they are'} missing here. Another program may be using the {unread === 1 ? 'file' : 'files'}.
              </span>
              <Button size="sm" onClick={() => void store.loadList()}>
                Try again
              </Button>
            </div>
          )}
          {!loaded ? (
            <p className="text-[13px] text-faint">Loading…</p>
          ) : list.length === 0 && unread > 0 ? null : list.length === 0 ? (
            <div className="flex flex-col items-center gap-2 rounded-lg border border-dashed border-border py-10 text-center text-[13px] text-faint">
              <Signpost size={26} aria-hidden />
              No adventures yet. Start one with New adventure.
            </div>
          ) : (
            <div className="space-y-1.5">
              {list.map((m) => (
                <div key={m.id} className="flex items-center gap-3 rounded-lg border border-border bg-panel px-4 py-3 hover:border-border-strong">
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className="truncate text-sm font-medium">{m.title}</span>
                      {m.ended && <Badge>Ended</Badge>}
                    </div>
                    <div className="truncate text-[12px] text-muted">
                      {[m.genre, m.worldTitle ? `From ${m.worldTitle}` : ''].filter(Boolean).join(' · ') || 'No genre'}
                    </div>
                  </div>
                  <div className="shrink-0 text-right text-xs text-muted tabular-nums">
                    <div>
                      {m.nodeCount} {m.nodeCount === 1 ? 'passage' : 'passages'}
                    </div>
                    <div className="text-faint">Played {relativeTime(m.updatedAt)}</div>
                  </div>
                  <Button ref={m.id === returnTo ? back : undefined} size="sm" disabled={opening} onClick={() => void store.open(m.id)}>
                    Open
                  </Button>
                  <DropdownMenu
                    trigger={
                      <button aria-label={`More for ${m.title}`} className={`rounded-md p-1.5 text-muted hover:bg-hover hover:text-text ${FOCUS}`}>
                        <MoreHorizontal size={16} />
                      </button>
                    }
                    items={[
                      { label: 'Rename', icon: <Pencil size={14} />, takesFocus: true, onSelect: () => setRenaming(m) },
                      'sep',
                      { label: 'Delete', icon: <Trash2 size={14} />, danger: true, takesFocus: true, onSelect: () => setDeleting(m) }
                    ]}
                  />
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
      </div>
      <NewAdventureDialog open={creating} onOpenChange={setCreating} />
      <NameDialog
        open={!!renaming}
        onOpenChange={(v) => !v && setRenaming(null)}
        title="Rename adventure"
        label="Title"
        initial={renaming?.title ?? ''}
        confirm="Rename"
        onSubmit={(t) => renaming && void store.rename(renaming.id, t)}
      />
      <ConfirmDialog
        open={!!deleting}
        onOpenChange={(v) => !v && setDeleting(null)}
        title="Delete this adventure?"
        body={<p>“{deleting?.title}” and all its paths go to the Recycle Bin.</p>}
        confirm="Delete"
        onConfirm={() => deleting && void store.remove(deleting.id)}
      />
    </div>
  )
}
