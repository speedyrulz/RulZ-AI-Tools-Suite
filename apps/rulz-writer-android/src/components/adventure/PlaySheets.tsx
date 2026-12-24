import { useMemo } from 'react'
import { newestLeaf, siblingsOf, type Adventure, type AdventureNode, type AdventureSetup } from '@shared/adventure'
import type { PhoneModel } from '@shared/phone'
import { mapRows } from '../../lib/adventureMap'
import { Button, Sheet } from '../ui'
import { SetupFields } from '../../pages/Adventures'

export function PassageMenuSheet({ adventure, node, position, busy, onClose, onMove, onRetry, onEdit }: {
  adventure: Adventure
  node: AdventureNode | undefined
  position: string | null
  busy: boolean
  onClose: () => void
  onMove: (id: string) => void
  onRetry: (node: AdventureNode, what: 'passage' | 'choices') => void
  onEdit: (node: AdventureNode) => void
}) {
  const siblings = node ? siblingsOf(adventure, node.id) : []
  return (
    <Sheet open={!!node} onOpenChange={(open) => !open && onClose()} title="Passage">
      <div className="space-y-2 px-4 pb-4">
        {node && (
          <>
            <Button className="w-full" onClick={() => {
              onMove(node.id)
              onClose()
            }}>Go back here</Button>
            {siblings.length > 1 && (
              <div className="flex gap-2">
                {[-1, 1].map((delta) => {
                  const sibling = siblings[siblings.findIndex((item) => item.id === node.id) + delta]
                  return (
                    <Button
                      key={delta}
                      className="flex-1"
                      disabled={!sibling}
                      onClick={() => {
                        const leaf = sibling && newestLeaf(adventure, sibling.id)
                        if (leaf) onMove(leaf.id)
                        onClose()
                      }}
                    >
                      {delta < 0 ? 'Previous path' : 'Next path'}
                    </Button>
                  )
                })}
              </div>
            )}
            {node.id === position && (
              <>
                <Button className="w-full" disabled={busy} onClick={() => onRetry(node, 'passage')}>Try again</Button>
                <Button className="w-full" disabled={busy} onClick={() => onRetry(node, 'choices')}>New choices</Button>
              </>
            )}
            <Button className="w-full" disabled={busy} onClick={() => onEdit(node)}>Edit</Button>
          </>
        )}
      </div>
    </Sheet>
  )
}

export function StateSheet({ open, node, onClose }: {
  open: boolean
  node: AdventureNode | undefined
  onClose: () => void
}) {
  const stats = node ? Object.entries(node.state.stats).map(([name, value]) => `${name}: ${value}`).join(', ') : ''
  return (
    <Sheet open={open} onOpenChange={(value) => !value && onClose()} title="State">
      <div className="space-y-4 px-4 pb-4">
        <p>Inventory: {node?.state.inventory.join(', ') || 'None'}</p>
        <p>Stats: {stats || 'None'}</p>
        <p>Flags: {node?.state.flags.join(', ') || 'None'}</p>
      </div>
    </Sheet>
  )
}

export function MapSheet({ open, adventure, path, onClose, onMove }: {
  open: boolean
  adventure: Adventure
  path: AdventureNode[]
  onClose: () => void
  onMove: (id: string) => void
}) {
  const rows = useMemo(() => open ? mapRows(adventure, path) : [], [open, adventure, path])
  return (
    <Sheet open={open} onOpenChange={(value) => !value && onClose()} title="Map">
      <div className="px-4 pb-4">
        {rows.map(({ node, depth, inPath }) => (
          <button
            key={node.id}
            className={`min-h-11 w-full rounded-lg px-3 text-left ${inPath ? 'bg-accent-soft text-text' : 'text-muted'}`}
            // Every passage is one level deeper than the last: without a limit a long story runs off the screen.
            style={{ paddingLeft: `${Math.min(depth, 12) * 12 + 12}px` }}
            onClick={() => {
              onMove(node.id)
              onClose()
            }}
          >
            {node.input.kind === 'start' ? 'Opening' : node.input.text.slice(0, 65)}
          </button>
        ))}
      </div>
    </Sheet>
  )
}

export function SettingsSheet({ setup, setSetup, models, saving, onClose, onSave }: {
  setup: AdventureSetup
  setSetup: (setup: AdventureSetup) => void
  models: PhoneModel[]
  saving: boolean
  onClose: () => void
  onSave: () => void
}) {
  return (
    <Sheet open onOpenChange={(value) => !value && onClose()} title="Settings">
      <fieldset disabled={saving} className="m-0 min-w-0 space-y-4 border-0 px-4 pb-4">
        <SetupFields setup={setup} setSetup={setSetup} models={models} />
        <Button variant="primary" className="w-full" onClick={onSave}>{saving ? 'Saving…' : 'Save'}</Button>
      </fieldset>
    </Sheet>
  )
}
