import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { newestLeaf, siblingsOf, type Adventure, type AdventureNode, type AdventureSetup } from '@shared/adventure'
import type { PhoneModel } from '@shared/phone'
import { mapRows } from '../../lib/adventureMap'
import { useAutoRead } from '../../stores/adventureRead'
import { EditSheet } from '../EditSheet'
import { Button, Field, Sheet, Switch } from '../ui'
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

/** Deeper passages are not indented further: a long story would push its rows off the screen. */
const MAX_INDENT = 6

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
      <div className="space-y-1 px-4 pb-4">
        {rows.map(({ node, depth, inPath, here, preview }) => (
          <MapButton key={node.id} here={here} inPath={inPath} indent={Math.min(depth, MAX_INDENT)} onClick={() => {
            onMove(node.id)
            onClose()
          }}>
            <span className="flex items-baseline gap-2">
              <span className="min-w-0 flex-1 truncate text-[14px] font-medium">{node.input.kind === 'start' ? 'Opening' : node.input.text}</span>
              {here && <span className="shrink-0 text-[12px] font-medium text-accent-text">You are here</span>}
              {node.ended && <span className="shrink-0 text-[12px] font-medium">The end</span>}
            </span>
            <span className="line-clamp-2 text-[13px] leading-snug break-words text-muted">{preview}</span>
          </MapButton>
        ))}
      </div>
    </Sheet>
  )
}

/** A row of the map; the one the reader is at is in view when the map opens. */
function MapButton({ here, inPath, indent, onClick, children }: {
  here: boolean
  inPath: boolean
  indent: number
  onClick: () => void
  children: ReactNode
}) {
  const ref = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    if (here) ref.current?.scrollIntoView({ block: 'center' })
  }, [here])
  return (
    <button
      ref={ref}
      aria-current={here ? 'true' : undefined}
      className={`block min-h-11 w-full rounded-lg border py-1.5 pr-3 text-left ${here ? 'border-accent' : 'border-transparent'} ${inPath ? 'bg-accent-soft' : 'active:bg-hover'}`}
      style={{ paddingLeft: `${indent * 12 + 10}px` }}
      onClick={onClick}
    >
      {children}
    </button>
  )
}

/** The fields Save sends. */
const SAVED_SETTINGS = ['title', 'genre', 'tone', 'length', 'choiceCount', 'modelId', 'temperature'] as const

export function SettingsSheet({ setup, setSetup, models, saving, onClose, onSave }: {
  setup: AdventureSetup
  setSetup: (setup: AdventureSetup) => void
  models: PhoneModel[]
  saving: boolean
  onClose: () => void
  onSave: () => void
}) {
  const autoRead = useAutoRead()
  // As the sheet was opened: what differs from this was changed here.
  const [opened] = useState(setup)
  const changed = SAVED_SETTINGS.some((key) => setup[key] !== opened[key])
  return (
    <EditSheet changed={changed} busy={saving} onClose={onClose} title="Settings">
      <fieldset disabled={saving} className="m-0 min-w-0 space-y-4 border-0 px-4 pb-4">
        <Field inline label="Read new passages aloud" hint="For passages you start on this phone. Choices are not read. Takes effect at once.">
          <Switch label="Read new passages aloud" checked={autoRead.on} onCheckedChange={autoRead.set} />
        </Field>
        <SetupFields setup={setup} setSetup={setSetup} models={models} />
        <Button variant="primary" className="w-full" onClick={onSave}>{saving ? 'Saving…' : 'Save'}</Button>
      </fieldset>
    </EditSheet>
  )
}
