import { AlertTriangle, RefreshCw, Save, Settings2, Undo2 } from 'lucide-react'
import { useRef, useState } from 'react'
import type { Look } from '@shared/looks'
import { lookKey } from '../../lib/looks'
import { useCatalog } from '../../stores/catalog'
import { pageKeyOf, useCreate } from '../../stores/create'
import { usePresets } from '../../stores/presets'
import { Badge, Button, Card, Field, IconButton, Select } from '../ui'

/** Whether the page differs from the look it was last set to, and whether Undo is still on offer. */
export function useLookState(): { current: Look | undefined; changed: boolean; canUndo: boolean } {
  const looks = usePresets((s) => s.looks)
  const lookId = useCreate((s) => s.lookId)
  const current = looks.find((l) => l.id === lookId)
  const recipes = useCatalog((s) => s.recipes)
  const changed = useCreate((s) => {
    if (!current) return false
    const want = lookKey(current, recipes.find((r) => r.id === current.settings.recipeId))
    return want !== null && pageKeyOf(s) !== want
  })
  const canUndo = useCreate((s) => s.lookUndo !== null && pageKeyOf(s) === s.lookUndo.key)
  return { current, changed, canUndo }
}

/** The Look card at the top of the Create column: choose a saved look (it is applied at once), save the page's setup as a
 *  look, update the current one, undo the last apply, and open the window that manages them. */
export function LooksBar() {
  const looks = usePresets((s) => s.looks)
  const setSaveOpen = usePresets((s) => s.setSaveOpen)
  const setManageOpen = usePresets((s) => s.setManageOpen)
  const applyLook = useCreate((s) => s.applyLook)
  const undoLook = useCreate((s) => s.undoLook)
  const updateLook = useCreate((s) => s.updateLook)
  const notes = useCreate((s) => s.lookNotes)
  const { current, changed, canUndo } = useLookState()
  const [updating, setUpdating] = useState(false)
  // set at once, so a second click in the same tick (before the re-render) is ignored
  const inFlight = useRef(false)

  const update = async (): Promise<void> => {
    if (inFlight.current) return
    inFlight.current = true
    setUpdating(true)
    try {
      await updateLook()
    } finally {
      inFlight.current = false
      setUpdating(false)
    }
  }

  // One card for both states, so the Save look button stays the same element: the first save gives the focus back to it.
  const empty = looks.length === 0
  return (
    <Card title="Look">
      <div className="space-y-3">
        {empty ? (
          <p className="text-[13px] text-muted">Save this page's model, settings and LoRAs as a look, and use them again with any prompt.</p>
        ) : (
          <Field
            label={
              <span className="flex items-center gap-2">
                Choose a look
                {current && changed && <Badge tone="warn">changed</Badge>}
              </span>
            }
          >
            <Select
              aria-label="Choose a look"
              value={current?.id ?? ''}
              onChange={(e) => {
                const look = looks.find((l) => l.id === e.target.value)
                if (look) void applyLook(look)
              }}
            >
              <option value="">No look chosen</option>
              {looks.map((l) => (
                <option key={l.id} value={l.id}>
                  {l.name}
                </option>
              ))}
            </Select>
          </Field>
        )}
        <div className="flex flex-wrap items-center gap-2">
          <Button size="sm" onClick={() => setSaveOpen(true)}>
            <Save size={14} />
            Save look
          </Button>
          {current && changed && (
            <Button size="sm" disabled={updating} onClick={() => void update()} title={`Overwrite "${current.name}" with what this page holds now`}>
              <RefreshCw size={14} />
              Update look
            </Button>
          )}
          {!empty && canUndo && (
            <Button size="sm" variant="ghost" onClick={undoLook}>
              <Undo2 size={14} />
              Undo
            </Button>
          )}
          {!empty && (
            <IconButton label="Manage looks" onClick={() => setManageOpen(true)}>
              <Settings2 size={16} />
            </IconButton>
          )}
        </div>
        {!empty && notes.length > 0 && (
          <div className="space-y-1 text-xs text-warn-text" aria-label="About this look">
            {notes.map((n) => (
              <p key={n} className="flex items-start gap-1.5">
                <AlertTriangle size={14} className="mt-px shrink-0" />
                {n}
              </p>
            ))}
          </div>
        )}
      </div>
    </Card>
  )
}
