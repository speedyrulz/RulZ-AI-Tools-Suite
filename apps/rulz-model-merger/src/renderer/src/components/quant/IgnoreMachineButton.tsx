import { EyeOff, Star } from 'lucide-react'
import { useEffect, useState } from 'react'
import { useMachines } from '../../stores/ignored'
import { Button, Dialog, Field, Input } from '../ui'

const NOTE_MAX = 200

/**
 * "Favorite" and "Ignore this machine" for a vast.ai machine (a rented instance or the offer a price check found).
 * Each asks for an optional note and only edits the shared list: nothing running is stopped or destroyed.
 */
export function IgnoreMachineButton({ machineId, gpu, dph, size = 'sm' }: { machineId: number | null | undefined; gpu?: string | null; dph?: number | null; size?: 'sm' | 'md' }) {
  const list = useMachines((s) => s.list)
  const busy = useMachines((s) => s.busy)
  const load = useMachines((s) => s.load)
  const ignore = useMachines((s) => s.ignore)
  const favorite = useMachines((s) => s.favorite)
  const unfavorite = useMachines((s) => s.unfavorite)
  const [mode, setMode] = useState<'ignore' | 'favorite' | null>(null)
  const [note, setNote] = useState('')
  useEffect(() => {
    void load()
  }, [load])
  if (!machineId) return null
  const isIgnored = list?.ignored.some((m) => m.machineId === machineId) ?? false
  const isFavorite = list?.favorites.some((m) => m.machineId === machineId) ?? false
  const start = (m: 'ignore' | 'favorite'): void => {
    setNote('')
    setMode(m)
  }
  return (
    <>
      <div className="flex flex-wrap items-center gap-2">
        {isIgnored ? (
          <span className="text-xs text-faint">Machine {machineId} is on your ignored list.</span>
        ) : (
          <>
            {isFavorite ? (
              <Button size={size} variant="ghost" disabled={busy} title="Remove favorite" onClick={() => void unfavorite(machineId)}>
                <Star size={14} className="fill-accent text-accent" />
                Remove favorite
              </Button>
            ) : (
              <Button size={size} variant="ghost" title="Favorite" onClick={() => start('favorite')}>
                <Star size={14} />
                Favorite
              </Button>
            )}
            <Button size={size} variant="ghost" onClick={() => start('ignore')}>
              <EyeOff size={14} />
              Ignore this machine
            </Button>
          </>
        )}
      </div>
      <Dialog
        open={mode !== null}
        onOpenChange={(o) => !o && setMode(null)}
        title={mode === 'favorite' ? 'Favorite this machine?' : 'Ignore this machine?'}
        footer={
          <>
            <Button onClick={() => setMode(null)}>Cancel</Button>
            <Button
              variant="primary"
              disabled={busy}
              onClick={() => {
                const done = mode === 'favorite' ? favorite(machineId, note.trim(), gpu ?? null, dph ?? null) : ignore(machineId, note.trim(), gpu ?? null)
                void done.then((ok) => {
                  if (ok) setMode(null)
                })
              }}
            >
              {mode === 'favorite' ? 'Favorite' : 'Ignore'}
            </Button>
          </>
        }
      >
        <p className="text-[13px] text-muted">
          {mode === 'favorite'
            ? `Machine ${machineId}${gpu ? ` (${gpu})` : ''} is picked first when its price is within 15% of the cheapest offer, in all RulZ apps. Nothing running is changed.`
            : `Machine ${machineId}${gpu ? ` (${gpu})` : ''} is hidden from every vast.ai search in all RulZ apps until you un-ignore it in Settings. Nothing running is stopped or destroyed.`}
        </p>
        <div className="mt-3">
          <Field label="Note (optional)">
            <Input aria-label="Note (optional)" value={note} maxLength={NOTE_MAX} placeholder={mode === 'favorite' ? 'For example: fast download' : 'For example: slow download'} onChange={(e) => setNote(e.target.value)} />
          </Field>
        </div>
      </Dialog>
    </>
  )
}
