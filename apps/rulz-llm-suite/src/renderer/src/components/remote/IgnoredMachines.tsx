import { EyeOff, LoaderCircle, Star } from 'lucide-react'
import { useEffect, useState } from 'react'
import { toast } from 'sonner'
import type { FavoriteMachine, IgnoredMachine, MachineLists } from '@shared/remote'
import { errorMessage, invoke } from '../../lib/api'
import { money } from '../../lib/remote'
import { Button, Dialog, Field, Input } from '../ui'

/** Catalog ids of the RulZ apps that write the shared list, as words. */
const APP_NAMES: Record<string, string> = {
  'rulz-trainer': 'RulZ AI Trainer',
  'music-trainer': 'RulZ Music Trainer',
  'training-captioner': 'Training Captioner',
  'model-merger': 'Model Merger',
  'llm-suite': 'LLM Suite'
}

export function ignoredAppName(app: string): string {
  return app ? (APP_NAMES[app] ?? app) : 'unknown'
}

function dateOf(iso: string): string {
  const d = new Date(iso)
  return Number.isNaN(d.getTime()) ? iso || 'unknown' : d.toLocaleDateString()
}

/** Asks for an optional note, then adds the machine to the shared list. It never stops or destroys an instance. */
export function IgnoreDialog(props: { machineId: number; gpu: string; hostId?: number | null; onClose: () => void; onDone: (list: MachineLists) => void }) {
  return <MarkDialog {...props} kind="ignore" dph={null} />
}

/** Asks for an optional note, then stars the machine; the GPU and the price seen are saved with it. */
export function FavoriteDialog(props: { machineId: number; gpu: string; dph: number | null; hostId?: number | null; onClose: () => void; onDone: (list: MachineLists) => void }) {
  return <MarkDialog {...props} kind="favorite" />
}

function MarkDialog({
  kind,
  machineId,
  gpu,
  dph,
  hostId = null,
  onClose,
  onDone
}: {
  kind: 'ignore' | 'favorite'
  machineId: number
  gpu: string
  dph: number | null
  hostId?: number | null
  onClose: () => void
  onDone: (list: MachineLists) => void
}) {
  const fav = kind === 'favorite'
  const [note, setNote] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const submit = async (): Promise<void> => {
    setBusy(true)
    setError('')
    try {
      const list = await invoke(fav ? 'remote:favoriteMachine' : 'remote:ignoreMachine', { machineId, note: note.trim(), gpu, hostId, dph })
      onDone(list)
      toast.success(fav ? `Machine ${machineId} is a favorite. It is listed first in searches.` : `Machine ${machineId} is on your ignored list.`)
      onClose()
    } catch (e) {
      setError(errorMessage(e))
      setBusy(false)
    }
  }
  return (
    <Dialog
      open
      onOpenChange={(o) => !o && onClose()}
      title={fav ? 'Favorite this machine?' : 'Ignore this machine?'}
      description={
        fav
          ? `Machine ${machineId}${gpu ? ` (${gpu})` : ''} is listed first in every RulZ app's vast.ai search, and Model Merger, which picks a machine by itself, prefers it when it costs at most 15% more.`
          : `Machine ${machineId}${gpu ? ` (${gpu})` : ''} is hidden from every RulZ app's vast.ai search until you un-ignore it. A running instance on it is not stopped.`
      }
      footer={
        <>
          <Button variant="ghost" onClick={onClose} disabled={busy}>
            Cancel
          </Button>
          <Button onClick={() => void submit()} disabled={busy}>
            {busy ? <LoaderCircle size={14} className="animate-spin" /> : fav ? <Star size={14} /> : <EyeOff size={14} />} {fav ? 'Favorite' : 'Ignore'}
          </Button>
        </>
      }
    >
      <form
        className="space-y-3 px-5 py-4"
        onSubmit={(e) => {
          e.preventDefault()
          if (!busy) void submit()
        }}
      >
        <Field label="Note" hint={fav ? 'Optional, up to 200 characters. For example: fast download.' : 'Optional, up to 200 characters. For example: slow download.'}>
          <Input autoFocus value={note} maxLength={200} placeholder="Why" onChange={(e) => setNote(e.target.value)} />
        </Field>
        {error && <div className="text-xs text-danger-text">{error}</div>}
      </form>
    </Dialog>
  )
}

/** Settings: the favorite and the ignored machines, with Remove favorite / Un-ignore. Shared by all RulZ apps. */
export function IgnoredMachinesSection() {
  const [list, setList] = useState<MachineLists | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState<string | null>(null)

  useEffect(() => {
    let alive = true
    invoke('remote:machineLists')
      .then((l) => alive && setList(l))
      .catch((e) => alive && setError(errorMessage(e)))
    return () => {
      alive = false
    }
  }, [])

  const change = async (key: string, channel: 'remote:unignoreMachine' | 'remote:unfavoriteMachine', id: number): Promise<void> => {
    setBusy(key)
    setError('')
    try {
      setList(await invoke(channel, id))
    } catch (e) {
      setError(errorMessage(e))
    } finally {
      setBusy(null)
    }
  }

  return (
    <div className="space-y-4">
      <p className="text-xs text-muted">These lists are shared by all RulZ apps: a machine marked in one is marked in all of them. Entries stay until you remove them.</p>
      {(error || list?.error) && <div className="text-xs text-danger-text">{error || list?.error}</div>}
      {list === null && !error ? (
        <div className="flex items-center gap-2 text-xs text-muted">
          <LoaderCircle size={14} className="animate-spin" /> Reading the lists…
        </div>
      ) : (
        list && (
          <>
            <MachineTable
              title="Favorites"
              empty="No favorite machine."
              rows={list.favorites}
              showPrice
              action="Remove favorite"
              busy={busy}
              onAction={(m) => void change(`f${m.machineId}`, 'remote:unfavoriteMachine', m.machineId)}
              prefix="f"
            />
            <MachineTable
              title="Ignored"
              empty="No machine is ignored."
              rows={list.ignored}
              action="Un-ignore"
              busy={busy}
              onAction={(m) => void change(`i${m.machineId}`, 'remote:unignoreMachine', m.machineId)}
              prefix="i"
            />
          </>
        )
      )}
    </div>
  )
}

function MachineTable({
  title,
  empty,
  rows,
  showPrice,
  action,
  busy,
  onAction,
  prefix
}: {
  title: string
  empty: string
  rows: (IgnoredMachine | FavoriteMachine)[]
  showPrice?: boolean
  action: string
  busy: string | null
  onAction: (m: IgnoredMachine) => void
  prefix: string
}) {
  return (
    <div>
      <h3 className="mb-1 text-xs font-medium">{title}</h3>
      {rows.length === 0 ? (
        <p className="text-sm text-muted">{empty}</p>
      ) : (
        <table className="w-full table-fixed text-[12px]">
          <thead className="text-left text-xs tracking-wide text-faint uppercase">
            <tr>
              <th className="w-20 py-1.5 font-medium">Machine</th>
              <th className="w-28 py-1.5 font-medium">GPU</th>
              {showPrice && <th className="w-20 py-1.5 font-medium">$/hour seen</th>}
              <th className="py-1.5 font-medium">Note</th>
              <th className="w-22 py-1.5 font-medium">Added</th>
              <th className="w-24 py-1.5 font-medium">By</th>
              <th className="w-28" />
            </tr>
          </thead>
          <tbody>
            {rows.map((m) => (
              <tr key={m.machineId} className="border-t border-border/60">
                <td className="py-1.5 tabular-nums">{m.machineId}</td>
                <td className="truncate pr-2" title={m.gpu}>
                  {m.gpu || '—'}
                </td>
                {showPrice && <td className="tabular-nums">{'dph' in m && m.dph !== null ? money(m.dph) : '—'}</td>}
                <td className="truncate pr-2" title={m.note}>
                  {m.note || '—'}
                </td>
                <td className="tabular-nums">{dateOf(m.added)}</td>
                <td className="truncate pr-2" title={ignoredAppName(m.app)}>
                  {ignoredAppName(m.app)}
                </td>
                <td className="py-1 text-right">
                  <Button size="sm" variant="ghost" disabled={busy === `${prefix}${m.machineId}`} onClick={() => onAction(m)}>
                    {action}
                  </Button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  )
}
