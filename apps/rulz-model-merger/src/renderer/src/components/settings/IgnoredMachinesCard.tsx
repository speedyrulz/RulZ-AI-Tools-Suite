import { EyeOff, Star } from 'lucide-react'
import { useEffect } from 'react'
import type { VastMachine } from '@shared/quant'
import { useMachines } from '../../stores/ignored'
import { Button, Card } from '../ui'

const APP_NAME: Record<string, string> = {
  'rulz-trainer': 'RulZ AI Trainer',
  'music-trainer': 'RulZ Music Trainer',
  'training-captioner': 'Training Captioner',
  'model-merger': 'Model Merger',
  'llm-suite': 'LLM Suite'
}

function dateOf(iso: string): string {
  return /^\d{4}-\d{2}-\d{2}/.test(iso) ? iso.slice(0, 10) : 'unknown date'
}

function Row({ m, favorite, busy, onRemove }: { m: VastMachine; favorite: boolean; busy: boolean; onRemove: () => void }) {
  return (
    <li className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border px-3 py-2 text-xs">
      <div className="min-w-0 space-y-0.5">
        <p className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <span className="inline-flex items-center gap-1.5 font-medium tabular-nums">
            {favorite ? <Star size={13} className="fill-accent text-accent" /> : <EyeOff size={13} />}
            Machine {m.machineId}
          </span>
          {m.gpu && <span className="text-muted">{m.gpu}</span>}
          {favorite && m.dph !== null && <span className="tabular-nums text-muted">${m.dph.toFixed(2)} per hour seen</span>}
          <span className="tabular-nums text-faint">{dateOf(m.added)}</span>
          {m.app && <span className="text-faint">Added in {APP_NAME[m.app] ?? m.app}</span>}
        </p>
        {m.note && <p className="break-words text-muted">{m.note}</p>}
      </div>
      <Button size="sm" variant="ghost" aria-label={`${favorite ? 'Remove favorite' : 'Un-ignore'} machine ${m.machineId}`} disabled={busy} onClick={onRemove}>
        {favorite ? 'Remove favorite' : 'Un-ignore'}
      </Button>
    </li>
  )
}

/** The shared lists of favorite and ignored vast.ai machines (docs/vast-ignore-contract.md). */
export function IgnoredMachinesCard() {
  const list = useMachines((s) => s.list)
  const busy = useMachines((s) => s.busy)
  const load = useMachines((s) => s.load)
  const unignore = useMachines((s) => s.unignore)
  const unfavorite = useMachines((s) => s.unfavorite)
  useEffect(() => {
    void load()
  }, [load])
  const favorites = list?.favorites ?? []
  const ignored = list?.ignored ?? []
  return (
    <Card title="vast.ai machines" description="Favorites are picked first when their price is within 15% of the cheapest offer. Ignored machines are never offered. The lists are shared by all RulZ apps.">
      {list?.error && <p className="mb-3 text-[13px] break-words text-danger-text">{list.error}</p>}
      <h3 className="mb-2 text-[13px] font-medium">Favorites</h3>
      {favorites.length === 0 ? (
        <p className="mb-4 text-[13px] text-muted">No favorite machines.</p>
      ) : (
        <ul className="mb-4 space-y-2">
          {favorites.map((m) => (
            <Row key={m.machineId} m={m} favorite busy={busy} onRemove={() => void unfavorite(m.machineId)} />
          ))}
        </ul>
      )}
      <h3 className="mb-2 text-[13px] font-medium">Ignored</h3>
      {ignored.length === 0 ? (
        <p className="text-[13px] text-muted">No machines are ignored.</p>
      ) : (
        <ul className="space-y-2">
          {ignored.map((m) => (
            <Row key={m.machineId} m={m} favorite={false} busy={busy} onRemove={() => void unignore(m.machineId)} />
          ))}
        </ul>
      )}
    </Card>
  )
}
