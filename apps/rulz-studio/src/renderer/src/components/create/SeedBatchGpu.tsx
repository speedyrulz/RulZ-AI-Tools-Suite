import { Dices } from 'lucide-react'
import { useEffect, useState } from 'react'
import { MAX_SEED } from '@shared/types'
import { MAX_BATCH, SEED_MODE_LABELS, effectiveGpu, gpuOptions, parseSeed, serverSummary } from '../../lib/create'
import { combinationsOf } from '../../lib/wildcards'
import { useCreate } from '../../stores/create'
import { usePresets } from '../../stores/presets'
import { selectOnlineIds, useServers } from '../../stores/servers'
import { Card, Field, IconButton, Input, NumberInput, Segmented } from '../ui'

/** What committing a typed seed does: an error, or the seed to set and whether the mode must become Fixed (a typed seed is ignored in Random mode). */
export function seedCommit(
  draft: string,
  current: number,
  mode: string
): { error: true } | { error: false; seed: number; toFixed: boolean } {
  const n = parseSeed(draft)
  if (n === null) return { error: true }
  return { error: false, seed: n, toFixed: mode === 'random' && n !== current }
}

function SeedField() {
  const seed = useCreate((s) => s.seed)
  const setSeed = useCreate((s) => s.setSeed)
  const setSeedMode = useCreate((s) => s.setSeedMode)
  const rollSeed = useCreate((s) => s.rollSeed)
  const [draft, setDraft] = useState(String(seed))
  const [error, setError] = useState(false)
  useEffect(() => {
    setDraft(String(seed))
    setError(false)
  }, [seed])
  const commit = (): void => {
    const r = seedCommit(draft, seed, useCreate.getState().seedMode)
    if (r.error) setError(true)
    else {
      setError(false)
      if (r.toFixed) setSeedMode('fixed')
      setSeed(r.seed)
    }
  }
  return (
    <div className="flex items-start gap-2">
      <div className="min-w-0 flex-1">
        <Input
          aria-label="Seed"
          inputMode="numeric"
          className="font-mono tabular-nums"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={commit}
          onKeyDown={(e) => {
            if (e.key === 'Enter') commit()
          }}
        />
        {error && <p className="mt-1 text-xs text-danger-text">A whole number from 0 to {MAX_SEED}</p>}
      </div>
      <IconButton label="Roll a new random seed" className="border border-border bg-panel-2" onClick={rollSeed}>
        <Dices size={16} />
      </IconButton>
    </div>
  )
}

export function SeedBatchGpu() {
  const seedMode = useCreate((s) => s.seedMode)
  const setSeedMode = useCreate((s) => s.setSeedMode)
  const count = useCreate((s) => s.count)
  const setCount = useCreate((s) => s.setCount)
  const gpu = useCreate((s) => s.gpu)
  const setGpu = useCreate((s) => s.setGpu)
  const prompt = useCreate((s) => String(s.values.prompt ?? ''))
  const before = useCreate((s) => s.before)
  const after = useCreate((s) => s.after)
  const wildcards = useCreate((s) => s.wildcards)
  const pickMode = useCreate((s) => s.pickMode)
  const lists = usePresets((s) => s.lists)
  // Every combination: the prompt's combinations decide how many pictures there are, not this field
  const combos = combinationsOf({ prompt, before, after, wildcards, pickMode, lists })
  const servers = useServers((s) => s.servers)
  const statuses = useServers((s) => s.statuses)
  const online = selectOnlineIds({ servers, statuses })
  const options = gpuOptions(servers, statuses)
  const sum = serverSummary(servers, statuses)
  return (
    <Card title="Seed, batch and card">
      <div className="space-y-4">
        <Field label="Seed">
          <SeedField />
        </Field>
        <Segmented
          label="Seed mode"
          value={seedMode}
          options={(['random', 'fixed', 'increment'] as const).map((m) => ({ value: m, label: SEED_MODE_LABELS[m] }))}
          onChange={setSeedMode}
        />
        <Field
          label="Pictures in this batch"
          hint={
            combos === null
              ? `1 to ${MAX_BATCH}`
              : combos > MAX_BATCH
                ? `Every combination decides, and the prompt has more than ${MAX_BATCH}. Take out some options.`
                : `Every combination decides: ${combos} ${combos === 1 ? 'picture' : 'pictures'}.`
          }
        >
          <NumberInput
            ariaLabel="Pictures in this batch"
            className="w-24"
            value={combos === null ? count : Math.min(combos, 999)}
            min={1}
            max={MAX_BATCH}
            step={1}
            disabled={combos !== null}
            onCommit={setCount}
          />
        </Field>
        <Field
          label="Card"
          hint={online.length < sum.total ? `${sum.text}. Both quietly uses the one that is up.` : undefined}
        >
          <Segmented
            label="Card"
            value={effectiveGpu(gpu, online)}
            options={options}
            onChange={setGpu}
          />
        </Field>
      </div>
    </Card>
  )
}
