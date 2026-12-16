import { AlertTriangle } from 'lucide-react'
import { useState } from 'react'
import { GRID_MAX_VALUES, GRID_MIN_VALUES, type GridAxisKind } from '@shared/grid'
import { cn } from '../../lib/format'
import { PER_BLOCK_UNAVAILABLE_TEXT, perBlockState } from '../../lib/merge'
import {
  AXIS_RANGE,
  activeBlockInputs,
  blockGroups,
  blockListVerified,
  blockRange,
  blockShortName,
  UNVERIFIED_BLOCKS_TEXT,
  dropStaleBlockKeys,
  otherBlockKeys,
  parseValues,
  setBlockKeys,
  staleBlockKeys,
  toggleBlockKey,
  valuesAreGenerated,
  valuesError
} from '../../lib/grid'
import { useApp } from '../../stores/app'
import { useGrid } from '../../stores/grid'
import { useMerge } from '../../stores/merge'
import { Badge, Button, Field, Input, NumberInput } from '../ui'

/** The first setting ('x', across) or the second one ('y', down). Both use the same editor. */
export type AxisSide = 'x' | 'y'

const CHIP = 'inline-flex h-7 min-w-7 items-center justify-center rounded-md border px-1.5 text-xs font-medium tabular-nums transition-colors disabled:cursor-not-allowed disabled:opacity-45'

/** From, To, Steps and the value list of one setting, with the "own values are kept" rule, and the block choice for Block ratio. */
export function AxisValuesEditor({ side, kind }: { side: AxisSide; kind: GridAxisKind }) {
  const axisKey = useGrid((s) => (side === 'x' ? s.axisKey : s.axisYKey))
  const from = useGrid((s) => (side === 'x' ? s.from : s.fromY))
  const to = useGrid((s) => (side === 'x' ? s.to : s.toY))
  const steps = useGrid((s) => (side === 'x' ? s.steps : s.stepsY))
  const valuesText = useGrid((s) => (side === 'x' ? s.valuesText : s.valuesTextY))
  const setRange = useGrid((s) => (side === 'x' ? s.setRange : s.setRangeY))
  const setValuesText = useGrid((s) => (side === 'x' ? s.setValuesText : s.setValuesTextY))
  const fillFromRange = useGrid((s) => (side === 'x' ? s.fillFromRange : s.fillFromRangeY))
  const models = useGrid((s) => s.models)
  const label = side === 'x' ? 'Values' : 'Values (second setting)'
  // The user's own values are kept when the range changes; this offers to replace them.
  const ownValues = !valuesAreGenerated({ axisKey, models: side === 'x' ? models : [], from, to, steps, valuesText })
  const err = valuesError(kind, valuesText)
  const range = AXIS_RANGE[kind]

  return (
    <div className="space-y-4">
      {kind === 'blockRatio' && <BlockPicker side={side} />}
      <div className="grid grid-cols-3 gap-3">
        <Field label="From">
          <NumberInput ariaLabel={side === 'y' ? 'From (second setting)' : undefined} value={from} min={range.min} max={range.max} step={0.05} onCommit={(v) => setRange({ from: v })} />
        </Field>
        <Field label="To">
          <NumberInput ariaLabel={side === 'y' ? 'To (second setting)' : undefined} value={to} min={range.min} max={range.max} step={0.05} onCommit={(v) => setRange({ to: v })} />
        </Field>
        <Field label="Steps">
          <NumberInput ariaLabel={side === 'y' ? 'Steps (second setting)' : undefined} value={steps} min={GRID_MIN_VALUES} max={GRID_MAX_VALUES} step={1} onCommit={(v) => setRange({ steps: v })} />
        </Field>
      </div>
      <Field
        label={label}
        hint={`${GRID_MIN_VALUES} to ${GRID_MAX_VALUES} values, separated by commas, from ${range.min} to ${range.max}. Edit the list to use your own.`}
      >
        <Input aria-label={label} className="tabular-nums" value={valuesText} aria-invalid={err !== null} onChange={(e) => setValuesText(e.target.value)} />
      </Field>
      {err ? (
        <p className="flex items-start gap-1.5 text-[13px] text-danger-text">
          <AlertTriangle size={14} className="mt-0.5 shrink-0" />
          {err}
        </p>
      ) : (
        <p className="text-xs text-faint tabular-nums">
          {parseValues(valuesText).values.length} {side === 'x' ? 'columns' : 'rows'}
        </p>
      )}
      {ownValues && (
        <div className="flex flex-wrap items-center gap-3">
          <p className="text-xs text-muted">Your own values are kept. Use Fill from range to replace them.</p>
          <Button size="sm" onClick={fillFromRange}>
            Fill from range
          </Button>
        </div>
      )}
    </div>
  )
}

/** Which blocks take the value of a Block ratio setting. Only the blocks this model really has are offered. */
export function BlockPicker({ side }: { side: AxisSide }) {
  const recipe = useMerge((s) => s.recipe)
  const check = useMerge((s) => s.check)
  const checking = useMerge((s) => s.checking)
  const checkError = useMerge((s) => s.checkError)
  const setPage = useApp((s) => s.setPage)
  const keys = useGrid((s) => (side === 'x' ? s.blockKeys : s.blockKeysY))
  // otherBlockKeys gives the same list while nothing changes (a new [] on every draw would redraw the page without end).
  const otherKeys = useGrid((s) => otherBlockKeys(s, side))
  const setKeys = useGrid((s) => s.setBlockKeys)
  const active = activeBlockInputs(check, recipe)

  // The Merge page says the same: no block node fits this model, so Per block cannot be used (and Start stays off).
  if (perBlockState(check) === 'unavailable') {
    return (
      <div className="space-y-2 rounded-lg border border-warn/25 bg-warn/10 px-3 py-2 text-[13px] text-warn-text">
        <p>{PER_BLOCK_UNAVAILABLE_TEXT}</p>
        <Button size="sm" onClick={() => setPage('merge')}>
          Go to the Merge page
        </Button>
      </div>
    )
  }

  if (!active) {
    return (
      <div className="space-y-2 rounded-lg border border-warn/25 bg-warn/10 px-3 py-2 text-[13px] text-warn-text">
        <p>
          {checking
            ? 'The Merge page is still checking the files. The blocks of your model will be listed here when it is done.'
            : checkError
              ? `The files could not be checked: ${checkError}`
              : 'The blocks of your model are not known yet. Choose A and B on the Merge page and let it check the files: it lists the blocks this model has, and you pick them here.'}
        </p>
        <Button size="sm" onClick={() => setPage('merge')}>
          Go to the Merge page
        </Button>
      </div>
    )
  }

  const stale = staleBlockKeys(keys, active)
  const groups = blockGroups(active)
  const chosen = keys.length - stale.length
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-[13px] font-medium">Blocks that take the value</span>
        <Badge tone={chosen > 0 ? 'accent' : 'neutral'}>
          {chosen} of {active.length} chosen
        </Badge>
        <span className="text-xs text-faint">The other blocks keep the value they have on the Merge page.</span>
      </div>
      {!blockListVerified(check, recipe) && (
        <p className="flex items-start gap-1.5 text-[13px] text-warn-text">
          <AlertTriangle size={14} className="mt-0.5 shrink-0" />
          {UNVERIFIED_BLOCKS_TEXT}
        </p>
      )}
      {stale.length > 0 && (
        <div className="flex flex-wrap items-center gap-3 text-[13px] text-warn-text">
          <p className="flex items-start gap-1.5">
            <AlertTriangle size={14} className="mt-0.5 shrink-0" />
            {stale.length} chosen block{stale.length === 1 ? ' is' : 's are'} not in this model any more. Start stays off until you remove {stale.length === 1 ? 'it' : 'them'}.
          </p>
          <Button size="sm" onClick={() => setKeys(side, dropStaleBlockKeys(keys, active))}>
            Remove {stale.length === 1 ? 'it' : 'them'}
          </Button>
        </div>
      )}
      <div className="max-h-[320px] space-y-3 overflow-y-auto rounded-lg border border-border bg-panel-2 p-3">
        {groups.map((g) => (
          <BlockGroupRow
            // Another model has other blocks: the range boxes start again.
            key={`${g.name}:${g.inputs.length}`}
            name={g.name}
            inputs={g.inputs}
            keys={keys}
            taken={otherKeys}
            onChange={(next) => setKeys(side, next)}
            active={active}
          />
        ))}
      </div>
    </div>
  )
}

function BlockGroupRow({
  name,
  inputs,
  keys,
  taken,
  active,
  onChange
}: {
  name: string
  inputs: string[]
  keys: string[]
  /** Blocks the other setting already uses: they cannot be chosen twice. */
  taken: string[]
  active: string[]
  onChange: (keys: string[]) => void
}) {
  const [lo, setLo] = useState(0)
  const [hi, setHi] = useState(Math.max(0, inputs.length - 1))
  const free = inputs.filter((i) => !taken.includes(i))
  const allOn = free.length > 0 && free.every((i) => keys.includes(i))
  const names = inputs.map((i) => blockShortName(i, name))
  return (
    <div>
      <div className="mb-1.5 flex flex-wrap items-center gap-2">
        <h4 className="font-mono text-xs font-medium">
          {name} <span className="text-faint">({inputs.length})</span>
        </h4>
        <Button size="sm" disabled={free.length === 0} onClick={() => onChange(setBlockKeys(keys, inputs, !allOn, active, taken))}>
          {allOn ? `Clear all of ${name}` : `All of ${name}`}
        </Button>
        {inputs.length > 2 && (
          <div className="flex flex-wrap items-center gap-1.5 text-xs text-muted">
            <span>Range</span>
            <select aria-label={`${name} range from`} className="h-7 rounded-md border border-border bg-panel px-1.5 text-xs" value={lo} onChange={(e) => setLo(Number(e.target.value))}>
              {names.map((n, i) => (
                <option key={i} value={i}>
                  {n}
                </option>
              ))}
            </select>
            <span>to</span>
            <select aria-label={`${name} range to`} className="h-7 rounded-md border border-border bg-panel px-1.5 text-xs" value={hi} onChange={(e) => setHi(Number(e.target.value))}>
              {names.map((n, i) => (
                <option key={i} value={i}>
                  {n}
                </option>
              ))}
            </select>
            <Button size="sm" onClick={() => onChange(setBlockKeys(keys, blockRange(inputs, lo, hi), true, active, taken))}>
              Add range
            </Button>
          </div>
        )}
      </div>
      <div className="flex flex-wrap gap-1">
        {inputs.map((i, n) => {
          const on = keys.includes(i)
          const used = taken.includes(i)
          return (
            <button
              key={i}
              type="button"
              aria-pressed={on}
              disabled={used}
              title={used ? `${i} is used by the other setting` : i}
              onClick={() => onChange(toggleBlockKey(keys, i, active))}
              className={cn(CHIP, on ? 'border-accent bg-accent text-accent-fg' : 'border-border bg-panel text-muted hover:bg-hover hover:text-text')}
            >
              {names[n]}
            </button>
          )
        })}
      </div>
    </div>
  )
}
