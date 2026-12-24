import { ChevronDown, ChevronRight, RotateCcw } from 'lucide-react'
import { useMemo, useState } from 'react'
import { LORA_BLOCK_LIMIT } from '@shared/loraMerge'
import { cn } from '../../lib/format'
import { blockFamilies, changedBlockCount, resetRowBlocks, rowBlockValue, setRowBlocks, type BlockFamily, type LoraRow } from '../../lib/loraMerge'
import { useLoraMerge } from '../../stores/loraMerge'
import { Button, NumberInput } from '../ui'

function Family({ family, row, index }: { family: BlockFamily; row: LoraRow; index: number }) {
  const patchRows = useLoraMerge((s) => s.patchRows)
  const [all, setAll] = useState(1)
  const set = (keys: string[], v: number): void => patchRows((r) => setRowBlocks(r, index, keys, v))
  const several = family.blocks.length > 1
  return (
    <div>
      {several && (
        <div className="mb-1.5 flex flex-wrap items-center gap-2">
          <h4 className="mr-auto text-xs font-medium">
            {family.label} <span className="text-faint tabular-nums">({family.blocks.length})</span>
          </h4>
          <NumberInput
            ariaLabel={`Strength for all ${family.label.toLowerCase()} of LoRA ${index + 1}`}
            value={all}
            onCommit={setAll}
            min={-LORA_BLOCK_LIMIT}
            max={LORA_BLOCK_LIMIT}
            step={0.05}
            className="h-7 w-[68px] px-2"
          />
          <Button
            size="sm"
            className="h-7 px-2"
            aria-label={`Set all ${family.label.toLowerCase()} of LoRA ${index + 1}`}
            onClick={() =>
              set(
                family.blocks.map((b) => b.key),
                all
              )
            }
          >
            Set all
          </Button>
        </div>
      )}
      <div className={cn('grid gap-x-3 gap-y-1.5', several && 'grid-cols-[repeat(auto-fill,minmax(112px,1fr))]')}>
        {family.blocks.map((b) => {
          const value = rowBlockValue(row, b.key)
          return (
            <div key={b.key} className="flex items-center gap-2" title={`${b.label}: ${b.layers.toLocaleString('en-US')} layers in the result`}>
              <span className={cn('text-xs tabular-nums', several ? 'w-8 shrink-0 text-right' : 'mr-auto font-medium', several && (value === 1 ? 'text-muted' : 'font-semibold'))}>{several ? b.short : b.label}</span>
              <NumberInput
                ariaLabel={`${b.label} of LoRA ${index + 1}`}
                value={value}
                onCommit={(v) => set([b.key], v)}
                min={-LORA_BLOCK_LIMIT}
                max={LORA_BLOCK_LIMIT}
                step={0.05}
                className={cn('h-7 w-[68px] px-2', value !== 1 && 'border-border-strong bg-hover font-semibold')}
              />
            </div>
          )
        })}
      </div>
    </div>
  )
}

/** The strength of each block of one LoRA, folded away. `input` is its position among the rows that have a LoRA. */
export function BlockStrengths({ row, index, input }: { row: LoraRow; index: number; input: number }) {
  const patchRows = useLoraMerge((s) => s.patchRows)
  const blocks = useLoraMerge((s) => s.check?.blocks)
  const checking = useLoraMerge((s) => s.checking)
  const [open, setOpen] = useState(false)
  const families = useMemo(() => blockFamilies(blocks, input), [blocks, input])
  const changed = changedBlockCount(row)
  const Icon = open ? ChevronDown : ChevronRight
  return (
    <div className="mt-2 pl-7">
      <button
        type="button"
        aria-expanded={open}
        aria-label={`Block strengths of LoRA ${index + 1} (${changed} changed)`}
        onClick={() => setOpen((o) => !o)}
        className="inline-flex items-center gap-1 text-[13px] text-muted hover:text-text"
      >
        <Icon size={14} />
        Block strengths <span className="tabular-nums">({changed} changed)</span>
      </button>
      {open && (
        <div className="mt-2 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-xs text-faint">Multiplies the weight for one part of the model. 1 changes nothing, 0 leaves the part out.</p>
            <Button size="sm" variant="ghost" aria-label={`Reset the block strengths of LoRA ${index + 1}`} onClick={() => patchRows((r) => resetRowBlocks(r, index))}>
              <RotateCcw size={14} />
              Reset
            </Button>
          </div>
          {families.length > 0 ? (
            <div className="max-h-[360px] space-y-3 overflow-y-auto rounded-lg border border-border bg-panel p-3">
              {families.map((f) => (
                <Family key={f.id} family={f} row={row} index={index} />
              ))}
            </div>
          ) : (
            <p className="text-[13px] text-muted">
              {checking ? 'Reading the blocks of this LoRA.' : 'The blocks of this LoRA could not be read. See the check below.'}
            </p>
          )}
        </div>
      )}
    </div>
  )
}
