import { ArrowDown, ArrowUp, Plus, RefreshCw, Trash2 } from 'lucide-react'
import { toast } from 'sonner'
import { MAX_LORA_MERGE_INPUTS } from '@shared/loraMerge'
import { LORA_WEIGHT_LIMIT, addRow, moveRow, namedRows, removeRow, setRow, type LoraRow } from '../../lib/loraMerge'
import { useRowFocus } from '../../lib/rowFocus'
import { rowKey } from '../../lib/rowKeys'
import { useLoraMerge } from '../../stores/loraMerge'
import { Button, Card, IconButton, NumberInput } from '../ui'
import { ModelSelect } from '../merge/controls'
import { BlockStrengths } from './BlockStrengths'

function Weight({ label, value, onChange }: { label: string; value: number; onChange: (v: number) => void }) {
  return (
    <div className="flex items-center gap-3">
      <input
        type="range"
        aria-label={label}
        min={-2}
        max={2}
        step={0.05}
        value={Math.min(2, Math.max(-2, value))}
        onChange={(e) => onChange(Number(e.target.value))}
        className="h-5 min-w-0 flex-1 cursor-pointer accent-accent"
      />
      <NumberInput
        ariaLabel={`${label}, number`}
        value={Number(value.toFixed(4))}
        onCommit={onChange}
        min={-LORA_WEIGHT_LIMIT}
        max={LORA_WEIGHT_LIMIT}
        step={0.05}
        className="h-8 w-24"
      />
    </div>
  )
}

function Row({ row, index, input, count, list }: { row: LoraRow; index: number; input: number; count: number; list: string[] }) {
  const patchRows = useLoraMerge((s) => s.patchRows)
  const n = index + 1
  return (
    <li data-row={rowKey(row)} className="rounded-lg border border-border bg-panel-2 p-3">
      <div className="flex items-center gap-2">
        <span className="w-5 shrink-0 text-center text-xs text-faint tabular-nums">{n}</span>
        <div className="min-w-0 flex-1">
          <ModelSelect
            label={`LoRA ${n}`}
            value={row.name}
            options={list}
            placeholder="Choose a LoRA"
            onChange={(name) => {
              if (name !== row.name && row.blocks) toast.info(`The block strengths of LoRA ${n} were set for the other file, so they are back at 1.`)
              patchRows((r) => setRow(r, index, { name }))
            }}
          />
        </div>
        <IconButton data-act="up" label={`Move LoRA ${n} up`} disabled={index === 0} onClick={() => patchRows((r) => moveRow(r, index, -1))}>
          <ArrowUp size={16} />
        </IconButton>
        <IconButton data-act="down" label={`Move LoRA ${n} down`} disabled={index === count - 1} onClick={() => patchRows((r) => moveRow(r, index, 1))}>
          <ArrowDown size={16} />
        </IconButton>
        <IconButton data-act="remove" label={`Remove LoRA ${n}`} onClick={() => patchRows((r) => removeRow(r, index))}>
          <Trash2 size={16} />
        </IconButton>
      </div>
      <div className="mt-3 pl-7 lg:max-w-md">
        <div className="mb-1 text-xs text-muted">Weight</div>
        <Weight label={`Weight of LoRA ${n}`} value={row.weight} onChange={(weight) => patchRows((r) => setRow(r, index, { weight }))} />
      </div>
      {row.name && <BlockStrengths row={row} index={index} input={input} />}
    </li>
  )
}

export function InputsCard() {
  const rows = useLoraMerge((s) => s.rows)
  const list = useLoraMerge((s) => s.list)
  const listLoading = useLoraMerge((s) => s.listLoading)
  const listError = useLoraMerge((s) => s.listError)
  const loadList = useLoraMerge((s) => s.loadList)
  const patchRows = useLoraMerge((s) => s.patchRows)
  const full = rows.length >= MAX_LORA_MERGE_INPUTS
  const rowFocus = useRowFocus(rows.map(rowKey).join())
  return (
    <div ref={rowFocus.ref} onClickCapture={rowFocus.onClickCapture} tabIndex={-1} role="group" aria-label="LoRAs to merge">
    <Card
      title="LoRAs to merge"
      description="Each LoRA's change is multiplied by its weight and the results are added up. To shrink a single LoRA, choose Shrink to a smaller rank below and pick just that one. One LoRA can also be saved again with other block strengths."
      actions={
        <div className="flex items-center gap-2">
          <IconButton label="Reload the LoRA list" disabled={listLoading} onClick={() => void loadList()}>
            <RefreshCw size={16} className={listLoading ? 'animate-spin' : undefined} />
          </IconButton>
          <Button size="sm" data-fallback disabled={full} onClick={() => patchRows(addRow)}>
            <Plus size={14} />
            Add LoRA
          </Button>
        </div>
      }
    >
      {listError && <p className="mb-3 text-[13px] text-danger-text">The LoRA list could not be read: {listError}</p>}
      {!listError && !listLoading && list.length === 0 && <p className="mb-3 text-[13px] text-muted">No LoRA files were found.</p>}
      <ul className="space-y-3">
        {rows.map((r, i) => (
          <Row key={rowKey(r)} row={r} index={i} input={namedRows(rows.slice(0, i)).length} count={rows.length} list={list} />
        ))}
      </ul>
      {full && <p className="mt-2 text-xs text-faint">At most {MAX_LORA_MERGE_INPUTS} LoRAs.</p>}
    </Card>
    </div>
  )
}
