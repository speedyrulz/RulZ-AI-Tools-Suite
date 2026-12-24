import { AlertTriangle, ArrowDown, ArrowUp, Loader2, Plus, RefreshCw, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { GRID_MAX_VALUES, GRID_MIN_VALUES } from '@shared/grid'
import {
  AXIS_RANGE,
  LORA_FILE_STRENGTH_KEY,
  LORA_SLOTS_FULL,
  addModel,
  filterModels,
  loraFileGoneText,
  loraFileNotes,
  loraFileSlots,
  loraFilesError,
  moveModel,
  removeModel,
  resolveAxisOption,
  resolveAxisOptionY
} from '../../lib/grid'
import { useApp } from '../../stores/app'
import { useGrid } from '../../stores/grid'
import { useMerge } from '../../stores/merge'
import { Button, Field, IconButton, Input, NumberInput, SELECT_CLASS } from '../ui'

/** A LoRA folder can hold very many files; the search finds the rest. */
const SHOWN_MAX = 200

/** The list editor of a LoRA file sweep: the slot the files go into, the chosen files in column order, and a searchable
 *  picker of the server's LoRAs (its own spelling of the names, which the start needs). */
export function LoraFilesEditor() {
  const recipe = useMerge((s) => s.recipe)
  const axisKey = useGrid((s) => s.axisKey)
  const axisYKey = useGrid((s) => s.axisYKey)
  const files = useGrid((s) => s.loraFiles)
  const strength = useGrid((s) => s.loraFileStrength)
  const setAxisKey = useGrid((s) => s.setAxisKey)
  const setFiles = useGrid((s) => s.setLoraFiles)
  const setStrength = useGrid((s) => s.setLoraFileStrength)
  const available = useApp((s) => s.capabilities?.loras ?? null)
  const loadError = useApp((s) => s.capabilitiesError)
  const reachable = useApp((s) => !!s.status?.reachable)
  const reload = useApp((s) => s.refreshCapabilities)
  const [search, setSearch] = useState('')
  const [loading, setLoading] = useState(false)

  const opt = resolveAxisOption(recipe, axisKey)
  const slot = opt?.axis.loraIndex ?? null
  const extra = opt?.axis.extraSlot === true
  const swept = resolveAxisOptionY(recipe, axisYKey, axisKey)?.key === LORA_FILE_STRENGTH_KEY
  const slots = loraFileSlots(recipe)
  const gone = opt ? loraFileGoneText(opt.key) : null
  const slotProblem = gone ?? slots.find((s) => s.key === opt?.key)?.problem ?? null
  const own = slot !== null ? recipe.loras[slot] : undefined
  const err = loraFilesError(files)
  const notes = loraFileNotes(files, recipe, slot, available)
  const full = files.length >= GRID_MAX_VALUES
  const matching = filterModels((available ?? []).filter((n) => !files.includes(n)), search, Infinity)
  const shown = matching.slice(0, SHOWN_MAX)
  const range = AXIS_RANGE.loraStrength
  const sweptText = 'The second setting sets the strength.'
  // The strength of a LoRA of the merge is that of its model part, as in every sweep of a LoRA strength.
  const clipText = own && recipe.kind === 'checkpoint' ? ` The text encoder strength stays ${own.clipStrength}${swept ? ', also at 0' : ''}.` : ''
  const ownHint = !extra && own ? `${swept ? sweptText : `They keep its strength on the Merge page: ${own.strength}.`}${clipText}` : undefined

  return (
    <div className="space-y-4">
      <Field label="Where the files go" hint={ownHint}>
        <select aria-label="Where the files go" className={SELECT_CLASS} value={opt?.key} aria-invalid={gone !== null} onChange={(e) => setAxisKey(e.target.value)}>
          {gone && (
            <option value={opt?.key} disabled>
              Choose where the files go
            </option>
          )}
          {slots.map((s) => (
            <option key={s.key} value={s.key} disabled={s.problem !== null}>
              {s.label}
            </option>
          ))}
        </select>
      </Field>
      {slotProblem && (
        <p className="flex items-start gap-1.5 text-[13px] text-danger-text">
          <AlertTriangle size={14} className="mt-0.5 shrink-0" />
          {slotProblem}
        </p>
      )}
      {slots[0].problem && slotProblem !== slots[0].problem && <p className="text-xs text-faint">An extra LoRA is off. {LORA_SLOTS_FULL}</p>}
      {extra && (
        <div className="w-40">
          <Field label="Strength" hint={swept ? sweptText : undefined}>
            <NumberInput ariaLabel="Strength of the LoRA files" value={strength} min={range.min} max={range.max} step={0.05} disabled={swept} onCommit={setStrength} />
          </Field>
        </div>
      )}
      <div>
        <p className="text-[13px] font-medium">Columns</p>
        {files.length === 0 ? (
          <p className="mt-1 text-[13px] text-muted">No file chosen yet. Pick {GRID_MIN_VALUES} to {GRID_MAX_VALUES} below, for example the epochs of one LoRA.</p>
        ) : (
          <ol className="mt-2 space-y-1.5">
            {files.map((f, i) => (
              <li key={f} className="flex items-center gap-2 rounded-lg border border-border bg-panel-2 px-3 py-1.5">
                <span className="w-5 shrink-0 text-xs text-faint tabular-nums">{i + 1}</span>
                <span className="min-w-0 flex-1 text-[13px] break-all" title={f}>
                  {f}
                </span>
                <IconButton label={`Move ${f} up`} disabled={i === 0} onClick={() => setFiles(moveModel(files, i, -1))}>
                  <ArrowUp size={14} />
                </IconButton>
                <IconButton label={`Move ${f} down`} disabled={i === files.length - 1} onClick={() => setFiles(moveModel(files, i, 1))}>
                  <ArrowDown size={14} />
                </IconButton>
                <IconButton label={`Remove ${f}`} onClick={() => setFiles(removeModel(files, i))}>
                  <Trash2 size={14} />
                </IconButton>
              </li>
            ))}
          </ol>
        )}
        {err && files.length > 0 && (
          <p className="mt-2 flex items-start gap-1.5 text-[13px] text-danger-text">
            <AlertTriangle size={14} className="mt-0.5 shrink-0" />
            {err}
          </p>
        )}
        {notes.map((n) => (
          <p key={n} className="mt-2 flex items-start gap-1.5 text-[13px] break-words text-warn-text">
            <AlertTriangle size={14} className="mt-0.5 shrink-0" />
            {n}
          </p>
        ))}
      </div>
      <div>
        <div className="flex items-center gap-2">
          <Input aria-label="Search LoRA files" placeholder="Search LoRA files" value={search} onChange={(e) => setSearch(e.target.value)} />
          <Button
            size="sm"
            disabled={loading || !reachable}
            title={reachable ? undefined : 'Connect to ComfyUI on the Server page first.'}
            onClick={() => {
              setLoading(true)
              void reload().finally(() => setLoading(false))
            }}
          >
            {loading ? <Loader2 size={14} className="animate-spin" /> : <RefreshCw size={14} />}
            Refresh
          </Button>
        </div>
        {loadError && (
          <p className="mt-2 flex items-start gap-1.5 text-[13px] break-words text-danger-text">
            <AlertTriangle size={14} className="mt-0.5 shrink-0" />
            {loadError}
          </p>
        )}
        <ul className="mt-2 max-h-56 space-y-1 overflow-y-auto" aria-label="LoRA files of the server">
          {shown.map((n) => (
            <li key={n}>
              <button
                type="button"
                disabled={full}
                title={full ? 'The list is full.' : undefined}
                onClick={() => setFiles(addModel(files, n))}
                className="flex w-full items-center gap-2 rounded-lg px-3 py-1.5 text-left text-[13px] hover:bg-panel-2 disabled:cursor-not-allowed disabled:opacity-45"
              >
                <Plus size={14} className="shrink-0" />
                <span className="min-w-0 break-all">{n}</span>
              </button>
            </li>
          ))}
          {available === null && !loadError && (
            <li className="px-3 py-1.5 text-[13px] text-muted">{reachable ? 'Reading the list.' : 'Connect to ComfyUI on the Server page to see its LoRA files.'}</li>
          )}
          {available !== null && shown.length === 0 && (
            <li className="px-3 py-1.5 text-[13px] text-muted">{available.length === 0 ? 'The server lists no LoRA files.' : 'No file matches.'}</li>
          )}
        </ul>
        {matching.length > shown.length && (
          <p className="mt-2 text-xs text-faint tabular-nums">
            The first {SHOWN_MAX} of {matching.length} files are shown. Search to find the others.
          </p>
        )}
        <p className="mt-2 text-xs text-faint tabular-nums">
          {files.length} of {GRID_MAX_VALUES} files. {full ? 'The list is full.' : 'Click a file to add it as the next column.'}
        </p>
      </div>
    </div>
  )
}
