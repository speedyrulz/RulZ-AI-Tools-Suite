import { AlertTriangle, ArrowDown, ArrowUp, Loader2, Plus, RefreshCw, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { GRID_MAX_VALUES, GRID_MIN_VALUES } from '@shared/grid'
import { filterModels, modelsError } from '../../lib/grid'
import { useGrid } from '../../stores/grid'
import { Button, IconButton, Input } from '../ui'

/** The list editor of a Model file sweep: the chosen files in column order, and a searchable picker of the files on disk. */
export function ModelFilesEditor() {
  const models = useGrid((s) => s.models)
  const available = useGrid((s) => s.availableModels)
  const loading = useGrid((s) => s.loadingModels)
  const loadError = useGrid((s) => s.modelsLoadError)
  const add = useGrid((s) => s.addModelFile)
  const remove = useGrid((s) => s.removeModelFile)
  const move = useGrid((s) => s.moveModelFile)
  const reload = useGrid((s) => s.loadAvailableModels)
  const [search, setSearch] = useState('')

  useEffect(() => {
    if (useGrid.getState().availableModels === null) void useGrid.getState().loadAvailableModels()
  }, [])

  const err = modelsError(models)
  const full = models.length >= GRID_MAX_VALUES
  const shown = filterModels(available ?? [], search).filter((n) => !models.includes(n))

  return (
    <div className="space-y-4">
      <div>
        <p className="text-[13px] font-medium">Columns</p>
        {models.length === 0 ? (
          <p className="mt-1 text-[13px] text-muted">No file chosen yet. Pick {GRID_MIN_VALUES} to {GRID_MAX_VALUES} below, for example a model and its quantized copies.</p>
        ) : (
          <ol className="mt-2 space-y-1.5">
            {models.map((m, i) => (
              <li key={m} className="flex items-center gap-2 rounded-lg border border-border bg-panel-2 px-3 py-1.5">
                <span className="w-5 shrink-0 text-xs text-faint tabular-nums">{i + 1}</span>
                <span className="min-w-0 flex-1 text-[13px] break-all" title={m}>
                  {m}
                </span>
                <IconButton label={`Move ${m} up`} disabled={i === 0} onClick={() => move(i, -1)}>
                  <ArrowUp size={14} />
                </IconButton>
                <IconButton label={`Move ${m} down`} disabled={i === models.length - 1} onClick={() => move(i, 1)}>
                  <ArrowDown size={14} />
                </IconButton>
                <IconButton label={`Remove ${m}`} onClick={() => remove(i)}>
                  <Trash2 size={14} />
                </IconButton>
              </li>
            ))}
          </ol>
        )}
        {err && models.length > 0 && (
          <p className="mt-2 flex items-start gap-1.5 text-[13px] text-danger-text">
            <AlertTriangle size={14} className="mt-0.5 shrink-0" />
            {err}
          </p>
        )}
      </div>
      <div>
        <div className="flex items-center gap-2">
          <Input aria-label="Search model files" placeholder="Search model files" value={search} onChange={(e) => setSearch(e.target.value)} />
          <Button size="sm" disabled={loading} onClick={() => void reload()}>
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
        <ul className="mt-2 max-h-56 space-y-1 overflow-y-auto" aria-label="Model files on disk">
          {shown.map((n) => (
            <li key={n}>
              <button
                type="button"
                disabled={full}
                onClick={() => add(n)}
                className="flex w-full items-center gap-2 rounded-lg px-3 py-1.5 text-left text-[13px] hover:bg-panel-2 disabled:cursor-not-allowed disabled:opacity-45"
              >
                <Plus size={14} className="shrink-0" />
                <span className="min-w-0 break-all">{n}</span>
              </button>
            </li>
          ))}
          {!loading && available !== null && shown.length === 0 && (
            <li className="px-3 py-1.5 text-[13px] text-muted">{available.length === 0 ? 'No .safetensors files found in diffusion_models.' : 'No file matches.'}</li>
          )}
        </ul>
        <p className="mt-2 text-xs text-faint tabular-nums">
          {models.length} of {GRID_MAX_VALUES} files. {full ? 'The list is full.' : 'Click a file to add it as the next column.'}
        </p>
      </div>
    </div>
  )
}
