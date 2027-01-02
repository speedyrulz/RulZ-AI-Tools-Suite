import { ArrowUpCircle, Cloud, Download, Ellipsis, Eye, FilterX, FolderOpen, FolderSearch, Gauge, Globe, Minimize2, Play, RefreshCw, Repeat, Search, Tag, Trash2, X } from 'lucide-react'
import { Fragment, useEffect, useMemo, useRef, useState } from 'react'
import { flushSync } from 'react-dom'
import { toast } from 'sonner'
import { adapterChoices } from '@shared/adapters'
import { isBasalt, isLlamaModel, seesImages } from '@shared/basalt'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import { displayName, labelOf } from '@shared/modelLabels'
import { qualityLine, type QualityMeasurement } from '@shared/quality'
import type { AdapterEntry, LoadConfig, ModelEntry } from '@shared/types'
import { AdapterConvertDialog } from '../components/models/AdapterConvertDialog'
import { BasaltBadge } from '../components/models/BasaltBadge'
import { BenchmarkView } from '../components/models/BenchmarkView'
import { QuantizeDialog } from '../components/models/QuantizeDialog'
import { EstimateView, useEstimate } from '../components/models/EstimateView'
import { LoadSettingsForm } from '../components/models/LoadSettingsForm'
import { ColorDot, FilterSelect, LabelEditor, TagBadges } from '../components/models/ModelLabels'
import { ModeDefaultsEditor, type ModeScope } from '../components/models/ModeDefaultsEditor'
import { Badge, Button, Dialog, DropdownMenu, IconButton, Input, useFocusAfter, type MenuItem } from '../components/ui'
import { useGrowOnScroll } from '../hooks/useGrowOnScroll'
import { usePageTarget } from '../hooks/usePageTarget'
import { errorMessage, invoke, on } from '../lib/api'
import { changeModelsFolder } from '../lib/modelsFolder'
import { openFolder } from '../lib/openFolder'
import { packRows } from '../lib/basaltModels'
import { badgesFor, priceLine, priceShort } from '../lib/cloud'
import { cn, formatBytes, formatTokens, relativeTime } from '../lib/format'
import { appLoadConfig } from '../lib/loadDefaults'
import { activeFilterCount, filterOptions, matchesSearch, passesFilters, useModelFilters } from '../lib/modelFilters'
import { useApp } from '../stores/app'
import { useModels } from '../stores/models'
import { updateSummary, useModelUpdates } from '../stores/modelUpdates'

type SortKey = 'name' | 'size' | 'modified'

export function ModelsPage() {
  const models = useModels((s) => s.models)
  const scanned = useModels((s) => s.scanned)
  const instances = useModels((s) => s.instances)
  const adapters = useModels((s) => s.adapters)
  const rescan = useModels((s) => s.rescan)
  const labels = useModels((s) => s.labels)
  const filters = useModelFilters((s) => s.page)
  const clearFilters = useModelFilters((s) => s.clear)
  const filterCount = activeFilterCount(filters)
  const settings = useApp((s) => s.settings)
  const openPicker = useApp((s) => s.openPicker)
  const [query, setQuery] = useState('')
  const [sort, setSort] = useState<SortKey>('name')
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [scanning, setScanning] = useState(false)
  // Load settings changed in the side panel but not saved, by model: another row must not drop them.
  const drafts = useRef(new Map<string, LoadConfig>())
  const [trashTarget, setTrashTarget] = useState<ModelEntry | null>(null)
  const [adapterTrash, setAdapterTrash] = useState<AdapterEntry | null>(null)
  const [convertOpen, setConvertOpen] = useState(false)
  /** The quantize dialog: open, with the model it was opened for (0.79.0). */
  const [quantize, setQuantize] = useState<{ modelId: string | null } | null>(null)
  const [benchId, setBenchId] = useState<string | null>(null)
  // Set by "Edit label…": the details panel opens with the label's name field focused.
  const [labelFocus, setLabelFocus] = useState(0)
  // The row to focus when the benchmark view has closed.
  const returnTo = useRef<string | null>(null)
  const updates = useModelUpdates((s) => s.report)
  const checkUpdates = useModelUpdates((s) => s.check)
  useEffect(() => void useModelUpdates.getState().init(), [])
  usePageTarget('models', (t) => {
    setBenchId(t.view === 'benchmark' ? (t.id ?? null) : null)
    if (t.view === 'quantize') setQuantize({ modelId: null })
  })
  const updateOf = (id: string) => updates.models.find((u) => u.modelId === id)
  const updateCount = updates.models.filter((u) => u.state === 'updated').length

  const list = useMemo(() => {
    const filtered = models.filter((m) => matchesSearch(m, query, labels) && passesFilters(m, filters, labels))
    // By name: the label's name where there is one, so labelled models sort by what is shown.
    const byName = (a: (typeof models)[number], b: (typeof models)[number]): number =>
      displayName(a, labels).localeCompare(displayName(b, labels), undefined, { numeric: true, sensitivity: 'base' }) || a.id.localeCompare(b.id)
    return [...filtered].sort((a, b) =>
      sort === 'size' ? b.sizeBytes - a.sizeBytes : sort === 'modified' ? b.modifiedAt - a.modifiedAt : byName(a, b)
    )
  }, [models, query, sort, labels, filters])
  const selected = models.find((m) => m.id === selectedId) ?? null
  // Remote models are definitions, not files on this PC: they are listed but not counted in the folder's size.
  const localModels = models.filter((m) => !m.remote && !m.cloud)
  const cloudCount = models.filter((m) => m.cloud).length
  // OpenRouter models are listed last, under their own heading.
  const ordered = useMemo(() => [...list.filter((m) => !m.cloud), ...list.filter((m) => m.cloud)], [list])
  // Only the rows near the visible part: with hundreds of models every letter in the search drew them all again.
  const { shown, rest, showAtLeast } = useGrowOnScroll(ordered.length, 30, 60, 53)
  const totalSize = localModels.reduce((sum, m) => sum + m.sizeBytes + (m.mmproj?.sizeBytes ?? 0), 0)

  const doRescan = async (): Promise<void> => {
    setScanning(true)
    await rescan()
    setScanning(false)
  }

  const benchModel = benchId ? models.find((m) => m.id === benchId) : undefined
  if (benchModel) {
    const back = (): void => {
      returnTo.current = benchModel.id
      showAtLeast(ordered.findIndex((m) => m.id === benchModel.id) + 1)
      setBenchId(null)
    }
    return <BenchmarkView key={benchModel.id} model={benchModel} onBack={back} />
  }

  return (
    <div className="flex h-full">
      <div className="flex min-w-0 flex-1 flex-col">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-2 border-b border-border px-6 py-4">
          {/* The buttons go to a second line before the title has less than this. */}
          <div className="min-w-64 flex-1">
            <h1 className="font-[family-name:var(--font-display)] text-base font-semibold">My Models</h1>
            <div className="truncate text-xs text-muted">
              {updateCount > 0 && <span className="text-accent-text">{updateCount} update{updateCount === 1 ? '' : 's'} on Hugging Face · </span>}
              {localModels.length} {localModels.length === 1 ? 'model' : 'models'} · {formatBytes(totalSize)}{models.length - cloudCount > localModels.length ? ` · ${models.length - cloudCount - localModels.length} on vast.ai` : ''}{cloudCount > 0 ? ` · ${cloudCount} at OpenRouter` : ''} · <span className="font-mono">{settings?.modelsDir}</span>
            </div>
          </div>
          <div className="flex flex-wrap items-center justify-end gap-2">
          <Button size="sm" onClick={() => settings && void openFolder(settings.modelsDir)}>
            <FolderOpen size={14} /> Open folder
          </Button>
          <Button
            size="sm"
            onClick={() => void changeModelsFolder()}
          >
            <FolderSearch size={14} /> Change folder
          </Button>
          <Button size="sm" onClick={() => setConvertOpen(true)}>
            <Repeat size={14} /> Convert PEFT adapter
          </Button>
          <Button size="sm" onClick={() => setQuantize({ modelId: null })}>
            <Minimize2 size={14} /> Quantize
          </Button>
          <Button
            size="sm"
            onClick={() => void checkUpdates()}
            disabled={updates.running}
            title={updates.checkedAt ? `Last checked ${relativeTime(updates.checkedAt)}` : 'Compares your models with their Hugging Face repositories'}
          >
            <ArrowUpCircle size={14} className={updates.running ? 'animate-pulse' : undefined} /> {updates.running ? 'Checking…' : 'Check for updates'}
          </Button>
          <Button size="sm" onClick={() => void doRescan()} disabled={scanning}>
            <RefreshCw size={14} className={scanning ? 'animate-spin' : undefined} /> Rescan
          </Button>
          </div>
        </div>

        <div className="flex items-center gap-3 px-6 py-3">
          <div className="relative w-72">
            <Search size={13} className="absolute top-1/2 left-2.5 -translate-y-1/2 text-faint" />
            <Input className="h-8 pl-7.5" placeholder="Search names, labels and tags" value={query} onChange={(e) => setQuery(e.target.value)} />
          </div>
          <div className="flex items-center gap-1 text-xs text-muted">
            Sort:
            {(['name', 'size', 'modified'] as SortKey[]).map((k) => (
              <button
                key={k}
                onClick={() => setSort(k)}
                aria-pressed={sort === k}
                className={cn('rounded px-2 py-1 capitalize', sort === k ? 'bg-hover text-text' : 'hover:text-text')}
              >
                {k}
              </button>
            ))}
          </div>
          <div className="flex-1" />
          {filterCount > 0 && (
            <span className="text-xs text-muted tabular-nums">
              {list.length} of {models.length} shown
            </span>
          )}
          {filterCount > 0 && (
            <Button size="sm" variant="ghost" onClick={() => clearFilters('page')}>
              <FilterX size={13} /> Clear {filterCount === 1 ? 'filter' : `${filterCount} filters`}
            </Button>
          )}
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto px-6 pb-6">
          {!scanned ? (
            <div className="py-16 text-center text-sm text-muted">Scanning models…</div>
          ) : models.length === 0 ? (
            <div className="py-16 text-center text-sm text-muted">
              No .gguf or .basalt models found in this folder.
              <div className="mt-4 flex flex-wrap justify-center gap-2">
                <Button variant="primary" onClick={() => useApp.getState().setPage('discover')}>
                  <Download size={15} /> Find a model to download
                </Button>
                <Button onClick={() => void changeModelsFolder()}>
                  <FolderSearch size={15} /> Change folder
                </Button>
              </div>
            </div>
          ) : (
            /* The fixed columns take 560px: narrower than this the model names had no room at all, so the table scrolls. */
            <table className="w-full min-w-[740px] table-fixed border-separate border-spacing-0 text-[13px]">
              <thead className="sticky top-0 z-10 bg-bg text-left text-xs text-faint">
                <tr>
                  <th className="border-b border-border py-2 pl-3 font-medium">Model</th>
                  <th className="w-28 border-b border-border py-2 font-medium">Architecture</th>
                  <th className="w-20 border-b border-border py-2 font-medium">Params</th>
                  <th className="w-24 border-b border-border py-2 font-medium">Quant</th>
                  <th className="w-20 border-b border-border py-2 font-medium">Context</th>
                  <th className="w-20 border-b border-border py-2 text-right font-medium">Size</th>
                  <th className="w-28 border-b border-border py-2" />
                </tr>
                <tr>
                  <th className="border-b border-border py-1.5 pr-3 pl-3 font-normal">
                    <div className="flex gap-1">
                      {/* Only where the models differ (a filter that is set always shows, to clear it). */}
                      {(['source', 'tag', 'vision'] as const)
                        .filter((k) => filters[k] || filterOptions(models, k, labels).length > (k === 'tag' ? 0 : 1))
                        .map((k) => (
                          <FilterSelect key={k} list="page" filterKey={k} models={models} showName className="w-0 max-w-48 flex-1" />
                        ))}
                    </div>
                  </th>
                  <th className="border-b border-border py-1.5 pr-1.5 font-normal">
                    <FilterSelect list="page" filterKey="arch" models={models} className="w-full" />
                  </th>
                  <th className="border-b border-border py-1.5 pr-1.5 font-normal">
                    <FilterSelect list="page" filterKey="params" models={models} className="w-full" />
                  </th>
                  <th className="border-b border-border py-1.5 pr-1.5 font-normal">
                    <FilterSelect list="page" filterKey="quant" models={models} className="w-full" />
                  </th>
                  <th className="border-b border-border py-1.5 pr-1.5 font-normal">
                    <FilterSelect list="page" filterKey="context" models={models} className="w-full" />
                  </th>
                  <th className="border-b border-border py-1.5 pr-1.5 font-normal">
                    <FilterSelect list="page" filterKey="size" models={models} className="w-full" />
                  </th>
                  <th className="border-b border-border py-1.5 pr-2 text-right font-normal">
                    {filterCount > 0 && (
                      <IconButton size="sm" label="Clear filters" onClick={() => clearFilters('page')}>
                        <FilterX size={14} />
                      </IconButton>
                    )}
                  </th>
                </tr>
              </thead>
              <tbody>
                {list.length === 0 && (
                  <tr>
                    <td colSpan={7} className="py-12 text-center text-sm text-muted">
                      No models match your search and filters.{' '}
                      {filterCount > 0 && (
                        <button className="text-accent-text hover:underline" onClick={() => clearFilters('page')}>
                          Clear filters
                        </button>
                      )}
                    </td>
                  </tr>
                )}
                {ordered.slice(0, shown).map((m, idx) => {
                  const inst = instances.find((i) => i.modelId === m.id)
                  const fits = m.cloud ? [] : adapterChoices(m, adapters)
                  const firstCloud = !!m.cloud && ordered.findIndex((x) => x.cloud) === idx
                  const label = labelOf(labels, m.id)
                  return (
                    <Fragment key={m.id}>
                    {firstCloud && (
                      <tr>
                        <td colSpan={7} className="border-b border-border pt-5 pb-2 pl-3 text-xs font-semibold text-faint">
                          OpenRouter <span className="font-normal tabular-nums">· {cloudCount}</span>
                        </td>
                      </tr>
                    )}
                    <tr
                      ref={(el) => {
                        if (!el || returnTo.current !== m.id) return
                        returnTo.current = null
                        el.focus()
                      }}
                      onClick={() => setSelectedId(m.id)}
                      // Keyboard: Tab reaches each row, Enter or Space opens its details (the mouse does it with a click).
                      tabIndex={0}
                      aria-current={selectedId === m.id ? 'true' : undefined}
                      aria-label={`${label?.name || m.name}: show details and settings`}
                      onKeyDown={(e) => {
                        if (e.target !== e.currentTarget) return
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault()
                          setSelectedId(m.id)
                        } else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
                          e.preventDefault()
                          // A held key can be faster than the rows that follow.
                          if (e.key === 'ArrowDown' && idx === shown - 1) flushSync(() => showAtLeast(shown + 60))
                          const row = e.key === 'ArrowDown' ? e.currentTarget.nextElementSibling : e.currentTarget.previousElementSibling
                          ;(row instanceof HTMLTableRowElement && row.tabIndex === 0 ? row : null)?.focus()
                        }
                      }}
                      className={cn('group cursor-default focus-visible:outline-offset-[-2px]', selectedId === m.id ? 'bg-accent-soft/50' : 'hover:bg-hover/50')}
                    >
                      <td className="border-b border-border py-2 pr-3 pl-3">
                        <div className="flex items-center gap-1.5">
                          <ColorDot color={label?.color} />
                          <span className="truncate font-medium" title={label?.name ? `${label.name} (${m.name})` : m.name}>
                            {label?.name || m.name}
                          </span>
                          <TagBadges label={label} max={3} />
                          {(seesImages(m) || m.cloud?.info.vision) && <Eye size={12} className="shrink-0 text-muted" aria-label="Takes images" />}
                          {m.cloud && (
                            <Badge>
                              <Globe size={11} /> OpenRouter
                            </Badge>
                          )}
                          {m.remote && (
                            <Badge>
                              <Cloud size={11} /> vast.ai
                            </Badge>
                          )}
                          {isBasalt(m) && <BasaltBadge />}
                          {inst && <Badge tone={inst.status === 'ready' ? 'ok' : 'accent'}>{inst.status === 'ready' ? (m.cloud ? 'Connected' : 'Loaded') : m.cloud ? 'Connecting' : 'Loading'}</Badge>}
                          {m.error && <Badge tone="danger">Unreadable</Badge>}
                          {updateOf(m.id)?.state === 'updated' && (
                            <span title={updateSummary(updateOf(m.id)!)}>
                              <Badge tone="accent">
                                <ArrowUpCircle size={11} /> Update
                              </Badge>
                            </span>
                          )}
                          {updateOf(m.id)?.state === 'removed' && (
                            <span title={updateSummary(updateOf(m.id)!)}>
                              <Badge tone="warn">Removed upstream</Badge>
                            </span>
                          )}
                        </div>
                        {label?.name && <div className="truncate text-[11px] text-muted">{m.name}</div>}
                        <div className="truncate text-[11px] text-faint">{m.remote ? 'Runs on a rented instance. Edit it on the vast.ai page.' : m.cloud ? `Runs at OpenRouter. Edit it on the OpenRouter page. ${priceLine(m.cloud.info)}` : m.folder || 'Models folder'}</div>
                        {fits.length > 0 && (
                          <div className="truncate text-[11px] text-faint" title={fits.map((a) => a.name).join(', ')}>
                            Adapters: {fits.map((a) => a.name).join(', ')}
                          </div>
                        )}
                      </td>
                      <td className="truncate border-b border-border py-2 text-muted">{m.info?.architecture ?? '—'}</td>
                      <td className="border-b border-border py-2 text-muted">{m.info?.sizeLabel ?? '—'}</td>
                      <td className="border-b border-border py-2">{m.info?.quantization ? <Badge>{m.info.quantization}</Badge> : '—'}</td>
                      <td className="border-b border-border py-2 text-muted tabular-nums">
                        {m.cloud ? formatTokens(m.cloud.contextLimit) : m.info?.contextLength ? formatTokens(m.info.contextLength) : '—'}
                      </td>
                      <td className="border-b border-border py-2 text-right text-muted tabular-nums">{m.cloud ? priceShort(m.cloud.info) : formatBytes(m.sizeBytes)}</td>
                      <td className="border-b border-border py-2 pr-2">
                        <div className="flex justify-end gap-1" onClick={(e) => e.stopPropagation()}>
                          <Button size="sm" variant="ghost" onClick={() => openPicker(m.id)}>
                            <Play size={12} /> {m.cloud ? 'Use' : 'Load'}
                          </Button>
                          <DropdownMenu
                            trigger={
                              <button className="rounded p-1.5 text-faint hover:bg-hover hover:text-text" aria-label="Model options">
                                <Ellipsis size={14} />
                              </button>
                            }
                            items={[
                              {
                                label: label ? 'Edit label…' : 'Add a label…',
                                icon: <Tag size={13} />,
                                takesFocus: true,
                                onSelect: () => {
                                  setSelectedId(m.id)
                                  setLabelFocus((n) => n + 1)
                                }
                              },
                              ...(!m.remote && !m.cloud
                                ? ([
                                    { label: 'Benchmark load settings…', icon: <Gauge size={13} />, onSelect: () => setBenchId(m.id), disabled: !!m.error, takesFocus: true },
                                    ...(isLlamaModel(m) ? [{ label: 'Quantize…', takesFocus: true, icon: <Minimize2 size={13} />, onSelect: () => setQuantize({ modelId: m.id }), disabled: !!m.error }] : []),
                                    { label: 'Show in Explorer', icon: <FolderOpen size={13} />, onSelect: () => void invoke('shell:showItem', m.path) },
                                    'sep',
                                    { label: 'Move to Recycle Bin…', takesFocus: true, icon: <Trash2 size={13} />, onSelect: () => setTrashTarget(m), danger: true }
                                  ] satisfies (MenuItem | 'sep')[])
                                : [])
                            ]}
                          />
                        </div>
                      </td>
                    </tr>
                    </Fragment>
                  )
                })}
                {shown < ordered.length && <tr {...rest} />}
              </tbody>
            </table>
          )}
          {scanned && adapters.length > 0 && <AdaptersSection adapters={adapters} models={models} onTrash={setAdapterTrash} />}
        </div>
      </div>

      {selected && (
        <ModelDetails key={selected.id} model={selected} drafts={drafts.current} focusLabel={labelFocus} onLabelFocused={() => setLabelFocus(0)} onClose={() => setSelectedId(null)} onBenchmark={() => setBenchId(selected.id)} />
      )}

      <Dialog
        open={!!trashTarget}
        onOpenChange={(o) => !o && setTrashTarget(null)}
        title="Move model to the Recycle Bin?"
        description={trashTarget ? `${trashTarget.files.length === 1 ? '1 file' : `${trashTarget.files.length} files`}, ${formatBytes(trashTarget.sizeBytes)}. You can restore ${trashTarget.files.length === 1 ? 'it' : 'them'} from the Recycle Bin.` : undefined}
        footer={
          <>
            <Button variant="ghost" onClick={() => setTrashTarget(null)}>
              Cancel
            </Button>
            <Button
              variant="danger"
              onClick={async () => {
                const t = trashTarget
                setTrashTarget(null)
                if (!t) return
                try {
                  await invoke('models:trash', t.id)
                  toast.success(`Moved ${t.name} to the Recycle Bin`)
                  if (selectedId === t.id) setSelectedId(null)
                } catch (e) {
                  toast.error(errorMessage(e))
                }
              }}
            >
              Move to Recycle Bin
            </Button>
          </>
        }
      >
        {trashTarget && <div className="px-5 py-3 font-mono text-xs break-all text-muted">{trashTarget.files.join('\n')}</div>}
      </Dialog>

      <Dialog
        open={!!adapterTrash}
        onOpenChange={(o) => !o && setAdapterTrash(null)}
        title="Move adapter to the Recycle Bin?"
        description={adapterTrash ? `${formatBytes(adapterTrash.sizeBytes)}. The file goes to the Recycle Bin, so you can restore it from there.` : undefined}
        footer={
          <>
            <Button variant="ghost" onClick={() => setAdapterTrash(null)}>
              Cancel
            </Button>
            <Button
              variant="danger"
              onClick={async () => {
                const t = adapterTrash
                setAdapterTrash(null)
                if (!t) return
                try {
                  await invoke('adapters:trash', t.id)
                  toast.success(`Moved ${t.name} to the Recycle Bin`)
                } catch (e) {
                  toast.error(errorMessage(e))
                }
              }}
            >
              Move to Recycle Bin
            </Button>
          </>
        }
      >
        {adapterTrash && <div className="px-5 py-3 font-mono text-xs break-all text-muted">{adapterTrash.path}</div>}
      </Dialog>

      <AdapterConvertDialog open={convertOpen} onClose={() => setConvertOpen(false)} />
      <QuantizeDialog open={!!quantize} modelId={quantize?.modelId ?? null} onClose={() => setQuantize(null)} />
    </div>
  )
}

const sameSettings = (a: LoadConfig, b: LoadConfig): boolean => JSON.stringify(a) === JSON.stringify(b)

/** Every LoRA adapter file in the models folder, with what it was trained on. */
function AdaptersSection({ adapters, models, onTrash }: { adapters: AdapterEntry[]; models: ModelEntry[]; onTrash: (a: AdapterEntry) => void }) {
  return (
    <section className="mt-8" aria-labelledby="adapters-heading">
      <h2 id="adapters-heading" className="mb-2 font-[family-name:var(--font-display)] text-[13px] font-semibold">
        Adapters <span className="font-normal text-faint tabular-nums">· {adapters.length}</span>
      </h2>
      <table className="w-full min-w-[640px] table-fixed border-separate border-spacing-0 text-[13px]">
        <thead className="text-left text-xs text-faint">
          <tr>
            <th className="border-b border-border py-2 pl-3 font-medium">Adapter</th>
            <th className="w-28 border-b border-border py-2 font-medium">Architecture</th>
            <th className="w-16 border-b border-border py-2 font-medium">Alpha</th>
            <th className="w-48 border-b border-border py-2 font-medium">Base model</th>
            <th className="w-20 border-b border-border py-2 text-right font-medium">Size</th>
            <th className="w-12 border-b border-border py-2" />
          </tr>
        </thead>
        <tbody>
          {adapters.map((a) => {
            const orphan = !models.some((m) => adapterChoices(m, [a]).length > 0)
            return (
              <tr key={a.id} className="hover:bg-hover/50">
                <td className="border-b border-border py-2 pr-3 pl-3">
                  <div className="truncate font-medium" title={a.id}>
                    {a.name}
                  </div>
                  {a.error ? (
                    <div className="truncate text-[11px] text-danger-text" title={a.error}>
                      Unreadable: {a.error}
                    </div>
                  ) : (
                    orphan && <div className="text-[11px] text-faint">No model with this architecture</div>
                  )}
                </td>
                <td className="truncate border-b border-border py-2 text-muted">{a.architecture || '—'}</td>
                <td className="border-b border-border py-2 text-muted tabular-nums">{a.info?.loraAlpha ?? '—'}</td>
                <td className="truncate border-b border-border py-2 text-muted" title={a.info?.baseModelName}>
                  {a.info?.baseModelName ?? '—'}
                </td>
                <td className="border-b border-border py-2 text-right text-muted tabular-nums">{formatBytes(a.sizeBytes)}</td>
                <td className="border-b border-border py-2 pr-2 text-right">
                  <IconButton size="sm" label="Move to Recycle Bin" onClick={() => onTrash(a)}>
                    <Trash2 size={14} />
                  </IconButton>
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </section>
  )
}

function ModelDetails({ model, drafts, focusLabel, onLabelFocused, onClose, onBenchmark }: { model: ModelEntry; drafts: Map<string, LoadConfig>; focusLabel: number; onLabelFocused: () => void; onClose: () => void; onBenchmark: () => void }) {
  const settings = useApp((s) => s.settings)
  const label = useModels((s) => labelOf(s.labels, model.id))
  const labelRef = useRef<HTMLInputElement>(null)
  useEffect(() => {
    if (!focusLabel) return
    labelRef.current?.scrollIntoView({ block: 'nearest' })
    labelRef.current?.focus()
    // Asked for once: choosing another model later leaves the focus where it is.
    onLabelFocused()
  }, [focusLabel])
  const [config, setShown] = useState<LoadConfig | null>(null)
  /** As they are saved, to tell whether the form holds something new. */
  const [saved, setSaved] = useState<LoadConfig | null>(null)
  const dirty = !!config && !!saved && !sameSettings(config, saved)
  const saveButton = useRef<HTMLButtonElement>(null)
  // Discard changes goes away with the changes.
  useFocusAfter(dirty, () => saveButton.current)
  const edit = (next: LoadConfig): void => {
    setShown(next)
    if (saved && sameSettings(next, saved)) drafts.delete(model.id)
    else drafts.set(model.id, next)
  }
  const showSaved = (c: LoadConfig): void => {
    drafts.delete(model.id)
    setSaved(c)
    setShown(c)
  }
  const [custom, setCustom] = useState(false)
  const [scope, setScope] = useState<ModeScope>('all')
  // Settings can be missing when they failed to load at start-up: the built-in defaults stand in.
  const estimate = useEstimate(model.id, config ?? settings?.defaultLoadConfig ?? DEFAULT_LOAD_CONFIG)

  useEffect(() => {
    // An OpenRouter model has no load settings.
    if (model.cloud) return
    void invoke('models:getDefaults', model.id).then(
      (d) => {
        setSaved(d.config)
        setShown(drafts.get(model.id) ?? d.config)
        setCustom(d.custom)
      },
      (e) => {
        toast.error(`Could not read this model's load settings: ${errorMessage(e)}`)
        if (settings) setShown(drafts.get(model.id) ?? appLoadConfig(model.id))
      }
    )
  }, [model.id])

  // Quality numbers measured after quantizing (kept by path, size and modified time, so a replaced file shows none).
  const [quality, setQuality] = useState<QualityMeasurement | null>(null)
  const measurable = isLlamaModel(model)
  useEffect(() => {
    setQuality(null)
    if (!measurable) return
    let alive = true
    const load = (): void => void invoke('quantize:quality', model.path).then((q) => alive && setQuality(q), () => undefined)
    load()
    // A measurement that ends while this panel is open: asked again each time a file's numbers arrive.
    let seen = 0
    const off = on('quantize:progress', (p) => {
      const n = p.measure?.results.length ?? 0
      if (n !== seen) {
        seen = n
        if (n) load()
      }
    })
    return () => {
      alive = false
      off()
    }
  }, [model.path, model.sizeBytes, model.modifiedAt, measurable])

  const i = model.info
  const cloud = model.cloud
  // What only a .gguf file has; a Basalt pack has rows of its own (packRows).
  const ggufRows: [string, string | undefined][] = [
    ['Chat template', i ? (i.hasChatTemplate ? 'Included' : 'Missing') : undefined],
    ['Vision projector', model.mmproj ? `${model.mmproj.path.split(/[\\/]/).pop()} (${formatBytes(model.mmproj.sizeBytes)})` : undefined],
    ['Built-in MTP layers', model.info?.mtpLayers ? String(model.info.mtpLayers) : undefined],
    ['Draft / MTP file', model.draftSidecar ? `${model.draftSidecar.path.split(/[\\/]/).pop()} (${formatBytes(model.draftSidecar.sizeBytes)})` : undefined],
    ['Files', model.files.length > 1 ? `${model.files.length} shards` : undefined]
  ]
  const rows: [string, string | undefined][] = cloud
    ? [
        ['Provider', 'OpenRouter'],
        ['Slug', cloud.slug],
        ['Price', priceLine(cloud.info)],
        ['Context the app uses', `${cloud.contextLimit.toLocaleString()} of ${cloud.info.contextLength.toLocaleString()}`],
        ['Longest reply', cloud.replyLimit.toLocaleString()],
        ['Features', badgesFor(cloud.info).map((b) => b.label).join(', ') || undefined],
        ['Other apps', cloud.allowApps ? 'May use it' : 'May not use it']
      ]
    : [
    ['Engine', isBasalt(model) ? 'Basalt' : undefined],
    ['Architecture', i?.architecture],
    ['Name in file', i?.name],
    ['Parameters', i?.sizeLabel],
    ['Quantization', i?.quantization],
    ['Measured quality', quality ? qualityLine(quality) : undefined],
    ['Trained context', i?.contextLength?.toLocaleString()],
    ['Layers', i?.blockCount?.toString()],
    ['Embedding size', i?.embeddingLength?.toString()],
    ['Attention heads', i?.headCount !== undefined ? `${i.headCount} (KV ${Math.round((i.headCountKv ?? 0) * 10) / 10})` : undefined],
    ['Experts', i?.expertCount ? `${i.expertUsedCount ?? '?'} of ${i.expertCount} active` : undefined],
    ['Sliding window', i?.slidingWindow?.toLocaleString()],
    ...(isBasalt(model) ? packRows(model) : ggufRows)
  ]

  return (
    <aside className="flex w-[400px] shrink-0 flex-col border-l border-border bg-panel">
      <div className="flex items-start justify-between gap-2 border-b border-border px-5 py-4">
        <div className="min-w-0">
          <div className="flex items-center gap-1.5 text-sm font-semibold break-words">
            <ColorDot color={label?.color} />
            <span className="min-w-0">{label?.name || model.name}</span>
          </div>
          {label?.name && <div className="mt-0.5 text-[11px] break-words text-muted">{model.name}</div>}
          {model.remote ? (
            <div className="mt-0.5 truncate text-[11px] text-faint">Runs on a rented vast.ai instance</div>
          ) : cloud ? (
            <div className="mt-0.5 text-[11px] text-faint">Runs at OpenRouter. Edit it on the OpenRouter page.</div>
          ) : (
            <button className="mt-0.5 truncate text-left text-[11px] text-faint hover:text-text" onClick={() => void invoke('shell:showItem', model.path)}>
              {model.path}
            </button>
          )}
        </div>
        <IconButton size="sm" label="Close" onClick={onClose}>
          <X size={16} />
        </IconButton>
      </div>
      <div className="min-h-0 flex-1 space-y-5 overflow-y-auto px-5 py-4">
        {model.error && <div className="rounded-md border border-danger-border bg-danger-bg p-2 text-xs text-danger-text">{model.error}</div>}
        <LabelEditor ref={labelRef} model={model} />
        {!model.remote && !cloud && <UpdateSection model={model} />}
        <dl className="grid grid-cols-[120px_1fr] gap-x-3 gap-y-1.5 text-xs">
          {rows
            .filter(([, v]) => v)
            .map(([k, v]) => (
              <div key={k} className="contents">
                <dt className="text-faint">{k}</dt>
                <dd className="break-words">{v}</dd>
              </div>
            ))}
        </dl>
        <ModeDefaultsEditor
          modelId={model.id}
          model={model}
          remote={model.remote}
          scope={scope}
          onScope={setScope}
          allView={
            cloud ? (
              <p className="text-xs text-muted">A model at OpenRouter is not loaded on this PC, so it has no load settings. Choose a mode above to set its own sampling and system prompt.</p>
            ) : (
            <>
              <div>
                <div className="mb-3 flex items-center justify-between">
                  <h3 className="text-xs font-semibold text-faint">Default load settings</h3>
                  {custom ? <Badge tone="accent">Custom</Badge> : <Badge>App defaults</Badge>}
                </div>
                {config && <LoadSettingsForm model={model} config={config} onChange={edit} estimate={estimate} remote={model.remote} />}
              </div>
              <EstimateView estimate={estimate} />
            </>
            )
          }
        />
      </div>
      <div className="flex flex-wrap justify-end gap-2 border-t border-border px-5 py-3">
        {scope === 'all' && dirty && (
          <div className="flex w-full items-center justify-between text-xs">
            <span role="status" className="text-warn-text">
              Changes not saved
            </span>
            <button className="text-muted hover:text-text" onClick={() => saved && showSaved(saved)}>
              Discard changes
            </button>
          </div>
        )}
        {cloud && (
          <Button variant="ghost" onClick={() => useApp.getState().setPage('openrouter')}>
            <Globe size={14} /> OpenRouter page
          </Button>
        )}
        {!model.remote && !cloud && (
          <Button variant="ghost" disabled={!!model.error} onClick={onBenchmark}>
            <Gauge size={14} /> Benchmark
          </Button>
        )}
        {scope === 'all' && custom && !cloud && (
          <Button
            variant="ghost"
            onClick={async () => {
              let fresh: LoadConfig
              try {
                await invoke('models:setDefaults', model.id, null)
                // Asked again, because the app defaults do not all apply to every model: a Basalt pack takes no extra llama-server arguments.
                fresh = (await invoke('models:getDefaults', model.id)).config
              } catch (e) {
                return void toast.error(`Could not reset the load settings: ${errorMessage(e)}`)
              }
              setCustom(false)
              showSaved(fresh)
              toast.success('Using app default settings')
            }}
          >
            Reset
          </Button>
        )}
        {scope === 'all' && !cloud && (
          <Button
            ref={saveButton}
            variant="primary"
            disabled={!config}
            onClick={async () => {
              if (!config) return
              try {
                await invoke('models:setDefaults', model.id, config)
              } catch (e) {
                return void toast.error(`Could not save the load settings: ${errorMessage(e)}`)
              }
              setCustom(true)
              // What was sent; an edit made since stays.
              setSaved(config)
              if (drafts.get(model.id) === config) drafts.delete(model.id)
              toast.success('Saved default load settings')
            }}
          >
            Save as default
          </Button>
        )}
      </div>
    </aside>
  )
}

/** Where the model came from on Hugging Face and whether a newer version is there (0.71.0). */
function UpdateSection({ model }: { model: ModelEntry }) {
  const u = useModelUpdates((s) => s.report.models.find((m) => m.modelId === model.id))
  const running = useModelUpdates((s) => s.report.running)
  const queuing = useModelUpdates((s) => s.queuing.includes(model.id))
  const check = useModelUpdates((s) => s.check)
  const download = useModelUpdates((s) => s.downloadUpdate)
  const loaded = useModels((s) => s.instances.some((i) => i.modelId === model.id))
  if (!u) {
    return (
      <div className="flex items-center justify-between gap-2 text-xs">
        <span className="text-muted">Not checked for updates yet.</span>
        <Button size="sm" variant="ghost" disabled={running} onClick={() => void check(model.id)}>
          <ArrowUpCircle size={12} /> Check
        </Button>
      </div>
    )
  }
  const changed = u.files.filter((f) => f.state === 'changed')
  return (
    <div className="space-y-2 rounded-md border border-border p-3 text-xs">
      <div className="flex items-center justify-between gap-2">
        <h3 className="font-semibold text-faint">Hugging Face</h3>
        {u.state === 'updated' ? <Badge tone="accent">Update</Badge> : u.state === 'removed' ? <Badge tone="warn">Removed upstream</Badge> : u.state === 'current' ? <Badge tone="ok">Newest</Badge> : <Badge>Unknown</Badge>}
      </div>
      <a className="block truncate font-mono text-accent-text hover:underline" href={`https://huggingface.co/${u.repo}`} target="_blank" rel="noreferrer">
        {u.repo}
      </a>
      <p className="text-muted">
        {updateSummary(u)} Checked {relativeTime(u.checkedAt)}
        {u.lastModified ? `; the repository last changed ${relativeTime(Date.parse(u.lastModified))}` : ''}.
      </p>
      {changed.length > 0 && (
        <ul className="space-y-0.5 text-muted">
          {changed.map((f) => (
            <li key={f.localPath} className="truncate" title={f.path}>
              {f.path.split('/').pop()}: {formatBytes(f.localBytes)} → {f.remoteBytes !== null ? formatBytes(f.remoteBytes) : '?'}
            </li>
          ))}
        </ul>
      )}
      <div className="flex flex-wrap justify-end gap-1.5">
        <Button size="sm" variant="ghost" disabled={running} onClick={() => void check(model.id)}>
          Check again
        </Button>
        {u.state === 'updated' && (
          <Button size="sm" disabled={queuing || loaded} title={loaded ? 'Unload the model first: Windows does not let a file in use be replaced.' : 'The old files go to the Recycle Bin once the new ones are checked.'} onClick={() => void download(model.id)}>
            <ArrowUpCircle size={12} /> Download update
          </Button>
        )}
      </div>
    </div>
  )
}
