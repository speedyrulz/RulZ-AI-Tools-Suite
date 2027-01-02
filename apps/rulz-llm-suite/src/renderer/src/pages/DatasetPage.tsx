// Dataset generator (0.74.0): a prompt template over a list of inputs with one or more models; keep, reject or edit each
// output, then export the kept ones as training data for RulZ LLM Trainer.
import { Check, Database, Download, FileUp, Pencil, Play, Plus, RotateCcw, Square, Trash2, X } from 'lucide-react'
import { memo, useEffect, useMemo, useState } from 'react'
import { toast } from 'sonner'
import {
  datasetProblems,
  droppedText,
  fillTemplate,
  inputColumns,
  itemText,
  MAX_DATASET_MODELS,
  parsePasted,
  type DatasetConfig,
  type DatasetItem,
  type DatasetModel,
  type DatasetRun
} from '@shared/dataset'
import { datasetFlags, undecidedRefusals } from '@shared/datasetFlags'
import { criteriaHash, suggestions } from '@shared/datasetJudge'
import { DatasetJudgeBar, JudgedLine, judgeFilters } from '../components/dataset/DatasetJudge'
import { Badge, Button, Dialog, Field, IconButton, Input, NumberInput, ProgressBar, Select, Switch, Textarea } from '../components/ui'
import { useGrowing } from '../hooks/useGrowing'
import { usePageTarget } from '../hooks/usePageTarget'
import { errorMessage, invoke } from '../lib/api'
import { openFolder } from '../lib/openFolder'
import { cn, relativeTime } from '../lib/format'
import { useDataset, type NewRunDraft } from '../stores/dataset'
import { useModels } from '../stores/models'

const newModel = (modelId = ''): DatasetModel => ({ modelId, temperature: 0.8, topP: null, maxTokens: 1024 })

export function DatasetPage() {
  const list = useDataset((s) => s.list)
  const run = useDataset((s) => s.run)
  const open = useDataset((s) => s.open)
  useEffect(() => void useDataset.getState().init(), [])
  usePageTarget('datasets', (t) => t.id && void open(t.id))
  return (
    <div className="flex h-full">
      <aside className="flex w-64 shrink-0 flex-col border-r border-border bg-panel">
        <div className="flex items-center gap-2 border-b border-border px-4 py-4">
          <Database size={16} className="text-muted" />
          <h1 className="flex-1 font-[family-name:var(--font-display)] text-base font-semibold">Datasets</h1>
          <IconButton size="sm" label="New run" onClick={() => void open(null)}>
            <Plus size={15} />
          </IconButton>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto py-1">
          {list.length === 0 && <p className="px-4 py-3 text-xs text-muted">No runs yet.</p>}
          {list.map((r) => (
            <button
              key={r.id}
              onClick={() => void open(r.id)}
              aria-current={run?.id === r.id ? 'true' : undefined}
              className={cn('block w-full px-4 py-2 text-left', run?.id === r.id ? 'bg-accent-soft/50' : 'hover:bg-hover/50')}
            >
              <div className="truncate text-[13px] font-medium">{r.title}</div>
              <div className="text-[11px] text-faint tabular-nums">
                {r.done}/{r.total} written · {r.kept} kept · {r.status === 'running' || r.status === 'waiting' ? 'running' : relativeTime(r.updatedAt)}
              </div>
            </button>
          ))}
        </div>
      </aside>
      {/* Keyed: a clicked notification can switch the run under an open Delete or Export dialog, which then has to close. */}
      <div className="min-w-0 flex-1 overflow-y-auto">{run ? <RunView key={run.id} run={run} /> : <NewRun />}</div>
    </div>
  )
}

function NewRun() {
  const models = useModels((s) => s.models)
  const activeModelId = useModels((s) => s.activeModelId)
  const create = useDataset((s) => s.create)
  // In the store: a visit to another page must not empty the form.
  const draft = useDataset((s) => s.draft)
  const fresh = (): NewRunDraft => ({
    title: '',
    inputs: [],
    pasted: '',
    source: null,
    config: { template: '{{input}}', systemPrompt: '', models: [newModel(activeModelId ?? '')], samples: 1, thinkingOff: true }
  })
  const { title, inputs, pasted, source, config } = draft ?? fresh()
  // From the store as it is now: a file import answers later than the form was drawn.
  const change = (patch: Partial<NewRunDraft>): void => useDataset.setState((s) => ({ draft: { ...(s.draft ?? fresh()), ...patch } }))
  const setConfig = (to: (c: DatasetConfig) => DatasetConfig): void => change({ config: to((useDataset.getState().draft ?? fresh()).config) })
  const [busy, setBusy] = useState(false)
  // Pasted text: one input per line (until a file is imported).
  const lines = useMemo(() => parsePasted(pasted), [pasted])
  const rows = source ? inputs : lines.rows
  const cols = inputColumns(rows)
  const req = { title, config: { ...config, models: config.models.filter((m) => m.modelId) }, inputs: rows }
  const problems = [...(!source && lines.problem ? [lines.problem] : []), ...datasetProblems(req)]
  const usable = models.filter((m) => !m.remote)
  const total = rows.length * req.config.models.length * config.samples
  const setModel = (i: number, patch: Partial<DatasetModel>): void => setConfig((c) => ({ ...c, models: c.models.map((m, j) => (j === i ? { ...m, ...patch } : m)) }))

  return (
    <div className="mx-auto max-w-3xl space-y-5 px-6 py-6">
      <div>
        <h2 className="text-base font-semibold">New dataset run</h2>
        <p className="text-xs text-muted">
          Runs the prompt over every input with each model. You keep or reject the outputs, then export the kept ones as training data for RulZ LLM Trainer. Runs one output at a time, so chats can still use the model between outputs.
        </p>
      </div>
      <Field label="Name">
        <Input value={title} maxLength={120} placeholder="Customer replies, polite" onChange={(e) => change({ title: e.target.value })} />
      </Field>
      <Field label="Inputs" hint={source ? `${rows.length.toLocaleString()} rows from ${source.split(/[\\/]/).pop()} · columns: ${cols.join(', ')}` : `One input per line (${rows.length.toLocaleString()} so far), or import a .jsonl, .csv or .txt file. Use them in the prompt as {{input}}.`}>
        {source ? (
          <div className="flex items-center gap-2 rounded-md border border-border px-3 py-2 text-xs">
            <span className="min-w-0 flex-1 truncate">{source}</span>
            <Button size="sm" variant="ghost" onClick={() => change({ source: null, inputs: [] })}>
              <X size={13} /> Use pasted lines
            </Button>
          </div>
        ) : (
          <Textarea rows={6} value={pasted} placeholder={'Write a haiku about the sea\nExplain recursion to a child'} onChange={(e) => change({ pasted: e.target.value })} />
        )}
        <div className="mt-1.5">
          <Button
            size="sm"
            variant="ghost"
            onClick={async () => {
              try {
                const r = await invoke('dataset:importInputs')
                if (!r) return
                change({ inputs: r.inputs, source: r.file })
                const c = inputColumns(r.inputs)
                if (c.length && !c.includes('input')) setConfig((x) => (x.template === '{{input}}' ? { ...x, template: `{{${c[0]}}}` } : x))
              } catch (e) {
                toast.error(`Could not read the file: ${errorMessage(e)}`)
              }
            }}
          >
            <FileUp size={13} /> Import a file…
          </Button>
        </div>
      </Field>
      <Field label="Prompt" hint={`The user message. ${cols.length ? `Fields: ${cols.map((c) => `{{${c}}}`).join(' ')}` : ''}`}>
        <Textarea rows={4} className="font-mono text-[12.5px]" value={config.template} onChange={(e) => setConfig((c) => ({ ...c, template: e.target.value }))} />
      </Field>
      {rows[0] && (
        <div className="rounded-md border border-border bg-panel-2 p-3 text-xs">
          <div className="mb-1 text-faint">First prompt</div>
          <div className="whitespace-pre-wrap">{fillTemplate(config.template, rows[0])}</div>
        </div>
      )}
      <Field label="System prompt" hint="Optional; goes into the training rows too.">
        <Textarea rows={2} value={config.systemPrompt} onChange={(e) => setConfig((c) => ({ ...c, systemPrompt: e.target.value }))} />
      </Field>
      <div className="space-y-2">
        <div className="text-xs font-semibold text-faint">Models</div>
        {config.models.map((m, i) => (
          <div key={i} className="grid grid-cols-[1fr_90px_100px_auto] items-end gap-2">
            <Field label={i === 0 ? 'Model' : ''}>
              <Select value={m.modelId} onChange={(e) => setModel(i, { modelId: e.target.value })}>
                <option value="">Choose a model…</option>
                {usable.map((x) => (
                  <option key={x.id} value={x.id}>
                    {x.name}
                    {x.cloud ? ' (OpenRouter)' : ''}
                  </option>
                ))}
              </Select>
            </Field>
            <Field label={i === 0 ? 'Temperature' : ''}>
              <NumberInput value={m.temperature} min={0} max={2} step={0.1} onChange={(v) => setModel(i, { temperature: v ?? 0.8 })} />
            </Field>
            <Field label={i === 0 ? 'Reply tokens' : ''}>
              <NumberInput value={m.maxTokens} min={16} max={32768} step={64} onChange={(v) => setModel(i, { maxTokens: Math.round(v ?? 1024) })} />
            </Field>
            <IconButton label="Remove this model" disabled={config.models.length === 1} onClick={() => setConfig((c) => ({ ...c, models: c.models.filter((_, j) => j !== i) }))}>
              <X size={14} />
            </IconButton>
          </div>
        ))}
        {config.models.length < MAX_DATASET_MODELS && (
          <Button size="sm" variant="ghost" onClick={() => setConfig((c) => ({ ...c, models: [...c.models, newModel()] }))}>
            <Plus size={13} /> Add a model
          </Button>
        )}
      </div>
      <div className="flex flex-wrap items-center gap-6">
        <Field inline label="Outputs per input and model">
          <Select value={String(config.samples)} onChange={(e) => setConfig((c) => ({ ...c, samples: Number(e.target.value) }))}>
            {[1, 2, 3, 4].map((n) => (
              <option key={n} value={n}>
                {n}
              </option>
            ))}
          </Select>
        </Field>
        <Field inline label="Thinking off">
          <Switch checked={config.thinkingOff} onCheckedChange={(v) => setConfig((c) => ({ ...c, thinkingOff: v }))} />
        </Field>
      </div>
      <div className="flex items-center gap-3 border-t border-border pt-4">
        <span className="min-w-0 flex-1 text-xs text-muted">{problems.length ? problems[0] : `${total.toLocaleString()} output${total === 1 ? '' : 's'} to write.`}</span>
        <Button
          variant="primary"
          disabled={!!problems.length || busy}
          onClick={async () => {
            setBusy(true)
            await create(req)
            setBusy(false)
          }}
        >
          <Play size={14} /> Start
        </Button>
      </div>
    </div>
  )
}

type Filter = 'all' | 'undecided' | 'keep' | 'reject' | 'problems' | 'flagged' | 'sugKeep' | 'sugReject' | 'outdated'

function RunView({ run }: { run: DatasetRun }) {
  const models = useModels((s) => s.models)
  const { start, stop, retry, remove, rejectMany } = useDataset.getState()
  const [filter, setFilter] = useState<Filter>('all')
  const [exportOpen, setExportOpen] = useState(false)
  const [confirmDelete, setConfirmDelete] = useState(false)
  const name = (id: string): string => models.find((m) => m.id === id)?.name ?? id
  const done = run.items.filter((i) => i.state === 'done' || i.state === 'error').length
  const running = run.status === 'running' || run.status === 'waiting'
  const judging = !!run.judging && !run.judging.ended
  const flags = useMemo(() => datasetFlags(run.items), [run.items])
  const refusals = useMemo(() => undecidedRefusals(run.items, flags), [run.items, flags])
  const hash = useMemo(() => (run.judge ? criteriaHash(run.judge.criteria) : null), [run.judge])
  const found = useMemo(() => suggestions({ items: run.items, judge: run.judge }), [run.items, run.judge])
  const outdated = useMemo(() => new Set(found.outdated), [found])
  const suggested = useMemo(() => (filter === 'sugKeep' ? new Set(found.keep) : filter === 'sugReject' ? new Set(found.reject) : outdated), [found, outdated, filter])
  const shown = useMemo(
    () =>
      run.items.filter((i) =>
        filter === 'sugKeep' || filter === 'sugReject' || filter === 'outdated' ? suggested.has(i.id) : filter === 'all' ? true : filter === 'undecided' ? i.state === 'done' && i.verdict === null : filter === 'problems' ? i.state === 'error' || i.stopReason === 'length' : filter === 'flagged' ? flags.cutOff.has(i.id) || flags.duplicate.has(i.id) || flags.refusal.has(i.id) : i.verdict === filter
      ),
    [run.items, filter, flags, suggested]
  )
  const byInput = useMemo(() => {
    const m = new Map<number, DatasetItem[]>()
    for (const i of shown) m.set(i.input, [...(m.get(i.input) ?? []), i])
    return [...m.entries()].sort((a, b) => a[0] - b[0])
  }, [shown])
  // The first rows show at once: 200 inputs with several long outputs each held the window for the better part of a second.
  const rows = useGrowing(Math.min(byInput.length, 200), 10, 100)
  const failed = run.items.filter((i) => i.state === 'error' || i.stopReason === 'length')

  return (
    <div className="px-6 py-5">
      <div className="flex flex-wrap items-center gap-2">
        <div className="min-w-0 flex-1">
          <h2 className="truncate text-base font-semibold">{run.title}</h2>
          <p className="text-xs text-muted">
            {run.inputs.length.toLocaleString()} inputs · {run.config.models.map((m) => name(m.modelId)).join(', ')} · {run.config.samples} per input and model
          </p>
        </div>
        {running ? (
          <>
            <Button size="sm" onClick={() => void stop(false)}>
              <Square size={12} /> Stop after this one
            </Button>
            <Button size="sm" variant="ghost" onClick={() => void stop(true)}>
              Stop now
            </Button>
          </>
        ) : (
          run.status !== 'done' && (
            <Button size="sm" variant="primary" disabled={judging} title={judging ? 'Stop the judge first.' : undefined} onClick={() => void start()}>
              <Play size={12} /> {done ? 'Continue' : 'Start'}
            </Button>
          )
        )}
        {failed.length > 0 && !running && (
          <Button size="sm" variant="ghost" title={judging ? 'Stops the judge first.' : undefined} onClick={() => void retry(failed.map((i) => i.id))}>
            <RotateCcw size={12} /> Write {failed.length} failed or cut-off again
          </Button>
        )}
        <Button size="sm" onClick={() => setExportOpen(true)}>
          <Download size={13} /> Export training data…
        </Button>
        <IconButton label="Delete this run" onClick={() => setConfirmDelete(true)}>
          <Trash2 size={14} />
        </IconButton>
      </div>
      <div className="mt-3 flex items-center gap-3">
        <ProgressBar value={run.items.length ? done / run.items.length : 0} className="flex-1" />
        <span className="text-xs text-muted tabular-nums">
          {done}/{run.items.length}
        </span>
      </div>
      {run.note && <p className="mt-1 text-xs text-muted">{run.note}</p>}
      <DatasetJudgeBar key={run.id} run={run} found={found} writing={running} />
      <div className="mt-4 flex flex-wrap items-center gap-1 text-xs">
        {(
          [
            ['all', 'All'],
            ['undecided', 'Undecided'],
            ['keep', 'Kept'],
            ['reject', 'Rejected'],
            ['problems', 'Failed or cut off'],
            ['flagged', 'Flagged'],
            ...judgeFilters(!!run.judge, outdated.size > 0, filter)
          ] as [Filter, string][]
        ).map(([k, label]) => (
          <button key={k} aria-pressed={filter === k} onClick={() => setFilter(k)} className={cn('rounded px-2 py-1', filter === k ? 'bg-hover text-text' : 'text-muted hover:text-text')}>
            {label}
          </button>
        ))}
        {refusals.length > 0 && (
          <Button size="sm" variant="ghost" className="ml-auto" title="Rejects every undecided output that looks like a refusal, in the whole run. Outputs you already kept or rejected stay as they are." onClick={() => void rejectMany(refusals)}>
            <X size={12} /> Reject {refusals.length.toLocaleString()} refusal{refusals.length === 1 ? '' : 's'}
          </Button>
        )}
      </div>
      {filter === 'flagged' && <p className="mt-1 text-xs text-muted">Duplicates, cut-off outputs and outputs that look like a refusal. Duplicates and cut-off outputs need no verdict: the export writes a repeated text at most once per input as a training row and leaves cut-off outputs out.</p>}
      <div className="mt-3 space-y-4">
        {byInput.length === 0 && <p className="py-8 text-center text-sm text-muted">Nothing here.</p>}
        {byInput.slice(0, rows).map(([input, items]) => (
          <div key={input} className="rounded-lg border border-border">
            <div className="border-b border-border bg-panel-2 px-3 py-2 text-xs whitespace-pre-wrap text-muted">
              <span className="text-faint">#{input + 1} </span>
              {fillTemplate(run.config.template, run.inputs[input] ?? {}).slice(0, 600)}
            </div>
            <div className="divide-y divide-border">
              {items.map((it) => (
                <OutputRow key={it.id} item={it} model={name(it.modelId)} many={run.config.models.length > 1 || run.config.samples > 1} duplicate={flags.duplicate.has(it.id)} refusal={flags.refusal.has(it.id)} judge={it.judged ? name(it.judged.model) : ''} outdated={!!it.judged && it.judged.criteria !== hash} />
              ))}
            </div>
          </div>
        ))}
        {byInput.length > 200 && <p className="text-center text-xs text-muted">Showing the first 200 inputs. Use the filters to narrow the list.</p>}
      </div>
      <ExportDialog run={run} suggestedRejects={found.reject.length} open={exportOpen} onClose={() => setExportOpen(false)} />
      <Dialog
        open={confirmDelete}
        onOpenChange={setConfirmDelete}
        title="Delete this run?"
        description="Its inputs and outputs are deleted. Training data you exported stays where you saved it."
        footer={
          <>
            <Button variant="ghost" onClick={() => setConfirmDelete(false)}>
              Cancel
            </Button>
            <Button
              variant="danger"
              onClick={() => {
                setConfirmDelete(false)
                void remove(run.id)
              }}
            >
              Delete
            </Button>
          </>
        }
      />
    </div>
  )
}

/** Memoized: every finished output and every verdict makes a new run object, but only the changed item is new in it. */
const OutputRow = memo(function OutputRow({ item, model, many, duplicate, refusal, judge, outdated }: { item: DatasetItem; model: string; many: boolean; duplicate: boolean; refusal: boolean; judge: string; outdated: boolean }) {
  const live = useDataset((s) => s.live[item.id])
  const mark = useDataset((s) => s.mark)
  const [editing, setEditing] = useState<string | null>(null)
  const text = item.state === 'running' ? (live ?? '') : itemText(item)
  return (
    <div className="flex gap-3 px-3 py-2.5">
      <div className="min-w-0 flex-1">
        {many && (
          <div className="mb-1 text-[11px] text-faint">
            {model} · output {item.sample + 1}
            {item.tokensPerSecond ? ` · ${item.tokensPerSecond.toFixed(1)} tok/s` : ''}
          </div>
        )}
        {editing !== null ? (
          <div className="space-y-1.5">
            <Textarea rows={6} aria-label="Edit reply" value={editing} onChange={(e) => setEditing(e.target.value)} autoFocus />
            <div className="flex justify-end gap-1.5">
              {item.edited !== null && (
                <Button size="sm" variant="ghost" onClick={() => (void mark(item.id, { edited: null }), setEditing(null))}>
                  Back to the model's text
                </Button>
              )}
              <Button size="sm" variant="ghost" onClick={() => setEditing(null)}>
                Cancel
              </Button>
              <Button size="sm" variant="primary" onClick={() => (void mark(item.id, { edited: editing, verdict: 'keep' }), setEditing(null))}>
                Save and keep
              </Button>
            </div>
          </div>
        ) : (
          <div className={cn('text-[13px] whitespace-pre-wrap', item.verdict === 'reject' && 'text-muted line-through decoration-faint')}>
            {item.state === 'pending' ? <span className="text-faint">Waiting…</span> : text || <span className="text-faint">{item.state === 'running' ? 'Writing…' : 'No text'}</span>}
          </div>
        )}
        <div className="mt-1 flex flex-wrap gap-1.5">
          {item.edited !== null && <Badge tone="accent">Edited</Badge>}
          {item.error && <Badge tone="danger">{item.error}</Badge>}
          {item.stopReason === 'length' && <Badge tone="warn">Cut off at the reply limit</Badge>}
          {duplicate && (
            <span title="The same text as an earlier output for this input. The export never writes it as a training row more than once.">
              <Badge>Duplicate</Badge>
            </span>
          )}
          {refusal && <Badge tone="warn">Looks like a refusal</Badge>}
          {item.state === 'stopped' && <Badge>Stopped</Badge>}
        </div>
        {editing === null && <JudgedLine item={item} judge={judge} outdated={outdated} />}
      </div>
      {item.state === 'done' && editing === null && (
        <div className="flex shrink-0 items-start gap-0.5">
          <IconButton size="sm" label={item.verdict === 'keep' ? 'Kept (click to undo)' : 'Keep'} active={item.verdict === 'keep'} onClick={() => void mark(item.id, { verdict: item.verdict === 'keep' ? null : 'keep' })}>
            <Check size={14} />
          </IconButton>
          <IconButton size="sm" label={item.verdict === 'reject' ? 'Rejected (click to undo)' : 'Reject'} active={item.verdict === 'reject'} onClick={() => void mark(item.id, { verdict: item.verdict === 'reject' ? null : 'reject' })}>
            <X size={14} />
          </IconButton>
          <IconButton size="sm" label="Edit" onClick={() => setEditing(itemText(item))}>
            <Pencil size={13} />
          </IconButton>
        </div>
      )}
    </div>
  )
})

function ExportDialog({ run, suggestedRejects, open, onClose }: { run: DatasetRun; suggestedRejects: number; open: boolean; onClose: () => void }) {
  const [undecided, setUndecided] = useState(false)
  const kept = run.items.filter((i) => i.verdict === 'keep').length
  const und = run.items.filter((i) => i.state === 'done' && i.verdict === null).length
  return (
    <Dialog
      open={open}
      onOpenChange={(o) => !o && onClose()}
      title="Export training data"
      description="Writes train.jsonl (kept outputs, your edited text where you edited; a text that repeats for the same input is written once), pairs.jsonl (each kept output over each rejected one for the same input, and your edits over the model's text) and manifest.json into a new folder, in the format RulZ LLM Trainer reads. A text you kept is never used as the rejected side. Email addresses are replaced; cut-off outputs are left out on both sides."
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button
            variant="primary"
            onClick={async () => {
              try {
                const r = await invoke('dataset:export', run.id, { undecided })
                if (!r) return
                onClose()
                toast.success(`Exported ${r.train} training row${r.train === 1 ? '' : 's'} and ${r.pairs} pair${r.pairs === 1 ? '' : 's'}.`, {
                  description: droppedText(r.dropped) || undefined,
                  action: { label: 'Open folder', onClick: () => void openFolder(r.outDir) }
                })
              } catch (e) {
                toast.error(errorMessage(e))
              }
            }}
          >
            <Download size={14} /> Choose a folder…
          </Button>
        </>
      }
    >
      <div className="space-y-3 p-5 text-sm">
        <p>
          {kept} kept · {und} undecided
        </p>
        <Field inline label="Also export the undecided outputs" hint="As training rows, except copies of a text you rejected. Pairs still need a kept and a rejected output, or an edit.">
          <Switch checked={undecided} onCheckedChange={setUndecided} />
        </Field>
        {undecided && suggestedRejects > 0 && <p className="text-xs text-muted">{suggestedRejects.toLocaleString()} of the undecided outputs {suggestedRejects === 1 ? 'is' : 'are'} suggested to be rejected and would be exported too: a suggestion counts only once you accept it.</p>}
      </div>
    </Dialog>
  )
}
