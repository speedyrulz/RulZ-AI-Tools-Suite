import { AlertTriangle, Info, ListPlus, Loader2, OctagonAlert, Plus, RefreshCw, Shuffle, Undo2, X } from 'lucide-react'
import { useId, useState, type ReactNode } from 'react'
import { GRID_MAX_VALUES, type GridJob } from '@shared/grid'
import {
  ADD_SAME_TEXT,
  ADD_TEXT,
  addOffReason,
  addStartReason,
  addTypedPrompt,
  addTypedSeed,
  addTypedValues,
  bigText,
  columnLabels,
  draftOf,
  fieldsOff,
  fullText,
  isChanged,
  planText
} from '../../lib/addTo'
import { addSeed, axisLabelShort, axisYLabelShort, filterModels, loraFileNotes, promptHeader } from '../../lib/grid'
import { useAddTo } from '../../stores/addTo'
import { useApp } from '../../stores/app'
import { useGrid } from '../../stores/grid'
import { PlanPoints } from '../grid/PlanPoints'
import { Badge, Button, Checkbox, Dialog, Input } from '../ui'

/** A folder can hold very many files; the search finds the rest. */
const SHOWN_MAX = 100

/** "Add to this sweep" on Results. */
export function AddToSweepButton({ job }: { job: GridJob }) {
  const reason = useGrid((s) => addOffReason(s.grids, job))
  return (
    <Button size="sm" disabled={reason !== null} title={reason ?? 'Start a new sweep with more or other values, prompts or seeds, and copy the images that exist'} onClick={() => useAddTo.getState().open(job)}>
      <ListPlus size={14} />
      Add to this sweep
    </Button>
  )
}

interface Chip {
  text: string
  /** The full text, when `text` is a short form. */
  full?: string
  /** Not in the old sweep. */
  added: boolean
}

/** The values of one list, each with a button that takes it out. */
function Chips({ chips, onRemove }: { chips: Chip[]; onRemove: (i: number) => void }) {
  if (chips.length === 0) return <p className="text-xs text-muted">Nothing left.</p>
  return (
    <ul className="flex flex-wrap gap-1.5">
      {chips.map((c, i) => (
        <li key={i} className="max-w-full">
          <Badge tone={c.added ? 'accent' : 'neutral'} className="max-w-full pr-1 tabular-nums">
            <span className="truncate" title={c.full}>
              {c.text}
            </span>
            {c.added && <span className="font-normal">(new)</span>}
            <button type="button" aria-label={`Remove ${c.text}`} title="Remove" className="shrink-0 rounded-full p-0.5 hover:bg-hover" onClick={() => onRemove(i)}>
              <X size={12} />
            </button>
          </Badge>
        </li>
      ))}
    </ul>
  )
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  const id = useId()
  return (
    <section aria-labelledby={id} className="space-y-1.5">
      <h3 id={id} className="font-medium">
        {title}
      </h3>
      {children}
    </section>
  )
}

/** A field with its Add button. Enter adds too. `off`: why nothing can be added now. */
function AddField({ label, placeholder, value, off, button = 'Add', onType, onAdd, children }: { label: string; placeholder: string; value: string; off: string | null; button?: string; onType: (v: string) => void; onAdd: () => string | null; children?: ReactNode }) {
  const [error, setError] = useState<string | null>(null)
  const add = (): void => setError(onAdd())
  return (
    <>
      <div className="flex items-center gap-2">
        <Input
          aria-label={label}
          placeholder={placeholder}
          value={value}
          disabled={off !== null}
          onChange={(e) => {
            setError(null)
            onType(e.target.value)
          }}
          onKeyDown={(e) => {
            if (e.key !== 'Enter' || e.nativeEvent.isComposing) return
            e.preventDefault()
            add()
          }}
        />
        <Button size="sm" disabled={off !== null} title={off ?? undefined} onClick={add}>
          <Plus size={14} />
          {button}
        </Button>
        {children}
      </div>
      {off && <p className="text-xs text-muted">{off}</p>}
      {!off && error && (
        <p className="text-xs break-words text-danger-text" role="alert">
          {error}
        </p>
      )}
    </>
  )
}

/** The files of the server that can become a column. */
function FilePicker({ kind, files, onAdd }: { kind: 'modelFile' | 'loraFile'; files: string[]; onAdd: (name: string) => void }) {
  const loras = useApp((s) => s.capabilities?.loras ?? null)
  const loraError = useApp((s) => s.capabilitiesError)
  const models = useGrid((s) => s.availableModels)
  const modelError = useGrid((s) => s.modelsLoadError)
  const reachable = useApp((s) => !!s.status?.reachable)
  const [search, setSearch] = useState('')
  const [listed, error, what] = kind === 'loraFile' ? [loras, loraError, 'LoRA files'] : [models, modelError, 'model files']
  const full = fullText(files.length, GRID_MAX_VALUES, 'files')
  const matching = filterModels((listed ?? []).filter((n) => !files.includes(n)), search, Infinity)
  return (
    <>
      <div className="flex items-center gap-2">
        <Input aria-label={`Search ${what}`} placeholder={`Search ${what} to add`} value={search} onChange={(e) => setSearch(e.target.value)} />
        <Button size="sm" onClick={() => void (kind === 'loraFile' ? useApp.getState().refreshCapabilities() : useGrid.getState().loadAvailableModels())}>
          <RefreshCw size={14} />
          Refresh
        </Button>
      </div>
      {full && <p className="text-xs text-muted">{full}</p>}
      {error && <p className="text-xs break-words text-danger-text">{error}</p>}
      <ul className="max-h-36 overflow-y-auto rounded-lg border border-border" aria-label={`The server's ${what}`}>
        {matching.slice(0, SHOWN_MAX).map((n) => (
          <li key={n}>
            <button
              type="button"
              disabled={full !== null}
              title={full ?? undefined}
              className="flex w-full items-center gap-2 px-3 py-1 text-left hover:bg-panel-2 disabled:cursor-not-allowed disabled:opacity-45"
              onClick={() => onAdd(n)}
            >
              <Plus size={14} className="shrink-0" />
              <span className="min-w-0 break-all">{n}</span>
            </button>
          </li>
        ))}
        {matching.length === 0 && <li className="px-3 py-1 text-muted">{listed !== null ? 'No other file matches.' : !reachable ? 'Connect to ComfyUI on the Server page to see its files.' : error ? 'The list could not be read.' : 'Reading the list.'}</li>}
        {matching.length > SHOWN_MAX && <li className="px-3 py-1 text-xs text-muted">{matching.length - SHOWN_MAX} more. Search to find them.</li>}
      </ul>
    </>
  )
}

/** The lists of the new sweep, how many images are copied and made, and what is in the way. One for the whole app (see App.tsx). */
export function AddToSweepDialog() {
  const s = useAddTo()
  const grids = useGrid((g) => g.grids)
  const busy = useGrid((g) => g.starting)
  const { job, draft, typed, plan } = s
  const reason = job ? addStartReason({ ...s, job, grids, busy }) : null
  const changed = job !== null && isChanged(job, draft)
  const was = job ? draftOf(job) : null
  const off = fieldsOff(draft)
  // A new key gives the fields a fresh start, so an old "is in the list already" goes with the text it was about.
  const [undone, setUndone] = useState(0)
  const kind = job?.request.axis.kind
  const yLabel = job ? axisYLabelShort(job) : null
  const big = plan ? bigText(plan.cells) : null
  const without = <T,>(list: T[], i: number): T[] => list.filter((_, k) => k !== i)

  const values = (side: 'values' | 'valuesY', name: string): ReactNode =>
    was && (
      <>
        <Chips chips={draft[side].map((v) => ({ text: String(v), added: !was[side].includes(v) }))} onRemove={(i) => s.edit({ [side]: without(draft[side], i) })} />
        <AddField
          label={`New values of ${name}`}
          placeholder="For example 0.25, 0.75"
          value={typed[side]}
          off={off[side]}
          onType={(v) => s.type({ [side]: v })}
          onAdd={() => {
            const next = addTypedValues(draft[side], typed[side])
            if (next.error !== null) return next.error
            s.edit({ [side]: next.values })
            s.type({ [side]: '' })
            return null
          }}
        />
      </>
    )

  return (
    <Dialog
      open={job !== null}
      onOpenChange={(o) => {
        if (!o) s.close()
      }}
      title="Add to this sweep"
      footer={
        <>
          {plan && plan.blocks.length > 0 && (
            <Button disabled={s.checking || s.starting} title={s.checking ? 'The sweep is being checked.' : undefined} onClick={() => void s.check()}>
              <RefreshCw size={14} />
              Check again
            </Button>
          )}
          <Button onClick={() => (s.starting ? void useGrid.getState().cancelTwoGpuStart() : s.close())}>Cancel</Button>
          <Button variant="primary" disabled={reason !== null} title={reason ?? undefined} onClick={() => void s.start()}>
            {s.starting && <Loader2 size={14} className="animate-spin" />}
            Start new sweep
          </Button>
        </>
      }
    >
      {job && was && (
        <div className="space-y-4 text-[13px]">
          <p>{ADD_TEXT}</p>
          <fieldset key={undone} disabled={s.starting} className="min-w-0 space-y-4">
            <Section title={axisLabelShort(job)}>
              {kind === 'modelFile' || kind === 'loraFile' ? (
                <>
                  <Chips
                    chips={columnLabels(job, draft).map((text, i) => ({ text, full: draft.files[i], added: !was.files.includes(draft.files[i]) }))}
                    onRemove={(i) => s.edit({ files: without(draft.files, i) })}
                  />
                  {kind === 'loraFile' &&
                    // A file the server does not list is told by the check.
                    loraFileNotes(draft.files, job.request.recipe, job.request.axis.loraIndex, null).map((n) => (
                      <p key={n} className="flex items-start gap-1.5 text-xs break-words text-warn-text">
                        <AlertTriangle size={14} className="mt-px shrink-0" />
                        <span className="min-w-0">{n}</span>
                      </p>
                    ))}
                  <FilePicker kind={kind} files={draft.files} onAdd={(n) => s.edit({ files: [...draft.files, n] })} />
                </>
              ) : (
                values('values', axisLabelShort(job))
              )}
            </Section>
            {yLabel && <Section title={yLabel}>{values('valuesY', yLabel)}</Section>}
            <Section title="Prompts">
              <Chips
                chips={draft.prompts.map((p) => ({ text: promptHeader(p), full: p, added: !was.prompts.includes(p) }))}
                onRemove={(i) => s.edit({ prompts: without(draft.prompts, i) })}
              />
              <AddField
                label="New prompt"
                placeholder="New prompt"
                value={typed.prompt}
                off={off.prompt}
                onType={(prompt) => s.type({ prompt })}
                onAdd={() => {
                  const next = addTypedPrompt(draft.prompts, typed.prompt)
                  if (next.error !== null) return next.error
                  s.edit({ prompts: next.prompts })
                  s.type({ prompt: '' })
                  return null
                }}
              />
            </Section>
            <Section title="Seeds">
              <Chips chips={draft.seeds.map((v) => ({ text: String(v), added: !was.seeds.includes(v) }))} onRemove={(i) => s.edit({ seeds: without(draft.seeds, i) })} />
              <AddField
                label="New seed"
                placeholder="New seed"
                value={typed.seed}
                off={off.seed}
                onType={(seed) => s.type({ seed })}
                onAdd={() => {
                  const next = addTypedSeed(draft.seeds, typed.seed)
                  if (next.error !== null) return next.error
                  s.edit({ seeds: next.seeds })
                  s.type({ seed: '' })
                  return null
                }}
              >
                {off.seed === null && (
                  <Button size="sm" onClick={() => s.edit({ seeds: addSeed(draft.seeds) })}>
                    <Shuffle size={14} />
                    Add random
                  </Button>
                )}
              </AddField>
            </Section>
            {changed && (
              <Button
                size="sm"
                variant="ghost"
                onClick={() => {
                  s.undo()
                  setUndone(undone + 1)
                }}
              >
                <Undo2 size={14} />
                Undo all changes
              </Button>
            )}
          </fieldset>
          <div className="space-y-3 border-t border-border pt-3" aria-live="polite">
            {s.checking && (
              <p className="flex items-center gap-1.5 text-muted">
                <Loader2 size={14} className="animate-spin" />
                Checking the sweep and its files.
              </p>
            )}
            {plan && plan.cells > 0 && <p className="font-medium tabular-nums">{planText(grids, job, plan)}</p>}
            {plan && <PlanPoints plan={plan} ticks={s.ticks} onTick={s.tick} />}
            {plan && plan.blocks.length === 0 && big && (
              <Checkbox checked={s.big} onChange={s.setBig}>
                {big}
              </Checkbox>
            )}
            {s.error && (
              <p className="flex items-start gap-1.5 break-words text-danger-text" role="alert">
                <OctagonAlert size={16} className="mt-px shrink-0" />
                <span className="min-w-0">{s.error}</span>
              </p>
            )}
            {reason && !s.checking && <p className="text-xs text-muted">{reason}</p>}
          </div>
          <p className="flex items-start gap-2 text-xs text-muted">
            <Info size={14} className="mt-px shrink-0" />
            <span>{ADD_SAME_TEXT}</span>
          </p>
        </div>
      )}
    </Dialog>
  )
}
