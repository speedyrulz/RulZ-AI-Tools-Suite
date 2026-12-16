import { AlertTriangle, ChevronDown, ChevronRight, GitCompareArrows, Loader2, RefreshCw, XCircle } from 'lucide-react'
import { Fragment, useEffect, useMemo } from 'react'
import type { DiffCheck, DiffJob, DiffLayer } from '@shared/diffmap'
import {
  STATE_TEXT,
  cosine,
  currentTicks,
  diffRecipeSummary,
  diffStartReason,
  formatChange,
  formatCosine,
  groupLayers,
  isChanged,
  largestChange,
  netChange,
  nodeInputsFor,
  overview,
  rawChange,
  ratioPreview,
  sortBlocks,
  stateOf,
  summaryText,
  sumsOf,
  type DiffBlock
} from '../../lib/diffmap'
import { cn } from '../../lib/format'
import { formatSize } from '../../lib/loraMerge'
import { formatElapsed } from '../../lib/merge'
import { combineJobIsActive } from '../../lib/combine'
import { extractFraction, extractJobIsActive } from '../../lib/extract'
import { useCombine } from '../../stores/combine'
import { useDiff } from '../../stores/diffmap'
import { useExtract } from '../../stores/extract'
import { useMerge } from '../../stores/merge'
import { Button, CancelButton, Card, Field, Segmented, StatusChip, Tooltip } from '../ui'
import { ModelSelect, SliderField } from '../merge/controls'
import { SourceLine } from '../merge/CheckPanel'

function ModelsCard() {
  const recipe = useDiff((s) => s.recipe)
  const models = useDiff((s) => s.models)
  const loading = useDiff((s) => s.modelsLoading)
  const error = useDiff((s) => s.modelsError)
  const setRecipe = useDiff((s) => s.setRecipe)
  const loadModels = useDiff((s) => s.loadModels)
  const runCheck = useDiff((s) => s.runCheck)
  const folder = recipe.kind === 'diffusion' ? 'models/diffusion_models' : 'models/checkpoints'
  return (
    <Card
      title="Models"
      description="A is the base. B is the model you compare with it: a fine-tune, a saved merge or a quantized copy. Nothing is changed."
      actions={
        <Button
          size="sm"
          disabled={loading}
          onClick={() => {
            void loadModels()
            runCheck()
          }}
        >
          <RefreshCw size={14} className={loading ? 'animate-spin' : undefined} />
          Refresh models
        </Button>
      }
    >
      <div className="space-y-4">
        <Field label="Type of file">
          <Segmented
            label="Type of file"
            value={recipe.kind}
            onChange={(kind) => setRecipe({ kind })}
            options={[
              { value: 'diffusion', label: 'Diffusion model' },
              { value: 'checkpoint', label: 'Full checkpoint' }
            ]}
          />
        </Field>
        <p className="text-xs text-faint">
          {recipe.kind === 'diffusion'
            ? 'A diffusion model is the image network alone (models/diffusion_models).'
            : 'A full checkpoint holds the image network, the text encoder and the VAE (models/checkpoints). Only the diffusion model is compared.'}
        </p>
        {error && <p className="text-[13px] break-words text-danger-text">The model list could not be read: {error}</p>}
        <div className="grid gap-4 lg:grid-cols-2">
          <Field label="A (base model)">
            <ModelSelect
              label="Base model"
              value={recipe.a}
              options={models}
              placeholder="Choose the base model"
              emptyText={loading ? 'Reading the list.' : `No model files were found in ${folder}.`}
              onChange={(a) => setRecipe({ a })}
            />
          </Field>
          <Field label="B (model to compare)">
            <ModelSelect
              label="Model to compare"
              value={recipe.b}
              options={models}
              placeholder="Choose the model to compare"
              emptyText={loading ? 'Reading the list.' : `No model files were found in ${folder}.`}
              onChange={(b) => setRecipe({ b })}
            />
          </Field>
        </div>
      </div>
    </Card>
  )
}

function CheckCard({ check, checking, checkError, ready, storedProblem }: { check: DiffCheck | null; checking: boolean; checkError: string | null; ready: boolean; storedProblem: string | null }) {
  const tightRam = !!check && check.ramNeededBytes !== null && check.ramFreeBytes !== null && check.ramNeededBytes > check.ramFreeBytes
  return (
    <Card title="Check" description="Looks at the file headers before anything is loaded.">
      {!ready && !checking && !checkError && <p className="text-[13px] text-muted">Choose two different models to check them.</p>}
      {checking && (
        <p className="flex items-center gap-2 text-[13px] text-muted">
          <Loader2 size={14} className="animate-spin" />
          Checking the files.
        </p>
      )}
      {checkError && !checking && <p className="text-[13px] break-words text-danger-text">The files could not be checked: {checkError}</p>}
      {check && !checking && (
        <div className="space-y-4">
          <ul className="space-y-2">
            {check.a && <SourceLine letter="A" info={check.a} />}
            {check.b && <SourceLine letter="B" info={check.b} />}
          </ul>
          <dl className="flex flex-wrap gap-x-8 gap-y-2">
            <div>
              <dt className="text-xs text-faint">Weights both have</dt>
              <dd className="text-[13px] tabular-nums">{check.layers === null ? 'unknown' : check.layers.toLocaleString('en-US')}</dd>
            </div>
            <div>
              <dt className="text-xs text-faint">Memory needed</dt>
              <dd className={cn('text-[13px] tabular-nums', tightRam && 'text-warn-text')}>{formatSize(check.ramNeededBytes)}</dd>
            </div>
            <div>
              <dt className="text-xs text-faint">Memory free in WSL</dt>
              <dd className={cn('text-[13px] tabular-nums', tightRam && 'text-warn-text')}>{formatSize(check.ramFreeBytes)}</dd>
            </div>
          </dl>
          {check.problems.length > 0 && (
            <ul className="space-y-1.5 rounded-lg border border-danger-border bg-danger-bg px-3 py-2">
              {check.problems.map((p) => (
                <li key={p} className="flex items-start gap-2 text-[13px] text-danger-text">
                  <XCircle size={14} className="mt-0.5 shrink-0" />
                  {p}
                </li>
              ))}
            </ul>
          )}
          {check.warnings.length > 0 && (
            <ul className="space-y-1.5 rounded-lg border border-warn/25 bg-warn/10 px-3 py-2">
              {check.warnings.map((w) => (
                <li key={w} className="flex items-start gap-2 text-[13px] text-warn-text">
                  <AlertTriangle size={14} className="mt-0.5 shrink-0" />
                  {w}
                </li>
              ))}
            </ul>
          )}
          {storedProblem && <p className="text-[13px] break-words text-warn-text">{storedProblem}</p>}
          {check.problems.length === 0 && check.warnings.length === 0 && <p className="text-[13px] text-ok">These files can be compared.</p>}
        </div>
      )}
    </Card>
  )
}

/** Change of a block or layer as the table shows it: the number, or the state in words. */
function changeText(state: ReturnType<typeof stateOf>, change: number | null): string {
  return state === 'changed' ? formatChange(change) : STATE_TEXT[state]
}

function LayerRows({ block }: { block: DiffBlock }) {
  return (
    <tr>
      <td colSpan={5} className="bg-panel-2 px-3 py-2">
        <table className="w-full text-[12px]">
          <caption className="sr-only">Layers of {block.name}</caption>
          <thead>
            <tr className="text-left text-faint">
              <th scope="col" className="py-1 pr-3 font-medium">
                Layer
              </th>
              <th scope="col" className="py-1 pr-3 font-medium">
                Shape
              </th>
              <th scope="col" className="py-1 pr-3 text-right font-medium">
                Change
              </th>
              <th scope="col" className="py-1 pr-3 text-right font-medium">
                Measured
              </th>
              <th scope="col" className="py-1 text-right font-medium">
                Cosine
              </th>
            </tr>
          </thead>
          <tbody>
            {block.layers.map((l: DiffLayer) => {
              const sums = sumsOf([l])
              const st = stateOf(sums)
              return (
                <tr key={l.n} className="border-t border-border">
                  <td className="py-1 pr-3 font-mono break-all text-muted">{l.n}</td>
                  <td className="py-1 pr-3 text-faint tabular-nums">{l.s.join(' x ')}</td>
                  <td className="py-1 pr-3 text-right tabular-nums">{changeText(st, netChange(sums))}</td>
                  <td className="py-1 pr-3 text-right text-muted tabular-nums">{formatChange(rawChange(sums))}</td>
                  <td className="py-1 text-right tabular-nums">{isChanged(st) ? formatCosine(cosine(sums), true) : '–'}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </td>
    </tr>
  )
}

function BlockMap({ blocks, ticked, scale, inputs }: { blocks: DiffBlock[]; ticked: Set<string>; scale: number; inputs: string[] | null }) {
  const sort = useDiff((s) => s.sort)
  const setSort = useDiff((s) => s.setSort)
  const setTicked = useDiff((s) => s.setTicked)
  const expanded = useDiff((s) => s.expanded)
  const toggleExpanded = useDiff((s) => s.toggleExpanded)
  const shown = useMemo(() => sortBlocks(blocks, sort), [blocks, sort])
  const toggle = (name: string, on: boolean): void => {
    const next = new Set(ticked)
    if (on) next.add(name)
    else next.delete(name)
    // Remembers the grouping the ticks were made under, so they follow it when the blocks are regrouped.
    setTicked(blocks.filter((b) => b.covered && next.has(b.name)).map((b) => b.name), inputs)
  }
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h3 className="text-[13px] font-medium">Block map</h3>
        <Segmented
          label="Order of the blocks"
          value={sort}
          onChange={setSort}
          options={[
            { value: 'model', label: 'Model order' },
            { value: 'most', label: 'Most changed' }
          ]}
        />
      </div>
      <div className="overflow-x-auto rounded-lg border border-border">
        <table className="w-full min-w-[560px] border-collapse text-[13px]">
          <caption className="sr-only">How much model B differs from model A in each block. The bars share one scale that starts at 0.</caption>
          <thead className="bg-panel-2 text-left text-xs text-faint">
            <tr>
              <th scope="col" className="w-10 px-3 py-2 font-medium">
                <span className="sr-only">Use in a sweep</span>
              </th>
              <th scope="col" className="px-3 py-2 font-medium">
                Block
              </th>
              <th scope="col" className="w-[28%] px-3 py-2 font-medium">
                <span className="sr-only">Bar</span>
              </th>
              <th scope="col" className="px-3 py-2 text-right font-medium">
                Change
              </th>
              <th scope="col" className="px-3 py-2 text-right font-medium">
                Cosine
              </th>
            </tr>
          </thead>
          <tbody>
            {shown.map((b) => {
              const open = expanded.includes(b.name)
              const changed = isChanged(b.state)
              const width = changed ? (b.change === null || !(scale > 0) ? 1 : Math.min(1, b.change / scale)) : 0
              return (
                <Fragment key={b.name}>
                  <tr className="border-t border-border">
                    <td className="px-3 py-1.5">
                      <input
                        type="checkbox"
                        aria-label={`Use ${b.name} in a sweep`}
                        checked={ticked.has(b.name)}
                        disabled={!b.covered}
                        title={b.covered ? undefined : 'No input of the block merge node covers these layers, so they cannot be swept.'}
                        onChange={(e) => toggle(b.name, e.target.checked)}
                        className="size-[18px] rounded-[4px] accent-accent disabled:opacity-40"
                      />
                    </td>
                    <th scope="row" className="px-3 py-1.5 text-left font-normal">
                      <button
                        type="button"
                        aria-expanded={open}
                        onClick={() => toggleExpanded(b.name)}
                        className="inline-flex items-center gap-1 rounded-md text-left font-mono text-[12px] text-text hover:text-accent-text"
                        title={`${b.layers.length} ${b.layers.length === 1 ? 'layer' : 'layers'}`}
                      >
                        {open ? <ChevronDown size={14} className="shrink-0" /> : <ChevronRight size={14} className="shrink-0" />}
                        <span className={cn('break-all', !b.covered && 'font-sans italic')}>{b.name}</span>
                      </button>
                    </th>
                    <td className="px-3 py-1.5" aria-hidden="true">
                      <div className="h-2 overflow-hidden rounded-full bg-track">
                        <div className="h-full rounded-full bg-chart-1" style={{ width: `${width * 100}%` }} />
                      </div>
                    </td>
                    <td className={cn('px-3 py-1.5 text-right whitespace-nowrap tabular-nums', !changed && 'text-muted')}>{changeText(b.state, b.change)}</td>
                    <td className="px-3 py-1.5 text-right text-muted tabular-nums">{changed ? formatCosine(b.cosine, true) : '–'}</td>
                  </tr>
                  {open && <LayerRows block={b} />}
                </Fragment>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function ResultCard() {
  const shown = useDiff((s) => s.shown)
  const recipe = useDiff((s) => s.recipe)
  const ticked = useDiff((s) => s.ticked)
  const tickInputs = useDiff((s) => s.tickInputs)
  const strength = useDiff((s) => s.strength)
  const setStrength = useDiff((s) => s.setStrength)
  const preparing = useDiff((s) => s.preparing)
  const notice = useDiff((s) => s.notice)
  const useAsRatios = useDiff((s) => s.useAsRatios)
  const sweepBlocks = useDiff((s) => s.sweepBlocks)
  const mergeRecipe = useMerge((s) => s.recipe)
  const mergeCheck = useMerge((s) => s.check)
  const inputs = useMemo(() => nodeInputsFor({ recipe: mergeRecipe, check: mergeCheck }, recipe), [mergeRecipe, mergeCheck, recipe])
  const layers = shown?.result.layers
  const blocks = useMemo(() => (layers ? groupLayers(layers, inputs) : []), [layers, inputs])
  // The ticks of the current blocks: the default ones, or the user's, followed through their layers to this grouping.
  const ticks = useMemo(() => currentTicks(layers ?? [], ticked, tickInputs, inputs), [layers, ticked, tickInputs, inputs])
  if (!shown) return null
  const res = shown.result
  const o = overview(blocks, { unmatched: shown.result.summary.unmatched, tables: shown.result.summary.tables })
  const scale = largestChange(blocks)
  const noRounding = res.layers.filter((l) => l.f2 === null).length
  const busy = preparing !== null
  const sweepOff = ticks.size === 0 || o.allIdentical
  const sample = res.summary.unmatchedSample.join(', ')
  return (
    <Card
      title="Differences"
      description={`${diffRecipeSummary(recipe)}${shown.kept && shown.createdAt ? `. Kept from ${new Date(shown.createdAt).toLocaleString()}` : ''}.`}
    >
      <div className="space-y-5">
        <p className="text-[14px] font-medium">{summaryText(o)}</p>
        {res.summary.unmatched > 0 && (
          <p className="text-xs break-words text-muted" title={sample}>
            {res.summary.unmatched.toLocaleString('en-US')} {res.summary.unmatched === 1 ? 'weight is' : 'weights are'} only in one model and {res.summary.unmatched === 1 ? 'is' : 'are'} left out, for example {sample}.
          </p>
        )}
        {res.summary.tables > 0 && (
          <p className="text-xs text-muted">
            {res.summary.tables.toLocaleString('en-US')} fixed {res.summary.tables === 1 ? 'table differs' : 'tables differ'} between A and B. A block merge cannot change {res.summary.tables === 1 ? 'it' : 'them'}.
          </p>
        )}
        {res.summary.bothInt8 && (
          <p className="text-xs text-warn-text">Rounding to int8 makes small changes look larger than they are, so the numbers show where the change is better than how big it is.</p>
        )}
        {noRounding > 0 && (
          <p className="text-xs text-warn-text">
            The rounding of {noRounding.toLocaleString('en-US')} {noRounding === 1 ? 'weight' : 'weights'} could not be taken off, because A or B stores {noRounding === 1 ? 'it' : 'them'} in a format with no known step. Their numbers include it.
          </p>
        )}
        {blocks.length > 0 && <BlockMap blocks={blocks} ticked={ticks} scale={scale} inputs={inputs} />}
        {blocks.length > 0 && (
          <div className="grid gap-5 border-t border-border pt-5 lg:grid-cols-2">
            <div className="space-y-3">
              <h3 className="text-[13px] font-medium">Use as per-block ratios</h3>
              <Field label="Share of B in the most changed block" hint={ratioPreview(blocks, strength)}>
                <SliderField label="Share of B in the most changed block" value={strength} onChange={setStrength} min={0} max={1} step={0.01} compact />
              </Field>
              <Button variant="primary" disabled={busy} onClick={() => void useAsRatios()}>
                {preparing === 'ratios' ? <Loader2 size={14} className="animate-spin" /> : null}
                Use as per-block ratios
              </Button>
              <p className="text-xs text-faint">Fills the Merge page with A, B and mode Per block. It needs the block merge node of the connected ComfyUI.</p>
            </div>
            <div className="space-y-3">
              <h3 className="text-[13px] font-medium">Sweep these blocks</h3>
              <p className="text-[13px] text-muted">
                {sweepOff ? 'Tick the blocks to sweep in the table.' : `${ticks.size} ${ticks.size === 1 ? 'block is' : 'blocks are'} ticked${ticked === null ? ': the most changed ones, together at least half of the change' : ''}.`}
              </p>
              <Tooltip content={sweepOff ? 'Tick at least one block that differs.' : 'Sets up the Sweep page. Nothing starts rendering.'}>
                <span tabIndex={0} className="inline-flex">
                  <Button disabled={busy || sweepOff} onClick={() => void sweepBlocks()}>
                    {preparing === 'sweep' ? <Loader2 size={14} className="animate-spin" /> : null}
                    Sweep these blocks
                  </Button>
                </span>
              </Tooltip>
              <p className="text-xs text-faint">The sweep uses Block ratio on the ticked blocks. Share of A is set to 1, so the blocks that are not ticked stay model A.</p>
            </div>
          </div>
        )}
        {notice && <p className={cn('text-[13px] break-words', notice.tone === 'ok' ? 'text-ok' : 'text-warn-text')}>{notice.text}</p>}
      </div>
    </Card>
  )
}

function JobLine({ job }: { job: DiffJob }) {
  const frac = extractFraction(job.progress)
  const running = job.status === 'running'
  const tone = job.status === 'done' ? 'ok' : job.status === 'error' ? 'danger' : job.status === 'cancelled' ? 'idle' : 'warn'
  const label = { running: 'Running', done: 'Done', error: 'Failed', cancelled: 'Cancelled' }[job.status]
  const cancel = useDiff((s) => s.cancel)
  const label2 = job.progress ? 'Weights' : 'Opening the models'
  return (
    <div className="rounded-lg border border-border bg-panel-2 p-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
          <StatusChip tone={tone} label={label} busy={running} />
          <span className="text-xs text-faint">{diffRecipeSummary(job.recipe)}</span>
          {job.finishedAt !== null && <span className="text-xs text-faint tabular-nums">{formatElapsed(job.finishedAt - job.createdAt)}</span>}
        </div>
        {running && <CancelButton onCancel={() => cancel(job.id)} />}
      </div>
      {running && (
        <div className="mt-3">
          <div className="mb-1 flex justify-between text-xs text-muted">
            <span>{label2}</span>
            {job.progress && (
              <span className="tabular-nums">
                {job.progress.done.toLocaleString('en-US')} / {job.progress.total.toLocaleString('en-US')}
              </span>
            )}
          </div>
          <div className="h-1.5 overflow-hidden rounded-full bg-border" role="progressbar" aria-label={label2} aria-valuemin={0} aria-valuemax={100} aria-valuenow={frac === null ? undefined : Math.round(frac * 100)}>
            <div className={cn('h-full bg-accent transition-[width]', frac === null && 'w-1/3 animate-pulse')} style={frac === null ? undefined : { width: `${frac * 100}%` }} />
          </div>
        </div>
      )}
      {job.error && <p className="mt-3 text-[13px] break-words text-danger-text">{job.error}</p>}
      {job.note && <p className="mt-3 text-[13px] break-words text-warn-text">{job.note}</p>}
    </div>
  )
}

/** The "Compare models" half of the Merge page. It needs no ComfyUI connection to compare. */
export function DiffSection() {
  const recipe = useDiff((s) => s.recipe)
  const check = useDiff((s) => s.check)
  const checkKey = useDiff((s) => s.checkKey)
  const checking = useDiff((s) => s.checking)
  const checkError = useDiff((s) => s.checkError)
  const storedProblem = useDiff((s) => s.storedProblem)
  const job = useDiff((s) => s.job)
  const starting = useDiff((s) => s.starting)
  const shown = useDiff((s) => s.shown)
  const runCheck = useDiff((s) => s.runCheck)
  const start = useDiff((s) => s.start)
  const extractJobs = useExtract((s) => s.jobs)
  const combineJobs = useCombine((s) => s.jobs)

  // The model list and the check are read from disk each time the page opens: the files may have changed.
  useEffect(() => {
    void useDiff.getState().loadModels()
    useDiff.getState().runCheck()
  }, [])

  const running = job?.status === 'running'
  const extractActive = extractJobs.some((j) => extractJobIsActive(j.status))
  const combineActive = combineJobs.some((j) => combineJobIsActive(j.status))
  const reason = diffStartReason({
    recipe,
    otherRunning: extractActive || combineActive,
    otherKind: extractActive ? 'extract' : 'combine',
    running,
    starting,
    check,
    checkKey,
    checking,
    checkError
  })
  const button = (
    <Button variant="primary" size="lg" disabled={reason !== null} onClick={() => void start()}>
      <GitCompareArrows size={18} />
      {shown ? 'Compare again' : 'Compare'}
    </Button>
  )
  return (
    <div className="space-y-6">
      <ModelsCard />
      <CheckCard check={check} checking={checking} checkError={checkError} storedProblem={storedProblem} ready={!!recipe.a && !!recipe.b && recipe.a !== recipe.b} />
      <div className="flex items-center gap-4">
        {reason ? (
          <Tooltip content={reason}>
            <span tabIndex={0} className="inline-flex">
              {button}
            </span>
          </Tooltip>
        ) : (
          button
        )}
        {reason && <span className="text-[13px] text-muted">{reason}</span>}
        {checkError && !checking && (
          <Button size="sm" onClick={() => runCheck()}>
            Retry
          </Button>
        )}
      </div>
      {job && (job.status !== 'done' || job.note) && <JobLine job={job} />}
      <ResultCard />
    </div>
  )
}
