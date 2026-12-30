import { AlertTriangle, FileJson, Loader2, Plus, Shuffle, Trash2 } from 'lucide-react'
import { useEffect } from 'react'
import { GRID_MAX_PROMPTS, GRID_MAX_SEEDS, GRID_PROMPT_MAX, type GridRowKind } from '@shared/grid'
import {
  NO_AXIS_KEY,
  axisPickerOptions,
  axisPickerOptionsY,
  estimateSweep,
  estimateText,
  isLoraFileKey,
  parseValues,
  pickerKeyOf,
  promptsDescription,
  recipeLines,
  recipeReadiness,
  resolveAxisOption,
  resolveAxisOptionY,
  rowCountOf,
  rowsFieldLabel,
  seedsError,
  sweepSummaryText,
  templateFit,
  validSeed
} from '../../lib/grid'
import { CLIPS_HELP, CLIPS_LABEL, CLIPS_SPACE, CLIPS_URL, clipFacts } from '../../lib/clips'
import { parallelImages } from '../../lib/twoGpu'
import { useApp } from '../../stores/app'
import { useExtract } from '../../stores/extract'
import { useGrid } from '../../stores/grid'
import { useMerge } from '../../stores/merge'
import { AxisValuesEditor } from './AxisEditor'
import { LoraFilesEditor } from './LoraFilesEditor'
import { ModelFilesEditor } from './ModelFilesEditor'
import { Badge, Button, Card, Field, IconButton, NumberInput, Segmented, SELECT_CLASS, Switch } from '../ui'

export function TemplateCard() {
  const template = useGrid((s) => s.template)
  const loading = useGrid((s) => s.loadingTemplate)
  const choose = useGrid((s) => s.chooseTemplate)
  const clips = useGrid((s) => s.clips)
  const setClips = useGrid((s) => s.setClips)
  const byUrl = useApp((s) => s.settings?.connection.mode === 'url')
  return (
    <Card
      title="Workflow"
      description="Your own ComfyUI workflow renders every image. The merge replaces its model loader."
      actions={
        <Button size="sm" disabled={loading} onClick={() => void choose()}>
          {loading ? <Loader2 size={14} className="animate-spin" /> : <FileJson size={14} />}
          Choose workflow
        </Button>
      }
    >
      <p className="text-xs text-faint">Export your workflow from ComfyUI with Workflow &gt; Export (API).</p>
      {template && (
        <div className="mt-3 space-y-2">
          <p className="text-[13px] font-medium break-all" title={template.path}>
            {template.name}
          </p>
          {template.error ? (
            <p className="flex items-start gap-1.5 rounded-lg border border-danger-border bg-danger-bg px-3 py-2 text-[13px] break-words text-danger-text">
              <AlertTriangle size={14} className="mt-0.5 shrink-0" />
              {template.error}
            </p>
          ) : (
            <div className="flex flex-wrap gap-2">
              <Badge tone={template.modelLoader ? 'ok' : 'warn'}>
                {template.modelLoader ? `Model loader: ${template.modelLoader.classType}` : 'No model loader found'}
              </Badge>
              <Badge tone={template.promptInput ? 'ok' : 'warn'}>
                {template.promptInput ? `Prompt: ${template.promptInput.classType}` : 'No prompt node found'}
              </Badge>
              <Badge>
                {template.seedInputs.length} seed{template.seedInputs.length === 1 ? '' : 's'}
              </Badge>
              <Badge>
                {template.imageOutputs.length} image output{template.imageOutputs.length === 1 ? '' : 's'}
              </Badge>
            </div>
          )}
          {template.warnings.map((w, i) => (
            <p key={i} className="flex items-start gap-1.5 text-[13px] break-words text-warn-text">
              <AlertTriangle size={14} className="mt-0.5 shrink-0" />
              {w}
            </p>
          ))}
          {template.clip && !template.error && (
            <div className="space-y-1 border-t border-border pt-3">
              <div className="flex items-center gap-2">
                <Switch id="keep-clips" label={CLIPS_LABEL} checked={clips && !byUrl} onCheckedChange={setClips} disabled={byUrl} />
                <label htmlFor="keep-clips" className="text-[13px] font-medium">
                  {CLIPS_LABEL}
                </label>
              </div>
              {byUrl ? (
                <p className="text-xs text-muted">{CLIPS_URL}</p>
              ) : (
                <p className="text-xs text-muted">
                  {CLIPS_HELP} {clipFacts(template.clip)} {CLIPS_SPACE}
                </p>
              )}
            </div>
          )}
        </div>
      )}
    </Card>
  )
}

export function MergeCard() {
  const recipe = useMerge((s) => s.recipe)
  const template = useGrid((s) => s.template)
  const axisKey = useGrid((s) => s.axisKey)
  const setPage = useApp((s) => s.setPage)
  if (axisKey === 'modelFile') {
    return (
      <Card title="Merge" description="Not used for this sweep.">
        <p className="text-[13px] text-muted">
          A Model file sweep renders your workflow once per model file. The merge on the Merge page, its sources and its LoRAs are ignored. The
          workflow&apos;s own LoRA loaders stay as they are.
        </p>
      </Card>
    )
  }
  const fit = templateFit(template, recipe)
  const files = isLoraFileKey(axisKey) ? resolveAxisOption(recipe, axisKey)?.axis : undefined
  // The Values card says that the files need a slot again.
  const gone = files?.loraIndex === null
  const ready = recipeReadiness(recipe, files?.extraSlot || gone)
  return (
    <Card
      title="Merge"
      description="The merge set up on the Merge page. Nothing is saved as a model."
      actions={
        <Button
          size="sm"
          onClick={() => {
            useExtract.getState().setMode('merge')
            setPage('merge')
          }}
        >
          Edit on Merge page
        </Button>
      }
    >
      <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-[13px]">
        {recipeLines(recipe).map((l) => (
          <div key={l.label} className="contents">
            <dt className="text-muted">{l.label}</dt>
            <dd className="min-w-0 break-words">{l.value}</dd>
          </div>
        ))}
      </dl>
      {files && !gone && (
        <p className="mt-3 text-[13px] text-muted">
          {files.extraSlot
            ? 'For this sweep only, one more LoRA is added after these: the file of the column. The Merge page does not change.'
            : `For this sweep only, the file of the column takes the place of LoRA ${(files.loraIndex ?? 0) + 1}. The Merge page does not change.`}
        </p>
      )}
      {ready && (
        <p className="mt-3 flex items-start gap-1.5 text-[13px] text-warn-text">
          <AlertTriangle size={14} className="mt-0.5 shrink-0" />
          {ready}
        </p>
      )}
      {fit && (
        <p className="mt-3 flex items-start gap-1.5 rounded-lg border border-danger-border bg-danger-bg px-3 py-2 text-[13px] text-danger-text">
          <AlertTriangle size={14} className="mt-0.5 shrink-0" />
          {fit}
        </p>
      )}
    </Card>
  )
}

export function ValuesCard() {
  const recipe = useMerge((s) => s.recipe)
  const axisKey = useGrid((s) => s.axisKey)
  const setAxisKey = useGrid((s) => s.setAxisKey)

  const options = axisPickerOptions(recipe)
  const opt = resolveAxisOption(recipe, axisKey)
  const modelFile = opt?.axis.kind === 'modelFile'
  const template = useGrid((s) => s.template)
  const modelFit = modelFile ? templateFit(template, recipe, 'modelFile') : null
  const loraFile = opt?.axis.kind === 'loraFile'
  // The chosen setting may no longer exist after the merge changed: move to the one that does, with its own range.
  const optKey = opt?.key ?? null
  useEffect(() => {
    if (optKey && optKey !== axisKey) setAxisKey(optKey)
  }, [optKey, axisKey, setAxisKey])

  return (
    <Card title="Values" description="Each value is one column. Pick the setting to vary and the values to try.">
      {!opt ? (
        <div className="space-y-3">
          <p className="text-[13px] text-muted">The merge has nothing to vary yet. Use the ratio, the multiplier or a LoRA on the Merge page, or compare files.</p>
          <div className="flex flex-wrap gap-2">
            <Button size="sm" onClick={() => setAxisKey('loraFile')}>
              Compare LoRA files
            </Button>
            <Button size="sm" onClick={() => setAxisKey('modelFile')}>
              Compare model files
            </Button>
          </div>
        </div>
      ) : (
        <div className="space-y-4">
          <Field label="Setting to vary">
            <select aria-label="Setting to vary" className={SELECT_CLASS} value={pickerKeyOf(opt.key)} onChange={(e) => setAxisKey(e.target.value)}>
              {options.map((o) => (
                <option key={o.key} value={o.key}>
                  {o.label}
                </option>
              ))}
            </select>
          </Field>
          {modelFile ? (
            <>
              {modelFit && (
                <p className="flex items-start gap-1.5 rounded-lg border border-danger-border bg-danger-bg px-3 py-2 text-[13px] text-danger-text">
                  <AlertTriangle size={14} className="mt-0.5 shrink-0" />
                  {modelFit}
                </p>
              )}
              <ModelFilesEditor />
            </>
          ) : loraFile ? (
            <LoraFilesEditor />
          ) : (
            <AxisValuesEditor side="x" kind={opt.axis.kind} />
          )}
        </div>
      )}
    </Card>
  )
}

/** The second setting: its values go down the page. Off (None) unless the user picks one; off for a Model file sweep. */
export function SecondSettingCard() {
  const recipe = useMerge((s) => s.recipe)
  const axisKey = useGrid((s) => s.axisKey)
  const axisYKey = useGrid((s) => s.axisYKey)
  const setAxisKeyY = useGrid((s) => s.setAxisKeyY)
  const opt = resolveAxisOption(recipe, axisKey)
  const modelFile = opt?.axis.kind === 'modelFile'
  const optY = resolveAxisOptionY(recipe, axisYKey, opt?.key ?? axisKey)
  // A second setting this merge no longer has goes back to None. It is never swapped for another one.
  const wantedKey = optY?.key ?? NO_AXIS_KEY
  useEffect(() => {
    if (axisYKey !== wantedKey && !modelFile) setAxisKeyY(wantedKey)
  }, [axisYKey, wantedKey, modelFile, setAxisKeyY])

  if (!opt) return null
  if (modelFile) {
    return (
      <Card title="Second setting (down)" description="Off for a Model file sweep.">
        <p className="text-[13px] text-muted">A Model file sweep compares files, so it cannot vary a second setting. Choose another setting above to use this.</p>
      </Card>
    )
  }
  return (
    <Card
      title="Second setting (down)"
      description="Optional. Its values go down the page, the first setting goes across, and each prompt or seed is its own page."
    >
      <div className="space-y-4">
        <Field label="Second setting (down)">
          <select aria-label="Second setting (down)" className={SELECT_CLASS} value={optY?.key ?? NO_AXIS_KEY} onChange={(e) => setAxisKeyY(e.target.value)}>
            <option value={NO_AXIS_KEY}>None</option>
            {axisPickerOptionsY(recipe, opt.key).map((o) => (
              <option key={o.key} value={o.key} disabled={o.key === opt.key && o.key !== 'blockRatio'}>
                {o.label}
              </option>
            ))}
          </select>
        </Field>
        {optY && <AxisValuesEditor side="y" kind={optY.axis.kind} />}
      </div>
    </Card>
  )
}

const ROW_OPTIONS: Array<{ value: GridRowKind; label: string }> = [
  { value: 'prompts', label: 'Prompts' },
  { value: 'seeds', label: 'Seeds' }
]

const PROMPT_AREA =
  'min-h-20 w-full resize-y rounded-lg border border-border bg-panel px-3 py-2 text-[13px] placeholder:text-faint focus:border-accent'

export function PromptsCard() {
  const rowKind = useGrid((s) => s.rowKind)
  const prompts = useGrid((s) => s.prompts)
  const seed = useGrid((s) => s.seed)
  const seeds = useGrid((s) => s.seeds)
  const valuesText = useGrid((s) => s.valuesText)
  const valuesTextY = useGrid((s) => s.valuesTextY)
  const axisKey = useGrid((s) => s.axisKey)
  const axisYKey = useGrid((s) => s.axisYKey)
  const grids = useGrid((s) => s.grids)
  const recipe = useMerge((s) => s.recipe)
  const setRowKind = useGrid((s) => s.setRowKind)
  const setPrompt = useGrid((s) => s.setPrompt)
  const addPrompt = useGrid((s) => s.addPrompt)
  const removePrompt = useGrid((s) => s.removePrompt)
  const setSeed = useGrid((s) => s.setSeed)
  const rollSeed = useGrid((s) => s.rollSeed)
  const setSeedAt = useGrid((s) => s.setSeedAt)
  const addSeedRow = useGrid((s) => s.addSeedRow)
  const removeSeedRow = useGrid((s) => s.removeSeedRow)
  const rollSeeds = useGrid((s) => s.rollSeeds)

  const columns = parseValues(valuesText).values.length
  const rows = rowCountOf(rowKind, prompts, seeds)
  const seedsErr = rowKind === 'seeds' ? seedsError(seeds) : null
  // The second setting counts only when it is really on (not for a Model file sweep).
  const optX = resolveAxisOption(recipe, axisKey)
  const optY = resolveAxisOptionY(recipe, axisYKey, optX?.key ?? axisKey)
  const down = optY ? parseValues(valuesTextY).values.length : null
  const cells = columns * (down ?? 1) * rows
  // On two cards the cards work at the same time: the time is that of the card with the most images.
  const twoCheck = useGrid((s) => (s.twoGpus && s.twoCheck?.possible ? s.twoCheck : null))
  const twoRefs = useGrid((s) => s.twoReferences)
  const busiest = twoCheck ? parallelImages(columns, down ?? 1, twoCheck.pages, twoRefs && axisKey !== 'modelFile') : 0
  const estimate = estimateSweep(grids, cells, busiest > 0 ? busiest : null)
  const summary = (
    <p className="text-xs text-faint tabular-nums">
      {rows === 0
        ? `Type at least one ${rowKind === 'seeds' ? 'seed' : 'prompt'} to see how many images this makes.`
        : `${sweepSummaryText(columns, down, rows, rowKind)}.${estimate ? ` ${estimateText(estimate)}.` : ''} Each image renders like one image of your workflow, on the GPU or CPU of the ComfyUI server.`}
    </p>
  )
  return (
    <Card
      title="Prompts"
      description={promptsDescription(rowKind, optY !== null)}
      actions={
        rowKind === 'seeds' ? (
          <Button size="sm" disabled={seeds.length >= GRID_MAX_SEEDS} onClick={addSeedRow}>
            <Plus size={14} />
            Add seed
          </Button>
        ) : (
          <Button size="sm" disabled={prompts.length >= GRID_MAX_PROMPTS} onClick={addPrompt}>
            <Plus size={14} />
            Add prompt
          </Button>
        )
      }
    >
      <div className="space-y-3">
        <Field label={rowsFieldLabel(optY !== null)}>
          <Segmented label={rowsFieldLabel(optY !== null)} value={rowKind} options={ROW_OPTIONS} onChange={setRowKind} />
        </Field>
        {rowKind === 'seeds' ? (
          <>
            <textarea
              aria-label="Prompt"
              rows={3}
              maxLength={GRID_PROMPT_MAX}
              value={prompts[0] ?? ''}
              onChange={(e) => setPrompt(0, e.target.value)}
              placeholder="Prompt"
              className={PROMPT_AREA}
            />
            <div className="space-y-2">
              {seeds.map((s, i) => (
                <div key={i} className="flex items-end gap-2">
                  <div className="w-56">
                    <Field label={`Seed ${i + 1}`}>
                      <NumberInput ariaLabel={`Seed ${i + 1}`} value={s} min={0} max={Number.MAX_SAFE_INTEGER} step={1} onCommit={(v) => setSeedAt(i, Math.floor(v))} />
                    </Field>
                  </div>
                  {seeds.length > 1 && (
                    <IconButton label={`Remove seed ${i + 1}`} onClick={() => removeSeedRow(i)}>
                      <Trash2 size={14} />
                    </IconButton>
                  )}
                </div>
              ))}
              <Button onClick={rollSeeds}>
                <Shuffle size={16} />
                Random
              </Button>
            </div>
            {seedsErr && (
              <p className="text-[13px] text-danger-text" role="alert">
                {seedsErr}
              </p>
            )}
            {summary}
          </>
        ) : (
          <>
            {prompts.map((p, i) => (
              <div key={i} className="flex items-start gap-2">
                <textarea
                  aria-label={`Prompt ${i + 1}`}
                  rows={3}
                  maxLength={GRID_PROMPT_MAX}
                  value={p}
                  onChange={(e) => setPrompt(i, e.target.value)}
                  placeholder={`Prompt ${i + 1}`}
                  className={PROMPT_AREA}
                />
                {prompts.length > 1 && (
                  <IconButton label={`Remove prompt ${i + 1}`} onClick={() => removePrompt(i)}>
                    <Trash2 size={14} />
                  </IconButton>
                )}
              </div>
            ))}
            <div className="flex flex-wrap items-end gap-3">
              <div className="w-56">
                <Field label="Seed" hint={validSeed(seed) ? undefined : 'Use a whole number from 0 up.'}>
                  <NumberInput ariaLabel="Seed" value={seed} min={0} max={Number.MAX_SAFE_INTEGER} step={1} onCommit={(v) => setSeed(Math.floor(v))} />
                </Field>
              </div>
              <Button onClick={rollSeed}>
                <Shuffle size={16} />
                Random
              </Button>
            </div>
            {summary}
          </>
        )}
      </div>
    </Card>
  )
}
