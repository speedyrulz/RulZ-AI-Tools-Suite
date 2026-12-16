import { Dices, Plus, RefreshCw, Trash2 } from 'lucide-react'
import { COMBINE_DROP_MAX, COMBINE_KEEP_MAX, COMBINE_KEEP_MIN, COMBINE_MAX_TUNES, COMBINE_MIN_TUNES, COMBINE_SEED_MAX, COMBINE_SUBFOLDER, COMBINE_WEIGHT_MAX, type CombineTune } from '@shared/combine'
import {
  COMBINE_METHOD_TEXT,
  COMBINE_WEIGHT_MIN,
  addTune,
  clampCombineSeed,
  clampCombineWeight,
  dropFromPercent,
  keepFromPercent,
  newCombineSeed,
  percentFromShare,
  removeTune,
  setTune,
  validCombineName
} from '../../lib/combine'
import { EXTRACT_NAME_MAX } from '../../lib/extract'
import { rowKey } from '../../lib/rowKeys'
import { useCombine } from '../../stores/combine'
import { Button, Card, DebouncedInput, Field, IconButton, NumberInput, Segmented } from '../ui'
import { ModelSelect, SliderField } from '../merge/controls'

function TuneRow({ tune, index, count, models, loading, folder }: { tune: CombineTune; index: number; count: number; models: string[]; loading: boolean; folder: string }) {
  const patchTunes = useCombine((s) => s.patchTunes)
  const n = index + 1
  return (
    <li className="rounded-lg border border-border bg-panel-2 p-3">
      <div className="flex items-center gap-2">
        <span className="w-5 shrink-0 text-center text-xs text-faint tabular-nums">{n}</span>
        <div className="min-w-0 flex-1">
          <ModelSelect
            label={`Fine-tune ${n}`}
            value={tune.name}
            options={models}
            placeholder="Choose a fine-tune"
            emptyText={loading ? 'Reading the list.' : `No model files were found in ${folder}.`}
            onChange={(name) => patchTunes((t) => setTune(t, index, { name }))}
          />
        </div>
        <IconButton label={`Remove fine-tune ${n}`} disabled={count <= COMBINE_MIN_TUNES} onClick={() => patchTunes((t) => removeTune(t, index))}>
          <Trash2 size={16} />
        </IconButton>
      </div>
      <div className="mt-3 pl-7 lg:max-w-md">
        <div className="mb-1 text-xs text-muted">Weight</div>
        <SliderField
          label={`Weight of fine-tune ${n}`}
          value={tune.weight}
          min={COMBINE_WEIGHT_MIN}
          max={COMBINE_WEIGHT_MAX}
          step={0.05}
          compact
          onChange={(w) => patchTunes((t) => setTune(t, index, { weight: clampCombineWeight(w) }))}
        />
      </div>
    </li>
  )
}

export function ModelsCard() {
  const recipe = useCombine((s) => s.recipe)
  const models = useCombine((s) => s.models)
  const loading = useCombine((s) => s.modelsLoading)
  const error = useCombine((s) => s.modelsError)
  const setRecipe = useCombine((s) => s.setRecipe)
  const patchTunes = useCombine((s) => s.patchTunes)
  const loadModels = useCombine((s) => s.loadModels)
  const runCheck = useCombine((s) => s.runCheck)
  const folder = recipe.kind === 'diffusion' ? 'models/diffusion_models' : 'models/checkpoints'
  const tunes = recipe.tunes

  return (
    <Card
      title="Models"
      description="Choose the base model and two to five fine-tunes of it. The result holds the base model plus what the fine-tunes changed, combined so they disturb each other less."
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
              { value: 'diffusion', label: 'Diffusion models' },
              { value: 'checkpoint', label: 'Checkpoints' }
            ]}
          />
        </Field>
        <p className="text-xs text-faint">
          {recipe.kind === 'diffusion'
            ? 'A diffusion model is the image network alone (models/diffusion_models).'
            : 'A checkpoint holds the image network, the text encoder and the VAE (models/checkpoints).'}{' '}
          Only unquantized files can be combined (BF16, F16 or F32). Quantized and fp8 files are refused.
        </p>
        {error && <p className="text-[13px] break-words text-danger-text">The model list could not be read: {error}</p>}
        <Field label="Base model (A)" hint="Choose the model the fine-tunes were made from. What each fine-tune changed is measured against it.">
          <div className="max-w-xl">
            <ModelSelect
              label="Base model"
              value={recipe.a}
              options={models}
              placeholder="Choose the base model"
              emptyText={loading ? 'Reading the list.' : `No model files were found in ${folder}.`}
              onChange={(a) => setRecipe({ a })}
            />
          </div>
        </Field>
        <div>
          <div className="mb-2 flex items-center justify-between gap-3">
            <span className="text-[13px] font-medium">Fine-tunes</span>
            <Button size="sm" disabled={tunes.length >= COMBINE_MAX_TUNES} onClick={() => patchTunes(addTune)}>
              <Plus size={14} />
              Add fine-tune
            </Button>
          </div>
          <ul className="space-y-3">
            {tunes.map((t, i) => (
              <TuneRow key={rowKey(t)} tune={t} index={i} count={tunes.length} models={models} loading={loading} folder={folder} />
            ))}
          </ul>
          {tunes.length >= COMBINE_MAX_TUNES && <p className="mt-2 text-xs text-faint">At most {COMBINE_MAX_TUNES} fine-tunes.</p>}
        </div>
      </div>
    </Card>
  )
}

export function MethodCard() {
  const recipe = useCombine((s) => s.recipe)
  const setRecipe = useCombine((s) => s.setRecipe)
  const nameBad = !validCombineName(recipe.outputName)
  const folder = `models/${recipe.kind === 'diffusion' ? 'diffusion_models' : 'checkpoints'}/${COMBINE_SUBFOLDER}/`

  return (
    <Card title="Method" description={`How the fine-tunes are combined and saved. The result goes to ${folder}.`}>
      <div className="space-y-5">
        <Field label="Method">
          <Segmented
            label="Method"
            value={recipe.method}
            onChange={(method) => setRecipe({ method })}
            options={[
              { value: 'ties', label: 'TIES' },
              { value: 'dare', label: 'DARE' }
            ]}
          />
        </Field>
        <p className="text-xs text-faint">{COMBINE_METHOD_TEXT[recipe.method]}</p>
        {recipe.method === 'ties' ? (
          <Field
            label="Keep (percent)"
            hint={`The share of each fine-tune's changes that is kept in every layer, from ${percentFromShare(COMBINE_KEEP_MIN)} to ${percentFromShare(COMBINE_KEEP_MAX)}. A lower Keep means fewer, stronger parts of each fine-tune.`}
          >
            <div className="lg:max-w-md">
              <SliderField
                label="Keep (percent)"
                value={percentFromShare(recipe.keep)}
                min={percentFromShare(COMBINE_KEEP_MIN)}
                max={percentFromShare(COMBINE_KEEP_MAX)}
                step={1}
                compact
                onChange={(p) => setRecipe({ keep: keepFromPercent(p) })}
              />
            </div>
          </Field>
        ) : (
          <>
            <Field
              label="Drop (percent)"
              hint="The share of each fine-tune's changes that is dropped at random, from 0 to 95. DARE adds the changes together, so with weights of 1 each fine-tune counts fully."
            >
              <div className="lg:max-w-md">
                <SliderField
                  label="Drop (percent)"
                  value={percentFromShare(recipe.drop)}
                  min={0}
                  max={percentFromShare(COMBINE_DROP_MAX)}
                  step={1}
                  compact
                  onChange={(p) => setRecipe({ drop: dropFromPercent(p) })}
                />
              </div>
            </Field>
            <Field label="Seed" hint={`A whole number from 0 to ${COMBINE_SEED_MAX}. The same seed gives the same file.`}>
              <div className="flex flex-wrap items-center gap-3">
                <NumberInput
                  ariaLabel="Seed"
                  value={recipe.seed}
                  min={0}
                  max={COMBINE_SEED_MAX}
                  step={1}
                  className="h-9 w-[160px]"
                  onCommit={(v) => setRecipe({ seed: clampCombineSeed(v) })}
                />
                <Button size="sm" onClick={() => setRecipe({ seed: newCombineSeed() })}>
                  <Dices size={14} />
                  New random seed
                </Button>
              </div>
            </Field>
          </>
        )}
        {recipe.kind === 'checkpoint' && (
          <Field label="Text encoder" hint="The VAE is always the base model's.">
            <Segmented
              label="Text encoder"
              value={recipe.textEncoder}
              onChange={(textEncoder) => setRecipe({ textEncoder })}
              options={[
                { value: 'combine', label: 'Combine it too' },
                { value: 'a', label: "Keep the base model's" }
              ]}
            />
          </Field>
        )}
        <p className="text-xs text-faint">
          These merges cannot be swept before saving. A saved model can be swept on the Sweep page with Model file.
        </p>
        <div className="max-w-md">
          <Field
            label="Output name"
            hint={
              nameBad ? (
                <span className="text-danger-text">Use letters, digits, spaces and - _ . only, with at least one letter or digit, no dot at the start, and at most {EXTRACT_NAME_MAX} characters.</span>
              ) : (
                <>
                  Saved as {recipe.outputName.trim()}.safetensors in {folder}.
                </>
              )
            }
          >
            <DebouncedInput
              aria-label="Output name"
              value={recipe.outputName}
              delay={250}
              onCommit={(outputName) => setRecipe({ outputName })}
              onDraft={(outputName) => {
                if (outputName !== useCombine.getState().recipe.outputName) setRecipe({ outputName })
              }}
            />
          </Field>
        </div>
      </div>
    </Card>
  )
}
