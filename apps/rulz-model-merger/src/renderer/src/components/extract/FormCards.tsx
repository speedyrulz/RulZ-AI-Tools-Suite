import { RefreshCw } from 'lucide-react'
import { EXTRACT_RANK_MAX, EXTRACT_RANK_MIN, EXTRACT_RANK_PRESETS, EXTRACT_SUBFOLDER } from '@shared/extract'
import { EXTRACT_NAME_MAX, clampExtractRank, validExtractName } from '../../lib/extract'
import { useExtract } from '../../stores/extract'
import { Button, Card, DebouncedInput, Field, NumberInput, Segmented } from '../ui'
import { ModelSelect } from '../merge/controls'

export function ModelsCard() {
  const recipe = useExtract((s) => s.recipe)
  const models = useExtract((s) => s.models)
  const loading = useExtract((s) => s.modelsLoading)
  const error = useExtract((s) => s.modelsError)
  const setRecipe = useExtract((s) => s.setRecipe)
  const loadModels = useExtract((s) => s.loadModels)
  const runCheck = useExtract((s) => s.runCheck)
  const folder = recipe.kind === 'diffusion' ? 'models/diffusion_models' : 'models/checkpoints'

  return (
    <Card
      title="Models"
      description="A is the base. B is the model that changed from it: a fine-tune or a saved merge. The LoRA holds what B changed, so A plus this LoRA comes close to B."
      actions={
        <Button size="sm" disabled={loading} onClick={() => {
            void loadModels()
            runCheck()
          }}>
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
            : 'A full checkpoint holds the image network, the text encoder and the VAE (models/checkpoints). Only the image network is extracted: the text encoder and the VAE are left out of the LoRA.'}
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
          <Field label="B (changed model)">
            <ModelSelect
              label="Changed model"
              value={recipe.b}
              options={models}
              placeholder="Choose the changed model"
              emptyText={loading ? 'Reading the list.' : `No model files were found in ${folder}.`}
              onChange={(b) => setRecipe({ b })}
            />
          </Field>
        </div>
      </div>
    </Card>
  )
}

export function LoraCard() {
  const recipe = useExtract((s) => s.recipe)
  const setRecipe = useExtract((s) => s.setRecipe)
  const nameBad = !validExtractName(recipe.outputName)
  const preset = EXTRACT_RANK_PRESETS.find((p) => p === recipe.rank)

  return (
    <Card title="LoRA" description={`How the LoRA is built and saved. It goes to models/loras/${EXTRACT_SUBFOLDER}/.`}>
      <div className="space-y-5">
        <Field
          label="Rank"
          hint={`A higher rank keeps more of the change and makes a bigger file. Pick a preset or type a whole number from ${EXTRACT_RANK_MIN} to ${EXTRACT_RANK_MAX}.`}
        >
          <div className="flex flex-wrap items-center gap-3">
            <Segmented
              label="Rank presets"
              value={preset === undefined ? '' : String(preset)}
              onChange={(v) => setRecipe({ rank: Number(v) })}
              options={EXTRACT_RANK_PRESETS.map((p) => ({ value: String(p), label: String(p) }))}
            />
            <NumberInput
              ariaLabel="Rank"
              value={recipe.rank}
              min={EXTRACT_RANK_MIN}
              max={EXTRACT_RANK_MAX}
              step={1}
              className="h-9 w-[88px]"
              onCommit={(v) => setRecipe({ rank: clampExtractRank(v) })}
            />
          </div>
        </Field>
        <div className="max-w-md">
          <Field
            label="Output name"
            hint={
              nameBad ? (
                <span className="text-danger-text">Use letters, digits, spaces and - _ . only, with at least one letter or digit, no dot at the start, and at most {EXTRACT_NAME_MAX} characters.</span>
              ) : (
                <>
                  Saved as {recipe.outputName.trim()}.safetensors in models/loras/{EXTRACT_SUBFOLDER}/.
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
                if (outputName !== useExtract.getState().recipe.outputName) setRecipe({ outputName })
              }}
            />
          </Field>
        </div>
      </div>
    </Card>
  )
}
