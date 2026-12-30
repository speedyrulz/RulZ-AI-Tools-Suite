import type { LoraInfo, RecipeParam } from '@shared/types'
import { MAX_SEED } from '@shared/types'
import { AlertTriangle, Dices, Plus, X } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import {
  MAX_BATCH,
  SEED_MODE_LABELS,
  STRENGTH_MAX,
  STRENGTH_MIN,
  STRENGTH_STEP,
  enabledTriggers,
  familyLabel,
  findVariant,
  groupAnyRecipes,
  loraNote,
  promptTriggers,
  visibleParams,
  type LoraEntry
} from '../../lib/create'
import { recipesForTab } from '../../lib/edit'
import { splitFile } from '../../lib/format'
import { useCardView } from '../../stores/cards'
import { useCatalog } from '../../stores/catalog'
import { useEdit } from '../../stores/edit'
import { seedCommit } from '../create/SeedBatchGpu'
import { LoraPicker } from '../LoraPicker'
import { ModelPickerView } from '../ModelPickerView'
import { MoreSettingsView, ParamField } from '../MoreSettingsView'
import { RentalCardLine } from '../rental/CardLine'
import { RescanButton } from '../RescanButton'
import { Badge, Button, Card, Chip, Field, IconButton, Input, NumberInput, Segmented, Textarea } from '../ui'

// The Edit page's settings cards. The model and the "More settings" card share their looks with the Create page
// (ModelPickerView, MoreSettingsView). The others are versions of their own: the Create cards read the Create store
// directly, so these only use the same logic (lib/create.ts) and the same controls (ui.tsx).

export function useEditRecipe() {
  const recipeId = useEdit((s) => s.recipeId)
  const variantId = useEdit((s) => s.variantId)
  const recipe = useCatalog((s) => s.recipes.find((r) => r.id === recipeId))
  if (!recipe) return undefined
  const variant = findVariant(recipe, variantId)
  return { recipe, variant, params: visibleParams(recipe, variant) }
}

export function UntestedBadge({ untested }: { untested: boolean | undefined }) {
  if (!untested) return null
  return (
    <Badge tone="warn">
      <AlertTriangle size={12} />
      Not tested yet
    </Badge>
  )
}

// ---------------------------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------------------------
export function EditModelPicker() {
  const cur = useEditRecipe()
  const tab = useEdit((s) => s.tab)
  const secondPass = useEdit((s) => s.secondPass)
  const recipes = useCatalog((s) => s.recipes)
  const models = useEdit((s) => s.models)
  const selectRecipe = useEdit((s) => s.selectRecipe)
  const selectVariant = useEdit((s) => s.selectVariant)
  const setModel = useEdit((s) => s.setModel)
  const groups = useMemo(() => groupAnyRecipes(recipesForTab(recipes, tab, secondPass)), [recipes, tab, secondPass])

  if (!cur) return <Card title="Model">No recipe is installed for this tab.</Card>
  const { recipe, variant } = cur
  const noModel = recipe.modelSlots.length === 0 && recipe.variants.length <= 1

  return (
    <Card
      title="Model"
      actions={
        <div className="flex items-center gap-2">
          <UntestedBadge untested={recipe.untested} />
          <RescanButton onRescanned={() => useEdit.getState().scheduleCheck()} />
        </div>
      }
    >
      <div className="space-y-4">
        <ModelPickerView
          groups={groups}
          recipe={recipe}
          variant={variant}
          models={models}
          selectRecipe={selectRecipe}
          selectVariant={selectVariant}
          setModel={setModel}
          oneFamily={
            <p className="text-[13px] text-muted">
              Uses <span className="text-text">{familyLabel(recipe.family)}</span>
            </p>
          }
        />
        {noModel && <p className="text-xs text-faint">{recipe.label} needs no diffusion model.</p>}
      </div>
    </Card>
  )
}

// ---------------------------------------------------------------------------------------------
// Prompt
// ---------------------------------------------------------------------------------------------
export function EditPromptFields() {
  const cur = useEditRecipe()
  const tab = useEdit((s) => s.tab)
  const values = useEdit((s) => s.values)
  const loras = useEdit((s) => s.loras)
  const setValue = useEdit((s) => s.setValue)
  if (!cur || !cur.params.some((p) => p.key === 'prompt')) return null
  const prompt = String(values.prompt ?? '')
  const words = promptTriggers(loras, prompt)
  const hasNegative = cur.params.some((p) => p.key === 'negative')
  const instruction = tab === 'edit'
  return (
    <Card title={instruction ? 'What to change' : 'Prompt'}>
      <div className="space-y-4">
        <Field
          label={instruction ? 'Instruction' : 'Prompt'}
          hint={
            words.length > 0 ? (
              <span>
                Put in front: <span className="text-body">{words.join(', ')}</span>
              </span>
            ) : (
              'Trigger words of the LoRAs you switch on are put in front.'
            )
          }
        >
          <Textarea
            aria-label={instruction ? 'Instruction' : 'Prompt'}
            rows={instruction ? 3 : 4}
            placeholder={instruction ? "Say what to change, e.g. 'make the shirt blue'" : 'Describe the picture'}
            value={prompt}
            onChange={(e) => setValue('prompt', e.target.value)}
          />
        </Field>
        {hasNegative && (
          <Field label="Negative prompt">
            <Textarea
              aria-label="Negative prompt"
              rows={2}
              placeholder="What to leave out"
              value={String(values.negative ?? '')}
              onChange={(e) => setValue('negative', e.target.value)}
            />
          </Field>
        )}
      </div>
    </Card>
  )
}

// ---------------------------------------------------------------------------------------------
// LoRAs
// ---------------------------------------------------------------------------------------------
function LoraRow({ entry, info, family, onRemoved }: { entry: LoraEntry; info: LoraInfo | undefined; family: string; onRemoved: () => void }) {
  const setStrength = useEdit((s) => s.setStrength)
  const remove = useEdit((s) => s.removeLora)
  const toggle = useEdit((s) => s.toggleTrigger)
  const { dir, name } = splitFile(entry.file)
  const note = loraNote(info, family)
  const on = new Set(enabledTriggers(entry).map((w) => w.toLowerCase()))
  return (
    <li className="space-y-2 rounded-lg border border-border bg-panel-2 p-3">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="truncate text-[13px] font-medium" title={entry.file}>
            <span className="text-faint">{dir}</span>
            {name}
          </div>
          <div className="mt-1 flex flex-wrap gap-1.5">
            {info?.adapter === 'rulz-combined' && <Badge tone="accent">Combined</Badge>}
            {note?.kind === 'mismatch' && (
              <Badge tone="warn">
                <AlertTriangle size={12} />
                Trained for {familyLabel(note.family)}
              </Badge>
            )}
            {note?.kind === 'unknown' && <span className="text-xs text-faint">family unknown</span>}
          </div>
        </div>
        <IconButton
          label="Remove LoRA"
          className="size-8"
          onClick={() => {
            remove(entry.file)
            onRemoved()
          }}
        >
          <X size={16} />
        </IconButton>
      </div>
      <div className="flex items-center gap-3">
        <input
          type="range"
          aria-label={`Strength of ${name}`}
          className="min-w-0 flex-1"
          min={STRENGTH_MIN}
          max={STRENGTH_MAX}
          step={STRENGTH_STEP}
          value={entry.strength}
          onChange={(e) => setStrength(entry.file, Number(e.target.value))}
        />
        <NumberInput
          ariaLabel={`Strength number of ${name}`}
          className="w-20"
          value={entry.strength}
          min={STRENGTH_MIN}
          max={STRENGTH_MAX}
          step={STRENGTH_STEP}
          onCommit={(v) => setStrength(entry.file, v)}
        />
      </div>
      {entry.candidates.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5">
          {entry.candidates.map((w) => (
            <Chip key={w} active={on.has(w.toLowerCase())} onClick={() => toggle(entry.file, w)} title="Click to switch off or on">
              {w}
            </Chip>
          ))}
        </div>
      )}
    </li>
  )
}

export function EditLoraStack() {
  const cur = useEditRecipe()
  const stack = useEdit((s) => s.loras)
  const catalog = useCatalog((s) => s.loras)
  const add = useEdit((s) => s.addLora)
  const [adding, setAdding] = useState(false)
  const addButton = useRef<HTMLButtonElement>(null)
  const infoByFile = useMemo(() => new Map(catalog.map((l) => [l.file, l])), [catalog])
  // The upscale-model recipe has no diffusion model, so a LoRA has nothing to act on.
  if (cur && cur.recipe.family === 'upscale-model') return null
  const closePicker = (): void => {
    setAdding(false)
    // The focus was in the picker, which goes away.
    addButton.current?.focus()
  }
  return (
    <Card
      title="LoRAs"
      actions={
        <div className="flex items-center gap-1">
          <RescanButton onRescanned={() => useEdit.getState().scheduleCheck()} />
          <Button ref={addButton} size="sm" onClick={() => setAdding((a) => !a)} aria-expanded={adding}>
            <Plus size={14} />
            Add LoRA
          </Button>
        </div>
      }
    >
      <div className="space-y-3">
        {adding && <LoraPicker loras={catalog} taken={stack.map((l) => l.file)} onPick={add} onClose={closePicker} />}
        {stack.length === 0 ? (
          <p className="text-[13px] text-muted">No LoRAs. Add one to apply it to every picture of this batch.</p>
        ) : (
          <ul className="space-y-2">
            {stack.map((e) => (
              <LoraRow key={e.file} onRemoved={() => addButton.current?.focus()} entry={e} info={infoByFile.get(e.file)} family={cur?.recipe.family ?? ''} />
            ))}
          </ul>
        )}
      </div>
    </Card>
  )
}

// ---------------------------------------------------------------------------------------------
// Seed, batch, card
// ---------------------------------------------------------------------------------------------
function SeedField() {
  const seed = useEdit((s) => s.seed)
  const setSeed = useEdit((s) => s.setSeed)
  const setSeedMode = useEdit((s) => s.setSeedMode)
  const rollSeed = useEdit((s) => s.rollSeed)
  const [draft, setDraft] = useState(String(seed))
  const [error, setError] = useState(false)
  useEffect(() => {
    setDraft(String(seed))
    setError(false)
  }, [seed])
  const commit = (): void => {
    const r = seedCommit(draft, seed, useEdit.getState().seedMode)
    if (r.error) setError(true)
    else {
      setError(false)
      if (r.toFixed) setSeedMode('fixed')
      setSeed(r.seed)
    }
  }
  return (
    <div className="flex items-start gap-2">
      <div className="min-w-0 flex-1">
        <Input
          aria-label="Seed"
          inputMode="numeric"
          className="font-mono tabular-nums"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={commit}
          onKeyDown={(e) => {
            if (e.key === 'Enter') commit()
          }}
        />
        {error && <p className="mt-1 text-xs text-danger-text">A whole number from 0 to {MAX_SEED}</p>}
      </div>
      <IconButton label="Roll a new random seed" className="border border-border bg-panel-2" onClick={rollSeed}>
        <Dices size={16} />
      </IconButton>
    </div>
  )
}

export function EditSeedBatchGpu() {
  const seedMode = useEdit((s) => s.seedMode)
  const setSeedMode = useEdit((s) => s.setSeedMode)
  const count = useEdit((s) => s.count)
  const setCount = useEdit((s) => s.setCount)
  const gpu = useEdit((s) => s.gpu)
  const setGpu = useEdit((s) => s.setGpu)
  const { online, options, sum, effective } = useCardView(gpu)
  return (
    <Card title="Seed, batch and card">
      <div className="space-y-4">
        <Field label="Seed">
          <SeedField />
        </Field>
        <Segmented
          label="Seed mode"
          value={seedMode}
          options={(['random', 'fixed', 'increment'] as const).map((m) => ({ value: m, label: SEED_MODE_LABELS[m] }))}
          onChange={setSeedMode}
        />
        <Field label="Pictures in this batch" hint={`1 to ${MAX_BATCH}`}>
          <NumberInput ariaLabel="Pictures in this batch" className="w-24" value={count} min={1} max={MAX_BATCH} step={1} onCommit={setCount} />
        </Field>
        <Field label="Card" hint={online.length < sum.total ? `${sum.text}. Both quietly uses the one that is up.` : undefined}>
          <Segmented label="Card" stack={options.length > 3} value={effective} options={options} onChange={setGpu} />
          <RentalCardLine gpu={effective} />
        </Field>
      </div>
    </Card>
  )
}

// ---------------------------------------------------------------------------------------------
// More settings (steps, guidance, sampler ...)
// ---------------------------------------------------------------------------------------------
function Param({ p }: { p: RecipeParam }) {
  const value = useEdit((s) => s.values[p.key])
  const setValue = useEdit((s) => s.setValue)
  return <ParamField p={p} value={value} onChange={(v) => setValue(p.key, v)} />
}

export function EditMoreSettings() {
  return <MoreSettingsView params={useEditRecipe()?.params} Param={Param} />
}
