import { ChevronDown, Wand2 } from 'lucide-react'
import { useMemo, useState } from 'react'
import type { ParamKey, RecipeParam } from '@shared/types'
import { Card, Chip, NumberInput, Segmented } from '../components/controls'
import { BatchField, CardChoice, LoadingNote, LoraStack, SeedField, StartBar } from '../components/CreateParts'
import { TabPage } from '../components/TabPage'
import { Field, Input, Select, Textarea } from '../components/ui'
import {
  SEED_MODE_LABELS,
  choicesFor,
  findVariant,
  groupRecipes,
  promptTriggers,
  slotFiles,
  snapToStep,
  validateSize,
  visibleParams
} from '../lib/create'
import { MAX_TEXT, createBlocker } from '../lib/forms'
import { cn, splitFile } from '../lib/format'
import { useCatalog } from '../stores/catalog'
import { currentRecipe, useCreate } from '../stores/create'

const SHOWN: ParamKey[] = ['steps', 'guidance', 'sampler', 'scheduler', 'shift']

function ModelCard() {
  const form = useCreate((s) => s.form)!
  const recipes = useCatalog((s) => s.recipes)
  const files = useCatalog((s) => s.files)
  const selectRecipe = useCreate((s) => s.selectRecipe)
  const selectVariant = useCreate((s) => s.selectVariant)
  const setModel = useCreate((s) => s.setModel)
  const groups = useMemo(() => groupRecipes(recipes), [recipes])
  const recipe = currentRecipe(form.recipeId)
  if (!recipe) return null
  const variant = findVariant(recipe, form.variantId)
  const group = groups.find((g) => g.family === recipe.family)
  return (
    <Card title="Model">
      <div className="space-y-4">
        <Field label="Family">
          <Select
            aria-label="Family"
            value={recipe.family}
            onChange={(e) => {
              const g = groups.find((x) => x.family === e.target.value)
              if (g) selectRecipe(g.recipes[0].id)
            }}
          >
            {groups.map((g) => (
              <option key={g.family} value={g.family}>
                {g.label}
              </option>
            ))}
          </Select>
        </Field>
        {group && group.recipes.length > 1 && (
          <div role="radiogroup" aria-label="Recipe" className="flex flex-wrap gap-1.5">
            {group.recipes.map((r) => (
              <Chip key={r.id} active={r.id === recipe.id} onClick={() => selectRecipe(r.id)}>
                {r.label}
              </Chip>
            ))}
          </div>
        )}
        {recipe.variants.length > 1 && (
          <Field label="Variant">
            <Select aria-label="Variant" value={variant.id} onChange={(e) => selectVariant(e.target.value)}>
              {recipe.variants.map((v) => (
                <option key={v.id} value={v.id}>
                  {v.label}
                </option>
              ))}
            </Select>
          </Field>
        )}
        {recipe.modelSlots.map((slot) => {
          const current = form.models[slot.slot] ?? variant.models[slot.slot]
          const list = slotFiles(files[slot.folder] ?? [], slot.filter, current)
          return (
            <Field key={slot.slot} label={slot.label}>
              <Select aria-label={slot.label} value={current} onChange={(e) => setModel(slot.slot, e.target.value)}>
                {list.map((f) => (
                  <option key={f} value={f}>
                    {splitFile(f).name}
                    {splitFile(f).dir ? `  (${splitFile(f).dir.slice(0, -1)})` : ''}
                  </option>
                ))}
              </Select>
            </Field>
          )
        })}
      </div>
    </Card>
  )
}

function PromptCard() {
  const form = useCreate((s) => s.form)!
  const setValue = useCreate((s) => s.setValue)
  const recipe = currentRecipe(form.recipeId)
  const prompt = String(form.values.prompt ?? '')
  const words = promptTriggers(form.loras, prompt)
  const hasNegative = !!recipe && visibleParams(recipe, findVariant(recipe, form.variantId)).some((p) => p.key === 'negative')
  return (
    <Card title="Prompt">
      <div className="space-y-4">
        <Field
          label="Prompt"
          hint={words.length > 0 ? <span>Put in front: <span className="text-body">{words.join(', ')}</span></span> : 'Trigger words of the LoRAs you switch on are put in front.'}
        >
          <Textarea aria-label="Prompt" rows={5} maxLength={MAX_TEXT} placeholder="Describe the picture" value={prompt} onChange={(e) => setValue('prompt', e.target.value)} />
        </Field>
        {hasNegative && (
          <Field label="Negative prompt">
            <Textarea aria-label="Negative prompt" rows={2} maxLength={MAX_TEXT} placeholder="What to leave out" value={String(form.values.negative ?? '')} onChange={(e) => setValue('negative', e.target.value)} />
          </Field>
        )}
      </div>
    </Card>
  )
}

function SizeCard() {
  const form = useCreate((s) => s.form)!
  const setSize = useCreate((s) => s.setSize)
  const [error, setError] = useState<string | null>(null)
  const recipe = currentRecipe(form.recipeId)
  const wp = recipe?.params.find((p) => p.key === 'width')
  const hp = recipe?.params.find((p) => p.key === 'height')
  if (!recipe || !wp || !hp) return null
  const w = Number(form.values.width ?? wp.default)
  const h = Number(form.values.height ?? hp.default)
  const apply = (nw: number, nh: number): void => {
    const sw = snapToStep(nw, wp)
    const sh = snapToStep(nh, hp)
    setError(validateSize(sw, sh, recipe.params)?.message ?? null)
    setSize(sw, sh)
  }
  return (
    <Card title="Size">
      <div className="space-y-4">
        <div role="radiogroup" aria-label="Size presets" className="flex flex-wrap gap-1.5">
          {recipe.sizes.map(([pw, ph]) => (
            <Chip key={`${pw}x${ph}`} active={pw === w && ph === h} onClick={() => apply(pw, ph)}>
              {pw} x {ph}
            </Chip>
          ))}
        </div>
        <div className="grid grid-cols-2 gap-3">
          <Field label="Width" hint={`${wp.min ?? 64} to ${wp.max ?? 4096}, steps of ${wp.step ?? 1}`}>
            <NumberInput ariaLabel="Width" value={w} min={wp.min ?? 64} max={wp.max ?? 4096} step={wp.step} onCommit={(v) => apply(v, h)} />
          </Field>
          <Field label="Height" hint={`${hp.min ?? 64} to ${hp.max ?? 4096}, steps of ${hp.step ?? 1}`}>
            <NumberInput ariaLabel="Height" value={h} min={hp.min ?? 64} max={hp.max ?? 4096} step={hp.step} onCommit={(v) => apply(w, v)} />
          </Field>
        </div>
        {error && <p className="text-xs text-danger-text">{error}</p>}
      </div>
    </Card>
  )
}

function ParamField({ p }: { p: RecipeParam }) {
  const value = useCreate((s) => s.form?.values[p.key])
  const setValue = useCreate((s) => s.setValue)
  const current = value ?? p.default
  if (p.kind === 'choice') {
    const list = choicesFor(p)
    if (list.length === 0) {
      return (
        <Field label={p.label}>
          <Input aria-label={p.label} value={String(current)} onChange={(e) => setValue(p.key, e.target.value)} />
        </Field>
      )
    }
    const options = list.includes(String(current)) ? list : [String(current), ...list]
    return (
      <Field label={p.label}>
        <Select aria-label={p.label} value={String(current)} onChange={(e) => setValue(p.key, e.target.value)}>
          {options.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </Select>
      </Field>
    )
  }
  return (
    <Field label={p.label}>
      <NumberInput ariaLabel={p.label} value={Number(current)} min={p.min ?? 0} max={p.max ?? 1000} step={p.step} onCommit={(v) => setValue(p.key, snapToStep(v, p))} />
    </Field>
  )
}

function MoreSettings() {
  const form = useCreate((s) => s.form)!
  const [open, setOpen] = useState(false)
  const recipe = currentRecipe(form.recipeId)
  if (!recipe) return null
  const params = visibleParams(recipe, findVariant(recipe, form.variantId)).filter((p) => SHOWN.includes(p.key))
  if (params.length === 0) return null
  return (
    <Card>
      <button type="button" aria-expanded={open} onClick={() => setOpen((o) => !o)} className="flex min-h-9 w-full items-center justify-between font-[family-name:var(--font-display)] text-[15px] font-semibold">
        More settings
        <ChevronDown size={17} className={cn('text-muted transition-transform', open && 'rotate-180')} />
      </button>
      {open && (
        <div className="mt-4 grid grid-cols-2 gap-3">
          {params.map((p) => (
            <ParamField key={p.key} p={p} />
          ))}
        </div>
      )}
    </Card>
  )
}

function SeedCard() {
  const form = useCreate((s) => s.form)!
  const setSeedMode = useCreate((s) => s.setSeedMode)
  const typeSeed = useCreate((s) => s.typeSeed)
  const rollSeed = useCreate((s) => s.rollSeed)
  const setCount = useCreate((s) => s.setCount)
  const setGpu = useCreate((s) => s.setGpu)
  return (
    <Card title="Seed, batch and card">
      <div className="space-y-4">
        <Field label="Seed" hint={form.seedMode === 'random' ? 'A new random seed is used for each batch. Typing one switches to Fixed.' : undefined}>
          <SeedField seed={form.seed} onType={typeSeed} onRoll={rollSeed} />
        </Field>
        <Segmented label="Seed mode" value={form.seedMode} options={(['random', 'fixed', 'increment'] as const).map((m) => ({ value: m, label: SEED_MODE_LABELS[m] }))} onChange={setSeedMode} />
        <BatchField count={form.count} onChange={setCount} />
        <CardChoice gpu={form.gpu} onChange={setGpu} />
      </div>
    </Card>
  )
}

function Loras() {
  const form = useCreate((s) => s.form)!
  const loras = useCatalog((s) => s.loras)
  const add = useCreate((s) => s.addLora)
  const remove = useCreate((s) => s.removeLora)
  const setStrength = useCreate((s) => s.setStrength)
  const toggle = useCreate((s) => s.toggleTrigger)
  const recipe = currentRecipe(form.recipeId)
  if (!recipe) return null
  return (
    <LoraStack
      entries={form.loras}
      offered={loras}
      family={recipe.family}
      emptyText="No LoRAs. Tap Add LoRA to pick one."
      onAdd={add}
      onRemove={remove}
      onStrength={setStrength}
      onToggle={toggle}
    />
  )
}

export function Create() {
  const ready = useCreate((s) => s.ready)
  const form = useCreate((s) => s.form)
  const checks = useCreate((s) => s.checks)
  const submitting = useCreate((s) => s.submitting)
  const note = useCreate((s) => s.note)
  const start = useCreate((s) => s.start)
  const catalogLoaded = useCatalog((s) => s.loaded)
  const catalogError = useCatalog((s) => s.error)
  const recipes = useCatalog((s) => s.recipes)
  const have = recipes.some((r) => r.task === 'text-to-image')

  let body
  if (!catalogLoaded) body = <LoadingNote text="Reading the recipes and models…" error={catalogError} />
  else if (!have) body = <p className="p-4 text-[14px] text-muted">RulZ Studio on the computer has no picture recipes installed.</p>
  else if (!ready || !form) body = <LoadingNote text="Getting the form ready…" />
  else
    body = (
      <div className="mx-auto max-w-lg space-y-4 p-4">
        {catalogError && <p className="text-[13px] text-danger-text">{catalogError} The rest is shown; it is read again when the connection comes back.</p>}
        {note && <p className="text-[13px] text-warn-text">{note}</p>}
        <ModelCard />
        <PromptCard />
        <SizeCard />
        <MoreSettings />
        <Loras />
        <SeedCard />
      </div>
    )
  return (
    <TabPage
      title="Create"
      bottom={form && ready ? <StartBar checks={checks} gpu={form.gpu} blocker={createBlocker(form)} submitting={submitting} onStart={() => void start()} icon={<Wand2 size={17} />} /> : undefined}
    >
      {body}
    </TabPage>
  )
}
