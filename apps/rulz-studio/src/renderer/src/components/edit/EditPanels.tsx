import type { LoraInfo, ParamKey, RecipeParam } from '@shared/types'
import { MAX_SEED } from '@shared/types'
import { AlertTriangle, ChevronDown, Dices, Plus, Search, X } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import {
  MAX_BATCH,
  SEED_MODE_LABELS,
  STRENGTH_MAX,
  STRENGTH_MIN,
  STRENGTH_STEP,
  choicesFor,
  effectiveGpu,
  enabledTriggers,
  familyLabel,
  filterLoras,
  findVariant,
  gpuOptions,
  groupAnyRecipes,
  loraNote,
  promptTriggers,
  serverSummary,
  slotFiles,
  snapToStep,
  visibleParams,
  type LoraEntry
} from '../../lib/create'
import { recipesForTab } from '../../lib/edit'
import { cn, splitFile } from '../../lib/format'
import { useCatalog } from '../../stores/catalog'
import { useEdit } from '../../stores/edit'
import { selectOnlineIds, useServers } from '../../stores/servers'
import { seedCommit } from '../create/SeedBatchGpu'
import { Badge, Button, Card, Chip, Field, IconButton, Input, NumberInput, Segmented, Select, Textarea } from '../ui'

// The Edit page's own versions of the Create page's settings cards. The Create cards read the Create store directly, so
// they cannot be given another store; these use the same logic (lib/create.ts) and the same controls (ui.tsx).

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
  const files = useCatalog((s) => s.files)
  const models = useEdit((s) => s.models)
  const selectRecipe = useEdit((s) => s.selectRecipe)
  const selectVariant = useEdit((s) => s.selectVariant)
  const setModel = useEdit((s) => s.setModel)
  const groups = useMemo(() => groupAnyRecipes(recipesForTab(recipes, tab, secondPass)), [recipes, tab, secondPass])

  if (!cur) return <Card title="Model">No recipe is installed for this tab.</Card>
  const { recipe, variant } = cur
  const group = groups.find((g) => g.family === recipe.family)
  const noModel = recipe.modelSlots.length === 0 && recipe.variants.length <= 1

  return (
    <Card title="Model" actions={<UntestedBadge untested={recipe.untested} />}>
      <div className="space-y-4">
        {groups.length > 1 ? (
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
        ) : (
          <p className="text-[13px] text-muted">
            Uses <span className="text-text">{familyLabel(recipe.family)}</span>
          </p>
        )}
        {group && group.recipes.length > 1 && (
          <div role="radiogroup" aria-label="Recipe" className="flex flex-wrap gap-2">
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
          const current = models[slot.slot] ?? variant.models[slot.slot]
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
function LoraRow({ entry, info, family }: { entry: LoraEntry; info: LoraInfo | undefined; family: string }) {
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
        <IconButton label="Remove LoRA" className="size-8" onClick={() => remove(entry.file)}>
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

function AddLora({ onDone }: { onDone: () => void }) {
  const loras = useCatalog((s) => s.loras)
  const stack = useEdit((s) => s.loras)
  const add = useEdit((s) => s.addLora)
  const [search, setSearch] = useState('')
  const list = useMemo(() => filterLoras(loras, search, stack.map((l) => l.file)), [loras, search, stack])
  return (
    <div className="space-y-2 rounded-lg border border-border bg-sunken p-2">
      <div className="relative">
        <Search size={14} className="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2 text-faint" />
        <Input aria-label="Search LoRAs" placeholder="Search LoRAs" className="pl-9" value={search} autoFocus onChange={(e) => setSearch(e.target.value)} />
      </div>
      <ul className="max-h-56 space-y-0.5 overflow-y-auto">
        {list.slice(0, 80).map((l) => {
          const { dir, name } = splitFile(l.file)
          return (
            <li key={l.file}>
              <button
                className="flex w-full items-center justify-between gap-2 rounded-md px-2 py-1.5 text-left text-[13px] hover:bg-hover"
                onClick={() => {
                  add(l)
                  onDone()
                }}
              >
                <span className="min-w-0 truncate">
                  <span className="text-faint">{dir}</span>
                  {name}
                </span>
                <span className="shrink-0 text-xs text-faint">{l.family ? familyLabel(l.family) : 'family unknown'}</span>
              </button>
            </li>
          )
        })}
        {list.length === 0 && <li className="px-2 py-2 text-xs text-faint">No LoRA matches.</li>}
      </ul>
    </div>
  )
}

export function EditLoraStack() {
  const cur = useEditRecipe()
  const stack = useEdit((s) => s.loras)
  const catalog = useCatalog((s) => s.loras)
  const [adding, setAdding] = useState(false)
  const infoByFile = useMemo(() => new Map(catalog.map((l) => [l.file, l])), [catalog])
  // The upscale-model recipe has no diffusion model, so a LoRA has nothing to act on.
  if (cur && cur.recipe.family === 'upscale-model') return null
  return (
    <Card
      title="LoRAs"
      actions={
        <Button size="sm" onClick={() => setAdding((a) => !a)} aria-expanded={adding}>
          <Plus size={14} />
          Add LoRA
        </Button>
      }
    >
      <div className="space-y-3">
        {adding && <AddLora onDone={() => setAdding(false)} />}
        {stack.length === 0 ? (
          <p className="text-[13px] text-muted">No LoRAs. Add one to apply it to every picture of this batch.</p>
        ) : (
          <ul className="space-y-2">
            {stack.map((e) => (
              <LoraRow key={e.file} entry={e} info={infoByFile.get(e.file)} family={cur?.recipe.family ?? ''} />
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
  const servers = useServers((s) => s.servers)
  const statuses = useServers((s) => s.statuses)
  const online = selectOnlineIds({ servers, statuses })
  const options = gpuOptions(servers, statuses)
  const sum = serverSummary(servers, statuses)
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
          <Segmented label="Card" value={effectiveGpu(gpu, online)} options={options} onChange={setGpu} />
        </Field>
      </div>
    </Card>
  )
}

// ---------------------------------------------------------------------------------------------
// More settings (steps, guidance, sampler ...)
// ---------------------------------------------------------------------------------------------
const SHOWN: ParamKey[] = ['steps', 'guidance', 'sampler', 'scheduler', 'shift']

function ParamField({ p }: { p: RecipeParam }) {
  const value = useEdit((s) => s.values[p.key])
  const setValue = useEdit((s) => s.setValue)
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
      <NumberInput
        ariaLabel={p.label}
        value={Number(current)}
        min={p.min ?? 0}
        max={p.max ?? 1000}
        step={p.step}
        onCommit={(v) => setValue(p.key, snapToStep(v, p))}
      />
    </Field>
  )
}

export function EditMoreSettings() {
  const cur = useEditRecipe()
  const [open, setOpen] = useState(false)
  if (!cur) return null
  const params = cur.params.filter((p) => SHOWN.includes(p.key))
  if (params.length === 0) return null
  return (
    <Card>
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center justify-between font-[family-name:var(--font-display)] text-[15px] font-semibold"
      >
        More settings
        <ChevronDown size={16} className={cn('text-muted transition-transform', open && 'rotate-180')} />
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
