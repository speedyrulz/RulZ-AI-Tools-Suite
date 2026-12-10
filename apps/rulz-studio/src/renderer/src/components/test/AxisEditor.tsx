import { MAX_SEED, type JobSettings, type LoraInfo, type RecipeSummary } from '@shared/types'
import { Dices, Plus, X } from 'lucide-react'
import { choicesFor, findVariant, hasParam, visibleParams } from '../../lib/create'
import { splitFile } from '../../lib/format'
import {
  AXIS_KINDS,
  AXIS_LABELS,
  axisUnavailable,
  newAxisDraft,
  newTestSeed,
  toggleFile,
  type AxisDraft,
  type AxisKind
} from '../../lib/test-spec'
import { Button, Checkbox, Chip, Field, Input, Select } from '../ui'
import { FileChips, LoraFilePicker, NumberChips } from './parts'

/** Which LoRA of the base stack an axis changes (only asked when there are several). */
export function LoraSlotSelect({ base, value, onChange }: { base: JobSettings; value: number; onChange: (slot: number) => void }) {
  if (base.loras.length < 2) return null
  return (
    <Field label="Which LoRA">
      <Select aria-label="Which LoRA" value={String(value)} onChange={(e) => onChange(Number(e.target.value))}>
        {base.loras.map((l, i) => (
          <option key={`${l.file}-${i}`} value={i}>
            {splitFile(l.file).name}
          </option>
        ))}
      </Select>
    </Field>
  )
}

/** Choose what an axis changes and its values. `optional` adds a "Nothing" choice (the rows). */
export function AxisEditor({
  label,
  draft,
  onChange,
  base,
  recipe,
  loras,
  optional,
  hasPromptSet
}: {
  label: string
  draft: AxisDraft | null
  onChange: (draft: AxisDraft | null) => void
  base: JobSettings
  recipe: RecipeSummary | undefined
  loras: LoraInfo[]
  optional?: boolean
  hasPromptSet: boolean
}) {
  const set = (patch: Partial<AxisDraft>): void => {
    if (draft) onChange({ ...draft, ...patch })
  }
  const shown = recipe ? visibleParams(recipe, findVariant(recipe, base.variantId)) : []

  return (
    <div className="space-y-3 rounded-lg border border-border bg-panel-2 p-3">
      <Field label={label}>
        <Select
          aria-label={label}
          value={draft?.kind ?? ''}
          onChange={(e) => {
            const kind = e.target.value as AxisKind | ''
            onChange(kind ? newAxisDraft(kind, base, recipe) : null)
          }}
        >
          {optional && <option value="">Nothing (one row per prompt and seed)</option>}
          {AXIS_KINDS.map((k) => {
            const why = axisUnavailable(k, base, recipe)
            return (
              <option key={k} value={k} disabled={why !== null && draft?.kind !== k}>
                {AXIS_LABELS[k]}
                {why ? ` (${why})` : ''}
              </option>
            )
          })}
        </Select>
      </Field>

      {draft?.kind === 'loraStrength' && (
        <>
          <LoraSlotSelect base={base} value={draft.loraIndex} onChange={(loraIndex) => set({ loraIndex })} />
          <Field label="Strengths" hint="From -2 to 2.">
            <NumberChips label="strength" values={draft.numbers} min={-2} max={2} onChange={(numbers) => set({ numbers })} />
          </Field>
        </>
      )}

      {draft?.kind === 'loraFile' && (
        <>
          <LoraSlotSelect base={base} value={draft.loraIndex} onChange={(loraIndex) => set({ loraIndex })} />
          <Field label="LoRA files" hint="Trigger words stay those of the base LoRA.">
            <div className="space-y-2">
              <FileChips files={draft.files} onRemove={(f) => set({ files: draft.files.filter((x) => x !== f) })} />
              <Checkbox checked={draft.files.includes('')} onChange={() => set({ files: toggleFile(draft.files, '', []) })}>
                Include a column without this LoRA
              </Checkbox>
              <LoraFilePicker selected={draft.files} loras={loras} onToggle={(f) => set({ files: toggleFile(draft.files, f, []) })} />
            </div>
          </Field>
        </>
      )}

      {draft?.kind === 'variant' && recipe && (
        <Field label="Model variants" hint="Each uses that variant's own model files.">
          <div className="flex flex-wrap gap-1.5">
            {recipe.variants.map((v) => (
              <Chip
                key={v.id}
                active={draft.choices.includes(v.id)}
                onClick={() => set({ choices: draft.choices.includes(v.id) ? draft.choices.filter((c) => c !== v.id) : [...draft.choices, v.id] })}
              >
                {v.label}
              </Chip>
            ))}
          </div>
        </Field>
      )}

      {draft?.kind === 'steps' && (
        <Field label="Steps">
          <NumberChips
            label="steps"
            integer
            values={draft.numbers}
            min={hasParam(shown, 'steps')?.min ?? 1}
            max={hasParam(shown, 'steps')?.max ?? 1000}
            onChange={(numbers) => set({ numbers })}
          />
        </Field>
      )}

      {draft?.kind === 'guidance' && (
        <Field label="Guidance">
          <NumberChips
            label="guidance"
            values={draft.numbers}
            min={hasParam(shown, 'guidance')?.min ?? 0}
            max={hasParam(shown, 'guidance')?.max ?? 100}
            onChange={(numbers) => set({ numbers })}
          />
        </Field>
      )}

      {draft?.kind === 'sampler' && (
        <Field label="Samplers">
          <div className="flex flex-wrap gap-1.5">
            {(hasParam(shown, 'sampler') ? choicesFor(hasParam(shown, 'sampler')!) : []).map((c) => (
              <Chip
                key={c}
                active={draft.choices.includes(c)}
                onClick={() => set({ choices: draft.choices.includes(c) ? draft.choices.filter((x) => x !== c) : [...draft.choices, c] })}
              >
                {c}
              </Chip>
            ))}
          </div>
        </Field>
      )}

      {draft?.kind === 'seed' && (
        <Field label="Seeds" hint="The seed list below is not used when a seed is on a column or row.">
          <NumberChips label="seed" integer min={0} max={MAX_SEED} values={draft.numbers} onChange={(numbers) => set({ numbers })}>
            <Button size="sm" onClick={() => set({ numbers: [...draft.numbers, newTestSeed(draft.numbers)] })}>
              <Dices size={14} />
              Add random seed
            </Button>
          </NumberChips>
        </Field>
      )}

      {draft?.kind === 'promptReplace' && (
        <>
          <Field
            label="Find in the prompt"
            hint={
              !hasPromptSet && typeof base.values.prompt === 'string' && draft.find && !base.values.prompt.includes(draft.find)
                ? 'This text is not in the base prompt, so nothing would change.'
                : 'Every place it appears is replaced by each text below in turn.'
            }
          >
            <Input aria-label="Find in the prompt" value={draft.find} onChange={(e) => set({ find: e.target.value })} />
          </Field>
          <Field label="Replace with" hint="Leave a box empty to take the text out.">
            <ul className="space-y-1.5">
              {draft.replacements.map((r, i) => (
                <li key={i} className="flex gap-2">
                  <Input
                    aria-label={`Replacement ${i + 1}`}
                    value={r}
                    onChange={(e) => set({ replacements: draft.replacements.map((x, j) => (j === i ? e.target.value : x)) })}
                  />
                  <Button size="sm" variant="ghost" aria-label={`Remove replacement ${i + 1}`} onClick={() => set({ replacements: draft.replacements.filter((_, j) => j !== i) })}>
                    <X size={14} />
                  </Button>
                </li>
              ))}
            </ul>
            <Button size="sm" className="mt-1.5" onClick={() => set({ replacements: [...draft.replacements, ''] })}>
              <Plus size={14} />
              Add replacement
            </Button>
          </Field>
        </>
      )}
    </div>
  )
}
