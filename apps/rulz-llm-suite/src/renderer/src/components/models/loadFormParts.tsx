// The parts of the load settings that a llama.cpp model and a Basalt model share: LoadSettingsForm and BasaltLoadForm.
import * as Collapsible from '@radix-ui/react-collapsible'
import { ChevronRight } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import type { AppMode } from '@shared/modes'
import { REASONING_EFFORTS, type LoadConfig, type ModelSampling, type ReasoningEffort } from '@shared/types'
import { breakersToText, textToBreakers } from '@shared/variety'
import { formatTokens } from '../../lib/format'
import { EFFORT_LABELS } from '../chat/InferencePanel'
import { Field, NumberInput, Select, Slider, Switch, Textarea } from '../ui'

const MODE_NAMES = { writing: 'Writing', adventure: 'Adventure' } as const
const CTX_PRESETS = [4096, 8192, 16384, 32768, 65536, 131072, 262144]

/** The context length: a slider up to the model's own, a number, and the usual sizes. Empty = `autoLabel`. */
export function ContextLengthField({
  value,
  max,
  hint,
  autoLabel,
  onChange,
  children
}: {
  value: number | null
  max: number
  hint?: string
  autoLabel: string
  onChange: (v: number | null) => void
  /** A line under the sizes. */
  children?: ReactNode
}) {
  return (
    <Field label="Context length" hint={hint}>
      <div className="flex items-center gap-3">
        <Slider value={value ?? max} min={512} max={max} step={512} disabled={value === null} onChange={onChange} />
        <NumberInput
          value={value}
          placeholder="Auto"
          min={512}
          max={max}
          step={512}
          onChange={(v) => onChange(v === null ? null : Math.min(max, Math.max(512, Math.round(v))))}
        />
      </div>
      <div className="flex flex-wrap gap-1">
        <PresetChip active={value === null} onClick={() => onChange(null)}>
          {autoLabel}
        </PresetChip>
        {CTX_PRESETS.filter((p) => p <= max).map((p) => (
          <PresetChip key={p} active={value === p} onClick={() => onChange(p)}>
            {formatTokens(p)}
          </PresetChip>
        ))}
      </div>
      {children}
    </Field>
  )
}

/** Thinking, reasoning effort and thinking budget of a model. */
export function ThinkingSettings({
  config,
  onChange,
  mode,
  effortHint
}: {
  config: LoadConfig
  onChange: (c: LoadConfig) => void
  mode?: AppMode
  effortHint: string
}) {
  const set = <K extends keyof LoadConfig>(key: K, value: LoadConfig[K]): void => onChange({ ...config, [key]: value })
  return (
    <div className="space-y-2">
      <Field
        inline
        label="Thinking"
        hint="The model's default for requests that leave thinking on Auto, including chats and programs using the API server. A chat's own Thinking setting wins."
      >
        <Select className="w-28" value={config.thinking} onChange={(e) => set('thinking', e.target.value as LoadConfig['thinking'])}>
          <option value="auto">Auto</option>
          <option value="on">On</option>
          <option value="off">Off</option>
        </Select>
      </Field>
      {config.thinking !== 'off' && (
        <>
          <Field inline label="Reasoning effort" hint={effortHint}>
            <Select className="w-40" value={config.reasoningEffort} onChange={(e) => set('reasoningEffort', e.target.value as ReasoningEffort)}>
              {REASONING_EFFORTS.map((r) => (
                <option key={r} value={r}>
                  {EFFORT_LABELS[r]}
                </option>
              ))}
            </Select>
          </Field>
          <Field inline label="Thinking budget" hint="Tokens of thinking before the answer is forced; empty = no limit">
            <NumberInput
              value={config.thinkingBudget}
              placeholder="None"
              min={0}
              max={1_000_000}
              step={256}
              onChange={(v) => set('thinkingBudget', v === null ? null : Math.max(0, Math.min(1_000_000, Math.round(v))))}
            />
          </Field>
        </>
      )}
      {(mode === 'writing' || mode === 'adventure') && (
        <p className="text-[11px] text-faint">
          {MODE_NAMES[mode]} sends every request with thinking off, so these settings only affect other programs that use this model.
        </p>
      )}
    </div>
  )
}

type SamplingKey = Exclude<keyof ModelSampling, 'override' | 'drySequenceBreakers'>
const SAMPLING_FIELDS: { key: SamplingKey; label: string; hint: string; placeholder: string; min: number; max: number; step: number; integer?: boolean }[] = [
  { key: 'temperature', label: 'Temperature', hint: 'Higher = more varied, lower = more predictable', placeholder: '0.8', min: 0, max: 5, step: 0.05 },
  { key: 'topK', label: 'Top K', hint: 'Pick only from this many likeliest tokens; 0 = off', placeholder: '40', min: 0, max: 1000, step: 1, integer: true },
  { key: 'topP', label: 'Top P', hint: 'Pick from the likeliest tokens that add up to this share', placeholder: '0.95', min: 0, max: 1, step: 0.01 },
  { key: 'minP', label: 'Min P', hint: 'Drop tokens far less likely than the top one', placeholder: '0.05', min: 0, max: 1, step: 0.01 },
  { key: 'repeatPenalty', label: 'Repeat penalty', hint: '1 = off; higher discourages repeating recent text', placeholder: '1.0', min: 0, max: 5, step: 0.05 },
  { key: 'presencePenalty', label: 'Presence penalty', hint: 'Above 0 nudges toward new topics', placeholder: '0', min: -2, max: 2, step: 0.1 },
  { key: 'dryMultiplier', label: 'DRY multiplier', hint: '0 = off; around 0.8 stops the model repeating earlier phrases', placeholder: '0', min: 0, max: 5, step: 0.1 },
  { key: 'dryBase', label: 'DRY base', hint: 'How fast the penalty grows with the length of the repeat', placeholder: '1.75', min: 1, max: 10, step: 0.05 },
  { key: 'dryAllowedLength', label: 'DRY allowed length', hint: 'Repeats up to this many tokens are not penalised', placeholder: '2', min: 1, max: 1000, step: 1, integer: true },
  { key: 'dryPenaltyLastN', label: 'DRY look-back', hint: 'Tokens to look back over; -1 = the whole context', placeholder: '-1', min: -1, max: 1000000, step: 1, integer: true },
  { key: 'xtcProbability', label: 'XTC probability', hint: '0 = off; around 0.5 now and then skips the likeliest tokens for fresher wording', placeholder: '0', min: 0, max: 1, step: 0.05 },
  { key: 'xtcThreshold', label: 'XTC threshold', hint: 'Only tokens above this chance can be skipped; above 0.5 turns XTC off', placeholder: '0.1', min: 0, max: 1, step: 0.01 }
]

const DRY_KEYS: SamplingKey[] = ['dryMultiplier', 'dryBase', 'dryAllowedLength', 'dryPenaltyLastN']

/**
 * The sampling values for programs that reach the model through the API server. `basalt`: without DRY, which Basalt does not
 * have, and with what an empty value means there: the pack's own, which this app does not know, so nothing is shown for it.
 */
export function ApiSampling({ sampling, onChange, basalt }: { sampling: ModelSampling; onChange: (s: ModelSampling) => void; basalt?: boolean }) {
  const [open, setOpen] = useState(false)
  const setSampling = <K extends keyof ModelSampling>(key: K, value: ModelSampling[K]): void => onChange({ ...sampling, [key]: value })
  const fields = basalt ? SAMPLING_FIELDS.filter((f) => !DRY_KEYS.includes(f.key)) : SAMPLING_FIELDS
  const count = fields.filter((f) => sampling[f.key] !== null).length + (!basalt && sampling.drySequenceBreakers !== null ? 1 : 0)
  return (
    <Collapsible.Root open={open} onOpenChange={setOpen}>
      <Collapsible.Trigger className="flex items-center gap-1 text-xs font-medium text-muted hover:text-text">
        <ChevronRight size={14} className={open ? 'rotate-90 transition-transform' : 'transition-transform'} />
        API server sampling{count > 0 && <span className="text-faint"> · {count} set{sampling.override ? ', override' : ''}</span>}
      </Collapsible.Trigger>
      <Collapsible.Content className="mt-3 space-y-1">
        <p className="pb-1 text-[11px] text-faint">
          Used by programs that reach this model through the API server, when a request leaves a value out. Empty ={' '}
          {basalt ? "the pack's own value, or Basalt's default" : "llama.cpp's default"}. Chats and the app's modes use their own sampling
          settings, not these.
        </p>
        {fields.map((f) => (
          <Field key={f.key} inline label={f.label} hint={f.hint}>
            <NumberInput
              value={sampling[f.key]}
              placeholder={basalt ? 'Default' : f.placeholder}
              min={f.min}
              max={f.max}
              step={f.step}
              onChange={(v) => setSampling(f.key, v === null ? null : Math.max(f.min, Math.min(f.max, f.integer ? Math.round(v) : v)))}
            />
          </Field>
        ))}
        {!basalt && (
          <Field label="DRY sequence breakers" hint="One per line; empty = llama.cpp's own. Names added here are never penalised by DRY. Write a newline as \n">
            <Textarea
              rows={2}
              className="font-mono text-xs"
              placeholder={'\\n\n:\n"\n*'}
              defaultValue={breakersToText(sampling.drySequenceBreakers ?? [])}
              onBlur={(e) => {
                const list = textToBreakers(e.target.value)
                setSampling('drySequenceBreakers', list.length ? list : null)
              }}
            />
          </Field>
        )}
        <Field
          inline
          label="Override what programs send"
          hint="Use the values above even when a request sets its own, e.g. Claude Code's temperature. Empty values still keep the request's"
        >
          <Switch checked={sampling.override} onCheckedChange={(v) => setSampling('override', v)} />
        </Field>
      </Collapsible.Content>
    </Collapsible.Root>
  )
}

/** The "Advanced" part of the form, closed at first. */
export function AdvancedSection({ children }: { children: ReactNode }) {
  const [open, setOpen] = useState(false)
  return (
    <Collapsible.Root open={open} onOpenChange={setOpen}>
      <Collapsible.Trigger className="flex items-center gap-1 text-xs font-medium text-muted hover:text-text">
        <ChevronRight size={14} className={open ? 'rotate-90 transition-transform' : 'transition-transform'} />
        Advanced
      </Collapsible.Trigger>
      <Collapsible.Content className="mt-3 space-y-1">{children}</Collapsible.Content>
    </Collapsible.Root>
  )
}

export function PresetChip({ active, onClick, children }: { active: boolean; onClick: () => void; children: ReactNode }) {
  return (
    <button
      type="button"
      aria-pressed={active}
      onClick={onClick}
      className={
        active
          ? 'rounded border border-accent/50 bg-accent-soft px-1.5 py-px text-[11px] text-accent-text'
          : 'rounded border border-border px-1.5 py-px text-[11px] text-muted hover:bg-hover hover:text-text'
      }
    >
      {children}
    </button>
  )
}
