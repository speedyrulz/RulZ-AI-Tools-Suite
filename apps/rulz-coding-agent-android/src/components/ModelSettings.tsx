// The phone's version of the computer's Settings > Model settings: the same settings, laid out for a narrow screen.
import { useEffect, useRef, useState, type ReactNode } from 'react'
import { toast } from 'sonner'
import { DEFAULT_MAX_OUTPUT_TOKENS, KV_CACHE_TYPES, REASONING_EFFORTS, recommendedSampling } from '@shared/defaults'
import { CLOUD_CONTEXT_NOTE, MODE_LABEL } from '@shared/modes'
import { clampFillLimit, fillChoices, fillSummary, MAX_FILL_GB, MIN_FILL_GB, parseTensorSplit, rebalanceSplit, splitChoice, splitChoicePatch, toPercents } from '@shared/split'
import type { AgentMode, KvCacheType, LoadEstimate, LoadSettings, ModelLoadInfo, ModelModes, ReasoningEffort, SamplingSettings } from '@shared/types'
import { errorMessage, invoke } from '../lib/api'
import { cn, formatBytes, formatTokens } from '../lib/format'
import { openingSettingsFor, samplingNumber } from '../lib/modeLogic'
import { MAX_CONTEXT_FALLBACK, MAX_GPU_LAYERS, MIN_CONTEXT, validContext, validGpuLayers } from '../lib/uiLogic'
import { useApp } from '../stores/app'
import { useLink } from '../stores/link'
import { useModelModes, useModes } from '../stores/modes'
import { RentalNote } from './common'
import { SavedBox } from './SavedBox'
import { Badge, Button, Field, Input, Select, Switch } from './ui'

/**
 * Number box that allows an empty value (mapped to null). What is typed stays as typed; it is applied when the box loses focus
 * or Enter is pressed. `live`: a number inside [min, max], or an emptied box, is also reported while typing, so a Save button is
 * ready for the first tap; not for boxes whose every change is a saved request.
 */
function NumberBox({
  label,
  value,
  onChange,
  placeholder,
  min,
  max,
  step,
  live
}: {
  label: string
  value: number | null
  onChange: (v: number | null) => void
  placeholder?: string
  min?: number
  max?: number
  step?: number
  live?: boolean
}) {
  const [draft, setDraft] = useState<string | null>(null)
  /** The value from before a number was reported while typing: it comes back when the typing ends in something that is turned down. */
  const before = useRef<{ value: number | null } | null>(null)
  const commit = (el: HTMLInputElement): void => {
    if (before.current) onChange(before.current.value)
    before.current = null
    // Unfinished text ("-", "1e") reads as empty, but it is no wish to clear the value. The browser keeps showing it, so it is wiped by hand.
    if (el.validity.badInput) {
      el.value = ''
      setDraft(null)
      return
    }
    if (draft === null) return
    const raw = draft.trim()
    // An out-of-range value is turned down by onChange; the box then shows the saved value again.
    if (raw === '') onChange(null)
    else {
      const n = Number(raw)
      if (Number.isFinite(n)) onChange(n)
    }
    setDraft(null)
  }
  const typed = (el: HTMLInputElement): void => {
    const raw = el.value
    setDraft(raw)
    if (!live) return
    // Back to the value from before first, so a number that onChange turns down doesn't leave its first digits as the value.
    if (before.current) onChange(before.current.value)
    if (raw === '' && !el.validity.badInput) {
      before.current ??= { value }
      return onChange(null)
    }
    const n = Number(raw)
    if (raw.trim() === '' || !Number.isFinite(n) || (min !== undefined && n < min) || (max !== undefined && n > max)) return
    before.current ??= { value }
    onChange(n)
  }
  return (
    <Input
      type="number"
      inputMode="decimal"
      aria-label={label}
      className="h-10 w-28 text-right tabular-nums"
      value={draft ?? value ?? ''}
      placeholder={placeholder}
      min={min}
      max={max}
      step={step}
      onChange={(e) => typed(e.currentTarget)}
      onBlur={(e) => commit(e.currentTarget)}
      onKeyDown={(e) => {
        if (e.key === 'Enter') commit(e.currentTarget)
      }}
    />
  )
}

function SubHeading({ children }: { children: ReactNode }) {
  return <div className="pt-3 text-[13px] font-medium text-muted">{children}</div>
}

type NumericKey = 'temperature' | 'topP' | 'topK' | 'repeatPenalty' | 'maxOutputTokens'

const SAMPLING_FIELDS: { key: NumericKey; label: string; hint: string; min: number; max: number; step: number }[] = [
  { key: 'temperature', label: 'Creativity (temperature)', hint: 'Lower = more predictable code', min: 0, max: 2, step: 0.05 },
  { key: 'topP', label: 'Top P', hint: 'Likeliest words adding up to this share', min: 0, max: 1, step: 0.05 },
  { key: 'topK', label: 'Top K', hint: 'This many likeliest words (0 = no limit)', min: 0, max: 1000, step: 1 },
  { key: 'repeatPenalty', label: 'Repeat penalty', hint: 'Above 1 discourages repeating', min: 0.5, max: 2, step: 0.01 },
  { key: 'maxOutputTokens', label: 'Longest answer', hint: 'Tokens in one reply or tool call', min: 256, max: 131072, step: 256 }
]

/** The computer drops a bigger budget, which would leave no limit at all. */
const MAX_THINKING_BUDGET = 131072

const EMPTY_SAMPLING: Record<string, SamplingSettings> = {}
/** Sampling edits go out one at a time, each built from what the one before saved. */
let samplingQueue: Promise<unknown> = Promise.resolve()

/** The request field LLM Suite uses for each of this form's numbers. */
const REQUEST_FIELD: Partial<Record<NumericKey, string>> = { temperature: 'temperature', topP: 'top_p', topK: 'top_k', repeatPenalty: 'repeat_penalty' }

/** What stays when the values overridden here are cleared: the longest answer is this app's own setting. */
const onlyLength = (own: SamplingSettings): SamplingSettings => (own.maxOutputTokens === undefined ? {} : { maxOutputTokens: own.maxOutputTokens })

/** How the model writes: the owner's values over LLM Suite's Coding values over the recommended ones, saved per model on the computer. */
function Sampling({ model, modes }: { model: string; modes: ModelModes | null | undefined }) {
  const all = useApp((s) => s.settings?.modelSampling ?? EMPTY_SAMPLING)
  const update = useApp((s) => s.updateSettings)
  const own = all[model] ?? {}
  const suite = modes?.modes.coding.sampling ?? null
  const suiteRe = modes?.modes.re.sampling ?? null
  const rec: SamplingSettings = { maxOutputTokens: DEFAULT_MAX_OUTPUT_TOKENS, ...recommendedSampling(model) }
  /** LLM Suite's Coding value for a field, when it has one: it shows grey, and a value set here overrides it. */
  const suiteValue = (key: NumericKey): number | undefined => {
    const field = REQUEST_FIELD[key]
    const v = field && suite ? suite[field] : undefined
    return typeof v === 'number' ? v : undefined
  }
  const overridden = SAMPLING_FIELDS.filter((f) => own[f.key] !== undefined && suiteValue(f.key) !== undefined)

  // Every change (edits and the reset buttons) is built from what the computer has saved when its request is
  // sent, one after the other, not from this phone's copy: the computer doesn't tell the phone about changes
  // made there, and the whole map is replaced. A change is dropped when another computer was chosen meanwhile.
  // Tells whether it was saved.
  const queueSampling = (change: (latest: Record<string, SamplingSettings>) => Record<string, SamplingSettings>): Promise<boolean> => {
    const computer = useLink.getState().currentId
    const left = (): boolean => useLink.getState().currentId !== computer
    const saved = samplingQueue
      .then(async () => {
        if (left()) return false
        const latest = await invoke('settings:get')
        if (left()) return false
        return await update({ modelSampling: change(latest.modelSampling ?? EMPTY_SAMPLING) })
      })
      // Caught here, so a failed change never blocks the ones after it.
      .catch((e: unknown) => {
        toast.error(`Could not save settings: ${errorMessage(e)}`)
        return false
      })
    samplingQueue = saved
    return saved
  }
  const set = <K extends keyof SamplingSettings>(key: K, v: SamplingSettings[K] | undefined): Promise<boolean> =>
    queueSampling((latest) => {
      const next: SamplingSettings = { ...(latest[model] ?? {}) }
      if (v === undefined || v === '') delete next[key]
      else next[key] = v
      const rest = { ...latest }
      if (Object.keys(next).length) rest[model] = next
      else delete rest[model]
      return rest
    })
  const thinkingOff = own.thinking === 'off'

  return (
    <div className="space-y-1">
      {suite && (
        <p className="pb-1 text-[12px] text-faint">
          RulZ LLM Suite has Coding sampling for this model: its values show in grey, and a value you set here overrides it
          {overridden.length > 0 && <> ({overridden.map((f) => `${f.label.split(' (')[0]}: ${suiteValue(f.key)} there`).join(', ')})</>}.
        </p>
      )}
      {SAMPLING_FIELDS.map((f) => (
        <Field key={f.key} label={f.label} hint={f.hint} inline>
          <NumberBox
            label={f.label}
            value={own[f.key] ?? null}
            placeholder={suiteValue(f.key) !== undefined ? String(suiteValue(f.key)) : rec[f.key] !== undefined ? String(rec[f.key]) : 'Default'}
            min={f.min}
            max={f.max}
            step={f.step}
            onChange={(v) => {
              const n = samplingNumber(v, f.min, f.max, f.key === 'topK' || f.key === 'maxOutputTokens')
              if (n !== undefined) set(f.key, n ?? undefined)
            }}
          />
        </Field>
      ))}

      <SubHeading>Thinking</SubHeading>
      <div className="space-y-3 pt-1">
        <Field label="Think before answering" hint="For models that can reason first; coder models usually can't">
          <Select aria-label="Think before answering" value={own.thinking ?? ''} onChange={(e) => set('thinking', (e.target.value || undefined) as SamplingSettings['thinking'])}>
            <option value="">Model's default</option>
            <option value="on">On</option>
            <option value="off">Off</option>
          </Select>
        </Field>
        <Field label="Reasoning effort" hint="For models whose template takes one">
          <Select
            aria-label="Reasoning effort"
            disabled={thinkingOff}
            value={own.reasoningEffort ?? ''}
            onChange={(e) => set('reasoningEffort', (e.target.value || undefined) as ReasoningEffort | undefined)}
          >
            <option value="">Template's default</option>
            {REASONING_EFFORTS.map((r) => (
              <option key={r} value={r}>
                {r[0].toUpperCase() + r.slice(1)}
              </option>
            ))}
          </Select>
        </Field>
        <Field
          label="Thinking budget"
          hint={
            own.thinkingBudget === 0 && !thinkingOff ? (
              <span className="text-warn-text">0 skips thinking, so no thoughts will show. Clear it for no limit.</span>
            ) : (
              'Tokens before it must answer. Empty = no limit, 0 = skip thinking.'
            )
          }
          inline
        >
          <NumberBox
            label="Thinking budget"
            value={thinkingOff ? null : (own.thinkingBudget ?? null)}
            placeholder="No limit"
            min={0}
            max={MAX_THINKING_BUDGET}
            step={256}
            onChange={(v) => {
              const n = samplingNumber(v, 0, MAX_THINKING_BUDGET, true)
              if (!thinkingOff && n !== undefined) set('thinkingBudget', n ?? undefined)
            }}
          />
        </Field>
        {own.thinkingBudget !== undefined && !thinkingOff && (
          <Field label="When the budget runs out, add" hint="Optional nudge, e.g. “Time to answer.”">
            <SavedBox saved={own.thinkingBudgetMessage ?? ''} save={(text) => set('thinkingBudgetMessage', text || undefined)}>
              {(filled, leave) => <Input aria-label="Budget message" maxLength={500} defaultValue={filled} placeholder="Nothing" onBlur={(e) => leave(e.target.value.trim())} />}
            </SavedBox>
          </Field>
        )}
      </div>

      {Object.keys(own).length > 0 &&
        (suite ? (
          // One button clears what is overridden here; the longest answer stays this app's.
          Object.keys(onlyLength(own)).length < Object.keys(own).length && (
            <Button
              size="sm"
              variant="ghost"
              onClick={() =>
                queueSampling((latest) => {
                  const keep = onlyLength(latest[model] ?? {})
                  const rest = Object.fromEntries(Object.entries(latest).filter(([k]) => k !== model))
                  return Object.keys(keep).length ? { ...rest, [model]: keep } : rest
                })
              }
            >
              Use LLM Suite&apos;s Coding values
            </Button>
          )
        ) : (
          <Button size="sm" variant="ghost" onClick={() => queueSampling((latest) => Object.fromEntries(Object.entries(latest).filter(([k]) => k !== model)))}>
            Back to recommended
          </Button>
        ))}
      {suiteRe && (
        <p className="pt-1 text-[12px] text-faint">
          Reverse-engineering tasks use LLM Suite&apos;s Reverse engineering sampling as it is (
          {Object.entries(suiteRe)
            .slice(0, 6)
            .map(([k, v]) => `${k.replaceAll('_', ' ')} ${typeof v === 'object' ? '…' : String(v)}`)
            .join(', ')}
          ), not the values above.
        </p>
      )}
    </div>
  )
}

/** Only the settings that differ, so an older RulZ LLM Suite is never sent fields it doesn't know. */
export function changes(draft: LoadSettings, saved: LoadSettings): Partial<LoadSettings> {
  return Object.fromEntries(
    Object.entries(draft).filter(([k, v]) => JSON.stringify(v) !== JSON.stringify(saved[k as keyof LoadSettings]))
  ) as Partial<LoadSettings>
}

const VERDICT = {
  fits: { tone: 'ok', text: 'Fits in VRAM' },
  partial: { tone: 'warn', text: 'Partly on CPU (slower)' },
  tight: { tone: 'danger', text: 'Likely out of memory' },
  unknown: { tone: 'neutral', text: 'VRAM unknown' }
} as const

/** RulZ LLM Suite's estimate for the settings being edited (asked again shortly after each change). */
function useEstimate(model: string, info: ModelLoadInfo | null, draft: LoadSettings | null, mode?: AgentMode): LoadEstimate | undefined {
  const [preview, setPreview] = useState<LoadEstimate | undefined>()
  const patch = info && draft ? changes(draft, info.config) : {}
  const key = JSON.stringify(patch)
  useEffect(() => {
    setPreview(undefined)
    if (!info?.estimate || key === '{}') return
    let cancelled = false
    const t = setTimeout(() => {
      invoke('models:previewLoadSettings', model, patch, mode).then(
        (i) => !cancelled && setPreview(i.estimate),
        () => undefined
      )
    }, 400)
    return () => {
      cancelled = true
      clearTimeout(t)
    }
  }, [model, info, key, mode])
  return key === '{}' ? info?.estimate : preview
}

function CacheTypes({ keys, labels, draft, change }: { keys: readonly [keyof LoadSettings, keyof LoadSettings]; labels: [string, string]; draft: LoadSettings; change: (p: Partial<LoadSettings>) => void }) {
  return (
    <div className="grid grid-cols-2 gap-2">
      {keys.map((k, i) => (
        <Select key={k} aria-label={labels[i]} value={draft[k] as string} onChange={(e) => change({ [k]: e.target.value as KvCacheType })}>
          {KV_CACHE_TYPES.map((t) => (
            <option key={t} value={t}>
              {i === 0 ? 'K' : 'V'}: {t}
            </option>
          ))}
        </Select>
      ))}
    </div>
  )
}

/** Under "Fill GPU n first": the limit, what Auto does and what the fill comes to (the wording of RulZ LLM Suite's own form). */
function FillSettings({ info, draft, estimate, change }: { info: ModelLoadInfo; draft: LoadSettings; estimate?: LoadEstimate; change: (p: Partial<LoadSettings>) => void }) {
  const gpu = draft.mainGpu ?? 0
  const label = `Most VRAM to use on GPU${gpu} (GB)`
  const fill = estimate?.fill
  return (
    <div className="space-y-2 rounded-lg border border-border p-3">
      <Field label={label} hint={info.gpus.find((g) => g.index === gpu)?.name} inline>
        <NumberBox
          label={label}
          value={draft.fillLimitGb ?? null}
          placeholder="Auto"
          min={MIN_FILL_GB}
          max={MAX_FILL_GB}
          step={0.5}
          live
          onChange={(v) => change({ fillLimitGb: clampFillLimit(v) })}
        />
      </Field>
      <p className="text-[12px] text-faint">
        Auto fills GPU{gpu} with as many layers as fit in its free memory, leaving a 5% margin. Whole layers go there first, the rest on
        the other GPUs, and what is still left runs from system RAM.
      </p>
      {fill && (
        <p className="text-[13px] text-muted">
          {fillSummary(fill)}
          {fill.cpuLayers > 0 && fill.spill === 'cap' && ' (the limit keeps these off the GPU)'}
          {fill.autoContext && fill.contextLength ? `. Context ${formatTokens(fill.contextLength)}, chosen to fit.` : ''}
        </p>
      )}
      {estimate && !fill && (
        <p className="text-[13px] text-muted">This needs two GPUs, the chosen one included, and layers on the GPU. The model loads like the split by free memory.</p>
      )}
      {(fill?.cacheUnneeded || estimate?.moeCache) && (
        <p className="text-[12px] text-faint">
          {fill?.cacheUnneeded
            ? 'The whole model fits, so it loads without the automatic GPU cache.'
            : 'The automatic GPU cache takes the free VRAM itself, so this limit does not apply to it.'}
        </p>
      )}
    </div>
  )
}

export function GpuSplit({ info, draft, estimate, change }: { info: ModelLoadInfo; draft: LoadSettings; estimate?: LoadEstimate; change: (p: Partial<LoadSettings>) => void }) {
  const gpus = info.gpus
  // With no split saved yet, start in proportion to each card's memory.
  const totalMiB = gpus.reduce((sum, g) => sum + g.memTotalMiB, 0) || 1
  const percents = toPercents(parseTensorSplit(draft.tensorSplit ?? '', gpus.length) ?? gpus.map((g) => g.memTotalMiB / totalMiB))

  return (
    <>
      <SubHeading>GPU split</SubHeading>
      <div className="space-y-3 pt-1">
        <Field label="Use the graphics cards">
          <Select aria-label="GPU split" value={splitChoice(draft)} onChange={(e) => change(splitChoicePatch(e.target.value, draft, percents))}>
            <option value="auto">All, automatically</option>
            <option value="single">One GPU only</option>
            {fillChoices(draft, gpus).map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
            <option value="custom">Custom split</option>
          </Select>
        </Field>
        {draft.splitMode === 'single' && (
          <Field label="Which GPU">
            <Select aria-label="Which GPU" value={draft.mainGpu ?? 0} onChange={(e) => change({ mainGpu: Number(e.target.value) })}>
              {gpus.map((g) => (
                <option key={g.index} value={g.index}>
                  GPU {g.index}: {g.name}
                </option>
              ))}
            </Select>
          </Field>
        )}
        {draft.splitMode === 'fill' && <FillSettings info={info} draft={draft} estimate={estimate} change={change} />}
        {draft.splitMode === 'custom' &&
          gpus.map((g, i) => {
            const est = estimate?.perGpu.find((p) => p.index === g.index)
            return (
              <div key={g.index} className="space-y-1">
                <div className="flex items-baseline justify-between gap-2 text-[14px]">
                  <span className="min-w-0 truncate">
                    GPU {g.index}: {g.name}
                  </span>
                  <span className="shrink-0 font-medium tabular-nums">{percents[i]}%</span>
                </div>
                <input
                  type="range"
                  aria-label={`Share for GPU ${g.index}`}
                  className="h-8 w-full accent-[var(--accent)]"
                  min={0}
                  max={100}
                  value={percents[i]}
                  onChange={(e) => change({ tensorSplit: rebalanceSplit(percents, i, Number(e.target.value)).join(',') })}
                />
                <div className={cn('text-[12px]', est && est.bytes > est.freeBytes ? 'text-danger-text' : 'text-faint')}>
                  {est ? `${formatBytes(est.bytes)} of ${formatBytes(est.freeBytes)} free` : `${formatBytes(g.memTotalMiB * 1024 * 1024)} total`}
                </div>
              </div>
            )
          })}
      </div>
    </>
  )
}

function DraftTuning({ draft, change, builtIn }: { draft: LoadSettings; change: (p: Partial<LoadSettings>) => void; builtIn: boolean }) {
  return (
    <>
      <SubHeading>Draft model (MTP)</SubHeading>
      <div className="space-y-1">
        <Field label="Tokens to draft per step" hint="More can be faster if most are accepted" inline>
          <NumberBox label="Tokens to draft per step" value={draft.draftTokens ?? null} placeholder="Default" min={1} max={64} live onChange={(v) => (v === null || (v >= 1 && v <= 64)) && change({ draftTokens: v === null ? null : Math.round(v) })} />
        </Field>
        <Field label="Fewest worth drafting" hint="Skip drafting below this" inline>
          <NumberBox label="Fewest tokens worth drafting" value={draft.draftMinTokens ?? null} placeholder="0" min={0} max={64} live onChange={(v) => (v === null || (v >= 0 && v <= 64)) && change({ draftMinTokens: v === null ? null : Math.round(v) })} />
        </Field>
        <Field label="Least draft confidence" hint="Stop when the draft is less sure (0 to 1)" inline>
          <NumberBox label="Least draft confidence" value={draft.draftPMin ?? null} placeholder="Default" min={0} max={1} step={0.05} live onChange={(v) => (v === null || (v >= 0 && v <= 1)) && change({ draftPMin: v })} />
        </Field>
      </div>
      <div className="space-y-3 pt-2">
        <div className="grid grid-cols-2 gap-2">
          <Field label="Draft sampling">
            <Select aria-label="Draft sampling" value={draft.draftSampling} onChange={(e) => change({ draftSampling: e.target.value as LoadSettings['draftSampling'] })}>
              <option value="auto">Auto</option>
              <option value="greedy">Greedy</option>
              <option value="probabilistic">Probabilistic</option>
            </Select>
          </Field>
          {/* Built-in MTP layers run on the model's own weights, wherever those are. */}
          {!builtIn && (
            <Field label="Run the draft on">
              <Select aria-label="Run the draft on" value={draft.draftGpu} onChange={(e) => change({ draftGpu: e.target.value as LoadSettings['draftGpu'] })}>
                <option value="auto">Auto</option>
                <option value="gpu">GPU</option>
                <option value="cpu">CPU</option>
              </Select>
            </Field>
          )}
        </div>
        <Field label="Draft cache type">
          <CacheTypes keys={['draftCacheTypeK', 'draftCacheTypeV'] as const} labels={['Draft K cache type', 'Draft V cache type']} draft={draft} change={change} />
        </Field>
      </div>
    </>
  )
}

/** How RulZ LLM Suite loads the model. Saving restarts a loaded model, so changes wait for the button. */
function Loading({ model, mode, readOnly }: { model: string; mode?: AgentMode; readOnly?: boolean }) {
  const [info, setInfo] = useState<ModelLoadInfo | null>(null)
  const [draft, setDraft] = useState<LoadSettings | null>(null)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [saving, setSaving] = useState(false)
  const estimate = useEstimate(model, info, draft, mode)
  // Counts each pick of a model or mode (picking A, B, then A again is three): a slow save from an
  // earlier pick must not fill in what is on screen now.
  const visit = useRef(0)
  // Settings that couldn't be read because the connection was down are asked for again when it is back. Never with
  // a form on screen: its edits must stay.
  const linked = useLink((s) => s.state.kind === 'connected')
  const [again, setAgain] = useState(0)
  useEffect(() => {
    if (linked && error && !draft) setAgain((n) => n + 1)
  }, [linked])

  useEffect(() => {
    visit.current++
    setInfo(null)
    setDraft(null)
    setError('')
    setNotice('')
    // A save still under way is for the model or mode left: this one's form is free.
    setSaving(false)
    // A slow answer for the model (or mode) picked before must not fill in, and then save, this one's settings.
    let current = true
    invoke('models:loadSettings', model, mode).then(
      (i) => {
        if (!current) return
        setInfo(i)
        setDraft(i.config)
      },
      (e: Error) => current && setError(/Unknown request/i.test(e.message) ? 'Update RulZ Coding Agent on the computer (0.8.0 or later) to change load settings from the phone.' : e.message)
    )
    return () => {
      current = false
    }
  }, [model, mode, again])

  if (error && !draft) return <p className="text-[14px] text-warn-text">{error}</p>
  if (!info || !draft) return <p className="text-[14px] text-faint">Loading…</p>

  const change = (patch: Partial<LoadSettings>): void => setDraft({ ...draft, ...patch })
  const patch = changes(draft, info.config)
  const dirty = Object.keys(patch).length > 0
  const loaded = info.state === 'ready' || info.state === 'loading'
  const gpuMode = typeof draft.gpuLayers === 'number' ? 'number' : draft.gpuLayers
  // Older RulZ LLM Suite versions don't send these settings, so their controls stay hidden.
  const canSplit = draft.splitMode !== undefined && info.gpus.length > 1
  const choices = info.draftChoices ?? []
  const pickedDraft = draft.draftFile ? choices.find((c) => c.id === draft.draftFile) : undefined
  const hasAnyDraft = info.hasDraft !== false || !!draft.draftFile
  const canPickDraft = info.draftChoices !== undefined && draft.useDraft && (choices.length > 0 || !!info.defaultDraft)
  const canTuneDraft = draft.draftSampling !== undefined && hasAnyDraft && draft.useDraft
  const builtInDraft = pickedDraft ? pickedDraft.builtIn : !draft.draftFile && !!info.defaultDraft?.builtIn

  /** Saves (a loaded model restarts), or with `null` removes the mode's own settings. A reload LLM Suite refuses still saves: it says why. */
  const save = async (config: Partial<LoadSettings> | null): Promise<void> => {
    const asked = visit.current
    setSaving(true)
    setError('')
    setNotice('')
    try {
      const next = await invoke('models:setLoadSettings', model, config, mode)
      void useModes.getState().refresh(model, true)
      // Saved on the computer either way; but only show it if this model and mode are still the ones on screen.
      if (visit.current !== asked) return
      setInfo(next)
      setDraft(next.config)
      if (next.reloadBlocked) setNotice(`Saved, but the model was not reloaded: ${next.reloadBlocked}`)
    } catch (e) {
      if (visit.current === asked) setError(errorMessage(e))
    } finally {
      if (visit.current === asked) setSaving(false)
    }
  }

  return (
    // A disabled fieldset greys out and blocks every control inside it (a rental's settings are read-only; a change
    // made during a save would be lost, because the answer fills in the form).
    <fieldset disabled={readOnly || saving} className="m-0 min-w-0 space-y-1 border-0 p-0">
      <Field
        label="Context length"
        hint={`Tokens I keep in mind, from ${MIN_CONTEXT} up to ${formatTokens(info.maxContext || MAX_CONTEXT_FALLBACK)}. Empty = as much as fits.`}
        inline
      >
        <NumberBox
          label="Context length"
          value={draft.contextLength}
          placeholder="Fit"
          min={MIN_CONTEXT}
          max={info.maxContext || MAX_CONTEXT_FALLBACK}
          step={1024}
          live
          onChange={(v) => validContext(v, info.maxContext) && change({ contextLength: v === null ? null : v })}
        />
      </Field>
      <div className="space-y-3 pt-2">
        <Field label="GPU layers" hint="How much of the model goes on the graphics card">
          <div className="flex gap-2">
            <Select
              aria-label="GPU layers"
              value={gpuMode}
              onChange={(e) => {
                const m = e.target.value
                change({ gpuLayers: m === 'number' ? (typeof draft.gpuLayers === 'number' ? draft.gpuLayers : 32) : (m as 'auto' | 'all') })
              }}
            >
              <option value="auto">Auto</option>
              <option value="all">All</option>
              <option value="number">Number…</option>
            </Select>
            {gpuMode === 'number' && <NumberBox label="Number of GPU layers" value={draft.gpuLayers as number} min={0} max={MAX_GPU_LAYERS} live onChange={(v) => v !== null && validGpuLayers(v) && change({ gpuLayers: v })} />}
          </div>
        </Field>
        <Field label="Flash attention" hint="Faster and uses less memory on most GPUs">
          <Select aria-label="Flash attention" value={draft.flashAttention} onChange={(e) => change({ flashAttention: e.target.value as LoadSettings['flashAttention'] })}>
            <option value="auto">Auto</option>
            <option value="on">On</option>
            <option value="off">Off</option>
          </Select>
        </Field>
        <Field label="Memory cache type" hint="q8_0 roughly halves the cache's memory">
          <CacheTypes keys={['cacheTypeK', 'cacheTypeV'] as const} labels={['K cache type', 'V cache type']} draft={draft} change={change} />
        </Field>
      </div>
      <Field
        label="Speed up with a draft model"
        hint={
          info.defaultDraft
            ? `Uses ${info.defaultDraft.builtIn ? 'the MTP layers built into the model' : info.defaultDraft.name} unless you pick another`
            : hasAnyDraft
              ? 'Only works if the model comes with one'
              : choices.length
                ? 'No draft found with this model; pick one below'
                : 'This model has no draft (MTP) head'
        }
        inline
      >
        <Switch checked={draft.useDraft} onCheckedChange={(v) => change({ useDraft: v })} label="Speed up with a draft model" />
      </Field>

      {canSplit && <GpuSplit info={info} draft={draft} estimate={estimate} change={change} />}
      {canPickDraft && (
        <div className="pt-2">
          <Field label="Draft model" hint="Must come from the same base model, or it won't load or will only slow things down">
            <Select aria-label="Draft model" value={draft.draftFile ?? ''} onChange={(e) => change({ draftFile: e.target.value || null })}>
              <option value="">Automatic ({info.defaultDraft ? (info.defaultDraft.builtIn ? 'built-in MTP layers' : info.defaultDraft.name) : 'none found'})</option>
              {choices.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.builtIn ? c.name : `${c.name} (${c.folder.split('/').pop() || 'models folder'})`}
                </option>
              ))}
            </Select>
          </Field>
        </div>
      )}
      {canTuneDraft && <DraftTuning draft={draft} change={change} builtIn={builtInDraft} />}

      {estimate && (
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1 pt-3 text-[13px] text-muted">
          <Badge tone={VERDICT[estimate.verdict].tone}>{VERDICT[estimate.verdict].text}</Badge>
          <span>
            about {formatBytes(estimate.gpuBytes)} on the GPU{estimate.totalBytes > estimate.gpuBytes && `, ${formatBytes(estimate.totalBytes - estimate.gpuBytes)} in RAM`}
            {dirty && ' with these changes'}
          </span>
        </div>
      )}

      <div className="space-y-2 pt-3">
        <div className="flex gap-2">
          <Button variant="primary" className="flex-1" disabled={saving || !dirty} onClick={() => void save(patch)}>
            {saving ? 'Saving…' : loaded ? 'Save and restart model' : 'Save'}
          </Button>
          {dirty && !saving && (
            <Button
              variant="ghost"
              onClick={() => {
                // A box still being typed in lets go of its text first.
                ;(document.activeElement as HTMLElement | null)?.blur()
                setDraft(info.config)
              }}
            >
              Cancel
            </Button>
          )}
        </div>
        <p className="text-[12px] text-faint">
          {loaded ? `Loaded${info.loadedContext ? ` with ${formatTokens(info.loadedContext)} context` : ''}` : 'Not loaded; used the next time it loads'}
          {!mode && !info.custom && ' · using RulZ LLM Suite defaults'}
          {mode && ` · ${MODE_LABEL[mode]} ${info.modeOwn ? 'has load settings of its own' : 'uses the settings of all modes'}`}
        </p>
        {mode && info.modeOwn && (
          <div className="space-y-1">
            <Button variant="ghost" disabled={saving} onClick={() => void save(null)}>
              Use the settings of all modes
            </Button>
            <p className="text-[12px] text-faint">Removes {MODE_LABEL[mode]}&apos;s own load settings.</p>
          </div>
        )}
      </div>
      {notice && <p className="text-[14px] text-warn-text">{notice}</p>}
      {error && <p className="text-[14px] text-danger-text">{error}</p>}
    </fieldset>
  )
}

/** Generation and load settings for one model, under the model picker in Settings. */
export function ModelSettings({ model }: { model: string }) {
  const rental = useApp((s) => s.connection.models.find((m) => m.id === model))
  const { modes } = useModelModes()
  // "Settings for" exists only with a computer and a RulZ LLM Suite that have modes. It opens on Coding when
  // the model has load settings of its own for it, so an edit always changes what is used.
  // Chosen while rendering, not in an effect: Loading would first ask for the settings of the other choice.
  const [mode, setMode] = useState<AgentMode | 'all'>(() => openingSettingsFor(modes))
  const [opened, setOpened] = useState(modes ? model : '')
  if (modes && opened !== model) {
    setOpened(model)
    setMode(openingSettingsFor(modes))
  }
  const shownMode: AgentMode | undefined = modes && mode !== 'all' ? mode : undefined

  return (
    <div className="mt-3 space-y-5 rounded-xl border border-border bg-panel-2/50 p-3.5">
      <RentalNote model={rental} />
      <div>
        <div className="text-[12px] font-medium tracking-wide text-muted uppercase">How it writes</div>
        <p className="mb-2 text-[12px] text-faint">Saved for this model. Empty boxes use the value in grey.</p>
        <Sampling key={model} model={model} modes={modes} />
      </div>
      <div>
        <div className="text-[12px] font-medium tracking-wide text-muted uppercase">How it loads</div>
        <p className="mb-2 text-[12px] text-faint">
          {rental?.cloud
            ? CLOUD_CONTEXT_NOTE
            : rental?.rental
              ? 'Read-only: this model runs on a rented computer, so it is loaded and changed on RulZ LLM Suite’s vast.ai page, not from here.'
              : 'Saved in RulZ LLM Suite on the computer.'}
        </p>
        {modes && (
          <div className="mb-3">
            <Field label="Settings for">
              <Select aria-label="Settings for" value={mode} onChange={(e) => setMode(e.target.value as AgentMode | 'all')}>
                <option value="all">All modes</option>
                <option value="coding">{MODE_LABEL.coding}</option>
                <option value="re">{MODE_LABEL.re}</option>
              </Select>
            </Field>
          </div>
        )}
        {!rental?.cloud && <Loading model={model} mode={shownMode} readOnly={!!rental?.rental} />}
      </div>
    </div>
  )
}
