import { Play } from 'lucide-react'
import { useState } from 'react'
import { isBasalt } from '@shared/basalt'
import { adapterCapProblem, type CompareCandidate } from '@shared/compare'
import { displayName } from '@shared/modelLabels'
import type { LoadAdapter, ModelEntry, SamplingParams } from '@shared/types'
import { DEFAULT_SAMPLING } from '@shared/defaults'
import { chatDefaultsFor } from '../../lib/modes'
import { useApp } from '../../stores/app'
import { blindLoadProblem, useCompare } from '../../stores/compare'
import { modeDefaultsOf, useModels } from '../../stores/models'
import { AdapterPicker } from '../models/AdapterPicker'
import { Button, Field, Input, NumberInput, Select, Switch, Textarea } from '../ui'

interface Draft {
  modelId: string
  /** The user typed the name: it no longer follows the model and settings. */
  labelEdited: boolean
  label: string
  sampling: SamplingParams
  systemPrompt: string
  adapters: LoadAdapter[]
}

/** The model's chat sampling and system prompt (the app's defaults where it has none of its own). */
function defaultsFor(modelId: string): { sampling: SamplingParams; systemPrompt: string } {
  const s = useApp.getState().settings
  return chatDefaultsFor(modeDefaultsOf(modelId), { defaultSampling: s?.defaultSampling ?? DEFAULT_SAMPLING, defaultSystemPrompt: s?.defaultSystemPrompt ?? '' })
}

const draftFor = (modelId: string): Draft => ({ modelId, labelEdited: false, label: '', adapters: [], ...defaultsFor(modelId) })

/** A name that says what differs from the model's own chat settings. */
export function autoLabel(name: string, d: Pick<Draft, 'modelId' | 'sampling' | 'systemPrompt' | 'adapters'>, adapterNames: Record<string, string>): string {
  const base = defaultsFor(d.modelId)
  const parts: string[] = []
  if (d.sampling.temperature !== base.sampling.temperature) parts.push(`temp ${d.sampling.temperature}`)
  if (d.sampling.topP !== base.sampling.topP) parts.push(`top-p ${d.sampling.topP}`)
  if (d.systemPrompt !== base.systemPrompt) parts.push('own prompt')
  if (d.adapters.length) parts.push(d.adapters.map((a) => `${adapterNames[a.id] ?? a.id} x${a.scale}`).join(' + '))
  return parts.length ? `${name} (${parts.join(', ')})` : name
}

function CandidateForm({ title, draft, models, onChange, disabled }: { title: string; draft: Draft; models: ModelEntry[]; onChange: (d: Draft) => void; disabled: boolean }) {
  const labels = useModels((s) => s.labels)
  const adapters = useModels((s) => s.adapters)
  const model = models.find((m) => m.id === draft.modelId)
  const adapterNames = Object.fromEntries(adapters.map((a) => [a.id, a.name]))
  const apply = (patch: Partial<Draft>): void => {
    const next = { ...draft, ...patch }
    const nextModel = models.find((m) => m.id === next.modelId)
    if (!next.labelEdited) next.label = nextModel ? autoLabel(displayName(nextModel, labels), next, adapterNames) : ''
    onChange(next)
  }
  const setS = (p: Partial<SamplingParams>): void => apply({ sampling: { ...draft.sampling, ...p } })
  return (
    <div className="space-y-3 rounded-lg border border-border bg-panel-2/50 p-3">
      <div className="text-[13px] font-medium">{title}</div>
      <Field label="Model">
        <Select
          disabled={disabled}
          value={draft.modelId}
          onChange={(e) => {
            // A new model brings its own chat settings; the adapters belong to the old model.
            const m = e.target.value
            apply({ modelId: m, adapters: [], ...(m ? defaultsFor(m) : {}) })
          }}
        >
          <option value="">Choose a model…</option>
          {models.map((m) => (
            <option key={m.id} value={m.id}>
              {displayName(m, labels)}
            </option>
          ))}
        </Select>
      </Field>
      <div className="grid grid-cols-3 gap-3">
        <Field label="Temperature">
          <NumberInput value={draft.sampling.temperature} min={0} max={5} step={0.05} disabled={disabled} onChange={(v) => v !== null && setS({ temperature: v })} />
        </Field>
        <Field label="Top P">
          <NumberInput value={draft.sampling.topP} min={0} max={1} step={0.01} disabled={disabled} onChange={(v) => v !== null && setS({ topP: v })} />
        </Field>
        <Field label="Max tokens" hint="Empty = no limit">
          <NumberInput value={draft.sampling.maxTokens} min={1} step={64} disabled={disabled} onChange={(v) => setS({ maxTokens: v })} />
        </Field>
      </div>
      <Field label="System prompt" hint="Optional">
        <Textarea rows={3} disabled={disabled} value={draft.systemPrompt} onChange={(e) => apply({ systemPrompt: e.target.value })} />
      </Field>
      {/* The strengths go with each request, and Basalt keeps those the model was loaded with. */}
      {model && !isBasalt(model) && (
        <div className="space-y-1">
          <AdapterPicker model={model} adapters={draft.adapters} onChange={(a) => apply({ adapters: a })} />
          <p className="text-[11px] text-faint">In a compare a candidate runs with exactly the strengths set here: an adapter you do not tick runs at 0.</p>
        </div>
      )}
      <Field label="Name" hint={'Shown in the columns once revealed, and on the scoreboard'}>
        <Input value={draft.label} maxLength={80} disabled={disabled} placeholder="e.g. base or lora-v2" onChange={(e) => apply({ label: e.target.value, labelEdited: true })} />
      </Field>
    </div>
  )
}

/** The candidate a finished draft stands for. */
export function candidateOf(d: Draft, model: ModelEntry, label: string): CompareCandidate {
  return { label: d.label.trim() || label, modelId: d.modelId, modelName: model.name, sampling: d.sampling, systemPrompt: d.systemPrompt, adapters: d.adapters }
}

/** Sets up a compare: two candidates, blind mode and the first prompt. One Start button. */
export function SetupForm({ onCancel }: { onCancel: () => void }) {
  const models = useModels((s) => s.models).filter((m) => !m.remote && !m.cloud)
  const labels = useModels((s) => s.labels)
  const active = useModels((s) => s.activeModelId)
  const running = useCompare((s) => s.running)
  const create = useCompare((s) => s.create)
  const first = models.some((m) => m.id === active) ? (active as string) : ''
  // A compare the gate refused comes back with everything the user had entered.
  const refused = useCompare.getState().refusedSetup
  const refusal = useCompare((s) => s.refusedSetup?.message ?? null)
  const dismissRefusal = useCompare((s) => s.dismissRefusal)
  const draftOf = (c: CompareCandidate): Draft => ({ modelId: c.modelId, labelEdited: true, label: c.label, sampling: c.sampling, systemPrompt: c.systemPrompt, adapters: c.adapters })
  const [a, setA] = useState<Draft>(() => (refused ? draftOf(refused.setup.a) : draftFor(first)))
  // B starts as a copy of A: change one setting for "same model, different settings", or pick another model.
  const [b, setB] = useState<Draft>(() => (refused ? draftOf(refused.setup.b) : draftFor(first)))
  const [blind, setBlind] = useState(refused?.setup.blind ?? false)
  const [prompt, setPrompt] = useState(refused?.prompt ?? '')

  const entry = (d: Draft): ModelEntry | undefined => models.find((m) => m.id === d.modelId)
  const ma0 = entry(a)
  const mb0 = entry(b)
  const capProblem = ma0 && mb0 ? adapterCapProblem(candidateOf(a, ma0, displayName(ma0, labels)), candidateOf(b, mb0, displayName(mb0, labels))) : null
  // Re-read when instances load or unload (a blind compare of two models needs both loaded).
  useModels((s) => s.instances)
  const blindProblem = ma0 && mb0 ? blindLoadProblem(blind, candidateOf(a, ma0, ''), candidateOf(b, mb0, '')) : null
  const ready = !!ma0 && !!mb0 && prompt.trim().length > 0 && !running && !capProblem && !blindProblem
  const start = (): void => {
    const ma = entry(a)
    const mb = entry(b)
    if (!ma || !mb) return
    void create({ blind, a: candidateOf(a, ma, displayName(ma, labels)), b: candidateOf(b, mb, displayName(mb, labels)) }, prompt)
  }
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
        <CandidateForm title="Candidate A" draft={a} models={models} onChange={setA} disabled={false} />
        <CandidateForm title="Candidate B" draft={b} models={models} onChange={setB} disabled={false} />
      </div>
      {a.modelId && a.modelId === b.modelId && <p className="text-[12px] text-faint">Both candidates use one model: it is loaded once and answers A, then B.</p>}
      {refusal && <p className="text-[12.5px] text-danger-text">{refusal}</p>}
      {capProblem && <p className="text-[12.5px] text-danger-text">{capProblem}</p>}
      {blindProblem && <p className="text-[12.5px] text-danger-text">{blindProblem}</p>}
      <Field inline label="Blind mode" hint="The sides are shuffled and shown as A and B. You see which candidate wrote what after you vote.">
        <Switch checked={blind} onCheckedChange={setBlind} />
      </Field>
      <Field label="First prompt">
        <Textarea rows={4} value={prompt} placeholder="Ask both candidates the same thing…" onChange={(e) => setPrompt(e.target.value)} />
      </Field>
      <div className="flex items-center gap-2">
        <Button variant="primary" disabled={!ready} onClick={start}>
          <Play size={15} aria-hidden /> Start compare
        </Button>
        <Button variant="ghost" onClick={() => { dismissRefusal(); onCancel() }}>
          Cancel
        </Button>
        <span className="text-[12px] text-faint">It uses the model while it runs, so chats and Writing actions wait.</span>
      </div>
    </div>
  )
}
