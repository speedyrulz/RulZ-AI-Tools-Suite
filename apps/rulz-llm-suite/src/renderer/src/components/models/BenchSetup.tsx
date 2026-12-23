import { Play, TriangleAlert } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { BENCH_AXIS_NAMES, BENCH_KIND_HINTS, BENCH_KIND_NAMES, BENCH_PROMPT_TOKENS, BENCH_TEXT_KINDS, comboCount, type BenchAxisKey } from '@shared/benchmark'
import { benchBuildLabels } from '@shared/benchmark'
import type { EngineBuildChoice, LoadConfig, ModelEntry } from '@shared/types'
import {
  availableAxes,
  AXIS_SPECS,
  axisChoices,
  baseSummary,
  benchGpuList,
  benchHasDraft,
  buildBenchRequest,
  defaultBenchForm,
  runSizeNote,
  toggleKind,
  type AxisContext,
  type AxisForm,
  type BenchForm
} from '../../lib/bench'
import { toast } from 'sonner'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import { errorMessage, invoke } from '../../lib/api'
import { useApp } from '../../stores/app'
import { useModels } from '../../stores/models'
import { cn } from '../../lib/format'
import { activeBenchRun, useBench } from '../../stores/bench'
import { Button, Field, Input, NumberInput, Select, Switch } from '../ui'

const HINTS: Record<BenchAxisKey, string> = {
  gpuLayers: 'How many layers sit on the GPU.',
  gpus: 'Which GPUs hold the model. Fill puts whole layers on one card up to its limit, then the rest on the other cards.',
  cpuMoe: 'Keeps expert weights in system RAM; frees VRAM, usually slower. The automatic GPU cache keeps the most used experts in free VRAM.',
  cacheType: 'Precision of the KV cache. Smaller types save VRAM.',
  draft: 'Speculative decoding with the model’s draft. It gains most on predictable text, so compare the kinds of text in the results.',
  ngramSuffix:
    'Copies passages that repeat earlier text. It helps on the structured text, which repeats itself; conversation and prose show what it does to ordinary writing.',
  contextLength: 'Context size to load with.',
  batchSize: 'Tokens processed per batch.',
  ubatchSize: 'Tokens processed per micro-batch.',
  engineDir: 'The llama.cpp build the model loads with. Builds that lack a setting you vary are skipped for it.'
}

function AxisCard({ axisKey, form, ctx, onChange }: { axisKey: BenchAxisKey; form: AxisForm; ctx: AxisContext; onChange: (f: AxisForm) => void }) {
  const spec = AXIS_SPECS[axisKey]
  const choices = axisChoices(axisKey, ctx)
  return (
    <div className={cn('rounded-lg border p-3', form.vary ? 'border-accent/40 bg-accent-soft/20' : 'border-border bg-panel-2/40')}>
      <div className="flex items-center justify-between gap-3">
        <div className="min-w-0">
          <div className="text-[13px] font-medium">{BENCH_AXIS_NAMES[axisKey]}</div>
          <div className="text-[11px] text-faint">{HINTS[axisKey]}</div>
        </div>
        <label className="flex shrink-0 items-center gap-1.5 text-[12.5px]">
          <input type="checkbox" checked={form.vary} onChange={(e) => onChange({ ...form, vary: e.target.checked })} /> Vary
        </label>
      </div>
      {form.vary && (
        <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-2">
          {choices.map((c) => (
            <label key={c.id || 'app'} className="flex items-center gap-1.5 text-[12.5px]">
              <input
                type="checkbox"
                checked={form.picks.includes(c.id)}
                onChange={(e) => onChange({ ...form, picks: e.target.checked ? [...form.picks, c.id] : form.picks.filter((p) => p !== c.id) })}
              />
              {c.label}
            </label>
          ))}
          {spec.numbers && (
            <Input
              className="h-7.5 w-64 text-xs"
              value={form.custom}
              placeholder={spec.numberHint}
              onChange={(e) => onChange({ ...form, custom: e.target.value })}
              aria-label={`${BENCH_AXIS_NAMES[axisKey]}: numbers to try`}
            />
          )}
          {spec.limits && form.picks.some((p) => p.startsWith('fill:')) && (
            <Input
              className="h-7.5 w-72 text-xs"
              value={form.custom}
              placeholder="Limits in GB for Fill, e.g. 10, 12.5 (empty = automatic)"
              onChange={(e) => onChange({ ...form, custom: e.target.value })}
              aria-label="GPUs: limits in GB to try for the Fill choices"
            />
          )}
        </div>
      )}
    </div>
  )
}

/** Setup for a benchmark of one model: which settings to vary, the prompt, and Start. */
export function BenchSetup({ model }: { model: ModelEntry }) {
  const runs = useBench((s) => s.runs)
  const starting = useBench((s) => s.starting)
  const start = useBench((s) => s.start)
  const running = !!activeBenchRun(runs)
  const [base, setBase] = useState<LoadConfig | null>(null)
  const [custom, setCustom] = useState(false)
  const [form, setForm] = useState<BenchForm>(defaultBenchForm)
  const [builds, setBuilds] = useState<EngineBuildChoice[]>([])
  const engine = useApp((s) => s.engine)
  const hardware = useModels((s) => s.hardware)
  const library = useModels((s) => s.models)

  // The builds the load form's picker offers; the build is only varied when there is a choice.
  useEffect(() => {
    let live = true
    invoke('engine:builds').then(
      (c) => live && setBuilds(c),
      () => live && setBuilds([])
    )
    return () => {
      live = false
    }
  }, [])

  useEffect(() => {
    let live = true
    void invoke('models:getDefaults', model.id).then(
      (d) => {
        if (!live) return
        setBase(d.config)
        setCustom(d.custom)
      },
      (e) => {
        if (!live) return
        // Start from the app defaults instead of leaving the panel waiting for good.
        toast.error(`Could not read this model's load settings: ${errorMessage(e)}`)
        setBase(useApp.getState().settings?.defaultLoadConfig ?? DEFAULT_LOAD_CONFIG)
        setCustom(false)
      }
    )
    return () => {
      live = false
    }
  }, [model.id])

  const gpus = useMemo(() => benchGpuList(engine?.devices, hardware?.gpus), [engine?.devices, hardware?.gpus])
  const axisCtx = useMemo<AxisContext>(() => ({ gpus, builds }), [gpus, builds])
  const hasDraft = useMemo(() => benchHasDraft(model, base, library), [model, base, library])
  const buildCount = builds.filter((b) => b.ok).length
  const available = useMemo(
    () => availableAxes({ moe: !!model.info?.expertCount, hasDraft, gpuCount: gpus.length, buildCount }),
    [model, hasDraft, gpus.length, buildCount]
  )
  const built = useMemo(() => (base ? buildBenchRequest(form, { modelId: model.id, base, available, ...axisCtx }) : null), [form, base, model.id, available, axisCtx])
  const count = built ? comboCount(built.request.axes) : 0
  const setAxis = (k: BenchAxisKey, f: AxisForm): void => setForm((cur) => ({ ...cur, axes: { ...cur.axes, [k]: f } }))
  const set = <K extends keyof BenchForm>(k: K, v: BenchForm[K]): void => setForm((cur) => ({ ...cur, [k]: v }))

  return (
    <section className="space-y-4 rounded-xl border border-border bg-panel p-4">
      <div>
        <div className="font-[family-name:var(--font-display)] text-[13px] font-semibold">New benchmark</div>
        <div className="mt-0.5 text-xs text-muted">
          Runs the same prompts with every combination of the settings you vary, and shows speed and VRAM for each, so you can pick settings
          by measurement.
        </div>
      </div>

      <div className="rounded-lg border border-border bg-panel-2/40 p-3 text-xs">
        <div className="mb-0.5 text-[13px] font-medium">
          Starts from this model’s saved load settings <span className="font-normal text-faint">({custom ? 'custom' : 'app defaults'})</span>
        </div>
        <div className="text-muted">{base ? baseSummary(base, benchBuildLabels(builds)) : 'Reading the settings…'}</div>
        <div className="mt-0.5 text-faint">Settings you do not vary keep these values.</div>
      </div>

      <div className="space-y-2">
        {available.map((k) => (
          <AxisCard key={k} axisKey={k} form={form.axes[k]} ctx={axisCtx} onChange={(f) => setAxis(k, f)} />
        ))}
      </div>

      <div className="space-y-3 rounded-lg border border-border p-3">
        <div className="text-[13px] font-medium">Prompt</div>
        <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-[12.5px]">
          <span className="flex items-center gap-1.5">
            Prompt length
            <Select className="h-7.5 w-28 text-xs" value={form.promptTokens} onChange={(e) => set('promptTokens', Number(e.target.value))}>
              {[...new Set<number>([...BENCH_PROMPT_TOKENS, form.promptTokens])].sort((a, b) => a - b).map((n) => (
                <option key={n} value={n}>
                  {n} tokens
                </option>
              ))}
            </Select>
          </span>
          <span className="flex items-center gap-1.5">
            Generated tokens
            <NumberInput className="w-20" value={form.genTokens} min={8} max={4096} onChange={(v) => set('genTokens', v ?? form.genTokens)} />
          </span>
          <span className="flex items-center gap-1.5">
            Repeats
            <NumberInput className="w-14" value={form.repeats} min={1} max={10} onChange={(v) => set('repeats', v ?? form.repeats)} />
          </span>
          <label className="flex items-center gap-1.5">
            <Switch checked={form.skipLikelyOom} onCheckedChange={(v) => set('skipLikelyOom', v)} /> Skip combinations the estimate says won’t fit
          </label>
        </div>
        <div>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-[12.5px]">
            <span>Text to write</span>
            {BENCH_TEXT_KINDS.map((k) => (
              <label key={k} className="flex items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={form.kinds.includes(k)}
                  // The last ticked kind stays ticked: a run has to write something.
                  disabled={form.kinds.length === 1 && form.kinds[0] === k}
                  onChange={(e) => set('kinds', toggleKind(form.kinds, k, e.target.checked))}
                />
                {BENCH_KIND_NAMES[k]} <span className="text-faint">({BENCH_KIND_HINTS[k]})</span>
              </label>
            ))}
          </div>
          <div className="mt-1 text-[11px] text-faint">
            Each kind is timed on its own. Its prompt is filled to the prompt length with made-up notes in which no passage repeats, and ends
            with the start of what to write. Conversation and prose are written at temperature 0.6 with a fixed seed, structured text at
            temperature 0. Three kinds take about three times as long as one.
          </div>
        </div>
        <Field label="Label" hint="Optional, shown in the list of runs">
          <Input className="h-7.5 max-w-80 text-xs" value={form.label} maxLength={80} placeholder="e.g. 5090 layers and cache" onChange={(e) => set('label', e.target.value)} />
        </Field>
      </div>

      <div className="flex items-start gap-2 rounded-md border border-warn/40 bg-warn/10 px-3 py-2 text-xs text-warn">
        <TriangleAlert size={14} className="mt-px shrink-0" />
        <div>
          Starting unloads every loaded model, loads this model again for each combination, and uses the GPUs for the whole run. Do not use the
          model or the GPUs meanwhile, or the numbers will be off.
        </div>
      </div>

      <div className="flex items-center gap-3">
        <div className={cn('min-w-0 flex-1 text-[11.5px] tabular-nums', built?.problem ? 'text-danger' : 'text-faint')}>
          {built?.problem ?? runSizeNote(count, form.repeats, form.kinds.length)}
        </div>
        <Button
          variant="primary"
          disabled={!built || !!built.problem || running || starting}
          onClick={() => built && void start(built.request)}
        >
          <Play size={14} /> Start benchmark
        </Button>
      </div>
      {running && <div className="text-right text-[11.5px] text-faint">A benchmark is already running.</div>}
    </section>
  )
}
