import { Play, TriangleAlert } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { isBasalt, kvFormatsOf } from '@shared/basalt'
import { axisName, BENCH_KIND_HINTS, BENCH_KIND_NAMES, BENCH_PROMPT_TOKENS, BENCH_TEXT_KINDS, comboCount, MAX_DRAFT_WINDOW, MIN_DRAFT_WINDOW, type BenchAxisKey } from '@shared/benchmark'
import { benchBuildLabels } from '@shared/benchmark'
import type { EngineBuildChoice, LoadConfig, ModelEntry } from '@shared/types'
import {
  AXIS_SPECS,
  axisChoices,
  BASALT_NOTE,
  benchGpuList,
  buildBenchRequest,
  buildQueue,
  defaultBenchForm,
  modelAxes,
  modelSummary,
  queueCandidates,
  queueProblem,
  queueSizeNote,
  runSizeNote,
  toggleKind,
  TWO_ENGINES_NOTE,
  twoEngines,
  type AxisContext,
  type AxisForm,
  type BenchForm
} from '../../lib/bench'
import { toast } from 'sonner'
import { errorMessage, invoke } from '../../lib/api'
import { useApp } from '../../stores/app'
import { useModels } from '../../stores/models'
import { cn } from '../../lib/format'
import { appLoadConfig } from '../../lib/loadDefaults'
import { benchActive, useBench } from '../../stores/bench'
import { Button, Field, Input, NumberInput, Select, Switch } from '../ui'
import { BenchQueuePicker } from './BenchQueuePicker'

const HINTS: Record<BenchAxisKey, string> = {
  gpuLayers: 'How many layers sit on the GPU.',
  gpus: 'Which GPUs hold the model. Fill puts whole layers on one card up to its limit, then the rest on the other cards.',
  cpuMoe: 'Keeps expert weights in system RAM; frees VRAM, usually slower. The automatic GPU cache keeps the most used experts in free VRAM.',
  cacheType: 'Precision of the KV cache. Smaller types save VRAM.',
  kvFormat: 'How exactly Basalt keeps the KV cache. Smaller formats save VRAM.',
  draft: 'Speculative decoding with the model’s draft. It gains most on predictable text, so compare the kinds of text in the results.',
  draftPMin:
    'Stops a draft early once the draft model is less sure than this, so fewer wrong guesses are checked. Matters most with many draft tokens; DFlash2 drafts are often run with 0.35 to 0.45.',
  ngramSuffix:
    'Copies passages that repeat earlier text. It helps on the structured text, which repeats itself, and on copying; conversation and prose show what it does to ordinary writing.',
  contextLength: 'Context size to load with.',
  batchSize: 'Tokens processed per batch.',
  ubatchSize: 'Tokens processed per micro-batch.',
  engineDir: 'The llama.cpp build the model loads with. Builds that lack a setting you vary are skipped for it.'
}

/** What reads differently for a Basalt model. */
const BASALT_HINTS: Partial<Record<BenchAxisKey, string>> = {
  draft: 'The most tokens Basalt checks at once with the drafter inside the pack. It gains most on predictable text, so compare the kinds of text in the results.'
}

function AxisCard({ axisKey, engine, form, ctx, onChange }: { axisKey: BenchAxisKey; engine?: 'basalt'; form: AxisForm; ctx: AxisContext; onChange: (f: AxisForm) => void }) {
  const spec = AXIS_SPECS[axisKey]
  const choices = axisChoices(axisKey, ctx)
  const name = axisName(axisKey, engine)
  return (
    <div className={cn('rounded-lg border p-3', form.vary ? 'border-accent/40 bg-accent-soft/20' : 'border-border bg-panel-2/40')}>
      <div className="flex items-center justify-between gap-3">
        <div className="min-w-0">
          <div className="text-[13px] font-medium">{name}</div>
          <div className="text-[11px] text-faint">{(engine === 'basalt' && BASALT_HINTS[axisKey]) || HINTS[axisKey]}</div>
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
              placeholder={engine === 'basalt' && axisKey === 'draft' ? `From ${MIN_DRAFT_WINDOW} to ${MAX_DRAFT_WINDOW}, e.g. 4, 8` : spec.numberHint}
              onChange={(e) => onChange({ ...form, custom: e.target.value })}
              aria-label={`${name}: numbers to try`}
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

/** A model's saved load settings, or why they could not be read. */
const readBase = (modelId: string): Promise<LoadConfig | string> =>
  invoke('models:getDefaults', modelId).then(
    (d) => d.config,
    (e) => errorMessage(e)
  )

/** Setup for a benchmark: which settings to vary, the prompt, further models to compare with, and Start. */
export function BenchSetup({ model }: { model: ModelEntry }) {
  const starting = useBench((s) => s.starting)
  const start = useBench((s) => s.start)
  const startSeries = useBench((s) => s.startSeries)
  const active = useBench(benchActive)
  const [base, setBase] = useState<LoadConfig | null>(null)
  const [custom, setCustom] = useState(false)
  const [form, setForm] = useState<BenchForm>(() => defaultBenchForm(model))
  const [builds, setBuilds] = useState<EngineBuildChoice[]>([])
  const engine = useApp((s) => s.engine)
  const hardware = useModels((s) => s.hardware)
  const library = useModels((s) => s.models)
  // Further models of the queue, and their saved load settings (or why they could not be read).
  const [ticked, setTicked] = useState<string[]>([])
  const [bases, setBases] = useState<Record<string, LoadConfig | string>>({})
  const [checking, setChecking] = useState(false)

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
        setBase(appLoadConfig(model.id))
        setCustom(false)
      }
    )
    return () => {
      live = false
    }
  }, [model.id])

  const gpus = useMemo(() => benchGpuList(engine?.devices, hardware?.gpus), [engine?.devices, hardware?.gpus])
  const axisCtx = useMemo<AxisContext>(() => ({ gpus, builds, kvFormats: kvFormatsOf(model.info?.architecture) }), [gpus, builds, model])
  const available = useMemo(() => modelAxes(model, base, library, axisCtx), [model, base, library, axisCtx])
  const built = useMemo(() => (base ? buildBenchRequest(form, { modelId: model.id, base, available, model, ...axisCtx }) : null), [form, base, model, available, axisCtx])
  const count = built ? comboCount(built.request.axes) : 0
  const others = useMemo(() => queueCandidates(library, model.id), [library, model.id])
  const picked = useMemo(() => ticked.filter((id) => others.some((m) => m.id === id)), [ticked, others])
  const queueOf = (from: Record<string, LoadConfig | string | undefined>) =>
    buildQueue(form, [model, ...picked.flatMap((id) => others.filter((m) => m.id === id))], from, available, library, axisCtx)
  const queue = picked.length ? queueOf({ ...bases, [model.id]: base ?? undefined }) : []
  const inRun = picked.length ? queue.map((q) => q.model) : [model]
  const problem = picked.length ? queueProblem(queue) : (built?.problem ?? null)
  const ready = picked.length ? queue.every((q) => q.request) : !!built
  const toggleModel = (id: string, on: boolean): void => {
    setTicked((cur) => (on ? [...cur.filter((x) => x !== id), id] : cur.filter((x) => x !== id)))
    if (on) void readBase(id).then((b) => setBases((cur) => ({ ...cur, [id]: b })))
  }
  const begin = async (): Promise<void> => {
    if (!picked.length) {
      if (built) void start(built.request)
      return
    }
    setChecking(true)
    try {
      // Read again: a result can have been saved as a model's defaults since it was ticked.
      const fresh = Object.fromEntries(await Promise.all([model.id, ...picked].map(async (id) => [id, await readBase(id)] as const)))
      setBases((cur) => ({ ...cur, ...fresh }))
      const own = fresh[model.id]
      if (typeof own !== 'string') setBase(own)
      const now = queueOf(fresh)
      const why = queueProblem(now)
      if (why) toast.error(why)
      else await startSeries(now.flatMap((q) => (q.request ? [q.request] : [])))
    } finally {
      setChecking(false)
    }
  }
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
        <div className="text-muted">{base ? modelSummary(model, base, benchBuildLabels(builds)) : 'Reading the settings…'}</div>
        <div className="mt-0.5 text-faint">Settings you do not vary keep these values.</div>
      </div>

      {others.length > 0 && <BenchQueuePicker page={model} others={others} picked={picked} queue={queue} buildLabels={benchBuildLabels(builds)} onToggle={toggleModel} />}

      <div className="space-y-2">
        {available.map((k) => (
          <AxisCard key={k} axisKey={k} engine={model.engine} form={form.axes[k]} ctx={axisCtx} onChange={(f) => setAxis(k, f)} />
        ))}
      </div>

      <div className="space-y-3 rounded-lg border border-border p-3">
        <div className="text-[13px] font-medium">Prompt</div>
        <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-[12.5px]">
          <span className="flex items-center gap-1.5">
            Prompt length
            <Select aria-label="Prompt length" className="h-7.5 w-28 text-xs" value={form.promptTokens} onChange={(e) => set('promptTokens', Number(e.target.value))}>
              {[...new Set<number>([...BENCH_PROMPT_TOKENS, form.promptTokens])].sort((a, b) => a - b).map((n) => (
                <option key={n} value={n}>
                  {n} tokens
                </option>
              ))}
            </Select>
          </span>
          <span className="flex items-center gap-1.5">
            Generated tokens
            <NumberInput aria-label="Generated tokens" className="w-20" value={form.genTokens} min={8} max={4096} onChange={(v) => set('genTokens', v ?? form.genTokens)} />
          </span>
          <span className="flex items-center gap-1.5">
            Repeats
            <NumberInput aria-label="Repeats" className="w-14" value={form.repeats} min={1} max={10} onChange={(v) => set('repeats', v ?? form.repeats)} />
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
            with the start of what to write. Conversation and prose are written at temperature 0.6 with a fixed seed, structured text and
            copying at temperature 0. Three kinds take about three times as long as one. Copying is the best case for drafts and Faster
            repeated text: tick it to see what they do when the model hands back text it was given. It counts in the mean speed like the others.
          </div>
          {inRun.some(isBasalt) && <div className="mt-1 text-[11px] text-faint">{BASALT_NOTE}</div>}
          {twoEngines(inRun) && <div className="mt-1 text-[11px] text-faint">{TWO_ENGINES_NOTE}</div>}
        </div>
        <Field label="Label" hint="Optional, shown in the list of runs">
          <Input className="h-7.5 max-w-80 text-xs" value={form.label} maxLength={80} placeholder="e.g. 5090 layers and cache" onChange={(e) => set('label', e.target.value)} />
        </Field>
      </div>

      <div className="flex items-start gap-2 rounded-md border border-warn/40 bg-warn/10 px-3 py-2 text-xs text-warn-text">
        <TriangleAlert size={14} className="mt-px shrink-0" />
        <div>
          {picked.length
            ? 'Starting unloads every loaded model, loads each ticked model again for each of its combinations, and uses the GPUs until the last model is done. Chat and other jobs wait for the whole queue. Do not use the GPUs meanwhile, or the numbers will be off.'
            : 'Starting unloads every loaded model, loads this model again for each combination, and uses the GPUs for the whole run. Do not use the model or the GPUs meanwhile, or the numbers will be off.'}
        </div>
      </div>

      <div className="flex items-center gap-3">
        <div className={cn('min-w-0 flex-1 text-[11.5px] tabular-nums', problem ? 'text-danger' : 'text-faint')}>
          {problem ?? (picked.length ? queueSizeNote(queue, form.repeats, form.kinds.length) : runSizeNote(count, form.repeats, form.kinds.length))}
        </div>
        <Button
          variant="primary"
          disabled={!ready || !!problem || active || checking}
          onClick={() => void begin()}
        >
          <Play size={14} /> Start benchmark
        </Button>
      </div>
      {active && !starting && <div className="text-right text-[11.5px] text-faint">A benchmark is already running.</div>}
    </section>
  )
}
