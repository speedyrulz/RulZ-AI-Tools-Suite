import * as Collapsible from '@radix-ui/react-collapsible'
import { ChevronRight, FolderSearch } from 'lucide-react'
import { useState } from 'react'
import { AUTO_DRAFT_TOKENS, draftFiles, draftTokensFor, fileName, resolveDraft } from '@shared/draft'
import { splitArgs } from '@shared/engineOptions'
import { isQuantizedKv } from '@shared/kv'
import { breakersToText, textToBreakers } from '@shared/variety'
import { parseTensorSplit, rebalanceSplit, toPercents } from '@shared/split'
import type { AppMode } from '@shared/modes'
import { KV_CACHE_TYPES, REASONING_EFFORTS, type DraftKind, type KvCacheType, type LoadConfig, type MemoryEstimate, type ModelEntry, type ModelSampling, type ReasoningEffort, type SidecarFile } from '@shared/types'
import { invoke } from '../../lib/api'
import { moeCacheAdvice, moeCacheKeepState, decensorState, moeCacheState, ngramSuffixState, NO_SUCH_OPTION } from '../../lib/engineOptions'
import { useEngineOptions } from '../../lib/useEngineOptions'
import { cn, formatBytes, formatTokens } from '../../lib/format'
import { ninferArtifactOfEntry, ninferCapacityNote } from '../../lib/remote'
import { useApp } from '../../stores/app'
import { useModels } from '../../stores/models'
import { Field, IconButton, Input, NumberInput, Select, Slider, Switch, Textarea } from '../ui'
import { EFFORT_LABELS } from '../chat/InferencePanel'
import { AdapterPicker } from './AdapterPicker'
import { EngineBuildPicker } from './EngineBuildPicker'

const MODE_NAMES = { writing: 'Writing', adventure: 'Adventure' } as const
const CTX_PRESETS = [4096, 8192, 16384, 32768, 65536, 131072, 262144]
const DRAFT_LABELS: Record<DraftKind, string> = { mtp: 'MTP', eagle3: 'EAGLE-3', dflash: 'DFlash', dspark: 'DSpark' }

function draftLabel(d: SidecarFile): string {
  return d.builtIn ? 'built-in MTP layers' : `${DRAFT_LABELS[d.kind ?? 'mtp']} draft head`
}

function folderOf(path: string): string {
  return path.split(/[\\/]/).slice(-2, -1)[0] ?? ''
}

export function LoadSettingsForm({
  model,
  config,
  onChange,
  estimate,
  remote,
  hideApiSampling,
  mode
}: {
  /** The mode these settings are for, when the form knows it. */
  mode?: AppMode
  model: ModelEntry | null
  config: LoadConfig
  onChange: (c: LoadConfig) => void
  /** Leaves the API server sampling out: for the load settings of one mode, which never use it (the default ones do). */
  hideApiSampling?: boolean
  /** Shown next to each GPU's split slider. */
  estimate?: MemoryEstimate | null
  /** A model that runs on a vast.ai rental: the settings that name this PC's GPUs, threads, memory lock and template file are left out. */
  remote?: boolean
}) {
  const engine = useApp((s) => s.engine)
  const support = useEngineOptions()
  const cache = moeCacheState(config, support)
  const cacheKeep = moeCacheKeepState(support)
  const ngram = ngramSuffixState(config, support)
  const decensor = decensorState(config, support)
  const hardware = useModels((s) => s.hardware)
  const library = useModels((s) => s.models)
  const [advanced, setAdvanced] = useState(false)
  const [samplingOpen, setSamplingOpen] = useState(false)
  const setSampling = <K extends keyof ModelSampling>(key: K, value: ModelSampling[K]): void =>
    set('sampling', { ...config.sampling, [key]: value })
  const samplingSet = SAMPLING_FIELDS.filter((f) => config.sampling[f.key] !== null).length + (config.sampling.drySequenceBreakers !== null ? 1 : 0)
  const set = <K extends keyof LoadConfig>(key: K, value: LoadConfig[K]): void => onChange({ ...config, [key]: value })
  const kvAll = (t: KvCacheType): boolean =>
    config.cacheTypeK === t && config.cacheTypeV === t && config.draftCacheTypeK === t && config.draftCacheTypeV === t

  // A NInfer file has no GGUF metadata: its longest context comes from the app's own table.
  const ninfer = ninferArtifactOfEntry(model)
  const maxCtx = model?.info?.contextLength ?? ninfer?.maxContext ?? 131072
  const layers = model?.info?.blockCount ?? 0
  const gpus = engine?.devices.length
    ? engine.devices.map((d, i) => ({ index: i, name: d.name }))
    : (hardware?.gpus.map((g) => ({ index: g.index, name: g.name })) ?? [])
  const gpuMode = config.splitMode === 'single' ? `single:${config.mainGpu}` : config.splitMode === 'fill' ? `fill:${config.mainGpu}` : config.splitMode
  const fillGpu = gpus.find((g) => g.index === config.mainGpu)
  const otherDrafts = draftFiles(library)
  const draft = model ? resolveDraft(model, config, library) : undefined
  // Shown for MoE models, and on the defaults page where there is no model yet.
  const isMoe = model === null || !!model.info?.expertCount
  const moeLayers = model?.info?.expertBytesByLayer?.length ?? layers
  // On a rental the cache is never used, whatever the settings hold.
  const cacheOn = config.moeCache && !remote
  const canDraft = model === null || !!model.draft || !!model.info?.mtpLayers || otherDrafts.length > 0
  // NInfer on a rental: the room for context its last load with these memory settings reported.
  const room = ninfer ? ninferCapacityNote(model?.ninferCapacity, config, ninfer) : null

  return (
    <div className="space-y-4">
      <Field
        label="Context length"
        hint={model?.info?.contextLength || ninfer ? `Model supports ${formatTokens(maxCtx)} tokens` : undefined}
      >
        <div className="flex items-center gap-3">
          <Slider
            value={config.contextLength ?? maxCtx}
            min={512}
            max={maxCtx}
            step={512}
            disabled={config.contextLength === null}
            onChange={(v) => set('contextLength', v)}
          />
          <NumberInput
            value={config.contextLength}
            placeholder="Auto"
            min={512}
            max={maxCtx}
            step={512}
            onChange={(v) => set('contextLength', v === null ? null : Math.min(maxCtx, Math.max(512, Math.round(v))))}
          />
        </div>
        <div className="flex flex-wrap gap-1">
          <PresetChip active={config.contextLength === null} onClick={() => set('contextLength', null)}>
            Auto (fit)
          </PresetChip>
          {CTX_PRESETS.filter((p) => p <= maxCtx).map((p) => (
            <PresetChip key={p} active={config.contextLength === p} onClick={() => set('contextLength', p)}>
              {formatTokens(p)}
            </PresetChip>
          ))}
        </div>
        {room && <p className={cn('text-[11px]', room.warn ? 'text-warn' : 'text-faint')}>{room.text}</p>}
      </Field>

      <Field label="GPU offload" hint={layers ? `${layers} layers` : undefined}>
        <div className="flex items-center gap-2">
          <Select
            className="w-40"
            value={typeof config.gpuLayers === 'number' ? 'custom' : config.gpuLayers}
            onChange={(e) => {
              const v = e.target.value
              set('gpuLayers', v === 'custom' ? Math.max(0, layers) : (v as 'auto' | 'all'))
            }}
          >
            <option value="auto">Auto (fit to VRAM)</option>
            <option value="all">All layers on GPU</option>
            <option value="custom">Custom layer count</option>
          </Select>
          {typeof config.gpuLayers === 'number' && (
            <>
              <Slider value={config.gpuLayers} min={0} max={Math.max(1, layers + 1)} onChange={(v) => set('gpuLayers', v)} />
              <NumberInput className="w-16" value={config.gpuLayers} min={0} onChange={(v) => set('gpuLayers', Math.max(0, v ?? 0))} />
            </>
          )}
        </div>
      </Field>

      {isMoe && (
        <Field
          label="MoE expert offload"
          hint={
            cacheOn
              ? 'Experts in RAM, free VRAM caches them'
              : config.cpuMoe === 'off'
                ? 'Experts follow GPU offload'
                : estimate?.cpuExpertBytes
                  ? `${formatBytes(estimate.cpuExpertBytes)} of experts in RAM`
                  : 'Expert weights stay in system RAM'
          }
        >
          <div className="flex items-center gap-2">
            <Select
              className="w-56"
              aria-label="MoE expert offload"
              value={cacheOn ? 'cache' : typeof config.cpuMoe === 'number' ? 'custom' : config.cpuMoe}
              onChange={(e) => {
                const v = e.target.value
                // The cache replaces the offload setting, so choosing it clears that one; any other choice turns the cache off.
                if (v === 'cache') onChange({ ...config, moeCache: true, cpuMoe: 'off' })
                else onChange({ ...config, moeCache: false, cpuMoe: v === 'custom' ? Math.max(1, Math.round(moeLayers / 2)) : (v as 'off' | 'all') })
              }}
            >
              <option value="off">Off</option>
              {!remote && (
                <option value="cache" disabled={cache.missing && !config.moeCache}>
                  Automatic GPU cache
                </option>
              )}
              <option value="all">All experts on CPU</option>
              <option value="custom">Experts of first N layers</option>
            </Select>
            {!cacheOn && typeof config.cpuMoe === 'number' && (
              <>
                <Slider value={config.cpuMoe} min={1} max={Math.max(1, moeLayers)} onChange={(v) => set('cpuMoe', Math.max(1, v))} />
                <NumberInput className="w-16" value={config.cpuMoe} min={1} onChange={(v) => set('cpuMoe', Math.max(1, Math.round(v ?? 1)))} />
              </>
            )}
          </div>
          {!cacheOn && config.cpuMoe !== 'off' && (
            <p className="text-[11px] text-faint">
              Attention and shared weights stay on the GPU, so a big MoE runs far faster than with fewer GPU layers. Set GPU offload to
              All layers to use the freed VRAM.
            </p>
          )}
          {!remote && cache.missing && (
            <p className={cn('text-[11px]', config.moeCache ? 'text-warn' : 'text-faint')}>
              {NO_SUCH_OPTION}
              {config.moeCache && ' The automatic GPU cache is ignored: the experts follow GPU offload.'}
            </p>
          )}
          {cacheOn && (
            <div className="space-y-1 text-[11px] text-faint">
              <p>
                When the whole model fits in VRAM nothing changes. Otherwise the experts stay in RAM and the free VRAM holds the ones used
                most. It takes almost all free VRAM, which you can free from the top bar.
              </p>
              {cache.extraArg && <p className="text-warn">The extra argument {cache.extraArg} wins, so the automatic GPU cache is not used.</p>}
              {moeCacheAdvice(config) && <p>{moeCacheAdvice(config)}</p>}
            </div>
          )}
          {cacheOn && !cache.missing && (
            <div className="space-y-1 pt-1">
              <label className="flex items-center gap-2 text-xs">
                <Switch
                  aria-label="Remember the cached experts"
                  checked={config.moeCacheKeep}
                  disabled={cacheKeep.missing && !config.moeCacheKeep}
                  onCheckedChange={(v) => set('moeCacheKeep', v)}
                />
                Remember the cached experts
              </label>
              <p className="text-[11px] text-faint">
                The cache starts with the experts it held when the model was last unloaded, so the first replies do not have to fill it again.
                Loading takes longer, because those experts are read first.
              </p>
              {cacheKeep.missing && (
                <p className={cn('text-[11px]', config.moeCacheKeep ? 'text-warn' : 'text-faint')}>
                  {NO_SUCH_OPTION}
                  {config.moeCacheKeep && ' The cache starts empty.'}
                </p>
              )}
            </div>
          )}
        </Field>
      )}

      {!remote && (
        <Field label="GPUs">
          <Select
            value={gpuMode}
            onChange={(e) => {
              const v = e.target.value
              if (v.startsWith('single:')) onChange({ ...config, splitMode: 'single', mainGpu: Number(v.slice(7)) })
              else if (v.startsWith('fill:')) onChange({ ...config, splitMode: 'fill', mainGpu: Number(v.slice(5)) })
              else if (v === 'custom') {
                // Start the sliders from an even split unless a valid one is already saved.
                const even = toPercents(gpus.map(() => 1 / gpus.length)).join(',')
                onChange({ ...config, splitMode: 'custom', tensorSplit: parseTensorSplit(config.tensorSplit, gpus.length) ? config.tensorSplit : even })
              } else onChange({ ...config, splitMode: 'auto' })
            }}
          >
            <option value="auto">{gpus.length > 1 ? 'Split across all GPUs (by free memory)' : 'Automatic'}</option>
            {gpus.map((g) => (
              <option key={g.index} value={`single:${g.index}`}>
                Only GPU{g.index}: {g.name}
              </option>
            ))}
            {gpus.length > 1 &&
              gpus.map((g) => (
                <option key={`fill${g.index}`} value={`fill:${g.index}`}>
                  Fill GPU{g.index} first: {g.name}
                </option>
              ))}
            {gpus.length > 1 && <option value="custom">Custom split…</option>}
          </Select>
          {config.splitMode === 'fill' && (
            <FillSettings gpuName={fillGpu?.name} config={config} estimate={estimate} cacheOn={cacheOn} onLimit={(v) => set('fillLimitGb', v)} />
          )}
          {config.splitMode === 'custom' && gpus.length > 1 && (
            <GpuSplit gpus={gpus} split={config.tensorSplit} estimate={estimate} onChange={(s) => set('tensorSplit', s)} />
          )}
          {estimate?.loopSplit && (
            <p className="text-[11px] text-faint">
              Inkling loop model: llama.cpp gets {estimate.loopSplit.passed} so the weights split {estimate.loopSplit.percents.join('/')}.
            </p>
          )}
        </Field>
      )}

      <div className="grid grid-cols-3 gap-3">
        <Field label="Flash attention">
          <Select value={config.flashAttention} onChange={(e) => set('flashAttention', e.target.value as LoadConfig['flashAttention'])}>
            <option value="auto">Auto</option>
            <option value="on">On</option>
            <option value="off">Off</option>
          </Select>
        </Field>
        <Field label="K cache">
          <KvSelect value={config.cacheTypeK} onChange={(v) => set('cacheTypeK', v)} />
        </Field>
        <Field
          label="V cache"
          hint={config.flashAttention === 'off' && isQuantizedKv(config.cacheTypeV) ? 'F16 is used: a quantized V cache needs flash attention' : undefined}
        >
          <KvSelect value={config.cacheTypeV} onChange={(v) => set('cacheTypeV', v)} />
        </Field>
      </div>
      <div className="-mt-2 flex flex-wrap items-center gap-1 text-[11px] text-faint">
        KV cache:
        <PresetChip
          active={kvAll('q8_0')}
          onClick={() => onChange({ ...config, cacheTypeK: 'q8_0', cacheTypeV: 'q8_0', draftCacheTypeK: 'q8_0', draftCacheTypeV: 'q8_0' })}
        >
          Save VRAM (Q8_0, about half the size)
        </PresetChip>
        <PresetChip
          active={kvAll('f16')}
          onClick={() => onChange({ ...config, cacheTypeK: 'f16', cacheTypeV: 'f16', draftCacheTypeK: 'f16', draftCacheTypeV: 'f16' })}
        >
          Full precision (F16)
        </PresetChip>
      </div>

      {model?.mmproj && (
        <Field inline label="Vision projector" hint={model.mmproj.path.split(/[\\/]/).pop()}>
          <Switch checked={config.useMmproj} onCheckedChange={(v) => set('useMmproj', v)} />
        </Field>
      )}
      {model?.ple && (
        <Field inline label="Per-layer embeddings" hint={`${fileName(model.ple.path)}: always loaded with the model`}>
          <span className="text-xs text-muted">{formatBytes(model.ple.sizeBytes)} in RAM</span>
        </Field>
      )}
      {(model === null || model.mmproj) && config.useMmproj && (
        <Field
          inline
          label="Keep vision projector on CPU"
          hint={
            'Frees its VRAM (often 0.5–1.5 GB); images are encoded more slowly. ' +
            'For text-only chats, turning the projector off also lets llama-server reuse its prompt cache.'
          }
        >
          <Switch checked={config.mmprojOnCpu} onCheckedChange={(v) => set('mmprojOnCpu', v)} />
        </Field>
      )}

      {/* The app-wide defaults (no model) also carry these, for models that have a draft head. */}
      {canDraft && (
        <div className="space-y-2">
          <Field
            inline
            label={draft ? `Speculative decoding (${draftLabel(draft)})` : 'Speculative decoding (MTP / draft heads)'}
            hint={
              model === null
                ? 'Used for models that have MTP layers or come with a draft head file'
                : draft
                  ? `${draft.builtIn ? 'Inside the model file' : fileName(draft.path)} · drafts several tokens per step; output is unchanged`
                  : 'No draft found with this model; pick one below'
            }
          >
            <Switch checked={config.useDraft} onCheckedChange={(v) => set('useDraft', v)} />
          </Field>
          {config.useDraft && (
            <div className="space-y-1 rounded-lg border border-border p-3">
              {model && (
                <Field inline label="Draft model" hint="Must come from the same base model as this one; a mismatched draft fails to load or only slows things down">
                  <Select className="w-56" value={config.draftFile ?? ''} onChange={(e) => set('draftFile', e.target.value || null)}>
                    <option value="">Automatic ({model.draft ? draftLabel(model.draft) : 'none found'})</option>
                    {model.info?.mtpLayers && <option value="builtin">Built-in MTP layers</option>}
                    {otherDrafts.map((d) => (
                      <option key={d.path} value={d.path}>
                        {fileName(d.path)} ({folderOf(d.path)})
                      </option>
                    ))}
                    {config.draftFile && config.draftFile !== 'builtin' && !otherDrafts.some((d) => d.path === config.draftFile) && (
                      <option value={config.draftFile}>{fileName(config.draftFile)} (not found)</option>
                    )}
                  </Select>
                </Field>
              )}
              <Field
                inline
                label="Draft tokens per step"
                hint={`Most tokens drafted at once. Auto = ${AUTO_DRAFT_TOKENS.mtp}, or ${AUTO_DRAFT_TOKENS.dflash} for a DFlash draft head; empty = llama.cpp's 3`}
              >
                <span className="flex items-center gap-1.5">
                  <PresetChip active={config.draftTokens === 'auto'} onClick={() => set('draftTokens', 'auto')}>
                    Auto
                  </PresetChip>
                  {/* On Auto the box shows the number this draft gets; without a model there is no draft to know it from. */}
                  <NumberInput
                    value={draft?.kind ? draftTokensFor(config, draft.kind) : config.draftTokens === 'auto' ? null : config.draftTokens}
                    placeholder={config.draftTokens === 'auto' ? 'Auto' : '3'}
                    min={1}
                    max={64}
                    onChange={(v) => set('draftTokens', v === null ? null : Math.max(1, Math.min(64, Math.round(v))))}
                  />
                </span>
              </Field>
              <Field inline label="Minimum draft tokens" hint="Skip drafting when fewer would be proposed; empty = 0">
                <NumberInput value={config.draftMinTokens} placeholder="0" min={0} max={64} onChange={(v) => set('draftMinTokens', v === null ? null : Math.max(0, Math.min(64, Math.round(v))))} />
              </Field>
              <Field inline label="Minimum draft confidence" hint="Stop a draft early once its probability drops below this (0–1); empty = 0">
                <NumberInput value={config.draftPMin} placeholder="0" min={0} max={1} step={0.05} onChange={(v) => set('draftPMin', v === null ? null : Math.max(0, Math.min(1, v)))} />
              </Field>
              <Field inline label="Draft sampling" hint="Greedy takes the draft's top pick; probabilistic samples and verifies by rejection">
                <Select className="w-36" value={config.draftSampling} onChange={(e) => set('draftSampling', e.target.value as LoadConfig['draftSampling'])}>
                  <option value="auto">Auto</option>
                  <option value="greedy">Greedy</option>
                  <option value="probabilistic">Probabilistic</option>
                </Select>
              </Field>
              {!draft?.builtIn && (
              <Field inline label="Draft head placement" hint="CPU frees VRAM but drafts more slowly">
                <Select className="w-36" value={config.draftGpu} onChange={(e) => set('draftGpu', e.target.value as LoadConfig['draftGpu'])}>
                  <option value="auto">Auto</option>
                  <option value="gpu">GPU</option>
                  <option value="cpu">CPU</option>
                </Select>
              </Field>
              )}
              <div className="grid grid-cols-2 gap-3 pt-1">
                <Field label="Draft K cache">
                  <KvSelect value={config.draftCacheTypeK} onChange={(v) => set('draftCacheTypeK', v)} />
                </Field>
                <Field label="Draft V cache">
                  <KvSelect value={config.draftCacheTypeV} onChange={(v) => set('draftCacheTypeV', v)} />
                </Field>
              </div>
            </div>
          )}
        </div>
      )}

      {!remote && (
        <div className="space-y-1">
          <Field
            inline
            label="Faster repeated text"
            hint="Copies longer passages that already appeared in the chat, so repeating long text or code is faster. New writing gains nothing, and short edits can be a little slower. The output quality is unchanged."
          >
            <Switch checked={config.ngramSuffix} disabled={ngram.missing && !config.ngramSuffix} onCheckedChange={(v) => set('ngramSuffix', v)} />
          </Field>
          {ngram.missing && (
            <p className={cn('text-[11px]', config.ngramSuffix ? 'text-warn' : 'text-faint')}>
              {NO_SUCH_OPTION}
              {config.ngramSuffix && ' It is ignored.'}
            </p>
          )}
          {config.ngramSuffix && ngram.extraArg && (
            <p className="text-[11px] text-warn">The extra argument {ngram.extraArg} wins, so faster repeated text is not used.</p>
          )}
        </div>
      )}

      {!remote && (
        <div className="space-y-2">
          <Field
            inline
            label="Decensor"
            hint="Removes the model's refusals at run time. The first load of a model takes longer while its map is worked out; the map is kept in %LOCALAPPDATA%\llama-decensor."
          >
            <Select
              className="w-56"
              value={config.decensor}
              disabled={decensor.missing && config.decensor === 'off'}
              onChange={(e) => set('decensor', e.target.value as LoadConfig['decensor'])}
            >
              <option value="off">Off</option>
              <option value="auto">On (work out the map on first load)</option>
              <option value="file">Use a map file</option>
            </Select>
          </Field>
          {decensor.missing && (
            <p className={cn('text-[11px]', config.decensor !== 'off' ? 'text-warn' : 'text-faint')}>
              {NO_SUCH_OPTION}
              {config.decensor !== 'off' && ' It is ignored.'}
            </p>
          )}
          {config.decensor !== 'off' && decensor.extraArg && (
            <p className="text-[11px] text-warn">The extra argument {decensor.extraArg} wins, so the decensor is not used.</p>
          )}
          {config.decensor === 'file' && (
            <Field label="Map file" hint="A refusal map (.gguf) made for this model">
              <div className="flex gap-1.5">
                <Input value={config.decensorFile ?? ''} placeholder="None" onChange={(e) => set('decensorFile', e.target.value.trim() ? e.target.value : null)} />
                <IconButton
                  label="Browse"
                  onClick={async () => {
                    const p = await invoke('dialog:pickFile', {
                      title: 'Choose a refusal map',
                      filters: [{ name: 'Refusal maps', extensions: ['gguf'] }]
                    })
                    if (p) set('decensorFile', p)
                  }}
                >
                  <FolderSearch size={15} />
                </IconButton>
              </div>
            </Field>
          )}
          {config.decensor !== 'off' && (
            <Field label="Strength" hint="1 removes the refusal direction as the map says; lower is gentler, higher goes further">
              <div className="flex items-center gap-3">
                <Slider value={config.decensorStrength} min={0.1} max={2} step={0.05} onChange={(v) => set('decensorStrength', Math.round(v * 100) / 100)} />
                <NumberInput
                  value={config.decensorStrength}
                  min={0.1}
                  max={2}
                  step={0.05}
                  onChange={(v) => set('decensorStrength', v === null ? 1 : Math.min(2, Math.max(0.1, Math.round(v * 100) / 100)))}
                />
              </div>
            </Field>
          )}
        </div>
      )}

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
            <Field
              inline
              label="Reasoning effort"
              hint="The model's chat template must accept the level, or every request fails (Qwen4, for example, takes low, high and xhigh)."
            >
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

      {model && <AdapterPicker model={model} adapters={config.adapters ?? []} onChange={(a) => set('adapters', a)} remote={remote} />}

      {!hideApiSampling && (
        <Collapsible.Root open={samplingOpen} onOpenChange={setSamplingOpen}>
          <Collapsible.Trigger className="flex items-center gap-1 text-xs font-medium text-muted hover:text-text">
            <ChevronRight size={14} className={samplingOpen ? 'rotate-90 transition-transform' : 'transition-transform'} />
            API server sampling{samplingSet > 0 && <span className="text-faint"> · {samplingSet} set{config.sampling.override ? ', override' : ''}</span>}
          </Collapsible.Trigger>
          <Collapsible.Content className="mt-3 space-y-1">
            <p className="pb-1 text-[11px] text-faint">
              Used by programs that reach this model through the API server, when a request leaves a value out. Empty = llama.cpp's
              default. Chats and the app's modes use their own sampling settings, not these.
            </p>
            {SAMPLING_FIELDS.map((f) => (
              <Field key={f.key} inline label={f.label} hint={f.hint}>
                <NumberInput
                  value={config.sampling[f.key]}
                  placeholder={f.placeholder}
                  min={f.min}
                  max={f.max}
                  step={f.step}
                  onChange={(v) => setSampling(f.key, v === null ? null : Math.max(f.min, Math.min(f.max, f.integer ? Math.round(v) : v)))}
                />
              </Field>
            ))}
            <Field label="DRY sequence breakers" hint="One per line; empty = llama.cpp's own. Names added here are never penalised by DRY. Write a newline as \n">
              <Textarea
                rows={2}
                className="font-mono text-xs"
                placeholder={'\\n\n:\n"\n*'}
                defaultValue={breakersToText(config.sampling.drySequenceBreakers ?? [])}
                onBlur={(e) => {
                  const list = textToBreakers(e.target.value)
                  setSampling('drySequenceBreakers', list.length ? list : null)
                }}
              />
            </Field>
            <Field
              inline
              label="Override what programs send"
              hint="Use the values above even when a request sets its own, e.g. Claude Code's temperature. Empty values still keep the request's"
            >
              <Switch checked={config.sampling.override} onCheckedChange={(v) => setSampling('override', v)} />
            </Field>
          </Collapsible.Content>
        </Collapsible.Root>
      )}

      <Collapsible.Root open={advanced} onOpenChange={setAdvanced}>
        <Collapsible.Trigger className="flex items-center gap-1 text-xs font-medium text-muted hover:text-text">
          <ChevronRight size={14} className={advanced ? 'rotate-90 transition-transform' : 'transition-transform'} />
          Advanced
        </Collapsible.Trigger>
        <Collapsible.Content className="mt-3 space-y-1">
          {!remote && (
            <Field inline label="CPU threads" hint="Empty = automatic">
              <NumberInput value={config.threads} placeholder="Auto" min={1} onChange={(v) => set('threads', v)} />
            </Field>
          )}
          <Field inline label="Batch size" hint="Logical batch for prompt processing">
            <NumberInput value={config.batchSize} placeholder="2048" min={1} onChange={(v) => set('batchSize', v)} />
          </Field>
          <Field inline label="Micro-batch size">
            <NumberInput value={config.ubatchSize} placeholder="512" min={1} onChange={(v) => set('ubatchSize', v)} />
          </Field>
          <Field inline label="Parallel slots" hint="Concurrent requests sharing the context">
            <NumberInput value={config.parallel} min={1} max={64} onChange={(v) => set('parallel', Math.max(1, Math.min(64, Math.round(v ?? 1))))} />
          </Field>
          <Field inline label="Seed" hint="Empty = random">
            <NumberInput value={config.seed} placeholder="Random" onChange={(v) => set('seed', v === null ? null : Math.round(v))} />
          </Field>
          <Field inline label="Memory-map the model file (mmap)">
            <Switch checked={config.useMmap} onCheckedChange={(v) => set('useMmap', v)} />
          </Field>
          {!remote && (
            <Field inline label="Keep model in RAM (mlock)">
              <Switch checked={config.useMlock} onCheckedChange={(v) => set('useMlock', v)} />
            </Field>
          )}
          <div className="space-y-3 pt-2">
            {!remote && model && <EngineBuildPicker value={config.engineDir ?? ''} onChange={(d) => set('engineDir', d)} />}
            {!remote && (
              <Field label="Chat template override" hint="Jinja file; empty = model's own template">
                <div className="flex gap-1.5">
                  <Input value={config.chatTemplateFile} placeholder="None" onChange={(e) => set('chatTemplateFile', e.target.value)} />
                  <IconButton
                    label="Browse"
                    onClick={async () => {
                      const p = await invoke('dialog:pickFile', {
                        title: 'Choose a Jinja chat template',
                        filters: [{ name: 'Jinja templates', extensions: ['jinja', 'j2', 'txt'] }]
                      })
                      if (p) set('chatTemplateFile', p)
                    }}
                  >
                    <FolderSearch size={15} />
                  </IconButton>
                </div>
              </Field>
            )}
            <Field
              label="Tensor overrides"
              hint={
                estimate?.cpuOverrideBytes && estimate.cpuOverrideBytes > (estimate.cpuTableBytes ?? 0)
                  ? `${formatBytes(estimate.cpuOverrideBytes - (estimate.cpuTableBytes ?? 0))} kept in RAM by these rules`
                  : '--override-tensor; one pattern=buffer rule per line, e.g. blk\\.(3[0-9])\\.ffn_.*_exps=CPU'
              }
            >
              <Textarea
                className="font-mono text-xs"
                rows={2}
                placeholder="exps=CPU"
                value={config.overrideTensors}
                onChange={(e) => set('overrideTensors', e.target.value)}
              />
            </Field>
            <Field label="Extra llama-server arguments">
              <Input
                className="font-mono text-xs"
                placeholder="--no-warmup"
                value={config.extraArgs}
                onChange={(e) => set('extraArgs', e.target.value)}
              />
            </Field>
          </div>
        </Collapsible.Content>
      </Collapsible.Root>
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

/** Extra arguments that set what "Fill one GPU first" works out; they win over it. */
const FILL_FLAGS = new Set(['--tensor-split', '-ts', '--n-gpu-layers', '-ngl', '--gpu-layers', '--ctx-size', '-c', '--split-mode', '-sm', '--device', '-dev', '--main-gpu', '-mg'])

/** The first flag in the extra arguments that overrides the fill, or undefined. */
export function fillOverrideFlag(extraArgs: string): string | undefined {
  return splitArgs(extraArgs)
    .map((t) => t.split('=')[0])
    .find((f) => FILL_FLAGS.has(f))
}

/** The result of the fill in plain words, e.g. "28 layers on GPU0, 9 on GPU1, 4 in system RAM". */
export function fillSummary(fill: NonNullable<MemoryEstimate['fill']>): string {
  const plural = (n: number): string => (n === 1 ? 'layer' : 'layers')
  const on = fill.gpus.filter((g) => g.layers > 0)
  const parts = on.map((g, i) => (i === 0 ? `${g.layers} ${plural(g.layers)} on GPU${g.index}` : `${g.layers} on GPU${g.index}`))
  if (fill.cpuLayers > 0) parts.push(`${fill.cpuLayers} in system RAM`)
  if (!parts.length) return 'Nothing goes on a GPU'
  return parts.join(', ')
}

/** What sits under the GPUs select in "Fill one GPU first": the limit, what Auto does and what the fill came to. */
function FillSettings({
  gpuName,
  config,
  estimate,
  cacheOn,
  onLimit
}: {
  gpuName?: string
  config: LoadConfig
  estimate?: MemoryEstimate | null
  cacheOn: boolean
  onLimit: (gb: number | null) => void
}) {
  const fill = estimate?.fill
  const override = fillOverrideFlag(config.extraArgs)
  return (
    <div className="space-y-1.5 rounded-lg border border-border p-3">
      <Field inline label={`Most VRAM to use on GPU${config.mainGpu} (GB)`} hint={gpuName}>
        <NumberInput
          value={config.fillLimitGb}
          placeholder="Auto"
          min={0.5}
          max={1024}
          step={0.5}
          onChange={(v) => onLimit(v === null ? null : Math.min(1024, Math.max(0.5, v)))}
        />
      </Field>
      <p className="text-[11px] text-faint">
        Auto fills GPU{config.mainGpu} with as many layers as fit in its free memory, leaving a 5% margin. Whole layers go there first, the
        rest on the other GPUs, and what is still left runs from system RAM.
      </p>
      {estimate && fill && (
        <p className="text-xs text-muted">
          {fillSummary(fill)}
          {fill.cpuLayers > 0 && fill.spill === 'cap' && ' (the limit keeps these off the GPU)'}
          {fill.autoContext && fill.contextLength ? `. Context ${formatTokens(fill.contextLength)}, chosen to fit.` : ''}
        </p>
      )}
      {estimate && !fill && <p className="text-xs text-muted">This needs two GPUs, the chosen one included, and layers on the GPU. The model loads like the split by free memory.</p>}
      {cacheOn && (fill?.cacheUnneeded || estimate?.moeCache) && (
        <p className="text-[11px] text-faint">
          {fill?.cacheUnneeded
            ? 'The whole model fits, so it loads without the automatic GPU cache.'
            : 'The automatic GPU cache takes the free VRAM itself, so this limit does not apply to it.'}
        </p>
      )}
      {override && <p className="text-[11px] text-warn">The extra argument {override} wins over the fill for what it sets.</p>}
      <p className="text-[11px] text-faint">Benchmark corrections are not used in this mode: the layers depend on the memory that is free when you load.</p>
    </div>
  )
}

/** One slider per GPU; moving one rescales the others so the split always adds up to 100%. */
function GpuSplit({
  gpus,
  split,
  estimate,
  onChange
}: {
  gpus: { index: number; name: string }[]
  split: string
  estimate?: MemoryEstimate | null
  onChange: (split: string) => void
}) {
  const percents = toPercents(parseTensorSplit(split, gpus.length) ?? gpus.map(() => 1 / gpus.length))
  return (
    <div className="space-y-2.5 rounded-lg border border-border p-3">
      {gpus.map((g, i) => {
        const est = estimate?.perGpu.find((e) => e.index === g.index)
        const over = est !== undefined && est.bytes > est.freeBytes * 0.95
        return (
          <div key={g.index} className="space-y-1">
            <div className="flex items-baseline justify-between gap-2 text-xs">
              <span className="min-w-0 truncate">
                GPU{g.index}: {g.name}
              </span>
              <span className={cn('shrink-0 tabular-nums', over ? 'text-danger' : 'text-muted')}>
                {est ? `≈ ${formatBytes(est.bytes)} of ${formatBytes(est.freeBytes)} free` : percents[i] === 0 ? 'Not used' : ''}
              </span>
            </div>
            <div className="flex items-center gap-3">
              <Slider value={percents[i]} min={0} max={100} onChange={(v) => onChange(rebalanceSplit(percents, i, v).join(','))} />
              <span className="w-10 shrink-0 text-right text-xs tabular-nums">{percents[i]}%</span>
            </div>
          </div>
        )
      })}
    </div>
  )
}

function KvSelect({ value, onChange }: { value: KvCacheType; onChange: (v: KvCacheType) => void }) {
  return (
    <Select value={value} onChange={(e) => onChange(e.target.value as KvCacheType)}>
      {KV_CACHE_TYPES.map((t) => (
        <option key={t} value={t}>
          {t.toUpperCase()}
        </option>
      ))}
    </Select>
  )
}

function PresetChip({ active, onClick, children }: { active: boolean; onClick: () => void; children: React.ReactNode }) {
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
