import { AlertTriangle, FolderSearch, LoaderCircle } from 'lucide-react'
import { useEffect } from 'react'
import { BASALT_ADAPTER_ARCHS, BASALT_DRAFTERS, basaltAdapterBlock, hasControlVector, hasLookup, kvFormatsOf, kvOf } from '@shared/basalt'
import type { AppMode } from '@shared/modes'
import type { BasaltLoad, LoadConfig, ModelEntry } from '@shared/types'
import { invoke } from '../../lib/api'
import { basaltCards, GPU_MODES, hasDrafter, kvLabel, mainCard, oneRequestOnly, VISION_LABELS, visionModesOf, withHelper, withMainCard } from '../../lib/basaltModels'
import { formatTokens } from '../../lib/format'
import { openTarget } from '../../hooks/usePageTarget'
import { useApp } from '../../stores/app'
import { useBasalt } from '../../stores/basalt'
import { useModels } from '../../stores/models'
import { Button, Field, IconButton, Input, NumberInput, Select, Slider, Switch } from '../ui'
import { AdapterPicker } from './AdapterPicker'
import { AdvancedSection, ApiSampling, ContextLengthField, ThinkingSettings } from './loadFormParts'

/** Whole numbers only, inside what the saved settings accept. Null = left to Basalt. */
const whole = (v: number | null, min: number, max: number): number | null => (v === null ? null : Math.min(max, Math.max(min, Math.round(v))))

/** The load settings of a Basalt model (a .basalt pack): what Basalt uses and nothing else. */
export function BasaltLoadForm({
  model,
  config,
  onChange,
  hideApiSampling,
  hideBasaltAdapters,
  mode
}: {
  model: ModelEntry
  config: LoadConfig
  onChange: (c: LoadConfig) => void
  /** Leaves the API server sampling out: for the load settings of one mode, which never use it. */
  hideApiSampling?: boolean
  hideBasaltAdapters?: boolean
  mode?: AppMode
}) {
  const status = useBasalt((s) => s.status)
  const hardware = useModels((s) => s.hardware)
  const b = config.basalt
  const pack = model.basalt
  const arch = model.info?.architecture
  // What stops a control vector for this load, so the decensor can say so before the model is started (basalt/launch.ts).
  // Helpers that are not in this PC, and one that the main card itself became, do not count: the launcher drops them too.
  const allCards = basaltCards(hardware?.gpus ?? [], status)
  const mainIndex = mainCard(allCards, b.gpu)?.index ?? b.gpu
  const helpers = b.moreGpus.filter((g) => g !== mainIndex && allCards.some((c) => c.index === g)).length
  const adapterBlock = basaltAdapterBlock(arch, { gpuMode: b.gpuMode, moreGpus: helpers, kv: kvOf(arch, b.kv), contextLength: config.contextLength, extraArgs: config.extraArgs })
  const set = <K extends keyof LoadConfig>(key: K, value: LoadConfig[K]): void => onChange({ ...config, [key]: value })
  const setBasalt = (patch: Partial<BasaltLoad>): void => onChange({ ...config, basalt: { ...b, ...patch } })

  const maxCtx = model.info?.contextLength ?? 131072
  const formats = kvFormatsOf(arch)
  const autoKv = kvOf(arch, 'auto')
  const drafters = pack?.drafters ?? []
  // A choice this pack cannot follow counts as automatic, as it does when the model is loaded.
  const drafter = b.drafter === 'off' || (drafters.length > 1 && drafters.some((d) => d === b.drafter)) ? b.drafter : 'auto'
  const visionModes = visionModesOf(arch)
  const oneRequest = oneRequestOnly(arch)

  return (
    <div className="space-y-4">
      <BasaltProblem />
      <ContextLengthField
        value={config.contextLength}
        max={maxCtx}
        hint={model.info?.contextLength ? `Model supports ${formatTokens(maxCtx)} tokens` : undefined}
        autoLabel="As long as fits"
        onChange={(v) => set('contextLength', v)}
      />

      <Gpus b={b} cards={allCards} onChange={(next) => set('basalt', next)} />

      {formats.length > 0 && (
        <Field label="KV cache" hint="The memory of the chat so far">
          <Select value={formats.includes(b.kv) ? b.kv : 'auto'} onChange={(e) => setBasalt({ kv: e.target.value })}>
            <option value="auto">Automatic{autoKv ? ` (${autoKv})` : ''}</option>
            {formats.map((f) => (
              <option key={f} value={f}>
                {kvLabel(f, arch)}
              </option>
            ))}
          </Select>
        </Field>
      )}

      {hasDrafter(pack) && (
        <div className="space-y-1">
          <Field inline label="Speculative decoding" hint="Drafts several tokens per step with the drafter in the pack, which is faster on text that is easy to predict">
            <Select className="w-44" value={drafter} onChange={(e) => setBasalt({ drafter: e.target.value as BasaltLoad['drafter'] })}>
              <option value="auto">Automatic{drafters.length === 1 ? ` (${BASALT_DRAFTERS[drafters[0]]})` : ''}</option>
              {drafters.length > 1 &&
                drafters.map((d) => (
                  <option key={d} value={d}>
                    {BASALT_DRAFTERS[d]}
                  </option>
                ))}
              <option value="off">Off</option>
            </Select>
          </Field>
          {b.drafter !== 'off' && (
            <Field inline label="Draft window" hint="Most tokens checked in one step, 2 to 32; empty = Basalt's own for the model">
              <NumberInput value={b.draftWindow} placeholder="Auto" min={2} max={32} onChange={(v) => setBasalt({ draftWindow: whole(v, 2, 32) })} />
            </Field>
          )}
        </div>
      )}

      {hasLookup(arch) && (
        <div className="space-y-1">
          <Field
            inline
            label="Faster repeated text"
            hint="Copies longer passages that already appeared in the chat, so repeating long text or code is faster. Basalt uses it only where it expects more from it than from the drafter. The output quality is unchanged."
          >
            <Switch checked={b.suffixDraft && b.drafter !== 'off'} disabled={b.drafter === 'off'} onCheckedChange={(v) => setBasalt({ suffixDraft: v })} />
          </Field>
          {b.drafter === 'off' && <p className="text-[11px] text-faint">Off while speculative decoding is off: Basalt then drafts nothing.</p>}
        </div>
      )}

      {pack?.vision && (
        <Field inline label="Reading images" hint={visionModes.includes('gpu') ? 'Where the image encoder runs. Always on the GPU keeps VRAM for it' : 'The image encoder of this model takes VRAM only while it reads one'}>
          <Select
            className="w-60"
            value={visionModes.includes(b.vision) ? b.vision : 'dynamic'}
            onChange={(e) => setBasalt({ vision: e.target.value as BasaltLoad['vision'] })}
          >
            {visionModes.map((v) => (
              <option key={v} value={v}>
                {VISION_LABELS[v]}
              </option>
            ))}
          </Select>
        </Field>
      )}

      <Field
        inline
        label="Parallel requests"
        hint={oneRequest ? 'Basalt answers one request at a time with this model' : 'Requests answered at the same time, 1 to 64. Each can use the whole context; more take more memory'}
      >
        <NumberInput value={oneRequest ? 1 : config.parallel} min={1} max={64} disabled={oneRequest} onChange={(v) => set('parallel', whole(v, 1, 64) ?? 1)} />
      </Field>

      <ThinkingSettings
        config={config}
        onChange={onChange}
        mode={mode}
        effortHint="Only for models that have effort levels; Basalt takes the nearest one the model knows"
      />

      {!hideBasaltAdapters && !!arch && BASALT_ADAPTER_ARCHS.includes(arch) && <AdapterPicker model={model} adapters={config.adapters ?? []} onChange={(a) => set('adapters', a)} />}

      {hasControlVector(arch) && (
        <div className="space-y-2">
          <Field
            inline
            label="Decensor"
            hint="Removes the model's refusals at run time, with a refusal map (.gguf) made for the same model. Basalt cannot work one out itself, so choose a map file."
          >
            <Select className="w-56" value={config.decensor} onChange={(e) => set('decensor', e.target.value as LoadConfig['decensor'])}>
              <option value="off">Off</option>
              <option value="file">Use a map file</option>
              {config.decensor === 'auto' && <option value="auto">On (work out the map on first load)</option>}
            </Select>
          </Field>
          {config.decensor === 'auto' && (
            <p className="text-[11px] text-warn">Basalt cannot work a map out itself. Choose a map file, or switch the decensor off.</p>
          )}
          {config.decensor !== 'off' && adapterBlock && <p className="text-[11px] text-warn">{adapterBlock}, so the decensor is not used.</p>}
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

      {!hideApiSampling && <ApiSampling basalt sampling={config.sampling} onChange={(v) => set('sampling', v)} />}

      <AdvancedSection>
        <Field inline label="VRAM to leave free (MB)" hint="On the main GPU, 256 to 65,536. Raise it when other programs need VRAM; empty = Basalt's own for the model">
          <NumberInput value={b.vramReserveMiB} placeholder="Auto" min={256} max={65536} step={256} onChange={(v) => setBasalt({ vramReserveMiB: whole(v, 256, 65536) })} />
        </Field>
        <Field inline label="RAM to leave free (MB)" hint="For Windows and other programs; empty = 2,048">
          <NumberInput value={b.ramReserveMiB} placeholder="2048" min={0} max={1048576} step={512} onChange={(v) => setBasalt({ ramReserveMiB: whole(v, 0, 1048576) })} />
        </Field>
        {!!pack?.expertBytes && (
          <Field inline label="Most RAM for experts (GB)" hint="Experts that fit neither here nor on the GPU are read from the disk, which is slow; empty = automatic">
            <NumberInput value={b.expertRamGiB} placeholder="Auto" min={1} max={4096} onChange={(v) => setBasalt({ expertRamGiB: whole(v, 1, 4096) })} />
          </Field>
        )}
        <Field inline label="RAM for earlier chats (MB)" hint="Keeps chats you left ready, so going back to one does not read it again; 0 = off">
          <NumberInput
            value={b.conversationCacheMiB}
            min={0}
            max={1048576}
            step={1024}
            onChange={(v) => setBasalt({ conversationCacheMiB: whole(v, 0, 1048576) ?? 0 })}
          />
        </Field>
        <Field inline label="Seed" hint="Empty = random">
          <NumberInput value={config.seed} placeholder="Random" onChange={(v) => set('seed', v === null ? null : Math.round(v))} />
        </Field>
        <div className="pt-2">
          <Field label="Extra Basalt arguments">
            <Input className="font-mono text-xs" placeholder="--kv-pool full" value={config.extraArgs} onChange={(e) => set('extraArgs', e.target.value)} />
          </Field>
        </div>
      </AdvancedSection>
    </div>
  )
}

/** One line when Basalt cannot load models now, with the way to its settings. */
function BasaltProblem() {
  const status = useBasalt((s) => s.status)
  useEffect(() => void useBasalt.getState().load(), [])
  if (!status || status.ready) return null
  const busy = status.busy
  return (
    <div className="flex items-center gap-2 rounded-md border border-warn/40 bg-warn/10 px-3 py-2 text-xs text-warn-text">
      {busy ? <LoaderCircle size={14} className="shrink-0 animate-spin text-warn" /> : <AlertTriangle size={14} className="shrink-0 text-warn" />}
      <div className="min-w-0 flex-1">{busy ? `Basalt is being set up: ${busy.step}` : (status.problem ?? 'Basalt is not ready.')}</div>
      <Button size="sm" onClick={openBasaltSettings}>
        Open Settings
      </Button>
    </div>
  )
}

/** Opens Settings at its Basalt section. The load window would cover it, so it closes. */
function openBasaltSettings(): void {
  useApp.getState().closePicker()
  openTarget({ page: 'settings', view: 'engine', id: 'basalt' })
}

/** The main card, and which others help it. The others show only when the PC has one that can. */
function Gpus({ b, cards, onChange }: { b: BasaltLoad; cards: ReturnType<typeof basaltCards>; onChange: (b: BasaltLoad) => void }) {
  const auto = mainCard(cards, null)
  const main = mainCard(cards, b.gpu)
  const missing = b.gpu !== null && !cards.some((c) => c.index === b.gpu)
  // One that is ticked stays in the list, so that it can be unticked on a PC whose cards changed.
  const others = [
    ...cards.filter((c) => c.index !== main?.index && (c.helper || b.moreGpus.includes(c.index))),
    ...b.moreGpus.filter((g) => !cards.some((c) => c.index === g)).map((index) => ({ index, name: 'not found', note: undefined }))
  ]
  return (
    <>
      <Field label="GPU">
        <Select value={b.gpu ?? 'auto'} onChange={(e) => onChange(withMainCard(b, cards, e.target.value === 'auto' ? null : Number(e.target.value)))}>
          <option value="auto">{auto ? `Automatic (GPU${auto.index}: ${auto.name})` : 'Automatic'}</option>
          {cards.map((c) => (
            <option key={c.index} value={c.index} disabled={!c.main}>
              GPU{c.index}: {c.name}
              {!c.main && ' (needs an RTX 50-series card)'}
            </option>
          ))}
          {missing && <option value={b.gpu!}>GPU{b.gpu} (not found)</option>}
        </Select>
        {cards.length > 0 && !auto && (
          <p className="text-[11px] text-warn-text">No card in this PC can run this model: Basalt needs an RTX 50-series card. Choose a .gguf model instead; llama.cpp runs those on any card.</p>
        )}
        {auto && b.gpu !== null && !main?.main && <p className="text-[11px] text-warn-text">Basalt cannot run on the chosen GPU. Choose another one or Automatic.</p>}
      </Field>
      {others.length > 0 && (
        <Field label="More GPUs" hint="Help the main one with models that do not fit on it">
          <div className="space-y-1.5">
            {others.map((c) => (
              <label key={c.index} className="flex items-start gap-2 text-[13px]">
                <input type="checkbox" className="mt-1 shrink-0" checked={b.moreGpus.includes(c.index)} onChange={(e) => onChange(withHelper(b, c.index, e.target.checked))} />
                <span className="min-w-0">
                  GPU{c.index}: {c.name}
                  {c.note && <span className="block text-[11px] text-faint">{c.note}</span>}
                </span>
              </label>
            ))}
            {b.moreGpus.length > 0 && (
              <>
                <Select aria-label="How the GPUs share the work" value={b.gpuMode} onChange={(e) => onChange({ ...b, gpuMode: e.target.value as BasaltLoad['gpuMode'] })}>
                  {(Object.keys(GPU_MODES) as BasaltLoad['gpuMode'][]).map((m) => (
                    <option key={m} value={m}>
                      {GPU_MODES[m].label}
                    </option>
                  ))}
                </Select>
                <p className="text-[11px] text-faint">{GPU_MODES[b.gpuMode].hint} Not every model can do each of these; Basalt then says so when you load it.</p>
              </>
            )}
          </div>
        </Field>
      )}
    </>
  )
}
