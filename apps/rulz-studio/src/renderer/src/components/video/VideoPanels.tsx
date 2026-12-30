import type { LoraInfo } from '@shared/types'
import { FreeMemoryButton } from '../FreeMemoryButton'
import { MAX_SEED } from '@shared/types'
import { EXTEND_MIN_FRAMES, EXTEND_OVERLAP, VIDEO_FRAME_STEP, VIDEO_MAX_FRAMES, VIDEO_MAX_SECONDS, VIDEO_MIN_SECONDS, extendMaxLength, extendProblem } from '@shared/video'
import { AlertTriangle, ChevronDown, Clapperboard, Dices, FolderOpen, Loader2, Plus, StretchHorizontal, X } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../../lib/api'
import {
  STRENGTH_MAX,
  STRENGTH_MIN,
  STRENGTH_STEP,
  canGenerate,
  enabledTriggers,
  familyLabel,
  findVariant,
  loraNote,
  missingLines,
  parseSeed,
  serverLabel,
  slotFiles,
  visibleChecks,
  type LoraEntry
} from '../../lib/create'
import { CLIPS_MAX, batchRendering, batchTakes } from '../../lib/takes'
import { cn, splitFile } from '../../lib/format'
import { STATE_LABELS, jobFraction, stateTone } from '../../lib/jobs'
import { useBatchPreview } from '../create/PreviewPane'
import {
  DEFAULT_VIDEO_SIZES,
  VIDEO_MODE_LABELS,
  VIDEO_RAM_NOTE_BASE_GIB,
  VIDEO_MODE_TASKS,
  VIDEO_SEED_LABELS,
  addsText,
  clipLengthText,
  clipSeconds,
  lengthText,
  shownSeconds,
  totalText,
  videoLoras,
  videoTimeLeft,
  type VideoMode,
  type VideoSeedMode
} from '../../lib/video'
import { useApp } from '../../stores/app'
import { useCardView } from '../../stores/cards'
import { useCatalog } from '../../stores/catalog'
import { batchResults, useCreate } from '../../stores/create'
import { useJobs } from '../../stores/jobs'
import { useServers } from '../../stores/servers'
import { effectiveExtendLength, useVideo } from '../../stores/video'
import { usePromptHelperBusy } from '../../stores/promptHelper'
import { LoraPicker } from '../LoraPicker'
import { PromptHelperBar } from '../PromptHelperBar'
import { RentalCardLine } from '../rental/CardLine'
import { RescanButton } from '../RescanButton'
import { TakeStrip } from './Takes'
import { useTimeEstimate } from './useTimeEstimate'
import { Badge, Button, Card, Chip, EmptyState, Field, IconButton, Input, NumberInput, ProgressBar, Segmented, Select, Textarea } from '../ui'

export function ModeSwitch() {
  const mode = useVideo((s) => s.mode)
  const setMode = useVideo((s) => s.setMode)
  const recipes = useCatalog((s) => s.recipes)
  const have = (m: VideoMode): boolean => recipes.some((r) => r.task === VIDEO_MODE_TASKS[m])
  return (
    <Segmented
      label="Video mode"
      value={mode}
      options={(['text', 'reference', 'extend'] as const).filter(have).map((m) => ({ value: m, label: VIDEO_MODE_LABELS[m] }))}
      onChange={setMode}
    />
  )
}

export function ReferenceCard() {
  const mode = useVideo((s) => s.mode)
  const reference = useVideo((s) => s.reference)
  const pickFile = useVideo((s) => s.pickFile)
  if (mode !== 'reference') return null
  return (
    <Card title="Reference picture">
      <div className="space-y-3">
        {reference ? (
          <>
            <div className="flex max-h-48 items-center justify-center overflow-hidden rounded-lg border border-border bg-media">
              <img src={api().inputs.mediaUrl(reference.ref)} alt="The reference picture" className="max-h-48 object-contain" />
            </div>
            <p className="text-[13px] text-muted">
              <span className="tabular-nums text-text">
                {reference.width} x {reference.height}
              </span>{' '}
              {reference.itemId ? 'from the Gallery' : 'from a file'}
            </p>
          </>
        ) : (
          <p className="text-[13px] text-muted">No picture yet. Open one here, or press Make a video on a picture in the Gallery.</p>
        )}
        <Button size="sm" onClick={() => void pickFile()}>
          <FolderOpen size={14} />
          Open a picture...
        </Button>
      </div>
    </Card>
  )
}

/** Extend mode: the clip that an extension goes on from, in a player that starts shortly before its end (where the new part picks up). */
export function ClipCard() {
  const mode = useVideo((s) => s.mode)
  const clip = useVideo((s) => s.clip)
  if (mode !== 'extend') return null
  return (
    <Card title="Clip">
      <div className="space-y-3">
        {clip ? (
          <>
            <div className="flex max-h-48 items-center justify-center overflow-hidden rounded-lg border border-border bg-media">
              <video
                key={clip.ref}
                src={api().inputs.mediaUrl(clip.ref)}
                controls
                aria-label="The clip to extend"
                className="max-h-48 object-contain"
                onLoadedMetadata={(e) => {
                  const v = e.currentTarget
                  if (Number.isFinite(v.duration)) v.currentTime = Math.max(0, v.duration - 2)
                }}
              />
            </div>
            <p className="text-[13px] text-muted">
              <span className="tabular-nums text-text">{clipLengthText(clip.frames)}</span>,{' '}
              <span className="tabular-nums text-text">
                {clip.width} x {clip.height}
              </span>
            </p>
            <p className="text-xs text-faint">The new part starts from the last 1.6 seconds of this clip. Extending makes a new clip. The original stays in the gallery.</p>
          </>
        ) : (
          <p className="text-[13px] text-muted">No clip yet. Open a clip in the Gallery and choose Extend.</p>
        )}
      </div>
    </Card>
  )
}

export function PromptCard() {
  const prompt = useVideo((s) => s.prompt)
  const setPrompt = useVideo((s) => s.setPrompt)
  const mode = useVideo((s) => s.mode)
  const recipe = useVideo((s) => s.recipe())
  const helperBusy = usePromptHelperBusy((s) => s.busy)
  const generateVariations = useVideo((s) => s.generateVariations)
  return (
    <Card title="Prompt">
      <div className="space-y-4">
        <div className="space-y-1.5">
          <Textarea
            aria-label="Prompt"
            rows={5}
            placeholder={
              mode === 'reference'
                ? 'Say what happens to the person or thing in the picture'
                : mode === 'extend'
                  ? 'Say what happens next in the clip'
                  : 'Describe the clip: who, where, what moves'
            }
            value={prompt}
            readOnly={helperBusy}
            onChange={(e) => setPrompt(e.target.value)}
          />
          {mode === 'extend' && <p className="text-xs text-faint">Describe what happens next. Name sounds too: without them the new part tends to get quieter.</p>}
        </div>
        <PromptHelperBar
          prompt={prompt}
          setPrompt={setPrompt}
          style={recipe?.promptStyle}
          kind="video"
          defaultCount={4}
          onGenerate={generateVariations}
        />
      </div>
    </Card>
  )
}

/** Extend mode: how long a part to render, in the steps the model can make; the size is the clip's. */
function ExtendLengthCard() {
  const clip = useVideo((s) => s.clip)
  const length = useVideo(effectiveExtendLength)
  const setLength = useVideo((s) => s.setExtendFrames)
  const max = clip ? extendMaxLength(clip.frames) : VIDEO_MAX_FRAMES
  const problem = clip ? extendProblem(clip.frames) : null
  const off = !clip || max === 0
  return (
    <Card title="Length of the new part">
      <div className="space-y-4">
        <Field
          label="Added length"
          hint={
            problem ?? (clip ? totalText(clip.frames, length) : 'Open a clip first to see how long it gets.')
          }
        >
          <div className="flex items-center gap-3">
            <input
              type="range"
              aria-label="Length of the new part in frames"
              className="min-w-0 flex-1"
              min={EXTEND_MIN_FRAMES}
              max={Math.max(EXTEND_MIN_FRAMES, max)}
              step={VIDEO_FRAME_STEP}
              value={length}
              disabled={off}
              onChange={(e) => setLength(Number(e.target.value))}
            />
            <span className="w-24 text-right text-[13px] font-medium tabular-nums" aria-label="Added seconds">
              {addsText(length)}
            </span>
          </div>
          <p className="text-xs text-faint tabular-nums" aria-label="Frames">
            {length} frames are rendered. The first {EXTEND_OVERLAP} are the end of the clip again and are cut.
          </p>
        </Field>
        <Field label="Size">
          <p className="text-[13px] text-muted tabular-nums">{clip ? `${clip.width} x ${clip.height}, the size of the clip.` : 'The size of the clip is used.'}</p>
        </Field>
      </div>
    </Card>
  )
}

export function LengthSizeCard() {
  const mode = useVideo((s) => s.mode)
  if (mode === 'extend') return <ExtendLengthCard />
  return <PlainLengthSizeCard />
}

function PlainLengthSizeCard() {
  const seconds = useVideo((s) => s.seconds)
  const setSeconds = useVideo((s) => s.setSeconds)
  const width = useVideo((s) => s.width)
  const height = useVideo((s) => s.height)
  const setSize = useVideo((s) => s.setSize)
  const recipe = useVideo((s) => s.recipe())
  const sizes = recipe && recipe.sizes.length > 0 ? recipe.sizes : DEFAULT_VIDEO_SIZES
  const frames = useVideo((s) => s.frames)
  return (
    <Card title="Length and size">
      <div className="space-y-4">
        <Field label="Length in seconds" hint={`${lengthText(seconds)}. The length is rounded up to the nearest length the model takes.`}>
          <div className="flex items-center gap-3">
            <input
              type="range"
              aria-label="Length in seconds"
              className="min-w-0 flex-1"
              min={VIDEO_MIN_SECONDS}
              max={VIDEO_MAX_SECONDS}
              step={0.5}
              value={shownSeconds(seconds)}
              onChange={(e) => setSeconds(Number(e.target.value))}
            />
            <NumberInput ariaLabel="Seconds" className="w-20" value={shownSeconds(seconds)} min={VIDEO_MIN_SECONDS} max={VIDEO_MAX_SECONDS} step={0.5} onCommit={setSeconds} />
          </div>
          <p className="text-xs text-faint tabular-nums" aria-label="Frames">
            {frames} frames, {clipSeconds(seconds).toFixed(2)} s
          </p>
        </Field>
        <Field label="Size">
          <div role="radiogroup" aria-label="Size" className="flex flex-wrap gap-2">
            {sizes.map(([w, h]) => (
              <Chip key={`${w}x${h}`} active={w === width && h === height} onClick={() => setSize(w, h)}>
                {w} x {h}
              </Chip>
            ))}
          </div>
        </Field>
      </div>
    </Card>
  )
}

function SeedField() {
  const seed = useVideo((s) => s.seed)
  const setSeed = useVideo((s) => s.setSeed)
  const [draft, setDraft] = useState(String(seed))
  const [error, setError] = useState(false)
  useEffect(() => {
    setDraft(String(seed))
    setError(false)
  }, [seed])
  const commit = (): void => {
    const n = parseSeed(draft)
    if (n === null) setError(true)
    else {
      setError(false)
      setSeed(n)
    }
  }
  return (
    <div className="space-y-1">
      <div className="flex items-center gap-2">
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
        <IconButton label="Roll a new random seed" className="border border-border bg-panel-2" onClick={() => setSeed(Math.floor(Math.random() * 2 ** 31))}>
          <Dices size={16} />
        </IconButton>
      </div>
      {error && <p className="text-xs text-danger-text">A whole number from 0 to {MAX_SEED}</p>}
    </div>
  )
}

export function SeedCardGpu() {
  const seedMode = useVideo((s) => s.seedMode)
  const setSeedMode = useVideo((s) => s.setSeedMode)
  const lastSeed = useVideo((s) => s.lastSeed)
  const clips = useVideo((s) => s.clips)
  const setClips = useVideo((s) => s.setClips)
  const gpu = useVideo((s) => s.gpu)
  const setGpu = useVideo((s) => s.setGpu)
  const { online, options, sum, effective } = useCardView(gpu)
  return (
    <Card title="Seed and card">
      <div className="space-y-4">
        <Field label="Clips" hint={clips > 1 ? (seedMode === 'random' ? 'Each clip gets its own random seed.' : 'The seeds count up, one per clip.') : undefined}>
          <NumberInput ariaLabel="Clips" className="w-20" value={clips} min={1} max={CLIPS_MAX} step={1} onCommit={setClips} />
        </Field>
        <Segmented
          label="Seed mode"
          value={seedMode}
          options={(['random', 'fixed', 'last'] as VideoSeedMode[]).map((m) => ({ value: m, label: VIDEO_SEED_LABELS[m] }))}
          onChange={setSeedMode}
        />
        {seedMode === 'fixed' && (
          <Field label="Seed">
            <SeedField />
          </Field>
        )}
        {seedMode === 'last' && (
          <p className="text-xs text-faint tabular-nums">{lastSeed === null ? 'No clip made yet: a random seed is used.' : `Seed of the last clip: ${lastSeed}`}</p>
        )}
        <Field label="Card" hint={online.length < sum.total ? `${sum.text}. Video runs on an RTX 50 card only.` : 'Video runs on an RTX 50 card only.'}>
          <Segmented label="Card" stack={options.length > 3} value={effective} options={options} onChange={setGpu} />
          <RentalCardLine gpu={effective} />
        </Field>
      </div>
    </Card>
  )
}

function LoraRow({ entry, info, onRemoved }: { entry: LoraEntry; info: LoraInfo | undefined; onRemoved: () => void }) {
  const setStrength = useVideo((s) => s.setStrength)
  const remove = useVideo((s) => s.removeLora)
  const toggle = useVideo((s) => s.toggleTrigger)
  const { dir, name } = splitFile(entry.file)
  const note = loraNote(info, 'minimax-h3-video')
  const on = new Set(enabledTriggers(entry).map((w) => w.toLowerCase()))
  return (
    <li className="space-y-2 rounded-lg border border-border bg-panel-2 p-3">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0 truncate text-[13px] font-medium" title={entry.file}>
          <span className="text-faint">{dir}</span>
          {name}
          {note?.kind === 'mismatch' && (
            <Badge tone="warn">
              <AlertTriangle size={12} />
              Trained for {familyLabel(note.family)}
            </Badge>
          )}
        </div>
        <IconButton
          label="Remove LoRA"
          className="size-8"
          onClick={() => {
            remove(entry.file)
            onRemoved()
          }}
        >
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
        <NumberInput ariaLabel={`Strength number of ${name}`} className="w-20" value={entry.strength} min={STRENGTH_MIN} max={STRENGTH_MAX} step={STRENGTH_STEP} onCommit={(v) => setStrength(entry.file, v)} />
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

export function VideoLoraStack() {
  const stack = useVideo((s) => s.loras)
  const add = useVideo((s) => s.addLora)
  const recipe = useVideo((s) => s.recipe())
  const catalog = useCatalog((s) => s.loras)
  const [adding, setAdding] = useState(false)
  const addButton = useRef<HTMLButtonElement>(null)
  const offered = useMemo(() => videoLoras(catalog, recipe), [catalog, recipe])
  const infoByFile = useMemo(() => new Map(catalog.map((l) => [l.file, l])), [catalog])
  const closePicker = (): void => {
    setAdding(false)
    // The focus was in the picker, which goes away.
    addButton.current?.focus()
  }
  return (
    <Card
      title="LoRAs"
      actions={
        <div className="flex items-center gap-1">
          <RescanButton onRescanned={() => void useVideo.getState().runCheck()} />
          <Button ref={addButton} size="sm" onClick={() => setAdding((a) => !a)} aria-expanded={adding}>
            <Plus size={14} />
            Add LoRA
          </Button>
        </div>
      }
    >
      <div className="space-y-3">
        {adding && (
          <LoraPicker
            loras={offered}
            taken={stack.map((l) => l.file)}
            onPick={add}
            onClose={closePicker}
            showFamily={false}
            emptyText="No MiniMax H3 video LoRA matches."
          />
        )}
        {stack.length === 0 ? (
          <p className="text-[13px] text-muted">No LoRAs. Only LoRAs trained for MiniMax H3 video are offered.</p>
        ) : (
          <ul className="space-y-2">
            {stack.map((e) => (
              <LoraRow key={e.file} onRemoved={() => addButton.current?.focus()} entry={e} info={infoByFile.get(e.file)} />
            ))}
          </ul>
        )}
      </div>
    </Card>
  )
}

export function AdvancedCard() {
  const [open, setOpen] = useState(false)
  const knots = useVideo((s) => s.knots)
  const setKnots = useVideo((s) => s.setKnots)
  const adapter = useVideo((s) => s.adapter)
  const setAdapter = useVideo((s) => s.setAdapter)
  const recipe = useVideo((s) => s.recipe())
  const files = useCatalog((s) => s.files)
  const slot = recipe?.modelSlots.find((m) => m.slot === 'adapter')
  const current = adapter || (recipe ? findVariant(recipe, recipe.variants[0].id).models.adapter : '') || ''
  const list = slot ? slotFiles(files[slot.folder] ?? [], slot.filter, current) : []
  return (
    <Card>
      {/* Rescan sits beside the toggle, not in it, and shows while closed: this is the page's only model card. */}
      <div className="flex items-center gap-2">
        <button
          type="button"
          aria-expanded={open}
          onClick={() => setOpen((o) => !o)}
          className="flex min-w-0 flex-1 items-center justify-between font-[family-name:var(--font-display)] text-[15px] font-semibold"
        >
          Advanced
          <ChevronDown size={16} className={cn('text-muted transition-transform', open && 'rotate-180')} />
        </button>
        {slot && <RescanButton onRescanned={() => void useVideo.getState().runCheck()} />}
      </div>
      {open && (
        <div className="mt-4 space-y-4">
          <Field label="Knots" hint="The 7 sigma values of the 6 sampling steps, comma separated, from 1000 down to 0.">
            <Input aria-label="Knots" className="font-mono" value={knots} onChange={(e) => setKnots(e.target.value)} />
          </Field>
          {slot && (
            <Field label="Adapter file" hint="The Pika H3 Flex adapter (a LoRA file) that makes 6 steps enough.">
              <Select aria-label="Adapter file" value={current} onChange={(e) => setAdapter(e.target.value)}>
                {(list.length > 0 ? list : [current]).map((f) => (
                  <option key={f} value={f}>
                    {splitFile(f).name}
                  </option>
                ))}
              </Select>
            </Field>
          )}
        </div>
      )}
    </Card>
  )
}

export function NeedsNote() {
  const margin = useApp((s) => s.settings?.ramMarginGiB ?? 12)
  const mode = useVideo((s) => s.mode)
  // The time follows the render length (the part that is made, with the 39 frames it starts from), not the clip's length.
  const rendered = useVideo(effectiveExtendLength)
  return (
    <p className="rounded-lg border border-border bg-panel-2 p-3 text-xs text-muted">
      Video needs an RTX 50 card and about {VIDEO_RAM_NOTE_BASE_GIB + margin} GiB of free RAM ({VIDEO_RAM_NOTE_BASE_GIB} GiB plus the RAM
      margin in Settings).{' '}
      {mode === 'extend'
        ? `${rendered} frames are rendered. Adding 4.3 s to a 1024 x 1024 clip took six to seven minutes on an RTX 5060 Ti.`
        : 'A 5 second clip takes about four minutes.'}{' '}
      The clip has sound.
    </p>
  )
}

export function VideoBar() {
  const mode = useVideo((s) => s.mode)
  const reference = useVideo((s) => s.reference)
  const checks = useVideo((s) => s.checks)
  const gpu = useVideo((s) => s.gpu)
  const submitting = useVideo((s) => s.submitting)
  const generate = useVideo((s) => s.generate)
  const blocker = useVideo((s) => s.blocker())
  const servers = useServers((s) => s.servers)
  const statuses = useServers((s) => s.statuses)
  const view = useCardView(gpu)
  const { effective, hasTarget } = view
  const clips = useVideo((s) => s.clips)
  const estimate = useTimeEstimate()
  const names = useMemo(() => {
    const byId = new Map(statuses.map((s) => [s.id, s]))
    return Object.fromEntries(servers.map((s) => [s.id, serverLabel(s, byId.get(s.id))]))
  }, [servers, statuses])
  const lines = checks ? missingLines(visibleChecks(checks, effective), names) : []
  const allowed = canGenerate(checks, effective) && hasTarget && !blocker
  void reference
  return (
    <div className="space-y-2 border-t border-border bg-panel p-4">
      {lines.length > 0 && (
        <div className="space-y-1 text-xs text-warn-text">
          {lines.map((l) => (
            <p key={l} className="flex items-start gap-1.5">
              <AlertTriangle size={14} className="mt-px shrink-0" />
              {l}
            </p>
          ))}
          <p className="text-faint">
            {view.onRental
              ? 'The rental can only get the models RulZ Render knows. Choose another card or model.'
              : "Install missing files and nodes with RulZFlow's Missing models window."}
          </p>
        </div>
      )}
      {!hasTarget && (
        <p className="flex items-center gap-1.5 text-xs text-danger-text">
          <AlertTriangle size={14} />
          No server is running. Start one with RulZ ComfyUI Launcher.
        </p>
      )}
      {blocker && <p className="text-center text-xs text-faint">{blocker}</p>}
      <Button variant="primary" size="lg" className="w-full" disabled={!allowed || submitting} onClick={() => void generate()}>
        {submitting ? <Loader2 size={16} className="animate-spin" /> : mode === 'extend' ? <StretchHorizontal size={16} /> : <Clapperboard size={16} />}
        {clips > 1 ? `Render ${clips} clips` : mode === 'extend' ? 'Extend' : 'Generate'}
      </Button>
      {estimate && <p className="text-center text-xs text-faint tabular-nums">{estimate}</p>}
      <p className="text-center text-xs text-faint">Ctrl+Enter</p>
    </div>
  )
}

/** Live preview, progress and time left while clips of the batch render; the finished clips play below. */
export function VideoPreview() {
  const mode = useVideo((s) => s.mode)
  const batchId = useVideo((s) => s.batchId)
  const byPrompt = useVideo((s) => s.byPrompt)
  const batchClips = useVideo((s) => s.batchClips)
  const gone = useVideo((s) => s.batchGone)
  const loadBatch = useVideo((s) => s.loadBatch)
  const recent = useCreate((s) => s.recent)
  const jobs = useJobs((s) => s.jobs)
  const servers = useServers((s) => s.servers)
  const [now, setNow] = useState(() => Date.now())
  const { job, frame } = useBatchPreview(batchId)
  const active = job?.state === 'running' || job?.state === 'collecting'
  useEffect(() => {
    if (!active) return
    const t = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(t)
  }, [active])
  // The library is the truth: read when the page is shown, when a clip of the batch is filed, and when the window comes
  // back (a clip may have been deleted in Explorer).
  const filed = batchResults(recent, batchId)
    .map((i) => i.id)
    .join()
  useEffect(() => {
    void loadBatch(filed !== '')
  }, [batchId, filed, loadBatch])
  useEffect(() => {
    const again = (): void => void loadBatch(filed !== '')
    window.addEventListener('focus', again)
    return () => window.removeEventListener('focus', again)
  }, [filed, loadBatch])
  const serverName = servers.find((s) => s.id === job?.serverId)?.name
  const left = job ? videoTimeLeft(job, now) : null

  if (!batchId) {
    return (
      <EmptyState icon={<Clapperboard size={28} />} title="Nothing rendering yet">
        Press {mode === 'extend' ? 'Extend' : 'Generate'}. The live preview and the finished clip appear here.
      </EmptyState>
    )
  }
  const takes = batchTakes(jobs, batchClips, batchId, byPrompt)
  const rendering = batchRendering(jobs, batchId)
  const count = jobs.filter((j) => j.batchId === batchId).length
  const live = rendering || (takes.length === 0 && !gone)
  return (
    <section className="space-y-3">
      <div className="flex flex-wrap items-center gap-3">
        <h2 className="font-[family-name:var(--font-display)] text-[15px] font-semibold">{live ? 'Live preview' : takes.length > 1 ? 'Your clips' : 'Your clip'}</h2>
        {job && live && <Badge tone={stateTone(job.state)}>{STATE_LABELS[job.state]}</Badge>}
        {job && live && count > 1 && (
          <span className="text-xs text-faint tabular-nums">
            Clip {job.index + 1} of {count}
          </span>
        )}
        {serverName && <span className="text-xs text-faint">{serverName}</span>}
      </div>
      {live && (
        <div className="flex aspect-video max-h-[60vh] w-full items-center justify-center overflow-hidden rounded-xl border border-border bg-media">
          {frame ? (
            <img src={frame} alt="Preview of the clip being made" className="size-full object-contain" />
          ) : (
            <span className="text-[13px] text-faint">{job?.waitReason ?? 'No preview yet'}</span>
          )}
        </div>
      )}
      {job && live && (
        <div className="space-y-1.5">
          <ProgressBar value={jobFraction(job)} label={`Clip ${job.index + 1} progress`} />
          <FreeMemoryButton job={job} />
          <div className="flex justify-between text-xs text-faint tabular-nums">
            <span>{job.progress && left !== 'Decoding' ? `Step ${job.progress.value} of ${job.progress.max}` : (job.waitReason ?? '')}</span>
            {left && <span aria-label="Time left">{left}</span>}
            {job.error && <span className="text-danger-text">{job.error}</span>}
          </div>
        </div>
      )}
      {takes.length > 0 ? (
        <TakeStrip key={batchId} takes={takes} ended={!rendering} />
      ) : (
        !live && <p className="text-[13px] text-muted">The clips of this batch are not in the library any more.</p>
      )}
    </section>
  )
}
