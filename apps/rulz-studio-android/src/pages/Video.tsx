import { ChevronDown, Clapperboard, Images, Camera, X } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { VIDEO_MAX_SECONDS, VIDEO_MIN_SECONDS } from '@shared/video'
import { Card, Chip, EmptyState, NumberInput, ProgressBar, Segmented, runningPercent } from '../components/controls'
import { CardChoice, LoadingNote, LoraStack, SeedField, StartBar } from '../components/CreateParts'
import { GalleryGrid, Thumb } from '../components/Pictures'
import { TabPage } from '../components/TabPage'
import { Button, Field, Input, Select, Sheet, Textarea } from '../components/ui'
import { findVariant, slotFiles } from '../lib/create'
import { MAX_TEXT } from '../lib/forms'
import { cn, splitFile } from '../lib/format'
import {
  DEFAULT_VIDEO_SIZES,
  VIDEO_MODE_LABELS,
  VIDEO_SEED_LABELS,
  clipSeconds,
  lengthText,
  shownSeconds,
  videoLoras,
  type VideoMode,
  type VideoSeedMode
} from '../lib/video'
import { useCatalog } from '../stores/catalog'
import { usePicker } from '../stores/gallery'
import { useVideo } from '../stores/video'

function ModeSwitch() {
  const form = useVideo((s) => s.form)!
  const setMode = useVideo((s) => s.setMode)
  const recipes = useCatalog((s) => s.recipes)
  const have = (m: VideoMode): boolean => recipes.some((r) => r.task === (m === 'text' ? 'text-to-video' : 'reference-to-video'))
  return <Segmented label="Video mode" value={form.mode} options={(['text', 'reference'] as const).filter(have).map((m) => ({ value: m, label: VIDEO_MODE_LABELS[m] }))} onChange={setMode} />
}

/** Pick one of the Gallery's pictures as the start frame. */
function GalleryPicker({ open, onOpenChange }: { open: boolean; onOpenChange: (o: boolean) => void }) {
  const useGalleryPicture = useVideo((s) => s.useGalleryPicture)
  const reload = usePicker((s) => s.reload)
  const total = usePicker((s) => s.total)
  const loaded = usePicker((s) => s.items.length > 0 || s.done)
  useEffect(() => {
    if (open && !loaded) void reload()
  }, [open, loaded, reload])
  return (
    <Sheet open={open} onOpenChange={onOpenChange} title="Pick a picture from the Gallery" description={total ? `${total} ${total === 1 ? 'picture' : 'pictures'}` : undefined} full>
      <GalleryGrid
        store={usePicker}
        onOpen={(item) => {
          void useGalleryPicture(item.id).then((ok) => ok && onOpenChange(false))
        }}
      />
    </Sheet>
  )
}

function StartFrameCard() {
  const form = useVideo((s) => s.form)!
  const preview = useVideo((s) => s.referencePreview)
  const uploading = useVideo((s) => s.uploading)
  const usePhoto = useVideo((s) => s.usePhoto)
  const clear = useVideo((s) => s.clearReference)
  const [picking, setPicking] = useState(false)
  const file = useRef<HTMLInputElement>(null)
  if (form.mode !== 'reference') return null
  const ref = form.reference
  return (
    <Card title="Start frame">
      <div className="space-y-3">
        {ref ? (
          <div className="flex items-center gap-3">
            <div className="size-24 shrink-0 overflow-hidden rounded-lg border border-border bg-panel-2">
              {ref.itemId ? <Thumb id={ref.itemId} className="size-full" /> : preview ? <img src={preview} alt="The start frame" className="size-full object-cover" /> : <div className="flex size-full items-center justify-center p-2 text-center text-[11px] text-faint">Kept on the computer</div>}
            </div>
            <div className="min-w-0 flex-1 text-[13px] text-muted">
              {ref.width > 0 && (
                <p className="tabular-nums text-text">
                  {ref.width} x {ref.height}
                </p>
              )}
              <p>{ref.itemId ? 'From the Gallery' : preview ? 'From this phone' : 'From the settings you used'}</p>
            </div>
            <Button size="sm" variant="ghost" onClick={clear} aria-label="Remove the start frame">
              <X size={15} />
            </Button>
          </div>
        ) : (
          <p className="text-[13px] text-muted">No start frame yet. Pick a picture from the Gallery, or a photo from this phone.</p>
        )}
        {uploading !== null && (
          <div className="space-y-1">
            <ProgressBar value={uploading} label="Sending the photo" />
            <p className="text-[12px] text-faint">Sending the photo to the computer…</p>
          </div>
        )}
        <div className="flex flex-wrap gap-2">
          <Button size="sm" onClick={() => setPicking(true)} disabled={uploading !== null}>
            <Images size={15} />
            From the Gallery
          </Button>
          <Button size="sm" onClick={() => file.current?.click()} disabled={uploading !== null}>
            <Camera size={15} />
            From my photos
          </Button>
          <input
            ref={file}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0]
              e.target.value = ''
              if (f) void usePhoto(f)
            }}
          />
        </div>
      </div>
      <GalleryPicker open={picking} onOpenChange={setPicking} />
    </Card>
  )
}

function PromptCard() {
  const form = useVideo((s) => s.form)!
  const setPrompt = useVideo((s) => s.setPrompt)
  return (
    <Card title="Prompt">
      <Textarea
        aria-label="Prompt"
        rows={5}
        maxLength={MAX_TEXT}
        placeholder={form.mode === 'reference' ? 'Say what happens to the person or thing in the picture' : 'Describe the clip: who, where, what moves'}
        value={form.prompt}
        onChange={(e) => setPrompt(e.target.value)}
      />
    </Card>
  )
}

function LengthSizeCard() {
  const form = useVideo((s) => s.form)!
  const setSeconds = useVideo((s) => s.setSeconds)
  const setSize = useVideo((s) => s.setSize)
  const recipe = useVideo((s) => s.recipe())
  const sizes = recipe && recipe.sizes.length > 0 ? recipe.sizes : DEFAULT_VIDEO_SIZES
  return (
    <Card title="Length and size">
      <div className="space-y-4">
        <Field label="Length in seconds" hint={`${lengthText(form.seconds)}. The length is rounded up to the nearest length the model takes.`}>
          <div className="flex items-center gap-3">
            <input
              type="range"
              aria-label="Length in seconds"
              className="min-w-0 flex-1 accent-[var(--accent)]"
              min={VIDEO_MIN_SECONDS}
              max={VIDEO_MAX_SECONDS}
              step={0.5}
              value={shownSeconds(form.seconds)}
              onChange={(e) => setSeconds(Number(e.target.value))}
            />
            <NumberInput ariaLabel="Seconds" className="w-20" value={shownSeconds(form.seconds)} min={VIDEO_MIN_SECONDS} max={VIDEO_MAX_SECONDS} step={0.5} onCommit={setSeconds} />
          </div>
          <p className="text-xs text-faint tabular-nums" aria-label="Frames">
            {form.frames} frames, {clipSeconds(form.seconds).toFixed(2)} s
          </p>
        </Field>
        <Field label="Size">
          <div role="radiogroup" aria-label="Size" className="flex flex-wrap gap-1.5">
            {sizes.map(([w, h]) => (
              <Chip key={`${w}x${h}`} active={w === form.width && h === form.height} onClick={() => setSize(w, h)}>
                {w} x {h}
              </Chip>
            ))}
          </div>
        </Field>
      </div>
    </Card>
  )
}

function SeedCard() {
  const form = useVideo((s) => s.form)!
  const setSeedMode = useVideo((s) => s.setSeedMode)
  const typeSeed = useVideo((s) => s.typeSeed)
  const rollSeed = useVideo((s) => s.rollSeed)
  const setGpu = useVideo((s) => s.setGpu)
  return (
    <Card title="Seed and card">
      <div className="space-y-4">
        <Segmented label="Seed mode" value={form.seedMode} options={(['random', 'fixed', 'last'] as VideoSeedMode[]).map((m) => ({ value: m, label: VIDEO_SEED_LABELS[m] }))} onChange={setSeedMode} />
        {form.seedMode === 'fixed' && (
          <Field label="Seed">
            <SeedField seed={form.seed} onType={typeSeed} onRoll={rollSeed} />
          </Field>
        )}
        {form.seedMode === 'last' && <p className="text-xs text-faint tabular-nums">{form.lastSeed === null ? 'No clip made yet: a random seed is used.' : `Seed of the last clip: ${form.lastSeed}`}</p>}
        <CardChoice gpu={form.gpu} onChange={setGpu} hint="Video runs on an RTX 50 card only." />
      </div>
    </Card>
  )
}

function Loras() {
  const form = useVideo((s) => s.form)!
  const catalog = useCatalog((s) => s.loras)
  const recipe = useVideo((s) => s.recipe())
  const add = useVideo((s) => s.addLora)
  const remove = useVideo((s) => s.removeLora)
  const setStrength = useVideo((s) => s.setStrength)
  const toggle = useVideo((s) => s.toggleTrigger)
  const offered = useMemo(() => videoLoras(catalog, recipe), [catalog, recipe])
  return (
    <LoraStack
      entries={form.loras}
      offered={offered}
      family="minimax-h3-video"
      emptyText="No LoRAs. Only LoRAs trained for MiniMax H3 video are offered."
      onAdd={add}
      onRemove={remove}
      onStrength={setStrength}
      onToggle={toggle}
    />
  )
}

function AdvancedCard() {
  const form = useVideo((s) => s.form)!
  const [open, setOpen] = useState(false)
  const setKnots = useVideo((s) => s.setKnots)
  const setAdapter = useVideo((s) => s.setAdapter)
  const recipe = useVideo((s) => s.recipe())
  const files = useCatalog((s) => s.files)
  const slot = recipe?.modelSlots.find((m) => m.slot === 'adapter')
  const current = form.adapter || (recipe ? findVariant(recipe, recipe.variants[0].id).models.adapter : '') || ''
  const list = slot ? slotFiles(files[slot.folder] ?? [], slot.filter, current) : []
  return (
    <Card>
      <button type="button" aria-expanded={open} onClick={() => setOpen((o) => !o)} className="flex min-h-9 w-full items-center justify-between font-[family-name:var(--font-display)] text-[15px] font-semibold">
        Advanced
        <ChevronDown size={17} className={cn('text-muted transition-transform', open && 'rotate-180')} />
      </button>
      {open && (
        <div className="mt-4 space-y-4">
          <Field label="Knots" hint="The 7 sigma values of the 6 sampling steps, comma separated, from 1000 down to 0.">
            <Input aria-label="Knots" className="font-mono" value={form.knots} onChange={(e) => setKnots(e.target.value)} />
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

export function Video() {
  const ready = useVideo((s) => s.ready)
  const form = useVideo((s) => s.form)
  const checks = useVideo((s) => s.checks)
  const submitting = useVideo((s) => s.submitting)
  const uploading = useVideo((s) => s.uploading)
  const note = useVideo((s) => s.note)
  const start = useVideo((s) => s.start)
  const blocker = useVideo((s) => s.blocker())
  const loaded = useCatalog((s) => s.loaded)
  const catalogError = useCatalog((s) => s.error)
  const have = useCatalog((s) => s.recipes.some((r) => r.task === 'text-to-video' || r.task === 'reference-to-video'))

  let body
  if (!loaded) body = <LoadingNote text="Reading the recipes and models…" error={catalogError} />
  else if (!have) body = <EmptyState icon={<Clapperboard size={28} />} title="No video recipe installed">The MiniMax H3 video recipes are not in the RulZ Render on the computer.</EmptyState>
  else if (!ready || !form) body = <LoadingNote text="Getting the form ready…" />
  else
    body = (
      <div className="mx-auto max-w-lg space-y-4 p-4">
        <p className="rounded-xl border border-border bg-panel-2 p-3 text-xs text-muted">Video needs an RTX 50 card and a lot of free RAM on the computer. A 5 second clip takes about four minutes. The clip has sound.</p>
        {catalogError && <p className="text-[13px] text-danger-text">{catalogError} The rest is shown; it is read again when the connection comes back.</p>}
        {note && <p className="text-[13px] text-warn-text">{note}</p>}
        <ModeSwitch />
        <StartFrameCard />
        <PromptCard />
        <LengthSizeCard />
        <Loras />
        <SeedCard />
        <AdvancedCard />
      </div>
    )
  return (
    <TabPage
      title="Video"
      bottom={
        form && ready ? (
          <StartBar
            checks={checks}
            gpu={form.gpu}
            blocker={blocker}
            busyText={uploading !== null ? `Sending the photo… ${runningPercent(uploading)}%` : null}
            submitting={submitting}
            onStart={() => void start()}
            icon={<Clapperboard size={17} />}
          />
        ) : undefined
      }
    >
      {body}
    </TabPage>
  )
}
