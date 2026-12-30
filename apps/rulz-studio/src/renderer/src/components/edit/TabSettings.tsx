import { EDIT_MAX_MP } from '@shared/types'
import { AlertTriangle, FolderOpen } from 'lucide-react'
import {
  DENOISE_FALLBACK,
  MASK_BLEND,
  MASK_GROW,
  UPSCALE_FACTORS,
  renderSize,
  secondPassChoices,
  sizeLimits,
  upscaleSize
} from '../../lib/edit'
import { useCatalog } from '../../stores/catalog'
import { useEdit } from '../../stores/edit'
import { Button, Card, Chip, Field, Switch } from '../ui'
import { useEditRecipe } from './EditPanels'
import { useMaskQuestion } from './MaskQuestion'

function SliderField({
  label,
  value,
  min,
  max,
  step,
  onChange,
  hint,
  format
}: {
  label: string
  value: number
  min: number
  max: number
  step: number
  onChange: (v: number) => void
  hint?: string
  format?: (v: number) => string
}) {
  return (
    <Field label={label} hint={hint}>
      <div className="flex items-center gap-3">
        <input
          type="range"
          aria-label={label}
          className="min-w-0 flex-1"
          min={min}
          max={max}
          step={step}
          value={value}
          onChange={(e) => onChange(Number(e.target.value))}
        />
        <span className="w-14 text-right text-[13px] tabular-nums">{format ? format(value) : value}</span>
      </div>
    </Field>
  )
}

/** The picture being edited: where it comes from, its size, and the button to open another. */
export function SourceCard() {
  const source = useEdit((s) => s.source)
  const note = useEdit((s) => s.sourceNote)
  const openFile = useEdit((s) => s.openFile)
  const mask = useMaskQuestion()
  return (
    <Card title="Picture">
      <div className="space-y-3">
        {source ? (
          <p className="text-[13px] text-muted">
            <span className="tabular-nums text-text">
              {source.width} x {source.height}
            </span>{' '}
            {source.itemId ? 'from the Gallery' : 'from a file'}
          </p>
        ) : (
          <p className="text-[13px] text-muted">No picture yet. Open one here, or press Edit on a picture in the Gallery.</p>
        )}
        {note && (
          <p className="flex items-start gap-1.5 text-xs text-warn-text">
            <AlertTriangle size={14} className="mt-px shrink-0" />
            {note}
          </p>
        )}
        <Button size="sm" onClick={() => void openFile(mask.confirm)}>
          <FolderOpen size={14} />
          Open a picture...
        </Button>
        {mask.question}
      </div>
    </Card>
  )
}

/** The settings that belong to the current tab: denoise, the mask edges, the upscale size. */
export function TabSettings() {
  const cur = useEditRecipe()
  const tab = useEdit((s) => s.tab)
  const source = useEdit((s) => s.source)
  const values = useEdit((s) => s.values)
  const setValue = useEdit((s) => s.setValue)
  const factor = useEdit((s) => s.upscaleFactor)
  const setFactor = useEdit((s) => s.setUpscaleFactor)
  const secondPass = useEdit((s) => s.secondPass)
  const setSecondPass = useEdit((s) => s.setSecondPass)
  const recipes = useCatalog((s) => s.recipes)
  if (!cur) return null
  const denoiseParam = cur.params.find((p) => p.key === 'denoise')
  const denoise = (
    <SliderField
      label="Denoise"
      value={Number(values.denoise ?? denoiseParam?.default ?? 0.7)}
      min={Math.max(denoiseParam?.min ?? 0, DENOISE_FALLBACK.min)}
      max={Math.min(denoiseParam?.max ?? DENOISE_FALLBACK.max, DENOISE_FALLBACK.max)}
      step={denoiseParam?.step ?? DENOISE_FALLBACK.step}
      hint="Low keeps more of the picture, high redraws more."
      onChange={(v) => setValue('denoise', v)}
      format={(v) => v.toFixed(2)}
    />
  )
  // Shown only for a recipe that takes a size (the Qwen edit recipe follows the picture itself).
  const size = source && cur.params.some((p) => p.key === 'width') ? renderSize(tab, source, factor, secondPass, cur.recipe) : null

  if (tab === 'image-to-image') {
    return (
      <Card title="Image to image">
        <div className="space-y-4">
          {denoiseParam && denoise}
          {size?.error && <p className="text-xs text-danger-text">{size.error}</p>}
          {size && !size.error && (
            <p className="text-xs text-faint">
              Renders at <span className="tabular-nums text-body">{size.width} x {size.height}</span>, the picture&apos;s size, at most {EDIT_MAX_MP} megapixels.
            </p>
          )}
        </div>
      </Card>
    )
  }

  if (tab === 'inpaint') {
    return (
      <Card title="Inpaint">
        <div className="space-y-4">
          <SliderField
            label="Grow the mask"
            value={Number(values.maskGrow ?? MASK_GROW.default)}
            min={MASK_GROW.min}
            max={MASK_GROW.max}
            step={1}
            hint="Pixels the painted area is made bigger by."
            onChange={(v) => setValue('maskGrow', v)}
            format={(v) => `${v} px`}
          />
          <SliderField
            label="Soft edge"
            value={Number(values.maskBlend ?? MASK_BLEND.default)}
            min={MASK_BLEND.min}
            max={MASK_BLEND.max}
            step={1}
            hint="Pixels over which the new part fades into the old."
            onChange={(v) => setValue('maskBlend', v)}
            format={(v) => `${v} px`}
          />
          {denoiseParam && denoise}
        </div>
      </Card>
    )
  }

  if (tab === 'upscale') {
    const choices = secondPassChoices(recipes)
    const result = source ? upscaleSize(source.width, source.height, factor, secondPass, sizeLimits(cur.recipe)) : null
    return (
      <Card title="Upscale">
        <div className="space-y-4">
          <Field label="Make it">
            <div role="radiogroup" aria-label="Upscale factor" className="flex flex-wrap gap-2">
              {UPSCALE_FACTORS.map((f) => (
                <Chip key={f} active={f === factor} onClick={() => setFactor(f)}>
                  {f}x
                </Chip>
              ))}
            </div>
          </Field>
          {result?.error && <p className="text-xs text-danger-text">{result.error}</p>}
          {result && !result.error && (
            <p className="text-xs text-faint">
              Result <span className="tabular-nums text-body">{result.width} x {result.height}</span>
            </p>
          )}
          {result?.message && (
            <p className="flex items-start gap-1.5 text-xs text-warn-text">
              <AlertTriangle size={14} className="mt-px shrink-0" />
              {result.message}
            </p>
          )}
          <label className="flex items-center justify-between gap-3 text-[13px]">
            <span>Second pass with the picture&apos;s model</span>
            <Switch
              label="Second pass with the picture's model"
              checked={secondPass}
              disabled={!(choices.on && choices.off)}
              onCheckedChange={setSecondPass}
            />
          </label>
          {secondPass && denoiseParam && denoise}
          {!secondPass && <p className="text-xs text-faint">Only the upscale model scales the picture; nothing is redrawn.</p>}
        </div>
      </Card>
    )
  }

  return (
    <Card title="Edit with a prompt">
      <div className="space-y-3">
        <p className="text-xs text-muted">The picture is given to the model as the reference, and the instruction says what to change.</p>
        {size?.error && <p className="text-xs text-danger-text">{size.error}</p>}
        {size && !size.error && (
          <p className="text-xs text-faint">
            Renders at <span className="tabular-nums text-body">{size.width} x {size.height}</span>, the picture&apos;s size, at most {EDIT_MAX_MP} megapixels.
          </p>
        )}
      </div>
    </Card>
  )
}
