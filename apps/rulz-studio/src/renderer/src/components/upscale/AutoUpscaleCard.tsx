import { useClipUpscale } from '../../stores/clipUpscale'
import { Card, Switch } from '../ui'
import { HowFields, UpscalerReason, sizeHintFor, useUpscalerCheck } from './ClipUpscale'

/** The Video page's switch: every clip this page makes from now on is upscaled by itself. */
export function AutoUpscaleCard() {
  const settings = useClipUpscale((s) => s.settings)
  const upscaler = useClipUpscale((s) => s.upscaler)
  const save = useClipUpscale((s) => s.saveSettings)
  useUpscalerCheck()
  const on = settings?.auto ?? false
  return (
    <Card
      title="Upscale new clips"
      description="RulZ Video Upscaler makes every new clip of this page larger and sharper, as a clip of its own. Clips from the Workflows page are left out. Each can take minutes to hours on this PC's graphics card, and jobs for this PC wait meanwhile."
      actions={
        // It can always be switched off, also when the upscaler is gone.
        <Switch label="Upscale new clips" checked={on} disabled={!settings || (!on && !upscaler?.ok)} onCheckedChange={(auto) => void save({ auto })} />
      }
    >
      <div className="space-y-4">
        <UpscalerReason />
        {settings && on && <HowFields how={settings} onChange={({ size, speed }) => void save({ size, speed })} sizeHint={sizeHintFor(settings.size)} />}
      </div>
    </Card>
  )
}
