import { QUANT_NAME_MAX, QUICK_FORMAT_LABEL, QUICK_FORMAT_TEXT, validQuantName } from '../../lib/quant'
import { useQuant } from '../../stores/quant'
import { Card, DebouncedInput, Field, Segmented } from '../ui'
import { QUICK_QUANT_FORMATS, type QuickQuantFormat } from '@shared/quant'

/** Format choice and output name of a quick quantize. */
export function QuickCard() {
  const format = useQuant((s) => s.format)
  const outputName = useQuant((s) => s.outputName)
  const setFormat = useQuant((s) => s.setFormat)
  const setOutputName = useQuant((s) => s.setOutputName)
  const bad = outputName !== '' && !validQuantName(outputName)

  return (
    <Card title="Quick quantize" description="Every layer that can be quantized goes to one format. The rest stays as stored.">
      <div className="space-y-5">
        <Field label="Format" hint={QUICK_FORMAT_TEXT[format]}>
          <Segmented
            label="Format"
            value={format}
            onChange={(f: QuickQuantFormat) => setFormat(f)}
            options={QUICK_QUANT_FORMATS.map((f) => ({ value: f, label: QUICK_FORMAT_LABEL[f] }))}
          />
        </Field>
        <div className="max-w-md">
          <Field
            label="Output name"
            hint={
              bad ? (
                <span className="text-danger-text">Use letters, digits, spaces and - _ . only, at most {QUANT_NAME_MAX} characters.</span>
              ) : outputName.trim() === '' ? (
                'Type a name for the new file, or pick a source to get one filled in.'
              ) : (
                <>
                  Saved as models/diffusion_models/quantized/{outputName.trim()}.safetensors. An existing file is never overwritten.
                </>
              )
            }
          >
            <DebouncedInput aria-label="Output name" value={outputName} delay={250} onCommit={setOutputName} />
          </Field>
        </div>
      </div>
    </Card>
  )
}
