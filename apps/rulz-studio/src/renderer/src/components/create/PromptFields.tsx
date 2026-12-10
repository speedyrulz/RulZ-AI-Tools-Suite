import { promptTriggers } from '../../lib/create'
import { useCreate } from '../../stores/create'
import { Card, Field, Textarea } from '../ui'
import { useRecipe } from './useRecipe'

export function PromptFields() {
  const cur = useRecipe()
  const values = useCreate((s) => s.values)
  const loras = useCreate((s) => s.loras)
  const setValue = useCreate((s) => s.setValue)
  const prompt = String(values.prompt ?? '')
  const words = promptTriggers(loras, prompt)
  const hasNegative = cur?.params.some((p) => p.key === 'negative')
  return (
    <Card title="Prompt">
      <div className="space-y-4">
        <Field
          label="Prompt"
          hint={
            words.length > 0 ? (
              <span>
                Put in front: <span className="text-body">{words.join(', ')}</span>
              </span>
            ) : (
              'Trigger words of the LoRAs you switch on are put in front.'
            )
          }
        >
          <Textarea
            aria-label="Prompt"
            rows={5}
            placeholder="Describe the picture"
            value={prompt}
            onChange={(e) => setValue('prompt', e.target.value)}
          />
        </Field>
        {hasNegative && (
          <Field label="Negative prompt">
            <Textarea
              aria-label="Negative prompt"
              rows={2}
              placeholder="What to leave out"
              value={String(values.negative ?? '')}
              onChange={(e) => setValue('negative', e.target.value)}
            />
          </Field>
        )}
      </div>
    </Card>
  )
}
