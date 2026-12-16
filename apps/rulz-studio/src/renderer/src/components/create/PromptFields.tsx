import { X } from 'lucide-react'
import { joinPrompt } from '@shared/looks'
import { promptTriggers } from '../../lib/create'
import { useCreate } from '../../stores/create'
import { usePromptHelperBusy } from '../../stores/promptHelper'
import { PromptHelperBar } from '../PromptHelperBar'
import { Card, Field, IconButton, Textarea } from '../ui'
import { useRecipe } from './useRecipe'
import { WildcardFields } from './WildcardFields'

/** "Before your prompt: ..." with a button that takes it off the page. */
function AroundText({ label, text, clearLabel, onClear }: { label: string; text: string; clearLabel: string; onClear: () => void }) {
  return (
    <div className="flex items-start gap-1 text-xs text-muted">
      <p className="min-w-0 flex-1 py-0.5 break-words">
        {label}: <span className="text-body">{text}</span>
      </p>
      <IconButton label={clearLabel} className="size-6" onClick={onClear}>
        <X size={14} />
      </IconButton>
    </div>
  )
}

export function PromptFields() {
  const cur = useRecipe()
  const values = useCreate((s) => s.values)
  const loras = useCreate((s) => s.loras)
  const setValue = useCreate((s) => s.setValue)
  const helperBusy = usePromptHelperBusy((s) => s.busy)
  const count = useCreate((s) => s.count)
  const before = useCreate((s) => s.before)
  const after = useCreate((s) => s.after)
  const setBefore = useCreate((s) => s.setBefore)
  const setAfter = useCreate((s) => s.setAfter)
  const generateVariations = useCreate((s) => s.generateVariations)
  const prompt = String(values.prompt ?? '')
  // the trigger words are worked out on the prompt that is really sent: the text of a look is part of it
  const words = promptTriggers(loras, joinPrompt(before, prompt, after))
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
            readOnly={helperBusy}
            onChange={(e) => setValue('prompt', e.target.value)}
          />
        </Field>
        {before.trim() !== '' && (
          <AroundText label="Before your prompt" text={before} clearLabel="Clear the text before the prompt" onClear={() => setBefore('')} />
        )}
        {after.trim() !== '' && (
          <AroundText label="After your prompt" text={after} clearLabel="Clear the text after the prompt" onClear={() => setAfter('')} />
        )}
        <WildcardFields />
        <PromptHelperBar
          prompt={prompt}
          setPrompt={(t) => setValue('prompt', t)}
          style={cur?.recipe.promptStyle}
          kind="image"
          defaultCount={count}
          onGenerate={generateVariations}
        />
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
