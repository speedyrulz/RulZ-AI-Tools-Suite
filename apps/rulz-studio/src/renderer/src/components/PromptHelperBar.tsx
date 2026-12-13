import { PROMPT_VARIATIONS_MAX, PROMPT_VARIATIONS_MIN, type PromptHelperAction } from '@shared/types'
import { Layers, PenLine, Sparkles, Undo2, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import { usePromptHelperBusy } from '../stores/promptHelper'
import { clampVariations } from '../lib/promptHelper'
import { Button, Checkbox, NumberInput, Spinner } from './ui'

/** The prompt helper's buttons for a prompt box: Expand, Rewrite for this model, Variations (LLM Suite, main process).
 *  All three are secondary buttons; the page keeps its one red button. */
export function PromptHelperBar({
  prompt,
  setPrompt,
  style,
  kind,
  defaultCount,
  onGenerate
}: {
  prompt: string
  setPrompt: (text: string) => void
  /** The recipe's promptStyle. */
  style?: string
  kind: 'image' | 'video'
  /** The batch size, to start the variations number at. */
  defaultCount: number
  /** Queues one job per prompt; true when it worked. */
  onGenerate: (prompts: string[]) => Promise<boolean>
}) {
  // Busy state, the request id and the Variations answer live in the store, so the bar can be mounted again (Queue page
  // and back) and still shows Cancel and the result.
  // Everything of this box is kept per kind (image or video), so the other page's request, answer or Undo never shows
  // here. One request runs at a time: while the other box's runs, the buttons here are disabled.
  const running = usePromptHelperBusy((s) => s.action)
  const owner = usePromptHelperBusy((s) => s.owner)
  const error = usePromptHelperBusy((s) => s.error[kind])
  const list = usePromptHelperBusy((s) => s.variations[kind])
  const undo = usePromptHelperBusy((s) => s.undo[kind])
  const busy = owner === kind ? running : null
  const otherBusy = running !== null && owner !== kind
  const [count, setCount] = useState(() => clampVariations(defaultCount))
  const [queuing, setQueuing] = useState(false)
  useEffect(() => {
    usePromptHelperBusy.getState().setLatestPrompt(kind, prompt)
  }, [kind, prompt])

  const empty = !prompt.trim()
  const run = (action: PromptHelperAction): Promise<void> => {
    if (running !== null || empty) return Promise.resolve()
    usePromptHelperBusy.getState().setLatestPrompt(kind, prompt)
    return usePromptHelperBusy.getState().run({
      action,
      prompt,
      kind,
      ...(style ? { style } : {}),
      count,
      // the page's own prompt store: it lands even when this bar was unmounted meanwhile (the store keeps the Undo)
      onPrompt: (_before, after) => setPrompt(after)
    })
  }
  const cancel = (): void => usePromptHelperBusy.getState().cancel()
  const setList = (next: typeof list): void => usePromptHelperBusy.getState().setVariations(kind, next)
  const setUndo = (next: typeof undo): void => usePromptHelperBusy.getState().setUndo(kind, next)
  const picked = list?.filter((v) => v.on) ?? []
  const generate = async (): Promise<void> => {
    if (queuing || picked.length === 0) return
    setQueuing(true)
    try {
      if (await onGenerate(picked.map((v) => v.text))) setList(null)
    } finally {
      setQueuing(false)
    }
  }
  // Undo is offered until the text is edited again.
  const canUndo = undo !== null && prompt === undo.after

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <Button size="sm" disabled={running !== null || empty} onClick={() => void run('expand')} title="Add detail to the prompt with LLM Suite">
          {busy === 'expand' ? <Spinner size={14} /> : <Sparkles size={14} />}
          Expand
        </Button>
        <Button size="sm" disabled={running !== null || empty} onClick={() => void run('rewrite')} title="Write the prompt the way this model likes it">
          {busy === 'rewrite' ? <Spinner size={14} /> : <PenLine size={14} />}
          Rewrite for this model
        </Button>
        <Button size="sm" disabled={running !== null || empty} onClick={() => void run('variations')} title="Ask LLM Suite for different wordings">
          {busy === 'variations' ? <Spinner size={14} /> : <Layers size={14} />}
          Variations
        </Button>
        <NumberInput
          ariaLabel="Number of variations"
          className="w-16"
          value={count}
          min={PROMPT_VARIATIONS_MIN}
          max={PROMPT_VARIATIONS_MAX}
          step={1}
          disabled={running !== null}
          onCommit={(n) => setCount(clampVariations(n))}
        />
        {busy !== null && (
          <Button size="sm" variant="ghost" onClick={cancel}>
            <X size={14} />
            Cancel
          </Button>
        )}
        {canUndo && busy === null && (
          <Button
            size="sm"
            variant="ghost"
            onClick={() => {
              setPrompt(undo!.before)
              setUndo(null)
            }}
          >
            <Undo2 size={14} />
            Undo
          </Button>
        )}
      </div>
      {busy !== null && (
        <p role="status" className="text-xs text-muted">
          Asking LLM Suite. This can take a minute.
        </p>
      )}
      {otherBusy && (
        <p role="status" className="text-xs text-muted">
          LLM Suite is working on the {owner === 'video' ? 'video' : 'image'} prompt. Wait for it or cancel it there.
        </p>
      )}
      {error && (
        <p role="alert" className="text-xs text-danger-text">
          {error}
        </p>
      )}
      {list && (
        <div className="space-y-2 rounded-lg border border-border bg-panel-2 p-3" aria-label="Prompt variations">
          <p className="text-[13px] font-medium">Pick the prompts to make</p>
          <ul className="space-y-2">
            {list.map((v, i) => (
              <li key={i}>
                <Checkbox checked={v.on} onChange={(on) => setList(list.map((x, j) => (j === i ? { ...x, on } : x)))}>
                  <span className="text-[13px] leading-5">{v.text}</span>
                </Checkbox>
              </li>
            ))}
          </ul>
          <div className="flex items-center gap-2">
            <Button size="sm" disabled={picked.length === 0 || queuing} onClick={() => void generate()}>
              {queuing && <Spinner size={14} />}
              Generate variations
            </Button>
            <Button size="sm" variant="ghost" onClick={() => setList(null)}>
              Close the list
            </Button>
            <span className="text-xs text-faint">
              {picked.length} of {list.length} ticked
            </span>
          </div>
        </div>
      )}
    </div>
  )
}
