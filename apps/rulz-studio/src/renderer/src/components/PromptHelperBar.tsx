import { PROMPT_VARIATIONS_MAX, PROMPT_VARIATIONS_MIN, type PromptHelperAction } from '@shared/types'
import { Layers, PenLine, Sparkles, Undo2, X } from 'lucide-react'
import { useRef, useState } from 'react'
import { api } from '../lib/api'
import { usePromptHelperBusy } from '../stores/promptHelper'
import { clampVariations, helperErrorText, isCancelled, newRequestId } from '../lib/promptHelper'
import { Button, Checkbox, NumberInput, Spinner } from './ui'

interface Variation {
  text: string
  on: boolean
}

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
  const [busy, setBusy] = useState<PromptHelperAction | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [undo, setUndo] = useState<{ before: string; after: string } | null>(null)
  const [count, setCount] = useState(() => clampVariations(defaultCount))
  const [list, setList] = useState<Variation[] | null>(null)
  const [queuing, setQueuing] = useState(false)
  const current = useRef<string | null>(null)
  const latest = useRef(prompt)
  latest.current = prompt

  const empty = !prompt.trim()
  const run = async (action: PromptHelperAction): Promise<void> => {
    if (busy || empty) return
    const id = newRequestId()
    current.current = id
    setBusy(action)
    usePromptHelperBusy.getState().setBusy(true) // the prompt box is read-only until the answer is in
    setError(null)
    try {
      const res = await api().promptHelper.run({
        id,
        action,
        prompt,
        kind,
        ...(style ? { style } : {}),
        ...(action === 'variations' ? { count } : {})
      })
      if (action === 'variations') {
        setList(res.prompts.map((text) => ({ text, on: true })))
      } else if (res.prompts[0]) {
        // The box is read-only meanwhile, but the prompt can still change from outside (Use these settings): then the
        // answer belongs to a prompt that is gone, and is dropped.
        if (latest.current !== prompt) setError('The prompt changed while LLM Suite worked, so its answer was not used.')
        else {
          setUndo({ before: prompt, after: res.prompts[0] })
          setPrompt(res.prompts[0])
        }
      }
    } catch (e) {
      if (!isCancelled(e)) setError(helperErrorText(e))
    } finally {
      current.current = null
      usePromptHelperBusy.getState().setBusy(false)
      setBusy(null)
    }
  }
  const cancel = (): void => {
    if (current.current) void api().promptHelper.cancel(current.current)
  }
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
        <Button size="sm" disabled={busy !== null || empty} onClick={() => void run('expand')} title="Add detail to the prompt with LLM Suite">
          {busy === 'expand' ? <Spinner size={14} /> : <Sparkles size={14} />}
          Expand
        </Button>
        <Button size="sm" disabled={busy !== null || empty} onClick={() => void run('rewrite')} title="Write the prompt the way this model likes it">
          {busy === 'rewrite' ? <Spinner size={14} /> : <PenLine size={14} />}
          Rewrite for this model
        </Button>
        <Button size="sm" disabled={busy !== null || empty} onClick={() => void run('variations')} title="Ask LLM Suite for different wordings">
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
          disabled={busy !== null}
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
