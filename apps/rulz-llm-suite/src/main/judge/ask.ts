// One request to a judge model, for the compare/benchmark judge (judge/service.ts) and the dataset judge (dataset/service.ts).
import { DEFAULT_SAMPLING } from '@shared/defaults'
import type { StreamEvent, WireMessage } from '@shared/types'
import type { WritingChat } from '../writing/runs'

/** The most a judge may write (thinking included) for one verdict. */
export const JUDGE_MAX_TOKENS = 4096

export interface JudgeAsk {
  requestId: string
  modelId: string
  instanceId: string
  messages: WireMessage[]
  resumeKey: string
  /** Default 0. */
  temperature?: number
}

/** The answer's text, or null when it was stopped. Throws on an error. `holder.abort` stops the request while it runs. */
export function askJudge(chat: WritingChat, req: JudgeAsk, holder: { abort: (() => void) | null }): Promise<string | null> {
  const { requestId, modelId, instanceId, messages, resumeKey, temperature = 0 } = req
  let text = ''
  return new Promise<string | null>((resolve, reject) => {
    let settled = false
    const finish = (fn: () => void): void => {
      if (settled) return
      settled = true
      off()
      holder.abort = null
      fn()
    }
    const off = chat.subscribe(requestId, (e: StreamEvent) => {
      if (e.type === 'delta' && e.content) text += e.content
      else if (e.type === 'error') finish(() => reject(new Error(e.error)))
      else if (e.type === 'done') finish(() => resolve(e.stats.stopReason === 'stopped' ? null : text))
    })
    holder.abort = () => chat.abort(requestId)
    chat
      .start({
        requestId,
        modelId,
        instanceId,
        messages,
        sampling: { ...DEFAULT_SAMPLING, temperature, maxTokens: JUDGE_MAX_TOKENS, seed: 1 },
        adapters: null,
        overflow: 'truncateMiddle',
        resumeKey
      })
      .catch((err) => finish(() => reject(err as Error)))
  })
}
