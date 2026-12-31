// Save now and Sample now beside Stop: a save or a round of samples of the run that trains, once, after its current
// step (rulztrainer/livereq.py). The trainer's status says which of them it takes now, and why not.
import { useState } from 'react'
import * as I from './icons'
import { ApiError, runPath, sendJson } from './api'
import { saladRun, worded } from './remoteModel'
import { toast } from './toast'
import type { RunStatusData } from './runTypes'

export type Ask = 'save' | 'sample'

const LABEL: Record<Ask, string> = { save: 'Save now', sample: 'Sample now' }
const HINT: Record<Ask, string> = {
  save: 'Save the LoRA after the current step; the run goes on',
  sample: 'Render the sample prompts after the current step; the run goes on'
}
/** Loading, past the last step, or a Trainer that does not know the two: its status says nothing about them. */
export const NOT_NOW = 'Only while the run is training its steps.'

/** Why this run cannot be asked for `what` now; '' when it can. */
export function askRefusal(status: Pick<RunStatusData, 'requests'> | null | undefined, what: Ask, fleet = false): string {
  return status?.requests?.[what] ?? (fleet ? `${NOT_NOW} The Trainer on the instance must be new enough to know this.` : NOT_NOW)
}

/** The request: this PC's run by its own route, a run on a vast.ai instance through the Fleet. */
export function sendAsk(id: string, what: Ask, fleet: boolean): Promise<{ message?: string } | null> {
  return fleet ? sendJson('POST', runPath(id, '/fleet/ask'), { what }) : sendJson('POST', runPath(id, `/${what}-now`))
}

export function AskButtons({ id, status, fleet, off, not = '', onAsked }: {
  id: string
  status: RunStatusData | null
  fleet: boolean
  /** A stop is under way: it saves by itself. */
  off: boolean
  /** Why nothing can be asked of it at all. */
  not?: string
  onAsked?: () => void
}) {
  const [sending, setSending] = useState<Ask | null>(null)
  const ask = async (what: Ask) => {
    setSending(what)
    try {
      const r = await sendAsk(id, what, fleet)
      toast(r?.message ?? `${LABEL[what]}: after the current step.`)
      onAsked?.()
    } catch (e) {
      toast(e instanceof ApiError ? e.message : 'The request failed', 'error')
    } finally {
      setSending(null)
    }
  }
  return (
    <>
      {(['save', 'sample'] as const).map((what) => {
        const why = not || worded(askRefusal(status, what, fleet), saladRun(id))
        const Icon = what === 'save' ? I.Save : I.Image
        return (
          <button key={what} type="button" className="rz-btn rz-btn--secondary" disabled={off || sending != null || why !== ''} title={why || HINT[what]} onClick={() => ask(what)}>
            <Icon className="rz-icon" aria-hidden />{LABEL[what]}
          </button>
        )
      })}
    </>
  )
}
