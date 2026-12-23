// Screen 2: approve. Nothing runs before this: Approve and start makes the run folder, then sends the start.
import { useState } from 'react'
import type { Facts, RunId } from '@shared/flow/window'
import { useData } from '../data'
import { go } from '../nav'
import { stepName } from '../model'
import { buildWorkflow, type Answers } from '../workflow'
import { Dialog } from '../ui/modal'
import { StatusLine } from '../ui/parts'
import * as I from '../ui/icons'

/** "Collect, prepare, caption, check, train and test" */
function listed(names: string[]): string {
  const low = names.map((n, i) => (i === 0 ? n : n.toLowerCase()))
  return low.length < 2 ? low.join('') : `${low.slice(0, -1).join(', ')} and ${low[low.length - 1]}`
}

export function Approve({ answers, facts, onClose }: { answers: Answers; facts: Facts; onClose: () => void }): React.JSX.Element {
  const { flow } = useData()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [made, setMade] = useState<RunId | null>(null)
  const w = buildWorkflow(answers)
  const jobs = w.steps.filter((s) => s.type === 'job')
  const card = facts.gpus.find((g) => g.uuid === answers.gpu)
  const names = listed(jobs.map((s) => stepName(w, s)))
  const reviews = w.steps.filter((s) => s.type === 'review').length

  const approve = async (): Promise<void> => {
    setBusy(true)
    setError(null)
    try {
      let id = made
      if (!id) {
        const r = await flow.create({ workflow: w })
        if ('error' in r) {
          setError(r.error)
          return
        }
        id = r.ok
        setMade(id)
      }
      const no = await flow.send(id, { request: 'start' })
      if (no) {
        setError(no)
        return
      }
      onClose()
      go({ page: 'run', id })
    } catch {
      setError('The launcher did not answer. Try again.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <Dialog
      id="approve"
      title={`Approve ${answers.name}`}
      desc="Nothing is started before you approve."
      onClose={onClose}
      foot={
        <>
          {made ? (
            <button type="button" className="rz-btn rz-btn--ghost" onClick={() => { onClose(); go({ page: 'run', id: made }) }}>Open the run</button>
          ) : (
            <button type="button" className="rz-btn rz-btn--ghost" onClick={onClose}>Cancel</button>
          )}
          <button type="button" className="rz-btn rz-btn--primary" data-autofocus disabled={busy} onClick={() => void approve()}>
            <I.Play className="rz-icon" aria-hidden />{made ? 'Start again' : 'Approve and start'}
          </button>
        </>
      }
    >
      <dl className="fl-facts">
        <dt>On this PC</dt>
        <dd>{names}{card ? `, on GPU ${card.index} (${card.name})` : ''}</dd>
        <dt>Looks</dt>
        <dd>{reviews === 0 ? 'None: it runs to the end by itself.' : `${reviews === 2 ? 'Twice' : 'Once'}: it waits for you to look at the ${answers.lookAfterCollect && answers.lookAfterCaption ? 'pictures and the captions' : answers.lookAfterCollect ? 'pictures' : 'captions'}.`}</dd>
        <dt>Cost</dt>
        <dd>Nothing is rented, so there is no price and no limit.</dd>
        <dt>Saved in</dt>
        <dd className="fl-code">{facts.runsFolder}</dd>
      </dl>
      {error && <StatusLine tone="error">{error}</StatusLine>}
    </Dialog>
  )
}
