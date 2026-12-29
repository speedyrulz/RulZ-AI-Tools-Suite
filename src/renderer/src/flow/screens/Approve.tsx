// Screens 2 and 10: approve. Nothing runs before this: Approve and start makes the run folder, then sends the start. With a
// rented machine the user types a spending limit here, for this one workflow and all its machines: it is kept nowhere else in the window.
import { Fragment, useState } from 'react'
import { worstOf } from '@shared/flow/rentals'
import type { Facts, RunId } from '@shared/flow/window'
import { useData } from '../data'
import { go } from '../nav'
import { stepName } from '../model'
import { longestText } from '../rent'
import { buildWorkflow, gpusText, mostItCosts, readLimit, rentingSteps, usdUp, type Answers } from '../workflow'
import { Dialog } from '../ui/modal'
import { Field, StatusLine, UnitInput } from '../ui/parts'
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
  const here = jobs.filter((s) => s.where.place !== 'vast')
  const names = listed(here.map((s) => stepName(w, s)))
  const renting = rentingSteps(w)
  const ask = renting.length > 0
  const two = renting.length > 1
  const disks = [...new Set(renting.map((x) => `${x.ask.diskGb.toLocaleString('en-US')} GB`))].join(' or ')
  const pictures = Number(answers.most).toLocaleString('en-US')
  const most = mostItCosts(w)
  const [typed, setTyped] = useState('')
  const limit = ask ? readLimit(w, typed) : null
  const needsLimit = limit !== null && limit.reason !== null
  const reviews = w.steps.filter((s) => s.type === 'review').length

  const approve = async (): Promise<void> => {
    if (needsLimit) return
    setBusy(true)
    setError(null)
    try {
      let id = made
      if (!id) {
        const r = await flow.create({ workflow: w, ...(limit?.limit ? { limit: limit.limit } : {}) })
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
      desc={ask ? 'Nothing is rented or started before you approve.' : 'Nothing is started before you approve.'}
      onClose={onClose}
      foot={
        <>
          {needsLimit && <span className="fl-hint fl-grow" id="limit-why">{typed.trim() === '' ? limit.reason : 'Correct your spending limit.'}</span>}
          {made ? (
            <button type="button" className="rz-btn rz-btn--ghost" onClick={() => { onClose(); go({ page: 'run', id: made }) }}>Open the run</button>
          ) : (
            <button type="button" className="rz-btn rz-btn--ghost" onClick={onClose}>Cancel</button>
          )}
          <button type="button" className="rz-btn rz-btn--primary" data-autofocus={ask ? undefined : true} disabled={busy || needsLimit} aria-describedby={needsLimit ? 'limit-why' : undefined} onClick={() => void approve()}>
            {ask && !made ? <I.Check className="rz-icon" aria-hidden /> : <I.Play className="rz-icon" aria-hidden />}{made ? 'Start again' : 'Approve and start'}
          </button>
        </>
      }
    >
      {/* (it opens at the top, to be read first: the limit is below it) */}
      <dl className="fl-facts" tabIndex={ask ? -1 : undefined} data-autofocus={ask ? true : undefined}>
        <dt>On this PC</dt>
        <dd>{names}{card ? `, on GPU ${card.index} (${card.name})` : ''}</dd>
        {ask && (
          <>
            {renting.map(({ step, ask: r }) => (
              <Fragment key={step.id}>
                <dt>On vast.ai</dt>
                <dd>{step.kind === 'caption' ? 'Caption, on a machine of its own' : 'Train and test, on one machine'} with an {gpusText(r.gpus)}</dd>
                {r.model && <><dt>Model</dt><dd>{r.model.name}, which the machine downloads</dd></>}
                <dt>Highest price</dt>
                <dd>{usdUp(r.pricePerHour)} per hour</dd>
                <dt>Longest</dt>
                <dd>{longestText(r)}</dd>
                <dt>For data</dt>
                <dd>At most {usdUp(r.mostTraffic)}, for what is sent and fetched</dd>
                {two && <><dt>In all</dt><dd>At most {usdUp(worstOf(r))} for this machine while it runs</dd></>}
                <dt>Leaves this PC</dt>
                {step.kind === 'caption'
                  ? <dd>Smaller copies of up to {pictures} pictures, under numbers instead of their file names, and the prompt with the trigger word.</dd>
                  : <dd>Up to {pictures} pictures with their captions, the training config{answers.references.length > 0 ? ', your reference photos' : ''} and the test prompts. Model files too, when the config uses some that are only on this PC.</dd>}
              </Fragment>
            ))}
            <dt>At the end</dt>
            <dd>{two ? 'Each machine is deleted once every one of its files is on this PC.' : 'Deleted once every file is on this PC.'} If a file is missing, it is stopped instead, and its {disks} disk costs money each day until you decide. That is on top of your limit.</dd>
            <dt>Good to know</dt>
            <dd>In the first minutes only this PC can stop {two ? 'a' : 'the'} machine: keep it on until the run page says that the machine’s own timer runs.</dd>
          </>
        )}
        <dt>Looks</dt>
        <dd>{reviews === 0 ? 'None: it runs to the end by itself.' : `${reviews === 2 ? 'Twice' : 'Once'}: it waits for you to look at the ${answers.lookAfterCollect && answers.lookAfterCaption ? 'pictures and the captions' : answers.lookAfterCollect ? 'pictures' : 'captions'}.`}</dd>
        {!ask && <><dt>Cost</dt><dd>Nothing is rented, so there is no price and no limit.</dd></>}
        <dt>Saved in</dt>
        <dd className="fl-code">{facts.runsFolder}</dd>
      </dl>
      {most !== null && limit && (
        <>
          <div className="fl-most"><span>{two ? 'The most both machines can cost together while they run, disks included' : 'The most it can cost while it runs, disk included'}</span><b className="rz-tnum">{usdUp(most)}</b></div>
          <Field id="limit" label="Your spending limit" hint={made ? 'This is what you approved for this workflow.' : typed.trim() === '' ? 'You type this yourself. No machine is rented that could go past it.' : limit.reason === null ? 'No machine is rented that could go past it.' : undefined} error={typed.trim() !== '' ? limit.reason : null}>
            <UnitInput id="limit" value={typed} unit="$" hintId="limit-h" bad={typed.trim() !== '' && needsLimit} disabled={made !== null || busy} onChange={setTyped} />
          </Field>
        </>
      )}
      {error && <StatusLine tone="error">{error}</StatusLine>}
    </Dialog>
  )
}
