// Screens 13 to 16: what the user decides about a rented machine that is left. One panel for each machine, and a box before
// anything that cannot be undone. The answers go through `answerRental`, which sends each question once.
import { useState } from 'react'
import type { RentalQuestion, RunView } from '@shared/flow/window'
import { useData } from '../data'
import { askedOf, boxFor, costPerDay, deleteWords, lineHasCost, machineHeading, machineName, missingList, perHourText, rentedNow, saveWords, trainerMachine, whenText, type Asked, type Box } from '../rent'
import { Badge, PanelCard, StatusLine, TintTile } from '../ui/parts'
import { Dialog } from '../ui/modal'
import { badgeIcon } from '../badges'
import * as I from '../ui/icons'

/** Opened as every web address of this window: in the user's browser. */
export const VAST_INSTANCES = 'https://cloud.vast.ai/instances/'

function Files({ q }: { q: RentalQuestion }): React.JSX.Element | null {
  const { names, more } = missingList(q)
  if (!names.length) return null
  return (
    <ul className="fl-files" tabIndex={0} aria-label="Files that are only on the machine">
      {names.map((n) => <li key={n}>{n}</li>)}
      {more && <li>{more}</li>}
    </ul>
  )
}

function NotThere({ a, busy, answer, onClose }: { a: Asked; busy: boolean; answer: (q: RentalQuestion) => void; onClose: () => void }): React.JSX.Element {
  const r = a.machine
  return (
    <Dialog
      id="not-there"
      title="Is it not on vast.ai?"
      desc={`One ${r.gpu} at ${perHourText(r.pricePerHour)}${r.startedAt === null ? '' : `, asked for at ${whenText(r.startedAt, Date.now())}`}.`}
      onClose={onClose}
      foot={
        <>
          <button type="button" className="rz-btn rz-btn--ghost" data-autofocus onClick={onClose}>Go back</button>
          <button type="button" className="rz-btn rz-btn--danger" disabled={busy} onClick={() => answer(a.dismiss!)}>It is not there</button>
        </>
      }
    >
      <p className="fl-p">Say this only after you looked at your instances on vast.ai. The label is <span className="fl-code">{r.label}</span>.</p>
      <StatusLine tone="warn">If the machine is there after all, nothing here will end it, and it costs money until you delete it on vast.ai.</StatusLine>
      <p className="fl-p fl-p--muted">The app looks at the list once more first. If it finds the machine, it keeps it and tells you.</p>
    </Dialog>
  )
}

/** Screen 15. (Exported for the tests.) */
export function SaveFiles({ view, a, busy, answer, onClose }: { view: RunView; a: Asked; busy: boolean; answer: (q: RentalQuestion) => void; onClose: () => void }): React.JSX.Element {
  const { flow, fail } = useData()
  const words = saveWords(a, view.money!)
  const step = a.machine.step ?? view.workflow.steps.find((s) => s.type === 'job' && s.kind === 'train')?.id ?? 'train'
  // (only the Trainer has a page that starts its machines)
  const trainer = trainerMachine(view.workflow, a.machine)
  return (
    <Dialog
      id="save-files"
      title={words.title}
      desc={`${machineName(a.machine)}. Only you can start it.`}
      onClose={onClose}
      foot={
        <>
          <button type="button" className="rz-btn rz-btn--ghost" onClick={onClose}>Cancel</button>
          {trainer
            ? <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={() => void flow.openInApp(view.id, step).then((no) => no && fail(no))}><I.ExternalLink className="rz-icon" aria-hidden />Open RulZ AI Trainer</button>
            : <a className="rz-btn rz-btn--secondary" data-autofocus href={VAST_INSTANCES} target="_blank" rel="noreferrer"><I.ExternalLink className="rz-icon" aria-hidden />Open vast.ai</a>}
          <button type="button" className="rz-btn rz-btn--primary" disabled={busy} onClick={() => answer(a.end!)}><I.Download className="rz-icon" aria-hidden />Fetch the files</button>
        </>
      }
    >
      <dl className="fl-facts">
        <dt>1. Start it</dt>
        <dd>{trainer ? 'In RulZ AI Trainer, on the Rent GPUs tab' : 'On vast.ai’s own Instances page'}</dd>
        <dt>2. Fetch</dt>
        <dd>Back here, once it runs. It is deleted when every file is on this PC, else it stops.</dd>
        <dt>It runs</dt>
        <dd>{words.runs}</dd>
        <dt>It costs</dt>
        <dd>{words.costs}</dd>
        <dt>It cannot</dt>
        <dd>{trainer ? 'Start a training or a test any more' : 'Write captions any more'}</dd>
      </dl>
      <StatusLine tone="warn">{words.warn}</StatusLine>
      <p className="fl-p fl-p--muted">Someone else may be using its GPU now. Then vast.ai cannot start it, and you can try again later.</p>
    </Dialog>
  )
}

function DeleteAnyway({ a, busy, answer, onClose }: { a: Asked; busy: boolean; answer: (q: RentalQuestion) => void; onClose: () => void }): React.JSX.Element {
  const words = deleteWords(a)
  return (
    <Dialog
      id="delete-anyway"
      title={words.title}
      desc={words.desc}
      onClose={onClose}
      foot={
        <>
          <button type="button" className="rz-btn rz-btn--ghost" data-autofocus onClick={onClose}>Keep the machine</button>
          <button type="button" className="rz-btn rz-btn--danger" disabled={busy} onClick={() => answer(a.deleteAnyway!)}><I.Trash2 className="rz-icon" aria-hidden />Delete it and the files</button>
        </>
      }
    >
      <p className="fl-p">{words.lead}</p>
      <Files q={a.deleteAnyway!} />
      <StatusLine tone="warn">What is only on the machine cannot be brought back. What is on this PC stays.</StatusLine>
    </Dialog>
  )
}

function Machine({ view, a, primary, cost, resume }: { view: RunView; a: Asked; primary: boolean; cost: boolean; resume: boolean }): React.JSX.Element {
  const { answerRental, answered } = useData()
  const [box, setBox] = useState<Box | null>(null)
  const busy = answered(view)
  const r = a.machine
  const close = (): void => setBox(null)
  const answer = (q: RentalQuestion): void => void answerRental(view, q).then((taken) => taken && close())
  // What a button of the panel does: only a box sends an answer that needs one.
  const press = (q: RentalQuestion): void => {
    const ask = boxFor(q, r)
    if (ask) setBox(ask)
    else answer(q)
  }
  const main = `rz-btn ${primary ? 'rz-btn--primary' : 'rz-btn--secondary'}`
  const sent = busy && <p className="fl-hint" role="status">Asked. It shows here once it is worked on.</p>

  if (a.dismiss) {
    return (
      <PanelCard>
        <div className="fl-machine__top">
          <TintTile><I.Server className="rz-icon" aria-hidden /></TintTile>
          <div className="fl-grow">
            <span className="rz-panelcard__step">What to do</span>
            <h2 className="rz-panelcard__h">Look at your instances on vast.ai</h2>
          </div>
        </div>
        <dl className="fl-facts">
          <dt>Look for</dt>
          <dd><span className="fl-code">{r.label}</span>, the label this workflow gave it</dd>
          <dt>It is there</dt>
          <dd>Press <b>Look once more</b>. It is found by its label and ended.</dd>
          <dt>It is not there</dt>
          <dd>Press <b>It is not there</b>. The app looks once more, then forgets it.</dd>
          {cost && <><dt>Cost</dt><dd>{costPerDay(r)}</dd></>}
        </dl>
        <div className="fl-row">
          <a className="rz-btn rz-btn--secondary" href={VAST_INSTANCES} target="_blank" rel="noreferrer"><I.ExternalLink className="rz-icon" aria-hidden />Open vast.ai</a>
          {a.end && <button type="button" className={main} disabled={busy} onClick={() => press(a.end!)}><I.RefreshCw className="rz-icon" aria-hidden />Look once more</button>}
          <button type="button" className="rz-btn rz-btn--ghost" aria-haspopup="dialog" disabled={busy} onClick={() => press(a.dismiss!)}>It is not there</button>
        </div>
        {sent}
        {box === 'dismiss' && <NotThere a={a} busy={busy} answer={answer} onClose={close} />}
      </PanelCard>
    )
  }

  const stopped = r.state === 'stopped'
  return (
    <PanelCard>
      <div className="fl-machine__top">
        <TintTile><I.Server className="rz-icon" aria-hidden /></TintTile>
        <div className="fl-grow">
          <span className="rz-panelcard__step">{machineName(r)}</span>
          <h2 className="rz-panelcard__h">{machineHeading(a)}</h2>
        </div>
        <Badge tone={stopped ? 'neutral' : 'warn'} icon={badgeIcon(stopped ? 'stop' : 'warn')}>{stopped ? 'Stopped' : 'Not ended'}</Badge>
      </div>
      <Files q={(a.deleteAnyway ?? a.end)!} />
      <dl className="fl-facts">
        {a.end && (stopped ? <><dt>Save the files</dt><dd>You start the machine, then they are fetched and it is deleted.</dd></> : <><dt>End it</dt><dd>Its files are fetched, then it is ended as you approved.</dd></>)}
        {a.deleteAnyway && <><dt>Delete anyway</dt><dd>What is only on it is lost, and it costs nothing any more.</dd></>}
        {resume && stopped && <><dt>Resume</dt><dd>Goes on with the workflow, on another rented machine when it needs one. This one stays until you delete it.</dd></>}
        {cost && <><dt>Cost</dt><dd>{costPerDay(r)}</dd></>}
      </dl>
      <div className="fl-row">
        {a.end && (stopped
          ? <button type="button" className={main} aria-haspopup="dialog" disabled={busy} onClick={() => press(a.end!)}><I.Download className="rz-icon" aria-hidden />Save the files</button>
          : <button type="button" className={main} disabled={busy} onClick={() => press(a.end!)}><I.Stop className="rz-icon" aria-hidden />End it</button>)}
        {a.deleteAnyway && <button type="button" className="rz-btn rz-btn--danger" aria-haspopup="dialog" disabled={busy} onClick={() => press(a.deleteAnyway!)}><I.Trash2 className="rz-icon" aria-hidden />Delete anyway</button>}
      </div>
      {sent}
      {box === 'save' && a.end && <SaveFiles view={view} a={a} busy={busy} answer={answer} onClose={close} />}
      {box === 'delete' && a.deleteAnyway && <DeleteAnyway a={a} busy={busy} answer={answer} onClose={close} />}
    </PanelCard>
  )
}

/**
 * The panels of every machine there is something to decide about; nothing while the runner works on the workflow. `primary`: the
 * page has no other primary button, so the first machine gets it.
 */
export function Machines({ view, resume, primary }: { view: RunView; resume: boolean; primary: boolean }): React.JSX.Element {
  const cost = !lineHasCost(rentedNow(view))
  return <>{askedOf(view.money).map((a, i) => <Machine key={a.machine.key} view={view} a={a} primary={primary && i === 0} cost={cost} resume={resume} />)}</>
}
