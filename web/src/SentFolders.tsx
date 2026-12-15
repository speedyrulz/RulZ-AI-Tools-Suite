// "Folder sent from <app>: <path>" with Use as dataset and Dismiss, at the top of every page of the app on this PC, until
// someone answers (also while a training runs). Only a page on this PC is shown the folder (docs/send-to-contract.md).
import { useState } from 'react'
import * as I from './icons'
import { dismissSent, sentText, useAsDataset, useSentFolders, type SentEntry } from './sentModel'

function Line({ e }: { e: SentEntry }) {
  const [busy, setBusy] = useState(false)
  const use = async () => {
    setBusy(true)
    try { await useAsDataset(e) } finally { setBusy(false) }
  }
  const dismiss = async () => {
    setBusy(true)
    try { await dismissSent(e) } finally { setBusy(false) }
  }
  return (
    <div className="rz-sent" role="status">
      <I.Info className="rz-icon" aria-hidden />
      <span className="rz-sent__text">{sentText(e)}</span>
      {e.path && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={busy} onClick={use}>Use as dataset</button>}
      <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={busy} onClick={dismiss}>Dismiss</button>
    </div>
  )
}

export function SentFolders() {
  const inbox = useSentFolders()
  if (!inbox.length) return null
  return <div className="rz-sentlist" aria-label="Sent from other RulZ apps">{inbox.map((e) => <Line key={e.id} e={e} />)}</div>
}
