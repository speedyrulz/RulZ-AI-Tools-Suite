// The "Add from Hugging Face zip" dialog: the Datasets page and the Train page's datasets list both open it.
import { useState } from 'react'
import * as I from './icons'
import { sendJson } from './api'
import { toast } from './toast'
import { CheckBox, Dialog } from './ui'
import { HF_REMOTE_NOTE, errText, plural, type DatasetItem } from './datasetModel'

/** What the server answers to adding zips: what was added (id and name), the rows that failed, and the whole list. */
export interface HfAnswer {
  remote_note?: string
  added?: { id?: string; name?: string }[]
  failed?: { row: number | null; name?: string; message: string }[]
  datasets?: DatasetItem[]
}

interface HfRow {
  link: string
  name: string
  password: string
}
const emptyRow = (): HfRow => ({ link: '', name: '', password: '' })

export function HfDialog({ onClose, onDone, onChanged, onAdded, local }: { onClose: () => void; onDone: () => void; onChanged: () => void; /** Called with every answer, also one with failed rows, before onChanged or onDone. */ onAdded?: (answer: HfAnswer) => void; local: boolean }) {
  const [rows, setRows] = useState<HfRow[]>([emptyRow()])
  const [download, setDownload] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const note = local ? null : HF_REMOTE_NOTE
  const set = (i: number, p: Partial<HfRow>) => setRows(rows.map((r, n) => (n === i ? { ...r, ...p } : r)))
  const ready = rows.some((r) => r.link.trim())
  const go = async () => {
    setBusy(true)
    setError(null)
    try {
      const sent = rows.filter((x) => x.link.trim())
      const r = await sendJson<HfAnswer>('POST', '/api/v1/datasets/hf', { rows: sent.map((x) => ({ link: x.link.trim(), name: x.name.trim(), password: x.password })), download })
      if (r.remote_note) toast(r.remote_note, 'info')
      onAdded?.(r)
      const failed = r.failed ?? []
      if (failed.length) {
        // a row that failed does not stop the others: what was added is in the list, the failed rows stay here with their reasons
        // a failure with no row names none of them: every row sent stays
        const bad = new Set(failed.map((f) => f.row))
        const general = failed.some((f) => typeof f.row !== 'number')
        setRows(general ? sent : sent.filter((_, n) => bad.has(n)))
        setError(failed.map((f) => `${f.name || (typeof f.row === 'number' ? `Zip ${f.row + 1}` : 'The zips')}: ${f.message}`).join(' '))
        if ((r.added ?? []).length) toast(`Added ${plural((r.added ?? []).length, 'zip')} to the list.`)
        onChanged()
        setBusy(false)
        return
      }
      // the passwords leave the page with the request
      setRows([emptyRow()])
      toast(download ? 'Added. The download has started.' : 'Added to the list. Press Download here on its page when you want the files.')
      onDone()
    } catch (e) {
      setError(errText(e))
      setBusy(false)
    }
  }
  return (
    <Dialog title="Add from Hugging Face zip" desc="A link to a zip on Hugging Face that holds a dataset. The zip is not downloaded until you say so." onClose={() => { if (!busy) onClose() }}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={onClose}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--primary" disabled={busy || !ready} onClick={() => { void go() }}>Add</button>
      </>}>
      <div className="ds-hf">
        {rows.map((r, i) => (
          <fieldset key={i} className="ds-hf__row">
            <legend className="rz-sr">Zip {i + 1}</legend>
            <label className="ds-f"><span>Link</span><input className="rz-input" aria-label={`Link of zip ${i + 1}`} data-autofocus={i === 0 ? true : undefined} value={r.link} onChange={(e) => set(i, { link: e.target.value })} placeholder="https://huggingface.co/datasets/.../file.zip" /></label>
            <label className="ds-f"><span>Name</span><input className="rz-input" aria-label={`Name of zip ${i + 1}`} value={r.name} onChange={(e) => set(i, { name: e.target.value })} placeholder="Taken from the file name" /></label>
            <label className="ds-f"><span>Password</span><input className="rz-input" type="password" autoComplete="new-password" aria-label={`Password of zip ${i + 1}`} value={r.password} onChange={(e) => set(i, { password: e.target.value })} placeholder="Only if the zip has one" /></label>
            {rows.length > 1 && <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" onClick={() => setRows(rows.filter((_, n) => n !== i))}><I.X className="rz-icon" aria-hidden />Remove this row</button>}
          </fieldset>
        ))}
        <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" onClick={() => setRows([...rows, emptyRow()])}><I.Plus className="rz-icon" aria-hidden />Add another zip</button>
        <label className="rz-check"><CheckBox checked={download} onChange={() => setDownload(!download)} label="Download and unzip on this PC now" /><span className="rz-check__label">Download and unzip on this PC now</span></label>
        {note && <p className="ds-note"><I.Info className="rz-icon" aria-hidden />{note}</p>}
        {error && <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
      </div>
    </Dialog>
  )
}
