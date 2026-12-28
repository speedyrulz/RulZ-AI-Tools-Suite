// "Pick this file": a side panel with one run's saved files, the one at the slider step (or the newest saved before it)
// ticked, and the two ways out: Download, and Copy to ComfyUI (the Files view's own route, one POST per file of a pair).
import { useMemo, useRef, useState } from 'react'
import * as I from './icons'
import { checkpointOfFile, checkpoints, FILES_GONE, preselect, SlotLook } from './compareModel'
import { groupInt } from './format'
import { sizeText } from './FilesView'
import type { SavedAnswer, StatusAnswer } from './runTypes'
import { CardSection } from './PickCard'
import { useComfyCopy } from './useComfyCopy'
import { useRunRoute } from './useRuns'
import { useModal } from './ui'

export const PICK_REMEMBERS = 'Download or Copy to ComfyUI also remembers this strength for the file\'s ComfyUI info card.'

/** `exact`: a Test LoRAs pick names the file it tested (`file`) and the strength it is picked at (`note`): that file is ticked, no step is looked for, and the run is not renamed. `answer` is not read then (the run's saved files tell if they are gone). `exact.onUse` runs when that very file is downloaded or copied (before the copy), never for another one. */
export function PickPanel({ id, name, look, answer, step, exact, onClose }: { id: string; name: string; look: SlotLook; answer: StatusAnswer | null; step: number; exact?: { file: string; note: string; onUse?: () => Promise<void> }; onClose: () => void }) {
  const box = useRef<HTMLElement>(null)
  useModal(box, onClose)
  const gone = !exact && !answer?.files
  const saved = useRunRoute<SavedAnswer>(id, '/saved', !gone, false)
  // a Test LoRAs pick is one file: its checkpoint shows (and Download / Copy to ComfyUI act on) that file only, not the whole group it sits in
  const list = useMemo(() => {
    const all = checkpoints(saved.data)
    if (!exact) return all
    return all.map((c) => (c.files.some((f) => f.name === exact.file) ? { ...c, files: c.files.filter((f) => f.name === exact.file) } : c))
  }, [saved.data, exact])
  const pre = useMemo(() => (exact ? { pick: checkpointOfFile(list, exact.file), exact: true, nearest: null } : preselect(list, step)), [list, step, exact])
  const [chosen, setChosen] = useState<string | null>(null)
  const current = list.find((c) => c.key === (chosen ?? pre.pick?.key)) ?? null
  const comfy = useComfyCopy(id)
  const [saving, setSaving] = useState(false)
  const use = current && current.files.some((f) => f.name === exact?.file) ? exact?.onUse : undefined
  const copy = async (names: string[]) => {
    setSaving(true)
    try {
      await use?.() // the card written by the copy reads what this remembers
      await comfy.copy(names)
    } finally {
      setSaving(false)
    }
  }
  const stepText = groupInt(step)

  return (
    <div className="rz-overlay cp-overlay" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <section className="cp-panel" role="dialog" aria-modal="true" aria-label={`Pick a file of ${name}`} ref={box}>
        <div className="cp-panel__head">
          <div>
            <h2 className="cp-panel__title">Pick this file</h2>
            <p className="cp-panel__sub"><span className="cp-swatch" style={{ background: look.token }} aria-hidden />{name}</p>
          </div>
          <button type="button" className="rz-iconbtn" aria-label="Close" title="Close" onClick={onClose}><I.X className="rz-icon" aria-hidden /></button>
        </div>
        <div className="cp-panel__body">
          {gone && <p className="cp-note"><I.Info className="rz-icon" aria-hidden />{FILES_GONE}</p>}
          {!gone && !saved.loaded && <p className="cp-note"><I.Info className="rz-icon" aria-hidden />Loading the saved files.</p>}
          {!gone && saved.error && !saved.data && <p className="cp-note"><I.Error className="rz-icon" aria-hidden />The saved files could not be read: {saved.error}</p>}
          {!gone && saved.data && list.length === 0 && <p className="cp-note"><I.Info className="rz-icon" aria-hidden />No LoRA file is saved for this run yet.</p>}
          {!gone && list.length > 0 && (
            <>
              <p className="cp-hint">
                {exact ? (pre.pick ? (current?.key === pre.pick.key ? `${exact.note}. This is the file the test used: ${exact.file}.` : `This is not the file the test used (${exact.file}).`) : `${exact.note}. The file the test used (${exact.file}) is not among this run's saved files: choose one below.`)
                  : pre.exact ? `Saved at step ${stepText}, the slider's step.`
                  : pre.pick ? `Nothing was saved at step ${stepText}: nearest saved: step ${groupInt(pre.nearest ?? 0)}.`
                  : `Nothing was saved at or before step ${stepText}: choose a file below.`}
              </p>
              <div role="radiogroup" aria-label="Saved files"> {/* native radio inputs: arrows move and select, Tab leaves the group */}
              <ul className="cp-files">
                {list.map((c) => {
                  const on = c.key === current?.key
                  return (
                    <li key={c.key}>
                      <label className="cp-file" data-on={on}>
                        <input type="radio" className="rz-sr" name={`pick-${id}`} checked={on} onChange={() => setChosen(c.key)} />
                        <span className="cp-file__name">{c.title}{c.files.some((f) => f.best) && <span className="rz-badge rz-badge--sm rz-badge--ok cp-best"><I.Trophy className="rz-icon" aria-hidden />Best</span>}</span>
                        <span className="cp-file__meta rz-tnum">
                          {c.step != null ? `step ${groupInt(c.step)}` : 'final'}
                          {c.files[0].likeness != null ? `, likeness ${c.files[0].likeness.toFixed(1)}%` : ''}
                          {`, ${sizeText(c.files.reduce((n, f) => n + f.size, 0))}`}
                          {c.files.length > 1 ? `, ${c.files.length} files` : ''}
                        </span>
                      </label>
                    </li>
                  )
                })}
              </ul>
              </div>
              <div className="cp-actions">
                {current && current.files.map((f) => (
                  <a key={f.name} className="rz-btn rz-btn--primary" href={f.url} download onClick={() => { void use?.() }}>
                    <I.Download className="rz-icon" aria-hidden />{current.files.length > 1 ? `Download ${f.name}` : 'Download'}
                  </a>
                ))}
                {saved.data?.comfyui && current && (
                  <button type="button" className="rz-btn rz-btn--secondary" disabled={comfy.busy || saving} onClick={() => { void copy(current.files.map((f) => f.name)) }}>
                    <I.Copy className="rz-icon" aria-hidden />Copy to ComfyUI
                  </button>
                )}
              </div>
              {use && <p className="cp-hint">{PICK_REMEMBERS}</p>}
              {current && <CardSection id={id} file={current.files[0].name} />}
            </>
          )}
        </div>
      </section>
      {comfy.dialogs}
    </div>
  )
}
