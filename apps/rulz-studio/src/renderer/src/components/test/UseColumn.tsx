import { lookNameProblem, LOOK_NAME_MAX } from '@shared/looks'
import type { JobSettings, TestStatus } from '@shared/types'
import { AlertTriangle, Columns3 } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { create } from 'zustand'
import { api } from '../../lib/api'
import { answerText, scoresFit } from '../../lib/likeness'
import { lookSettings } from '../../lib/looks'
import { notifyInfo } from '../../lib/notify'
import { loraDisplayName } from '../../lib/test-spec'
import {
  bestColumn,
  columnPictures,
  columnsUsable,
  keptOnCreate,
  noPictureReason,
  readColumnSettings,
  rowChoices,
  sweepLora,
  type ColumnSettings
} from '../../lib/testColumn'
import { useApp } from '../../stores/app'
import { useCatalog } from '../../stores/catalog'
import { useCreate } from '../../stores/create'
import { useLikeness } from '../../stores/likeness'
import { usePresets } from '../../stores/presets'
import { useTests } from '../../stores/tests'
import { nameTaken } from '../create/LookDialogs'
import { Button, Dialog, Field, Input, Select } from '../ui'

interface ColumnDialogState {
  /** The test whose window is open, with the column to start with (null = the best one, if there is one). */
  target: { testId: string; col: number | null; seq: number } | null
  open: (testId: string, col?: number) => void
  /** `back` gives the keyboard focus back to the button that opened the window. */
  close: (back?: boolean) => void
}

let seq = 0
let opener: HTMLElement | null = null

/** The score table opens the same window as the button of the test row. */
export const useColumnDialog = create<ColumnDialogState>()((set) => ({
  target: null,
  open: (testId, col) => {
    opener = typeof document !== 'undefined' && document.activeElement instanceof HTMLElement ? document.activeElement : null
    set({ target: { testId, col: col ?? null, seq: ++seq } })
  },
  close: (back = false) => {
    set({ target: null })
    const to = back ? opener : null
    opener = null
    // after the window has let go of the focus
    if (to) setTimeout(() => to.isConnected && to.focus({ preventScroll: true }), 0)
  }
}))

/** The column's settings on the Test page as a strength sweep of one of its LoRAs. */
export function sweepColumn(settings: JobSettings, lora: number): void {
  const tests = useTests.getState()
  tests.setBase(structuredClone(settings), 'a test column')
  tests.setMode('strength')
  tests.setStrengthSlot(lora)
  // the window was opened from the list, far below the form: the page scrolls up to it, as for Set up again
  useTests.setState({ formRequest: true })
  useApp.getState().setPage('test')
}

/** Saves a column as a look. The text before and after stays empty: the test has it as part of the prompt. */
export async function saveColumnLook(name: string, settings: JobSettings): Promise<boolean> {
  const saved = await usePresets.getState().saveLook({ name: name.trim(), settings: lookSettings(settings), before: '', after: '' })
  if (saved) notifyInfo(`Saved the look "${saved.name}". It is on the Create page.`)
  return !!saved
}

function keptNote(status: TestStatus, col: number): string | null {
  const kept = keptOnCreate(status.run.spec.x)
  if (!kept) return null
  const label = status.run.cols[col] ?? ''
  const x = status.run.spec.x
  const text = x.kind === 'promptReplace' && x.replacements[col] === '' ? `take the text "${x.find}" out of the prompt` : `set its text "${label}" in the prompt`
  return `The columns of this test differ in the ${kept}. Create and looks do not take the ${kept} from a test, so they get only the settings all columns share. To use this column, ${kept === 'prompt' ? text : `set "${label}"`} on the Create page yourself.`
}

/** The inside of the window. `initial` is the column asked for, else the best one is taken. */
export function ColumnForm({ status, initial, onDone, onCancel = onDone }: { status: TestStatus; initial: number | null; onDone: () => void; onCancel?: () => void }) {
  const run = status.run
  const record = useLikeness((s) => s.records[run.id])
  const recipe = useCatalog((s) => s.recipes.find((r) => r.id === run.spec.base.recipeId))
  const looks = usePresets((s) => s.looks)
  const [col, setCol] = useState<number | null>(() => initial ?? bestColumn(run, record))
  const rows = rowChoices(run)
  const [row, setRow] = useState<number | null>(null)
  const [chosenLora, setChosenLora] = useState<number | null>(null)
  const [naming, setNaming] = useState(false)
  const [name, setName] = useState('')
  const [problem, setProblem] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const [loaded, setLoaded] = useState<{ key: string; result: ColumnSettings } | null>(null)
  // set at once, so a second click before the re-render does nothing
  const acted = useRef(false)

  const ready = col !== null && (rows.length === 0 || row !== null)
  const ids = ready ? columnPictures(status, col, rows.length ? row : null) : []
  const key = ready ? JSON.stringify([col, row, ids]) : ''

  useEffect(() => {
    if (!key || ids.length === 0) return
    // an answer for another column, or after the window closed, is dropped
    let stale = false
    void readColumnSettings(ids, (id) => api().library.get(id)).then((result) => {
      if (!stale) setLoaded({ key, result })
    })
    return () => {
      stale = true
    }
  }, [key])

  const result = loaded && loaded.key === key ? loaded.result : null
  const settings = result && 'settings' in result ? result.settings : null
  const lora = settings ? (sweepLora(run, settings, col!, rows.length ? row : null) ?? chosenLora) : null
  const mustChooseLora = !!settings && settings.loras.length > 0 && sweepLora(run, settings, col!, rows.length ? row : null) === null
  const creatable = recipe?.task === 'text-to-image'
  const scores = record?.result && (record.phase === 'done' || record.phase === 'failed') && scoresFit(run, record.result) ? answerText(run, record.result) : null
  const note = col === null || !creatable ? null : keptNote(status, col)
  const unusable = run.cols.flatMap((label, i) => (columnPictures(status, i, null).length ? [] : [`${label}: ${noPictureReason(status, i, null)}`]))

  const once = (what: () => void): void => {
    if (acted.current) return
    acted.current = true
    what()
    onDone()
  }

  const save = async (): Promise<void> => {
    if (acted.current || !settings) return
    const why = lookNameProblem(name) ?? nameTaken(name, looks)
    setProblem(why)
    if (why) return
    acted.current = true
    setSaving(true)
    const saved = await saveColumnLook(name, settings)
    setSaving(false)
    if (saved) onCancel()
    else acted.current = false
  }

  if (naming) {
    return (
      <div className="space-y-4">
        <p className="text-xs text-muted">
          The look keeps the model, its variant and files, the settings and the LoRAs of this column. The prompt and the seed are not part of it, and it
          has no text before or after the prompt.
        </p>
        <Field label="Name">
          <Input aria-label="Look name" autoFocus maxLength={LOOK_NAME_MAX} value={name} onChange={(e) => setName(e.target.value)} />
        </Field>
        {problem && (
          <p role="alert" className="text-xs text-danger-text">
            {problem}
          </p>
        )}
        <div className="flex flex-wrap justify-end gap-2">
          <Button onClick={() => setNaming(false)}>Back</Button>
          <Button variant="primary" disabled={saving || !settings} onClick={() => void save()}>
            Save look
          </Button>
        </div>
      </div>
    )
  }

  return (
    <div className="space-y-4">
      {scores && (
        <div className="space-y-1">
          <p className="text-[13px] font-medium">{scores.line}</p>
          {[scores.weak, scores.warning].map(
            (t) =>
              t && (
                <p key={t} className="flex items-start gap-1.5 text-xs text-warn-text">
                  <AlertTriangle size={12} className="mt-0.5 shrink-0" aria-hidden />
                  {t}
                </p>
              )
          )}
        </div>
      )}
      <Field label="Column">
        <Select aria-label="Column" value={col ?? ''} onChange={(e) => (setCol(e.target.value === '' ? null : Number(e.target.value)), setChosenLora(null))}>
          <option value="">Choose a column</option>
          {run.cols.map((label, i) => {
            const none = columnPictures(status, i, null).length === 0
            return (
              <option key={i} value={i} disabled={none}>
                {label}
                {none ? ' (no finished picture)' : ''}
              </option>
            )
          })}
        </Select>
      </Field>
      {unusable.length > 0 && <p className="text-xs text-faint">Cannot be used: {unusable.join('; ')}.</p>}
      {rows.length > 0 && (
        <Field label="Row">
          <Select aria-label="Row" value={row ?? ''} onChange={(e) => (setRow(e.target.value === '' ? null : Number(e.target.value)), setChosenLora(null))}>
            <option value="">Choose a row</option>
            {rows.map((label, i) => (
              <option key={i} value={i}>
                {label}
              </option>
            ))}
          </Select>
        </Field>
      )}
      {ready && ids.length === 0 && (
        <p role="alert" className="text-xs text-danger-text">
          There is no finished picture here: {noPictureReason(status, col, rows.length ? row : null)}.
        </p>
      )}
      {result && 'error' in result && (
        <p role="alert" className="text-xs text-danger-text">
          {result.error}
        </p>
      )}
      {settings && (
        <ul className="space-y-0.5 text-xs text-muted" aria-label="LoRAs of this column">
          {settings.loras.length === 0 && <li>No LoRA.</li>}
          {settings.loras.map((l) => (
            <li key={l.file}>
              {loraDisplayName(l.file)} at {l.strength}
              {l.triggers.length > 0 ? `, trigger words: ${l.triggers.join(', ')}` : ''}
            </li>
          ))}
        </ul>
      )}
      {mustChooseLora && (
        <Field label="LoRA to sweep">
          <Select aria-label="LoRA to sweep" value={chosenLora ?? ''} onChange={(e) => setChosenLora(e.target.value === '' ? null : Number(e.target.value))}>
            <option value="">Choose a LoRA</option>
            {settings.loras.map((l, i) => (
              <option key={l.file} value={i}>
                {loraDisplayName(l.file)}
              </option>
            ))}
          </Select>
        </Field>
      )}
      {!recipe && <p className="text-xs text-muted">The recipe of this test is not installed any more, so its settings cannot be used.</p>}
      {recipe && !creatable && <p className="text-xs text-muted">This test starts from a picture edit, so Create and looks cannot take its settings.</p>}
      {creatable && (
        <p className="text-xs text-faint">The prompt, the seed and the text before and after on the Create page stay as they are. The negative prompt comes from the column.</p>
      )}
      {note && <p className="text-xs text-warn-text">{note}</p>}
      <div className="flex flex-wrap justify-end gap-2">
        <Button size="sm" onClick={onCancel}>Cancel</Button>
        {recipe && (!settings || settings.loras.length > 0) && (
          <Button size="sm" disabled={!settings || lora === null} onClick={() => once(() => sweepColumn(settings!, lora!))}>
            Sweep its strength
          </Button>
        )}
        {creatable && (
          <>
            <Button size="sm" disabled={!settings} onClick={() => setNaming(true)}>
              Save as look
            </Button>
            <Button size="sm" variant="primary" disabled={!settings} onClick={() => once(() => void useCreate.getState().applySettings(settings!))}>
              Use on Create
            </Button>
          </>
        )}
      </div>
    </div>
  )
}

/** "Use a column" on a finished test. */
export function UseColumn({ status }: { status: TestStatus }) {
  const id = status.run.id
  const target = useColumnDialog((s) => (s.target?.testId === id ? s.target : null))
  const openFor = useColumnDialog((s) => s.open)
  const close = useColumnDialog((s) => s.close)
  // a window left open must not come back when the page is shown again
  useEffect(
    () => () => {
      if (useColumnDialog.getState().target?.testId === id) close()
    },
    [id, close]
  )
  if (!columnsUsable(status)) return null
  return (
    <>
      <Button size="sm" onClick={() => openFor(id)}>
        <Columns3 size={14} />
        Use a column
      </Button>
      <Dialog open={!!target} onOpenChange={(o) => !o && close(true)} title="Use a column" returnFocus={false}>
        {target && <ColumnForm key={target.seq} status={status} initial={target.col} onDone={() => close()} onCancel={() => close(true)} />}
      </Dialog>
    </>
  )
}
