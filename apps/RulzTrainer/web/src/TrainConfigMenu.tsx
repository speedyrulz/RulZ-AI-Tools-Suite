// The config menu of the Train page (docs/new-ui-contract.md, "Config files"): Load, Upload a YAML, Save, Download,
// Undo, Reset, and the two moves between this page and the classic one. Each answer is shown as the page's note.
import { useEffect, useRef, useState, type ReactNode } from 'react'
import * as I from './icons'
import { saveRecipe } from './guideCalls'
import { toast } from './toast'
import { configCalls, dismissNote, loadedNote, readyToDownload, showNote, useNote } from './trainActions'
import { useTrain } from './trainCtx'
import { draftStore } from './trainData'
import { Dialog, PopMenu, type MenuItem } from './ui'

/** The most an uploaded YAML may hold (the server refuses more with 413). */
export const UPLOAD_MAX = 2_000_000

const bytesOf = (text: string): number => new TextEncoder().encode(text).length

/**
 * Where Save as a config file writes what was typed: a bare name goes in the configs folder, and `.yaml` is added when
 * the name has no `.yaml` / `.yml` ending ("my run" -> "configs/my run.yaml"). A typed folder ("D:/x/a", "configs/a")
 * is kept as typed, with the ending added the same way. Empty stays empty: the server then uses the job name.
 */
export function configSavePath(typed: string): string {
  const t = typed.trim()
  if (!t) return ''
  const withExt = /\.ya?ml$/i.test(t) ? t : `${t}.yaml`
  return /[\\/]/.test(t) ? withExt : `configs/${withExt}`
}

// ---------------------------------------------------------------- Undo (the menu's and the note's)

/**
 * Undo the last whole-draft replacement. It asks first when the draft moved on since the replacement (a replacement is
 * one rev, so the draft's rev is the Undo's rev plus one while nothing changed).
 */
export function useUndo(): { ask: () => void; busy: boolean; dialog: ReactNode } {
  const ctx = useTrain()
  const [busy, setBusy] = useState(false)
  const [confirm, setConfirm] = useState(false)
  const undo = ctx.draft.undo
  const go = async () => {
    setConfirm(false)
    setBusy(true)
    const what = undo?.what
    const r = await configCalls.undo()
    setBusy(false)
    if (r.ok) showNote({ tone: 'ok', message: what ? `Undone: ${what}` : 'Undone.', lines: [], lists: [] })
    else showNote({ tone: 'error', message: r.message, lines: [], lists: [] })
  }
  const ask = () => {
    if (busy || !undo) return
    // a change that still waits or is on its way is a change since the replacement too: Undo would throw it away
    const waiting = draftStore.getSnapshot().busy || Object.keys(draftStore.getSnapshot().unsent).length > 0
    if (waiting || ctx.draft.rev !== undo.rev + 1) setConfirm(true)
    else void go()
  }
  const dialog = confirm ? (
    <Dialog
      title="Undo and lose what you changed since?"
      desc={`You changed settings after "${undo?.what ?? 'the last replacement'}". Undo puts the settings back as they were before it, and those later changes are lost.`}
      onClose={() => setConfirm(false)}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={() => setConfirm(false)}>Keep my settings</button>
        <button type="button" className="rz-btn rz-btn--secondary" onClick={() => void go()}>Undo anyway</button>
      </>}
    />
  ) : null
  return { ask, busy, dialog }
}

// ---------------------------------------------------------------- the note

/** What the last config call or run action answered, above the page: message, lists, and Undo for 30 s. */
export function NoteBar() {
  const n = useNote()
  const undo = useUndo()
  if (!n) return null
  const Icon = n.tone === 'error' ? I.Error : n.tone === 'warn' ? I.Warn : I.Check
  return (
    <div className={`tp-note tp-note--${n.tone}`} role={n.tone === 'error' ? 'alert' : 'status'} data-note={n.id}>
      <Icon className="rz-icon tp-note__i" aria-hidden />
      <div className="tp-note__t">
        <b>{n.message}</b>
        {n.lines.map((l, i) => <span key={i} className="tp-note__line">{l}</span>)}
        {n.lists.map((l) => (
          <details key={l.label} className="tp-note__list">
            <summary>{l.label} ({l.keys.length})</summary>
            <span>{l.keys.join(', ')}</span>
          </details>
        ))}
      </div>
      {n.undo && (
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={undo.busy} onClick={undo.ask}>
          <I.RotateCcw className="rz-icon" aria-hidden />Undo
        </button>
      )}
      <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Dismiss this message" title="Dismiss this message" onClick={dismissNote}><I.X className="rz-icon" aria-hidden /></button>
      {undo.dialog}
    </div>
  )
}

// ---------------------------------------------------------------- the dialogs

function LoadDialog({ onClose, label }: { onClose: () => void; label: (k: string) => string }) {
  const ctx = useTrain()
  const configs = ctx.options?.configs ?? []
  const [path, setPath] = useState('')
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const go = async () => {
    const p = path.trim()
    if (!p || busy) return
    setBusy(true)
    setErr(null)
    const r = await configCalls.load({ path: p })
    setBusy(false)
    if (!r.ok) return setErr(r.message)
    showNote(loadedNote(r.data, label))
    onClose()
  }
  return (
    <Dialog
      title="Load a config file"
      desc="The settings of a YAML file on this PC replace the ones on this page. You can undo it."
      onClose={onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--secondary" disabled={busy || !path.trim()} onClick={() => void go()}>{busy ? 'Loading...' : 'Load'}</button>
      </>}
    >
      <div className="tc-dlg">
        {configs.length > 0 && (
          <label className="tc-dlg__f"><span>Config files in the configs folder</span>
            <select className="rz-select" aria-label="Config files on this PC" value={configs.includes(path) ? path : ''} onChange={(e) => { setPath(e.target.value); setErr(null) }}>
              <option value="">Choose one</option>
              {configs.map((c) => <option key={c} value={c}>{c}</option>)}
            </select>
          </label>
        )}
        <label className="tc-dlg__f"><span>Or the path of a file</span>
          <input className="rz-input tf-mono" data-autofocus aria-label="Path of a config file" placeholder="configs/my_run.yaml" value={path} onChange={(e) => { setPath(e.target.value); setErr(null) }} onKeyDown={(e) => { if (e.key === 'Enter') void go() }} />
        </label>
        {err && <p className="tc-dlg__err" role="alert"><I.Warn className="rz-icon" aria-hidden />{err}</p>}
      </div>
    </Dialog>
  )
}

/**
 * The save dialogs turn into "Replace?" in place, so useModal does not place the focus again: it goes to the button that
 * keeps what is there (a focused Save would have turned into Replace), and back to the name box after that button.
 */
function useReplaceFocus(asking: boolean) {
  const input = useRef<HTMLInputElement>(null)
  const keep = useRef<HTMLButtonElement>(null)
  useEffect(() => { (asking ? keep.current : input.current)?.focus() }, [asking])
  return { input, keep }
}

function SaveDialog({ onClose }: { onClose: () => void }) {
  const [path, setPath] = useState('')
  const [err, setErr] = useState<string | null>(null)
  /** The server said the file exists: the question it asked, until the person answers. */
  const [replace, setReplace] = useState<string | null>(null)
  const { input, keep } = useReplaceFocus(replace !== null)
  const [busy, setBusy] = useState(false)
  const go = async (again: boolean) => {
    if (busy) return
    setBusy(true)
    setErr(null)
    const r = await configCalls.save(configSavePath(path), again)
    setBusy(false)
    if (r.ok) {
      showNote({ tone: r.data.notice ? 'warn' : 'ok', message: r.data.message, lines: r.data.notice ? [r.data.notice] : [], lists: [] })
      onClose()
      return
    }
    if (r.status === 409 && r.code === 'exists') {
      setReplace((r.body as { message?: string } | undefined)?.message ?? r.message)
      return
    }
    setErr(r.message)
  }
  return (
    <Dialog
      title={replace ? 'Replace the file?' : 'Save the settings as a config file'}
      desc={replace ?? 'Type a name: it is saved in the configs folder as <name>.yaml. Leave it empty to use the job name.'}
      onClose={onClose}
      foot={replace ? (
        <>
          <button ref={keep} type="button" className="rz-btn rz-btn--secondary" onClick={() => setReplace(null)}>Keep the file</button>
          <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => void go(true)}>{busy ? 'Saving...' : 'Replace'}</button>
        </>
      ) : (
        <>
          <button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Cancel</button>
          <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => void go(false)}>{busy ? 'Saving...' : 'Save'}</button>
        </>
      )}
    >
      {replace && err && <p className="tc-dlg__err" role="alert"><I.Warn className="rz-icon" aria-hidden />{err}</p>}
      {!replace && (
        <div className="tc-dlg">
          <label className="tc-dlg__f"><span>Name</span>
            <input ref={input} className="rz-input tf-mono" data-autofocus aria-label="Path of the config file" placeholder="my_run" value={path} onChange={(e) => { setPath(e.target.value); setErr(null) }} onKeyDown={(e) => { if (e.key === 'Enter') void go(false) }} />
          </label>
          <p className="tc-dlg__where">{path.trim() ? `Saves as ${configSavePath(path)}` : 'Saves as configs/<job name>.yaml'}</p>
          {err && <p className="tc-dlg__err" role="alert"><I.Warn className="rz-icon" aria-hidden />{err}</p>}
        </div>
      )}
    </Dialog>
  )
}

/** Save the settings as a recipe: a name; when the server says it is taken, "Replace?" and the same call with `replace`. */
export function RecipeDialog({ onClose }: { onClose: () => void }) {
  const [name, setName] = useState('')
  const [err, setErr] = useState<string | null>(null)
  const [replace, setReplace] = useState<string | null>(null)
  const { input, keep } = useReplaceFocus(replace !== null)
  const [busy, setBusy] = useState(false)
  const go = async (again: boolean) => {
    const n = name.trim()
    if (busy || !n) return
    setBusy(true)
    setErr(null)
    const r = await saveRecipe(n, again)
    setBusy(false)
    if (r.ok) {
      showNote({ tone: 'ok', message: r.data.message || `Saved the recipe ${n}`, lines: [], lists: [] })
      onClose()
      return
    }
    if (r.status === 409 && r.code === 'exists') {
      setReplace((r.body as { message?: string } | undefined)?.message ?? `A recipe named ${n} exists.`)
      return
    }
    setErr(r.message)
  }
  return (
    <Dialog
      title={replace ? 'Replace the recipe?' : 'Save as a recipe'}
      desc={replace ?? 'A recipe keeps the settings you changed, without the ones that belong to one run (folders, trigger word, model link). Apply it from Guided.'}
      onClose={onClose}
      foot={replace ? (
        <>
          <button ref={keep} type="button" className="rz-btn rz-btn--secondary" onClick={() => setReplace(null)}>Keep the recipe</button>
          <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => void go(true)}>{busy ? 'Saving...' : 'Replace'}</button>
        </>
      ) : (
        <>
          <button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Cancel</button>
          <button type="button" className="rz-btn rz-btn--secondary" disabled={busy || !name.trim()} onClick={() => void go(false)}>{busy ? 'Saving...' : 'Save'}</button>
        </>
      )}
    >
      {replace && err && <p className="tc-dlg__err" role="alert"><I.Warn className="rz-icon" aria-hidden />{err}</p>}
      {!replace && (
        <div className="tc-dlg">
          <label className="tc-dlg__f"><span>Name</span>
            <input ref={input} className="rz-input" data-autofocus aria-label="Recipe name" placeholder="Character, fast" maxLength={120} value={name} onChange={(e) => { setName(e.target.value); setErr(null) }} onKeyDown={(e) => { if (e.key === 'Enter') void go(false) }} />
          </label>
          {err && <p className="tc-dlg__err" role="alert"><I.Warn className="rz-icon" aria-hidden />{err}</p>}
        </div>
      )}
    </Dialog>
  )
}

function ResetDialog({ onClose }: { onClose: () => void }) {
  const [busy, setBusy] = useState(false)
  const go = async () => {
    setBusy(true)
    const r = await configCalls.reset()
    setBusy(false)
    onClose()
    if (r.ok) showNote({ tone: 'ok', message: r.data.message, lines: [], lists: [], undo: true })
    else showNote({ tone: 'error', message: r.message, lines: [], lists: [] })
  }
  return (
    <Dialog
      title="Reset every setting to its default?"
      desc="Config files you saved are not touched."
      onClose={onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={onClose}>Keep my settings</button>
        <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => void go()}>Reset</button>
      </>}
    />
  )
}

// ---------------------------------------------------------------- the menu

export function ConfigMenu() {
  const ctx = useTrain()
  const [dialog, setDialog] = useState<'load' | 'save' | 'reset' | 'recipe' | null>(null)
  const [busy, setBusy] = useState(false)
  const file = useRef<HTMLInputElement>(null)
  const undo = useUndo()
  const label = (k: string) => ctx.layout.labels.get(k) ?? k
  const draft = ctx.draft

  const run = async (fn: () => Promise<void>) => {
    if (busy) return
    setBusy(true)
    try {
      await fn()
    } finally {
      setBusy(false)
    }
  }
  const upload = (f: File) =>
    run(async () => {
      let text: string
      try {
        text = await f.text()
      } catch {
        return showNote({ tone: 'error', message: `${f.name} could not be read.`, lines: [], lists: [] })
      }
      if (bytesOf(text) > UPLOAD_MAX) return showNote({ tone: 'error', message: `${f.name} is larger than 2 MB, which is more than a config file holds.`, lines: [], lists: [] })
      const r = await configCalls.load({ name: f.name, text })
      showNote(r.ok ? loadedNote(r.data, label) : { tone: 'error', message: r.message, lines: [], lists: [] })
    })
  const download = () =>
    run(async () => {
      const why = await readyToDownload()
      if (why) return void toast(why, 'error')
      const a = document.createElement('a')
      a.href = '/api/v1/draft/config.yaml'
      a.download = ''
      document.body.appendChild(a)
      a.click()
      a.remove()
    })
  const classic = (kind: 'from' | 'to') =>
    run(async () => {
      if (kind === 'from') {
        const r = await configCalls.fromClassic()
        showNote(r.ok ? { tone: 'ok', message: "Brought the classic page's settings here.", lines: [], lists: [], undo: true } : { tone: 'error', message: r.message, lines: [], lists: [] })
      } else {
        const r = await configCalls.toClassic()
        showNote(r.ok ? { tone: 'ok', message: r.data.message, lines: [], lists: [] } : { tone: 'error', message: r.message, lines: [], lists: [] })
      }
    })

  const items: MenuItem[] = [
    { label: 'Load a config file...', icon: 'FolderOpen', disabled: busy, onClick: () => setDialog('load') },
    { label: 'Upload a YAML file...', icon: 'Upload', disabled: busy, onClick: () => file.current?.click() },
    { label: 'Save as a config file...', icon: 'Save', disabled: busy, onClick: () => setDialog('save') },
    { label: 'Download as YAML', icon: 'Download', disabled: busy, onClick: () => void download() },
    ...(draft.guide ? [{ label: 'Save as a recipe...', icon: 'BookmarkPlus' as const, disabled: busy, onClick: () => setDialog('recipe') }] : []),
    { sep: true, label: '' },
    { label: 'Undo', icon: 'RotateCcw', disabled: busy || undo.busy || !draft.undo, note: draft.undo ? draft.undo.what : 'Nothing to undo', onClick: undo.ask },
    { label: "Reset to the app's values", icon: 'ListX', disabled: busy, onClick: () => setDialog('reset') },
    { sep: true, label: '' },
    { label: 'Bring from the classic page', icon: 'ArrowDown', disabled: busy, onClick: () => void classic('from') },
    { label: 'Send to the classic page', icon: 'Send', disabled: busy, onClick: () => void classic('to') }
  ]
  return (
    <>
      <PopMenu label="Config files" text="Config" icon="FolderOpen" items={items} up className="sp-cfg" />
      <input ref={file} type="file" className="rz-sr" tabIndex={-1} aria-hidden accept=".yaml,.yml,text/yaml" data-upload onChange={(e) => {
        const f = e.target.files?.[0]
        e.target.value = ''
        if (f) void upload(f)
      }} />
      {dialog === 'load' && <LoadDialog onClose={() => setDialog(null)} label={label} />}
      {dialog === 'save' && <SaveDialog onClose={() => setDialog(null)} />}
      {dialog === 'reset' && <ResetDialog onClose={() => setDialog(null)} />}
      {dialog === 'recipe' && <RecipeDialog onClose={() => setDialog(null)} />}
      {undo.dialog}
    </>
  )
}
