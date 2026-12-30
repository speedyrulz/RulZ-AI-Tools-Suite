// The boxes: the store's question boxes (delete, replace, problems) and the settings.
import { Check, Moon, Sun, X } from 'lucide-react'
import type { Settings } from '@shared/types'
import type { DialogButton, FileManagerStore, FMState } from './store'
import { Dialog } from './ui/modal'

const BUTTON_CLASS: Record<DialogButton['kind'], string> = {
  primary: 'rz-btn rz-btn--primary',
  danger: 'rz-btn rz-btn--danger',
  secondary: 'rz-btn rz-btn--secondary',
  ghost: 'rz-btn rz-btn--ghost'
}

export function QuestionDialog(props: { s: FMState; store: FileManagerStore }): React.JSX.Element | null {
  const { s, store } = props
  const d = s.dialog
  if (!d) return null
  return (
    <Dialog
      key={s.dialogNonce}
      id="fm-question"
      title={d.title}
      describedBy={d.paragraphs ? 'fm-question-d' : undefined}
      onClose={() => store.answerDialog(d.cancelId)}
      foot={d.buttons.map((b) => (
        <button key={b.id} type="button" className={BUTTON_CLASS[b.kind]} data-autofocus={b.autofocus ? '' : undefined} onClick={() => store.answerDialog(b.id)}>
          {b.label}
        </button>
      ))}
    >
      {d.paragraphs && <div id="fm-question-d">{d.paragraphs.map((p) => <p key={p} className="fm-dialog__p">{p}</p>)}</div>}
      {d.list && (
        <ul className="fm-dialog__list" tabIndex={0} aria-label="Details">
          {d.list.map((l, i) => (
            <li key={`${l.primary}-${i}`}>
              <span className="fm-dialog__primary">{l.primary}</span>
              {l.secondary && <span className="fm-dialog__secondary">{l.secondary}</span>}
            </li>
          ))}
        </ul>
      )}
      {d.more && <p className="fm-dialog__p fm-dialog__more">{d.more}</p>}
    </Dialog>
  )
}

function Choice<T extends string | number>(props: { label: string; value: T; options: { value: T; label: string; icon?: React.ReactNode }[]; onPick(v: T): void }): React.JSX.Element {
  return (
    <div className="fm-field">
      <span className="fm-field__label" id={`fm-f-${props.label.replace(/\s/g, '-')}`}>{props.label}</span>
      <div className="rz-seg" role="group" aria-labelledby={`fm-f-${props.label.replace(/\s/g, '-')}`}>
        {props.options.map((o) => (
          <button key={String(o.value)} type="button" className="rz-seg__b" aria-pressed={o.value === props.value} onClick={() => props.onPick(o.value)}>
            {o.icon}
            {o.label}
          </button>
        ))}
      </div>
    </div>
  )
}

function Check_(props: { label: string; hint?: string; checked: boolean; onChange(v: boolean): void }): React.JSX.Element {
  const id = `fm-c-${props.label.replace(/\s/g, '-')}`
  return (
    <div className="rz-check" onClick={() => props.onChange(!props.checked)}>
      <button type="button" role="checkbox" aria-checked={props.checked} aria-labelledby={id} className="rz-check__box" onClick={(e) => { e.stopPropagation(); props.onChange(!props.checked) }}>
        {props.checked && <Check className="rz-icon" aria-hidden />}
      </button>
      <span>
        <span className="rz-check__label" id={id}>{props.label}</span>
        {props.hint && <span className="rz-check__hint">{props.hint}</span>}
      </span>
    </div>
  )
}

export function SettingsDialog(props: { s: FMState; store: FileManagerStore }): React.JSX.Element | null {
  const { s, store } = props
  if (!s.settingsOpen) return null
  const st = s.settings
  const set = (c: Partial<Settings>): void => void store.setSettings(c)
  return (
    <Dialog id="fm-settings" title="Settings" onClose={() => store.openSettings(false)} foot={<button type="button" className="rz-btn rz-btn--primary" data-autofocus onClick={() => store.openSettings(false)}>Done</button>}>
      <Choice label="Theme" value={st.theme} onPick={(theme) => set({ theme })} options={[
        { value: 'dark', label: 'Dark', icon: <Moon className="rz-icon" aria-hidden /> },
        { value: 'light', label: 'Light', icon: <Sun className="rz-icon" aria-hidden /> }
      ]} />
      <Choice label="Page size" value={st.zoom} onPick={(zoom) => set({ zoom })} options={([80, 90, 100, 110, 125] as const).map((z) => ({ value: z, label: `${z}%` }))} />
      <Choice label="View in folders you have not switched yet" value={st.view} onPick={(view) => set({ view })} options={[
        { value: 'details', label: 'Details' }, { value: 'icons', label: 'Icons' }
      ]} />
      <Check_ label="Show hidden files" hint="Hidden items look faded." checked={st.showHidden} onChange={(showHidden) => set({ showHidden })} />
      <Check_ label="Show file name extensions" hint="Such as .png or .txt after a name." checked={st.showExtensions} onChange={(showExtensions) => set({ showExtensions })} />
    </Dialog>
  )
}

export function Toasts(props: { s: FMState; store: FileManagerStore }): React.JSX.Element {
  const { s, store } = props
  return (
    <div className="fm-toasts" aria-live="polite" aria-atomic="false">
      {s.toasts.map((t) => (
        <div key={t.id} className={`rz-toast${t.tone === 'error' ? ' rz-toast--error' : ''}`}>
          <span>{t.text}</span>
          <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Dismiss" onClick={() => store.dismissToast(t.id)}><X className="rz-icon" aria-hidden /></button>
        </div>
      ))}
    </div>
  )
}
