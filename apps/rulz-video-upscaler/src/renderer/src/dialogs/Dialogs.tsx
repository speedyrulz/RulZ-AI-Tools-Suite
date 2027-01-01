// Every dialog of the window. The store says which one is open.
import { useLayoutEffect, useRef, useState } from 'react'
import { Copy, ExternalLink, FolderOpen, Monitor, Moon, Sun } from 'lucide-react'
import type { FolderKind, H3Basis, LinkId } from '@shared/types'
import { bytesText } from '../lib/format'
import type { DialogState, State, Store } from '../store'
import { copyText } from '../ui/copy'
import { Dialog } from '../ui/modal'
import { Segments, Status } from '../ui/parts'
import { ForgetAllDialog, ForgetDialog, KnownList, RememberDialog } from './People'

export function LinkButton(props: { store: Store; link: LinkId; children: string }): React.JSX.Element {
  return (
    <button type="button" className="vu-link" onClick={() => props.store.openLink(props.link)}>
      {props.children}<ExternalLink className="rz-icon" aria-hidden /><span className="vu-sr"> (opens in your browser)</span>
    </button>
  )
}

const LICENSES = {
  wangp: {
    title: 'The license of WanGP',
    intro: 'The engine runs on WanGP, a program made by DeepBeepMeep. It is not part of this app. The app downloads it from its own page and sets it up in its own folder.',
    points: [
      'You can use it for free, also for your work.',
      'You cannot sell WanGP itself or build it into something that costs money.',
      'If you sell a result directly, name WanGP beside it, for example "Made with WanGP".',
      'Do not use it for what the license clearly forbids, such as fraud, abuse or harassing people.'
    ],
    link: 'wangp-licence' as LinkId,
    name: 'WanGP Community License 2.0',
    go: 'I agree, install it'
  },
  ltx: {
    title: 'The license of the models',
    intro: 'The detail is drawn by the LTX-2.5 models of Lightricks. What is not on this PC yet is downloaded now, up to about 43 GB. This happens only once.',
    points: [
      'They are free for people, and for companies with less than $10 million in revenue a year.',
      'Say that your results were made with AI when you show them to others.',
      'Do not make pictures of real people without their consent.',
      'Do not use them in a product that competes with what Lightricks sells.'
    ],
    link: 'ltx-licence' as LinkId,
    name: 'LTX-2.x Community License',
    go: 'I agree, start'
  }
}

function LicenseDialog(props: { store: Store; which: 'ltx' | 'wangp'; busy: boolean }): React.JSX.Element {
  const { store, which, busy } = props
  const l = LICENSES[which]
  return (
    <Dialog
      id="vu-license" title={l.title} onClose={() => store.openDialog(null)}
      foot={
        <>
          <button type="button" className="rz-btn rz-btn--ghost" data-autofocus onClick={() => store.openDialog(null)}>Not now</button>
          <button type="button" className="rz-btn rz-btn--primary" disabled={busy} onClick={() => void store.agree(which)}>{l.go}</button>
        </>
      }
    >
      <p className="vu-p">{l.intro}</p>
      <p className="vu-p">In short:</p>
      <ul className="vu-list">{l.points.map((p) => <li key={p}>{p}</li>)}</ul>
      <p className="vu-p">The full text counts: <LinkButton store={store} link={l.link}>{l.name}</LinkButton></p>
    </Dialog>
  )
}

const H3_CHOICES: { value: H3Basis; label: string }[] = [
  { value: 'outside', label: 'I am outside the US, the EU, the UK and South Korea, and use the results only there' },
  { value: 'us-personal', label: 'I am in the US and use it only personally, not commercially' },
  { value: 'permission', label: 'I have my own written permission from MiniMax for where I am' }
]

function H3Dialog(props: { store: Store; busy: boolean }): React.JSX.Element {
  const { store, busy } = props
  const [basis, setBasis] = useState<H3Basis | null>(null)
  return (
    <Dialog
      id="vu-h3" title="The license of MiniMax H3" onClose={() => store.openDialog(null)}
      foot={
        <>
          <button type="button" className="rz-btn rz-btn--ghost" data-autofocus onClick={() => store.openDialog(null)}>Not now</button>
          <button type="button" className="rz-btn rz-btn--primary" disabled={busy || basis === null} onClick={() => { if (basis) void store.agreeH3(basis) }}>I agree, start</button>
        </>
      }
    >
      <p className="vu-p">TaoMate draws with MiniMax H3, a model by MiniMax. Neither is part of this app. What is not on this PC yet is downloaded now, up to about 42 GB.</p>
      <p className="vu-p">In short:</p>
      <ul className="vu-list">
        <li>In the US you can use it here for personal, non-commercial purposes only. For anything commercial there, and for any use in the EU, the UK and South Korea, also of the results, you need permission from MiniMax first: <LinkButton store={store} link="h3-permission">Ask MiniMax</LinkButton></li>
        <li>TaoMate's own files are for academic research and demonstration only, not for commercial use, wherever you are.</li>
        <li>Say clearly that your results were made with AI when you show them in public.</li>
        <li>Do not imitate a person without their consent, and do not harm, deceive or harass anyone. The full list is in Section V and Exhibit A of the license.</li>
        <li>Do not use the results to improve other AI models.</li>
      </ul>
      <fieldset className="vu-choices">
        <legend className="vu-field__label">Which is true for you?</legend>
        {H3_CHOICES.map((c) => (
          <label key={c.value} className="vu-choice">
            <input type="radio" name="vu-h3-basis" value={c.value} checked={basis === c.value} onChange={() => setBasis(c.value)} />
            <span>{c.label}</span>
          </label>
        ))}
      </fieldset>
      <p className="vu-p">The full text counts: <LinkButton store={store} link="h3-licence">MiniMax H3 Community License Agreement</LinkButton></p>
    </Dialog>
  )
}

export function FolderRow(props: { store: Store; label: string; hint: string; path: string | null; none?: string; kind: FolderKind; clear?: 'wangp' | 'models'; disabled?: boolean }): React.JSX.Element {
  const { store, label, hint, path, kind, clear, disabled } = props
  return (
    <div className="vu-folder">
      <h3 className="vu-field__label">{label}</h3>
      <p className="vu-hint">{hint}</p>
      <p className={`vu-path${path ? '' : ' is-none'}`} title={path ?? undefined}>{path ?? props.none ?? 'None chosen'}</p>
      <div className="vu-row">
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={disabled} aria-label={`${path ? 'Change' : 'Choose'}: ${label}`} onClick={() => void store.pickFolder(kind)}>{path ? 'Change' : 'Choose'}</button>
        {path && <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" aria-label={`Open the folder: ${label}`} onClick={() => void store.run(store.api.openFolder(kind))}><FolderOpen className="rz-icon" aria-hidden />Open</button>}
        {path && clear && <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={disabled} aria-label={`Forget: ${label}`} onClick={() => void store.run(store.api.clearFolder(clear))}>Forget it</button>}
      </div>
    </div>
  )
}

function SettingsDialog(props: { store: Store; s: State }): React.JSX.Element {
  const { store, s } = props
  const { settings, version } = s.app
  return (
    <Dialog id="vu-settings" title="Settings" onClose={() => store.openDialog(null)} foot={<button type="button" className="rz-btn rz-btn--primary" data-autofocus onClick={() => store.openDialog(null)}>Done</button>}>
      <section className="vu-set">
        <h3 className="vu-field__label">Theme</h3>
        <Segments
          label="Theme" value={settings.theme} onPick={(theme) => store.setSettings({ theme })}
          options={[{ value: 'dark', label: 'Dark', icon: Moon }, { value: 'light', label: 'Light', icon: Sun }, { value: 'system', label: 'As Windows', icon: Monitor }]}
        />
      </section>
      <section className="vu-set"><FolderRow store={store} label="Folder for results" hint="Finished videos and pictures are saved here. Nothing is ever overwritten." path={settings.outputDir} kind="output" /></section>
      <section className="vu-set"><FolderRow store={store} label="More models" hint="If another program already has the LTX models, choose its models folder. The app only reads there and downloads less." path={settings.extraModels} kind="models" clear="models" /></section>
      <KnownList store={store} known={s.app.known} />
      <section className="vu-set">
        <h3 className="vu-field__label">About</h3>
        <p className="vu-p">RulZ Video Upscaler {version}, a free part of RulZ AI Tools. MIT License.</p>
        <ul className="vu-list">
          <li>The upscaling engine is taken from Morpho, a part of <LinkButton store={store} link="morpho">crisalida-studio</LinkButton> by Crisálida Pictures (MIT License).</li>
          <li>It runs on <LinkButton store={store} link="wangp">WanGP by DeepBeepMeep</LinkButton> (WanGP Community License 2.0). WanGP is installed separately. Its maker has nothing to do with this app and does not endorse it.</li>
          <li>The models are <LinkButton store={store} link="ltx">LTX-2.5 by Lightricks</LinkButton> (LTX-2.x Community License).</li>
          <li><LinkButton store={store} link="taomate">TaoMate-RefVSR by TaoLiveAIGC</LinkButton> runs on <b>MiniMax H3</b> by MiniMax (<LinkButton store={store} link="h3-licence">MiniMax H3 Community License</LinkButton>). TaoMate&apos;s own files are for academic research and demonstration only, not for commercial use. <LinkButton store={store} link="h3-report">Report forbidden use</LinkButton></li>
          <li>Real skin uses scans from <LinkButton store={store} link="skins">HSRD-100: 100 High-Quality 3D Human Scans Dataset</LinkButton> by Digital Reality Lab (CC BY 4.0), made into flat maps, and follows faces with MediaPipe by Google (Apache License 2.0).</li>
        </ul>
        <p className="vu-p"><LinkButton store={store} link="wiki">Help for this app</LinkButton></p>
      </section>
    </Dialog>
  )
}

function LogDialog(props: { store: Store; dialog: Extract<DialogState, { kind: 'log' }> }): React.JSX.Element {
  const { store, dialog } = props
  const [copied, setCopied] = useState<'no' | 'yes' | 'failed'>('no')
  const pre = useRef<HTMLPreElement>(null)
  const text = (dialog.lines ?? []).join('\n')
  // The newest lines are at the end.
  useLayoutEffect(() => {
    if (pre.current) pre.current.scrollTop = pre.current.scrollHeight
  }, [text])
  const copy = (): void => {
    if (pre.current) void copyText(pre.current).then((worked) => setCopied(worked ? 'yes' : 'failed'))
  }
  return (
    <Dialog
      id="vu-log" title="Log of the engine" wide onClose={() => store.openDialog(null)}
      foot={
        <>
          <span className="vu-grow vu-hint" role="status">{copied === 'yes' ? 'Copied.' : copied === 'failed' ? 'It could not be copied. Mark the text and press Ctrl+C.' : ''}</span>
          <button type="button" className="rz-btn rz-btn--secondary" disabled={text === ''} onClick={copy}><Copy className="rz-icon" aria-hidden />Copy</button>
          <button type="button" className="rz-btn rz-btn--primary" data-autofocus onClick={() => store.openDialog(null)}>Close</button>
        </>
      }
    >
      {dialog.problem ? <Status tone="error">{dialog.problem}</Status>
        : dialog.lines === null ? <p className="vu-hint">Reading the log.</p>
          : text === '' ? <p className="vu-hint">The log is empty. It fills up when the engine runs.</p>
            : <pre className="vu-log" tabIndex={0} aria-label="Log" ref={pre}>{text}</pre>}
    </Dialog>
  )
}

function RemoveDialog(props: { store: Store; s: State; id: string }): React.JSX.Element | null {
  const { store, s, id } = props
  const result = s.app.results.find((r) => r.id === id)
  if (!result) return null
  const there = result.files.filter((f) => f.exists).length
  return (
    <Dialog
      id="vu-remove" title={`Remove ${result.name}?`} onClose={() => store.openDialog(null)}
      foot={
        <>
          <button type="button" className="rz-btn rz-btn--ghost" data-autofocus onClick={() => store.openDialog(null)}>Cancel</button>
          <button type="button" className="rz-btn rz-btn--secondary" onClick={() => void store.removeResult(id, false)}>Only from this list</button>
          {there > 0 && <button type="button" className="rz-btn rz-btn--danger" onClick={() => void store.removeResult(id, true)}>{there === 1 ? 'Also delete the file' : `Also delete the ${there} files`}</button>}
        </>
      }
    >
      <p className="vu-p">{there === 0 ? 'The file is not there any more, so only this entry goes away.' : `You can take it off this list and keep the ${there === 1 ? 'file' : 'files'}, or move the ${there === 1 ? 'file' : 'files'} to the Recycle Bin too.`}</p>
    </Dialog>
  )
}

function ClearDialog(props: { store: Store; bytes: number | null }): React.JSX.Element {
  const { store, bytes } = props
  return (
    <Dialog
      id="vu-clear" title="Remove the kept parts?" onClose={() => store.openDialog(null)}
      foot={
        <>
          <button type="button" className="rz-btn rz-btn--ghost" data-autofocus onClick={() => store.openDialog(null)}>Cancel</button>
          <button type="button" className="rz-btn rz-btn--danger" onClick={() => { store.openDialog(null); void store.run(store.api.clearParts()) }}>Remove them</button>
        </>
      }
    >
      <p className="vu-p">{bytes ? `This frees ${bytesText(bytes)}. ` : ''}Your results and your own files stay. If you render one of these videos again, every shot is made anew. Older results may lose the picture of before in the comparison, when Windows cannot play the original here.</p>
    </Dialog>
  )
}

export function Dialogs(props: { store: Store; s: State }): React.JSX.Element | null {
  const { store, s } = props
  const d = s.dialog
  if (!d) return null
  switch (d.kind) {
    case 'license':
      return <LicenseDialog store={store} which={d.which} busy={d.busy} />
    case 'h3':
      return <H3Dialog store={store} busy={d.busy} />
    case 'settings':
    case 'forget':
    case 'forget-all':
      return (
        <>
          <SettingsDialog store={store} s={s} />
          {d.kind === 'forget' && <ForgetDialog store={store} s={s} id={d.id} />}
          {d.kind === 'forget-all' && <ForgetAllDialog store={store} s={s} />}
        </>
      )
    case 'remember':
      return <RememberDialog store={store} known={s.app.known} given={d.given} />
    case 'log':
      return <LogDialog store={store} dialog={d} />
    case 'remove':
      return <RemoveDialog store={store} s={s} id={d.id} />
    case 'clear':
      return <ClearDialog store={store} bytes={s.app.engine.partsBytes} />
  }
}
