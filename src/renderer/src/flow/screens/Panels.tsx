// The search (Ctrl+K), the Help panel and the Settings panel.
import { useEffect, useId, useMemo, useRef, useState } from 'react'
import { useData } from '../data'
import { go } from '../nav'
import { searchEntries } from '../model'
import { SidePanel, useModal } from '../ui/modal'
import { Switch } from '../ui/parts'
import * as I from '../ui/icons'

export function Search({ onClose }: { onClose: () => void }): React.JSX.Element {
  const { overview } = useData()
  const box = useRef<HTMLDivElement>(null)
  const [q, setQ] = useState('')
  const [at, setAt] = useState(0)
  const list = useId()
  useModal(box, onClose)
  const found = useMemo(() => searchEntries(overview.state === 'ready' ? overview.data.runs : [], q), [overview, q])
  useEffect(() => setAt(0), [q])
  useEffect(() => {
    document.getElementById(`${list}-${at}`)?.scrollIntoView({ block: 'nearest' })
  }, [at, q, list])
  // Where the mouse was: a list that scrolls under a mouse at rest must not take the highlight back.
  const pointer = useRef<{ x: number; y: number } | null>(null)
  const point = (e: React.MouseEvent, i: number): void => {
    const last = pointer.current
    pointer.current = { x: e.screenX, y: e.screenY }
    if (last && (last.x !== e.screenX || last.y !== e.screenY)) setAt(i)
  }
  const open = (i: number): void => {
    const e = found[i]
    if (!e) return
    go(e.to)
    onClose()
  }
  const key = (e: React.KeyboardEvent): void => {
    if (e.key === 'ArrowDown') {
      e.preventDefault()
      setAt((a) => Math.min(found.length - 1, a + 1))
    } else if (e.key === 'ArrowUp') {
      e.preventDefault()
      setAt((a) => Math.max(0, a - 1))
    } else if (e.key === 'Enter') {
      e.preventDefault()
      open(at)
    }
  }
  return (
    <div className="fl-scrim fl-scrim--top" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <div className="rz-dialog fl-search-box" role="dialog" aria-modal="true" aria-label="Search" ref={box}>
        <div className="rz-search fl-search-field">
          <I.Search className="rz-icon" aria-hidden />
          <input
            className="rz-input" data-autofocus placeholder="Search places and runs" aria-label="Search places and runs" role="combobox" aria-expanded="true" aria-controls={list}
            aria-activedescendant={found[at] ? `${list}-${at}` : undefined} value={q} onChange={(e) => setQ(e.target.value)} onKeyDown={key} autoComplete="off" spellCheck={false}
          />
          <span className="rz-kbd" aria-hidden>Esc</span>
        </div>
        <ul className="fl-results" id={list} role="listbox" aria-label="Results">
          {found.length === 0 && <li className="fl-results__none" role="option" aria-selected={false}>Nothing matches “{q}”.</li>}
          {found.map((e, i) => (
            <li key={e.key} id={`${list}-${i}`} role="option" aria-selected={i === at} className={`rz-menu__item${i === at ? ' is-highlighted' : ''}`} onMouseMove={(e) => point(e, i)} onClick={() => open(i)}>
              <span className="fl-grow"><span className="rz-row__name">{e.title}</span><br /><span className="rz-row__meta">{e.sub}</span></span>
            </li>
          ))}
        </ul>
      </div>
    </div>
  )
}

export function Help({ onClose }: { onClose: () => void }): React.JSX.Element {
  return (
    <SidePanel title="How a workflow works" id="help" onClose={onClose}>
      <div className="fl-prose">
        <p>A workflow makes a LoRA from start to finish: it collects pictures, lets you look at them, prepares them, writes a caption for each, checks the dataset, trains the LoRA and tests it.</p>
        <p>You set up each step once, then approve it. After that it runs by itself, one step after the other, even when this window is closed. Only one workflow runs at a time.</p>
        <p>When you asked to look, it waits for you after collecting and after captioning. You untick the pictures that do not belong and correct the captions. Nothing is deleted: a picture you leave out stays in its folder and is not used.</p>
        <p>You can pause it, stop it, or close it. Pause carries on where it was. Stop ends the programs it started. Close ends the run for good, and its files stay in their folder.</p>
        <p>When it is done, the result page shows the best save, the test pictures and the scores. With reference photos the pictures are scored; without them you get the pictures only.</p>
        <p>The training with its test can run on a machine rented on vast.ai, and so can captioning, on another one. You say what may be rented for each and type one spending limit for the whole workflow. It has to cover all machines at their most expensive, and nothing is rented that could go past it. The other steps run on this PC.</p>
        <p>A rented machine is deleted once every file is on this PC. If a file is missing, it is stopped instead, and you decide. A stopped machine still costs money for its disk each day, on top of your limit.</p>
      </div>
    </SidePanel>
  )
}

export function SettingsPanel({ onClose }: { onClose: () => void }): React.JSX.Element {
  const { flow, facts, settings, setSettings, reloadFacts, fail } = useData()
  const [busy, setBusy] = useState(false)
  const change = async (): Promise<void> => {
    setBusy(true)
    try {
      const pick = await flow.chooseFolder('runs')
      if (pick) {
        const no = await flow.setRunsFolder(pick)
        if (no) fail(no)
        reloadFacts()
      }
    } finally {
      setBusy(false)
    }
  }
  return (
    <SidePanel title="Settings" id="settings" onClose={onClose}>
      <div className="fl-prose">
        <div className="fl-sw">
          <span>
            <b className="fl-lab" id="awake-l">Keep this PC awake while a workflow works</b>
            <span className="fl-hint" id="awake-h">Stops Windows from going to sleep by itself while a step runs. Closing the lid or pressing the sleep button still puts it to sleep.</span>
          </span>
          <Switch checked={settings?.keepAwake ?? true} disabled={!settings} label="Keep this PC awake while a workflow works" onChange={(v) => void setSettings({ keepAwake: v })} />
        </div>
        <div className="fl-f">
          <b className="fl-lab">Where new runs are saved</b>
          <span className="fl-path" aria-live="polite">{facts?.runsFolder ?? 'Reading…'}</span>
          <div>
            <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => void change()}><I.FolderOpen className="rz-icon" aria-hidden />Change</button>
          </div>
        </div>
      </div>
    </SidePanel>
  )
}
