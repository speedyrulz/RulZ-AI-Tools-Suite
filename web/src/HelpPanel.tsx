// The Help panel: the topic list by group with a filter, one topic, or one setting's full text. It sits beside the page on
// a desktop and fills the screen on a phone. Its state is in helpStore (and the address, "#help=...").
import { useCallback, useEffect, useMemo, useRef, useState, type RefCallback, type RefObject } from 'react'
import * as I from './icons'
import { HelpMarkdown } from './HelpMarkdown'
import { closeHelp, consumeSkipRestore, helpBack, helpOpener, openSetting, openTopic, useHelp, type HelpView, type TopicInfo } from './helpStore'
import { useMedia, PHONE_QUERY } from './useMedia'
import { useJump, useSettingHelp, useSettingLabels, useTopicBody, useTopics, useTrainData } from './helpData'
import { openFirstRun } from './firstRunModel'

export const GROUP_ORDER = ['Getting started', 'Train', 'Models', 'Datasets', 'Runs', 'Compare', 'vast.ai', 'Reference']

/** Topics grouped in the manual's order (a group the list does not know comes last). */
export function groupTopics(topics: TopicInfo[], filter: string): { group: string; topics: TopicInfo[] }[] {
  const words = filter.toLowerCase().split(/\s+/).filter(Boolean)
  const keep = topics.filter((t) => {
    const hay = `${t.title} ${t.summary} ${t.group}`.toLowerCase()
    return words.every((w) => hay.includes(w))
  })
  const groups = new Map<string, TopicInfo[]>()
  for (const t of keep) groups.set(t.group, [...(groups.get(t.group) ?? []), t])
  const rank = (g: string) => (GROUP_ORDER.includes(g) ? GROUP_ORDER.indexOf(g) : GROUP_ORDER.length)
  return [...groups.entries()].sort((a, b) => rank(a[0]) - rank(b[0])).map(([group, list]) => ({ group, topics: list }))
}

function Note({ children, retry }: { children: string; retry?: () => void }) {
  return (
    <div className="hp-note" role="status">
      <p>{children}</p>
      {retry && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={retry}>Try again</button>}
    </div>
  )
}

function ListView() {
  const t = useTopics()
  const [q, setQ] = useState('')
  const groups = useMemo(() => (t.state === 'ready' ? groupTopics(t.data, q) : []), [t, q])
  return (
    <>
      <div className="hp-filter">
        <I.Search className="rz-icon" aria-hidden />
        <input className="rz-input" aria-label="Filter help topics" placeholder="Filter topics" value={q} onChange={(e) => setQ(e.target.value)} spellCheck={false} autoComplete="off" />
      </div>
      <button type="button" className="hp-topic hp-topic--start" onClick={() => openFirstRun()}>
        <span className="hp-topic__t"><I.Sparkles className="rz-icon" aria-hidden />Getting started</span>
        <span className="hp-topic__s">A short tour of the new UI.</span>
      </button>
      {t.state === 'loading' && <Note>Loading the help topics.</Note>}
      {t.state === 'error' && <Note retry={t.retry}>{`The help could not be read: ${t.message}`}</Note>}
      {t.state === 'none' && <Note>There are no help topics yet.</Note>}
      {t.state === 'ready' && groups.length === 0 && <Note>No topic matches that.</Note>}
      {groups.map((g) => (
        <section key={g.group} className="hp-group" aria-label={g.group}>
          <h3 className="hp-group__h">{g.group}</h3>
          <ul className="hp-topics">
            {g.topics.map((x) => (
              <li key={x.id}>
                <button type="button" className="hp-topic" onClick={() => openTopic(x.id)}>
                  <span className="hp-topic__t">{x.title}</span>
                  {x.summary && <span className="hp-topic__s">{x.summary}</span>}
                </button>
              </li>
            ))}
          </ul>
        </section>
      ))}
    </>
  )
}

function TopicView({ id, title }: { id: string; title: RefCallback<HTMLHeadingElement> }) {
  const t = useTopicBody(id)
  const data = useTrainData(false)
  const labels = useSettingLabels(data.schema)
  return (
    <>
      {t.state === 'loading' && <Note>Loading.</Note>}
      {t.state === 'none' && <Note>{`There is no help topic called ${id}.`}</Note>}
      {t.state === 'error' && <Note retry={t.retry}>{`The topic could not be read: ${t.message}`}</Note>}
      {t.state === 'ready' && (
        <>
          <h3 className="hp-title" ref={title} tabIndex={-1}>{t.data.title}</h3>
          <p className="hp-kicker rz-faint">{t.data.group}</p>
          <HelpMarkdown text={t.data.markdown} />
          {t.data.settings.length > 0 && (
            <section className="hp-related" aria-label="Settings in this topic">
              <h4 className="hp-h">Settings in this topic</h4>
              <ul className="hp-chips">
                {t.data.settings.map((k) => (
                  <li key={k}><button type="button" className="rz-chip" onClick={() => openSetting(k)}>{labels.get(k) ?? k}</button></li>
                ))}
              </ul>
            </section>
          )}
        </>
      )}
    </>
  )
}

function SettingView({ keyName, title }: { keyName: string; title: RefCallback<HTMLHeadingElement> }) {
  const s = useSettingHelp(keyName)
  const topics = useTopics()
  const data = useTrainData()
  const { plan, go } = useJump(data)
  const meta = data.schema?.settings.find((x) => x.key === keyName)
  const label = meta?.label || keyName
  const where = plan(keyName)
  const titles = new Map(topics.state === 'ready' ? topics.data.map((x) => [x.id, x.title]) : [])
  return (
    <>
      <h3 className="hp-title" ref={title} tabIndex={-1}>{label}</h3>
      <p className="hp-kicker rz-faint"><code className="hp-code">{keyName}</code>{meta ? ` · ${meta.section}` : ''}</p>
      {meta?.hint && <p className="hp-hint">{meta.hint}</p>}
      {s.state === 'loading' && <Note>Loading.</Note>}
      {s.state === 'error' && <Note retry={s.retry}>{`The text could not be read: ${s.message}`}</Note>}
      {s.state === 'none' && (
        <>
          <Note>There is no full explanation for this setting yet.</Note>
        </>
      )}
      {s.state === 'ready' && (
        <>
          <HelpMarkdown text={s.data.long} />
          {s.data.topics.length > 0 && (
            <section className="hp-related" aria-label="Read more">
              <h4 className="hp-h">Read more</h4>
              <ul className="hp-chips">
                {s.data.topics.map((id) => (
                  <li key={id}><button type="button" className="rz-chip" onClick={() => openTopic(id)}>{titles.get(id) ?? id}</button></li>
                ))}
              </ul>
            </section>
          )}
        </>
      )}
      {where && (
        <div className="hp-go">
          {where.hidden && <p className="hp-hidden"><I.Info className="rz-icon" aria-hidden />Not shown on the Train page now: {where.hidden}. It is in {where.where}.</p>}
          <button type="button" className="rz-btn rz-btn--secondary" onClick={() => { void go(keyName).then((ok) => { if (ok) closeHelp({ restoreFocus: false }) }) }}>
            <I.ArrowRight className="rz-icon" aria-hidden />Go to the setting
          </button>
        </div>
      )}
    </>
  )
}

const viewKey = (v: HelpView): string => (v.kind === 'list' ? 'list' : v.kind === 'topic' ? `t:${v.id}` : `s:${v.key}`)

export function HelpPanel({ returnFocus }: { returnFocus: RefObject<HTMLElement | null> }) {
  const help = useHelp()
  const close = useRef<HTMLButtonElement>(null)
  const box = useRef<HTMLElement>(null)
  const phone = useMedia(PHONE_QUERY)
  useEffect(() => {
    close.current?.focus()
    const esc = (e: KeyboardEvent) => {
      // a dialog on top (the search, the first-run guide) takes the key
      if (e.key === 'Escape' && !e.defaultPrevented && !document.querySelector('[aria-modal="true"]')) closeHelp()
    }
    document.addEventListener('keydown', esc)
    return () => {
      document.removeEventListener('keydown', esc)
      // the focus goes back to what opened the panel (the (i), What is this?, the search, the Help button); when that is
      // gone, to the Help button. A jump to a setting puts the focus on the setting instead.
      if (consumeSkipRestore()) return
      const o = helpOpener()
      ;(o?.isConnected ? o : returnFocus.current)?.focus()
    }
  }, [returnFocus])
  // a full-screen sheet on a phone holds the focus: Tab stays inside it
  useEffect(() => {
    if (!phone) return
    const trap = (e: KeyboardEvent) => {
      const el = box.current
      if (e.key !== 'Tab' || !el) return
      const t = Array.from(el.querySelectorAll<HTMLElement>('a[href], button:not([disabled]), input:not([disabled]), [tabindex]:not([tabindex="-1"])'))
      if (!t.length) return
      const at = document.activeElement
      if (!el.contains(at) || (e.shiftKey && at === t[0]) || (!e.shiftKey && at === t[t.length - 1])) {
        e.preventDefault()
        ;(e.shiftKey ? t[t.length - 1] : t[0]).focus()
      }
    }
    document.addEventListener('keydown', trap)
    return () => document.removeEventListener('keydown', trap)
  }, [phone])
  const key = viewKey(help.view)
  // a view reached by a link: the focus moves to its title once the title is drawn (not for the view the panel opened on)
  const seen = useRef<string | null>(null)
  const want = useRef(false)
  if (seen.current !== key) {
    want.current = seen.current != null
    seen.current = key
  }
  const title = useCallback<RefCallback<HTMLHeadingElement>>((el) => {
    if (el && want.current) {
      want.current = false
      el.focus()
    }
  }, [])
  const v = help.view
  return (
    <aside className="rz-panel hp-panel" aria-label="Help" ref={box}>
      <div className="rz-panel__head">
        {v.kind !== 'list' && (
          <button type="button" className="rz-iconbtn" aria-label="Back" title="Back" onClick={helpBack}>
            <I.ArrowLeft className="rz-icon" aria-hidden />
          </button>
        )}
        <h2 className="rz-panel__title">Help</h2>
        <button ref={close} className="rz-iconbtn" aria-label="Close help" title="Close help" onClick={() => closeHelp()}>
          <I.X className="rz-icon" aria-hidden />
        </button>
      </div>
      <div className="rz-panel__body hp-body" key={key}>
        {v.kind === 'list' && <ListView />}
        {v.kind === 'topic' && <TopicView id={v.id} title={title} />}
        {v.kind === 'setting' && <SettingView keyName={v.key} title={title} />}
      </div>
    </aside>
  )
}
