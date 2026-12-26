// The window: the rail on the left, the page on the right. The address (the part after "#") says which screen.
import { useCallback, useEffect, useMemo, useState, useRef } from 'react'
import type { Workflow } from '@shared/flow/run'
import type { RunRow } from '@shared/flow/window'
import mark from '../assets/mark.png'
import markLight from '../assets/mark-light.png'
import { useData, FlowProvider } from './data'
import { parseRoute, placeOf, type Route } from './route'
import { answersFromWorkflow, defaultAnswers, fillDefaults, listsLoading, LISTS, savedFrom, type Answers, type ListId, type Lists } from './workflow'
import { fracOf, listsWanted, needsUser, runCardRow, rowBadge, runProgressText, stepIdName } from './model'
import { Rail, type MeterModel, type RunCardModel } from './ui/Rail'
import * as I from './ui/icons'
import { SetUp } from './screens/SetUp'
import { Approve } from './screens/Approve'
import { Runs } from './screens/Runs'
import { RunPage } from './screens/RunPage'
import { ReviewCaptions, ReviewPictures } from './screens/Review'
import { Result } from './screens/Result'
import { Help, Search, SettingsPanel } from './screens/Panels'
import type { FlowApi } from '@shared/flow/window'

function useRoute(): Route {
  const [hash, setHash] = useState(window.location.hash)
  useEffect(() => {
    const on = (): void => setHash(window.location.hash)
    window.addEventListener('hashchange', on)
    return () => window.removeEventListener('hashchange', on)
  }, [])
  return useMemo(() => parseRoute(hash), [hash])
}

const gb = (mb: number): string => (mb / 1024).toFixed(1)

/** The rail's card: the run that works, else the first that needs the user (a rented machine that is left first), else idle. */
function runCardOf(runs: RunRow[], live: string | null): RunCardModel {
  const row = runCardRow(runs, live)
  if (!row) return { href: '#/runs', dot: 'neutral', stateLabel: 'Idle', name: 'Nothing running', lines: [], bar: null, ringLabel: 'Idle' }
  const running = row.shown === 'working' || row.shown === 'checking'
  const frac = fracOf(row.progress)
  return {
    href: `#/run/${row.id}`,
    dot: running ? 'running' : 'failed',
    stateLabel: row.machine ? rowBadge(row).label : running ? 'Running' : row.shown === 'waiting-for-you' ? 'Waiting for you' : 'Needs you',
    name: row.name,
    lines: [row.allDone ? 'All steps done' : `Step ${row.stepNumber} of ${row.steps}`, ...(row.machine ? [runProgressText(row).sub] : running && row.progress?.total ? [`${(row.progress.done ?? 0).toLocaleString('en-US')} of ${row.progress.total.toLocaleString('en-US')}`] : running ? [] : [stepIdName(row.step)])],
    bar: running ? (row.machine === 'ending' ? 'busy' : (frac ?? 'busy')) : null,
    ringLabel: row.progress?.text ?? stepIdName(row.step)
  }
}

function Shell(): React.JSX.Element {
  const { flow, overview, facts, settings, setSettings } = useData()
  const route = useRoute()
  const [answers, setAnswersState] = useState<Answers>(defaultAnswers)
  const [lists, setLists] = useState<Lists>(listsLoading)
  const [panel, setPanel] = useState<'help' | 'settings' | 'search' | null>(null)
  const [approve, setApprove] = useState(false)

  // the theme is a setting of the window
  const theme = settings?.theme ?? 'dark'
  useEffect(() => {
    document.documentElement.dataset.theme = theme
  }, [theme])

  // the saved prompts, configs and test sets, read from the apps when the set-up page opens (each read starts an app's Python,
  // so not on the other pages, and not when leaving); Try again by opening the screen again
  const wanted = listsWanted(route.page)
  useEffect(() => {
    if (!wanted) return
    let live = true
    const read = (id: ListId): void => {
      const { app, kind, list } = LISTS[id]
      flow.options(app, kind).then(
        (r) => live && setLists((l) => ({ ...l, [id]: 'ok' in r ? { state: 'ready', data: savedFrom(r.ok, list) } : { state: 'error', message: r.error } })),
        () => live && setLists((l) => ({ ...l, [id]: { state: 'error', message: 'The launcher did not answer. Try again.' } }))
      )
    }
    ;(['caption', 'train', 'test'] as const).forEach(read)
    return () => {
      live = false
    }
  }, [flow, wanted])

  const setAnswers = useCallback((f: (a: Answers) => Answers) => setAnswersState((a) => f(a)), [])
  // what the answers leave open takes the first choice (the card, the saved prompt, config and test set)
  const listsBefore = useRef(lists)
  useEffect(() => {
    const before = listsBefore.current
    // (a list that could not be read this time does not make the one before it forgotten)
    const last = { ...before }
    for (const id of ['caption', 'train', 'test'] as const) if (lists[id].state === 'ready') last[id] = lists[id]
    listsBefore.current = last
    setAnswersState((a) => fillDefaults(a, facts, lists, before))
  }, [facts, lists])

  useEffect(() => {
    const on = (e: KeyboardEvent): void => {
      if ((e.ctrlKey || e.metaKey) && !e.altKey && e.key.toLowerCase() === 'k') {
        if (document.querySelector('[aria-modal="true"]')) return
        e.preventDefault()
        setPanel('search')
      }
    }
    document.addEventListener('keydown', on)
    return () => document.removeEventListener('keydown', on)
  }, [])

  // a new screen starts at its top, with the focus on the page (the skip link's target)
  const key = JSON.stringify(route)
  useEffect(() => {
    document.getElementById('fl-scroll')?.scrollTo({ top: 0 })
    document.getElementById('fl-main')?.focus({ preventScroll: true })
  }, [key])

  const runs = overview.state === 'ready' ? overview.data.runs : []
  const live = overview.state === 'ready' ? overview.data.live : null
  const waiting = runs.filter(needsUser).length
  const meters: MeterModel = {
    gpus: (facts?.gpus ?? []).map((g) => {
      const used = g.totalMb - g.freeMb
      return { key: g.uuid, label: `GPU ${g.index}`, vram: `${gb(used)} / ${Math.round(g.totalMb / 1024)} GB`, frac: g.totalMb > 0 ? used / g.totalMb : 0, tip: `${g.name}\nVRAM ${gb(used)} of ${gb(g.totalMb)} GB used` }
    }),
    disk: facts?.diskFreeMb != null ? `${Math.round(facts.diskFreeMb / 1024).toLocaleString('en-US')} GB free` : null
  }

  const applyDraft = (w: Workflow): void => {
    setAnswersState((a) => answersFromWorkflow(w, a))
    window.location.hash = '#/'
  }

  const close = (): void => setPanel(null)
  let page: React.JSX.Element
  switch (route.page) {
    case 'setup':
      page = <SetUp answers={answers} setAnswers={setAnswers} lists={lists} facts={facts} onStart={() => setApprove(true)} />
      break
    case 'runs':
      page = <Runs />
      break
    case 'run':
      page = <RunPage key={route.id} id={route.id} onDraft={applyDraft} />
      break
    case 'review':
      page = <ReviewPictures key={`${route.id}${route.step}`} id={route.id} step={route.step} />
      break
    case 'captions':
      page = <ReviewCaptions key={`${route.id}${route.step}`} id={route.id} step={route.step} />
      break
    case 'result':
      page = <Result key={route.id} id={route.id} onDraft={applyDraft} />
      break
  }

  return (
    <>
      <a className="rz-skip" href="#fl-main" onClick={(e) => { e.preventDefault(); document.getElementById('fl-main')?.focus() }}>Skip to the page</a>
      <Rail
        theme={theme}
        logo={{ dark: mark, light: markLight }}
        brandLabel="AI Studio"
        places={[
          { id: 'workflows', label: 'Workflows', href: '#/', icon: <I.Workflow className="rz-icon" aria-hidden /> },
          { id: 'runs', label: 'Runs', href: '#/runs', icon: <I.ListChecks className="rz-icon" aria-hidden />, badge: { count: waiting, label: `${waiting} ${waiting === 1 ? 'run needs' : 'runs need'} you` } }
        ]}
        current={placeOf(route)}
        runCard={runCardOf(runs, live)}
        meters={meters}
        helpOpen={panel === 'help'}
        onSearch={() => setPanel('search')}
        onHelp={() => setPanel('help')}
        onTheme={() => void setSettings({ theme: theme === 'dark' ? 'light' : 'dark' })}
        onSettings={() => setPanel('settings')}
      />
      <div className="fl-scroll-area" id="fl-scroll">
        <main className="fl-page" id="fl-main" tabIndex={-1} aria-label="Workflows">
          {page}
        </main>
      </div>
      {approve && facts && <Approve answers={answers} facts={facts} onClose={() => setApprove(false)} />}
      {panel === 'search' && <Search onClose={close} />}
      {panel === 'help' && <Help onClose={close} />}
      {panel === 'settings' && <SettingsPanel onClose={close} />}
    </>
  )
}

export function FlowApp({ flow }: { flow: FlowApi }): React.JSX.Element {
  return (
    <FlowProvider flow={flow}>
      <Shell />
    </FlowProvider>
  )
}
