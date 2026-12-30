import { memo, useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { usePath } from './nav'
import { placeFromPath, PLACES } from './router'
import { useSnapshot } from './store'
import { chipModel, isStale, pillModel } from './pill'
import { applyTheme, otherTheme, readTheme, writeTheme, Theme } from './theme'
import { BottomBar } from './components'
import { Rail } from './Rail'
import { HelpPanel } from './HelpPanel'
import { installHelpAddress, toggleHelp, useHelp } from './helpStore'
import { SearchPalette, useSearchKey } from './Search'
import { FirstRun } from './FirstRun'
import { openFirstRun, shouldShowFirstRun, useFirstRunOpen } from './firstRunModel'
import { useTrainEpoch } from './settingJump'
import { PlacePage } from './pages'
import { GpusPage } from './GpusPage'
import { RunsPage } from './RunsPage'
import { RunPage } from './RunPage'
import { ComparePage } from './ComparePage'
import { NoSuchTest, TestPage } from './TestPage'
import { Toasts } from './Toasts'
import { SettingsPage } from './SettingsPage'
import { TrainPage } from './TrainPage'
import { DatasetsRoute } from './DatasetsPage'
import { pageKey, parseRoute } from './route'
import { ModelCleanupHost } from './ModelsPanel'
import { SentFolders } from './SentFolders'

// The frame draws again on every live `current` push (the pill, the chip): a page draws again only when its own props change
// (what it reads itself it still follows).
const Runs = memo(RunsPage)
const Run = memo(RunPage)
const Settings = memo(SettingsPage)
const Compare = memo(ComparePage)
const Test = memo(TestPage)
const Train = memo(TrainPage)
const Gpus = memo(GpusPage)
const Datasets = memo(DatasetsRoute)

export function App() {
  const path = usePath()
  const place = placeFromPath(path)
  const route = parseRoute(path)
  const snap = useSnapshot()
  const [theme, setTheme] = useState<Theme>(() => readTheme())
  const help = useHelp().open
  const firstRun = useFirstRunOpen()
  const trainEpoch = useTrainEpoch()
  const helpBtn = useRef<HTMLButtonElement>(null)
  useSearchKey()
  // the Help panel's place in the address (#help=...), and the first-run guide once per browser
  useEffect(() => installHelpAddress(), [])
  useEffect(() => {
    if (shouldShowFirstRun()) openFirstRun()
  }, [])

  const onSettings = route.page === 'settings'
  const onTrain = route.page === 'place' && place === 'train'
  // The Settings page belongs to no place: the rail highlights none of them.
  const shownPlace = onSettings ? null : place
  const onRun = route.page === 'run'
  useEffect(() => {
    // (a run's page names the tab itself, after the run)
    if (!onRun) document.title = `${onSettings ? 'Settings' : PLACES.find((p) => p.id === place)?.label ?? 'Train'} - RulZ AI Trainer`
  }, [place, onSettings, onRun])

  // Another page: it starts at its top (every page scrolls in the same box), and the keyboard goes on from the page when
  // what had the focus is gone with the old one. A run's views are one page.
  const page = pageKey(path)
  const lastPage = useRef(page)
  const moved = useRef(false)
  useLayoutEffect(() => {
    if (lastPage.current === page) return
    lastPage.current = page
    moved.current = true
    const main = document.getElementById('rz-main')
    if (main) main.scrollTop = 0
  }, [page])
  useEffect(() => {
    if (!moved.current) return
    moved.current = false
    const at = document.activeElement
    if (!at || at === document.body) document.getElementById('rz-main')?.focus({ preventScroll: true })
  }, [page])

  const pickTheme = useCallback((next: Theme) => {
    setTheme(next)
    applyTheme(next)
    writeTheme(next)
  }, [])
  const toggleTheme = () => pickTheme(otherTheme(theme))

  const stale = isStale(snap.state != null, snap.dropped)
  const loading = snap.state == null
  const pill = pillModel(snap.state)
  const chip = chipModel(snap.state)
  const rows = (snap.state?.machine?.rows ?? []).map((r) => `${r.label}: ${Math.round(r.free)} GB free of ${Math.round(r.total)}`).join('\n')

  return (
    <>
      <a className="rz-skip" href="#rz-main" onClick={(e) => { e.preventDefault(); document.getElementById('rz-main')?.focus() }}>Skip to the page</a>
      <Rail
        theme={theme}
        place={shownPlace}
        pill={pill}
        chip={chip}
        rows={rows}
        stale={stale}
        loading={loading}
        help={help}
        helpBtn={helpBtn}
        onHelp={toggleHelp}
        onTheme={toggleTheme}
      />
      <main id="rz-main" tabIndex={-1} className={route.page === 'runs' || route.page === 'run' || route.page === 'compare' || onTrain ? 'rz-main--work' : undefined}>
        {snap.fatal && (
          <div className="rz-lost" role="alert">
            <span>Lost the connection. Reload the page.</span>
            <button className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => location.reload()}>Reload</button>
          </div>
        )}
        <SentFolders />
        {route.page === 'runs' && <Runs />}
        {route.page === 'run' && <Run key={route.id} id={route.id} view={route.view} />}
        {route.page === 'settings' && <Settings />}
        {route.page === 'compare' && !route.test && !route.badTest && <Compare />}
        {route.page === 'compare' && route.badTest && <NoSuchTest />}
        {route.page === 'compare' && route.test && <Test key={`${route.test.where}/${route.test.id}`} where={route.test.where} id={route.test.id} />}
        {onTrain && <Train key={trainEpoch} />}
        {route.page === 'place' && place === 'gpus' && <Gpus />}
        {route.page === 'place' && place === 'datasets' && <Datasets path={path} />}
        {route.page === 'place' && !onTrain && place !== 'gpus' && place !== 'datasets' && <PlacePage place={place} pill={pill} showRun={false} stale={stale} loading={loading} />}
      </main>
      {help && <HelpPanel returnFocus={helpBtn} />}
      <SearchPalette />
      {firstRun && <FirstRun theme={theme} onTheme={pickTheme} />}
      <BottomBar place={shownPlace} />
      <Toasts />
      <ModelCleanupHost />
    </>
  )
}
